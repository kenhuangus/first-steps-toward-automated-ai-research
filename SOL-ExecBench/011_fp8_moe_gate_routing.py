# Copyright 2026 Recursive
# SPDX-License-Identifier: Apache-2.0

"""FP8 MoE gate routing: E4M3 quant-dequant in Triton, cuBLASLt FAST_16BF GEMM with timed autotune over 32 heuristic candidates, NVRTC-compiled group-limited top-K launched via the Driver API."""

import torch
import triton
import triton.language as tl
import ctypes
import struct

_N_ROUTED = 256
_HIDDEN = 7168
_KB = _HIDDEN // 128

# ---- Triton QDQ kernel: outputs W in normal [N, K] layout ----
@triton.jit
def _qdq_xw_kernel(
    X_ptr, SX_ptr, W_ptr, SW_ptr, XOUT_ptr, WOUT_ptr, M, X_BLOCKS,
    BLOCK_M: tl.constexpr, W_BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < X_BLOCKS:
        pid_m = pid // 56
        pid_k = pid - pid_m * 56
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_k * 128 + tl.arange(0, 128)
        mask_m = offs_m < M
        x = tl.load(
            X_ptr + offs_m[:, None] * 7168 + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        x_scale = tl.load(SX_ptr + offs_m * 56 + pid_k, mask=mask_m, other=1.0)
        x_inv_scale = 1.0 / x_scale
        x_fp8 = tl.clamp(x * x_inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
        x_dq = x_fp8.to(tl.float16) * x_scale[:, None].to(tl.float16)
        tl.store(
            XOUT_ptr + offs_m[:, None] * 7168 + offs_k[None, :],
            x_dq,
            mask=mask_m[:, None],
        )
    else:
        wpid = pid - X_BLOCKS
        tiles_n = 256 // W_BLOCK_N
        pid_k = wpid // tiles_n
        pid_nt = wpid - pid_k * tiles_n
        offs_n = pid_nt * W_BLOCK_N + tl.arange(0, W_BLOCK_N)
        offs_k = pid_k * 128 + tl.arange(0, 128)
        n_block = (pid_nt * W_BLOCK_N) // 128
        w = tl.load(
            W_ptr + offs_n[:, None] * 7168 + offs_k[None, :],
            eviction_policy="evict_first",
        ).to(tl.float32)
        w_scale = tl.load(SW_ptr + pid_k * 2 + n_block)
        w_inv_scale = 1.0 / w_scale
        w_fp8 = tl.clamp(w * w_inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        w_dq = w_fp8.to(tl.float16) * w_scale.to(tl.float16)
        tl.store(
            WOUT_ptr + offs_n[:, None] * 7168 + offs_k[None, :],
            w_dq,
        )


# ---- NVRTC CUDA routing kernel ----
_ROUTE_CUDA_SRC = r"""
extern "C" {

__device__ __forceinline__ float h2f(const unsigned short* p) {
    float r;
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(*p));
    return r;
}

__device__ __forceinline__ float bf2f(const unsigned short* p) {
    float r;
    asm volatile("cvt.f32.bf16 %0, %1;" : "=f"(r) : "h"(*p));
    return r;
}

__launch_bounds__(128, 8)
__global__ void route_topk8_norm(
    const unsigned short* __restrict__ logits,
    long long* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    const unsigned short* __restrict__ bias,
    float scale_val,
    int rows)
{
    const int E = 256;
    const int G = 8;
    const int PG = 32;
    const int K = 8;
    const unsigned kMask = 0xffffffffu;
    const float kNegInf = -__int_as_float(0x7f800000);

    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= rows) return;

    const unsigned short* row_ptr = logits + (long long)row * E;
    float route[8];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        int e = g * PG + lane;
        float v = h2f(&row_ptr[e]);
        float s = 1.0f / (1.0f + __expf(-v));
        route[g] = s + bf2f(&bias[e]);
    }

    float group_scores[8];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        float v = route[g];
        float first_val = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            first_val = fmaxf(first_val, __shfl_xor_sync(kMask, first_val, off));
        unsigned int max_mask_top1 = __ballot_sync(kMask, v == first_val);
        int argmax_lane = __ffs(max_mask_top1) - 1;
        float second_val = (lane == argmax_lane) ? kNegInf : v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            second_val = fmaxf(second_val, __shfl_xor_sync(kMask, second_val, off));
        group_scores[g] = first_val + second_val;
    }

    float v0 = kNegInf, v1 = kNegInf, v2 = kNegInf, v3 = kNegInf;
    int i0 = 8, i1 = 9, i2 = 10, i3 = 11;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        float v = group_scores[g];
        if (v > v0 || (v == v0 && g < i0)) {
            v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = g;
        } else if (v > v1 || (v == v1 && g < i1)) {
            v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = g;
        } else if (v > v2 || (v == v2 && g < i2)) {
            v3 = v2; i3 = i2; v2 = v; i2 = g;
        } else if (v > v3 || (v == v3 && g < i3)) {
            v3 = v; i3 = g;
        }
    }

    int kept_groups[4];
    kept_groups[0] = i0; kept_groups[1] = i1;
    kept_groups[2] = i2; kept_groups[3] = i3;
    unsigned int used_mask = 0;

    float my_v = kNegInf;
    int my_i = E;
    float kth = kNegInf;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        float best = kNegInf;
        int best_idx = E;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int g = kept_groups[j];
            float cv = ((used_mask >> g) & 1u) ? kNegInf : route[g];
            int idx = g * PG + lane;
            if (cv > best || (cv == best && idx < best_idx)) {
                best = cv; best_idx = idx;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_down_sync(kMask, best, off);
            int other_idx = __shfl_down_sync(kMask, best_idx, off);
            if (other > best || (other == best && other_idx < best_idx)) {
                best = other; best_idx = other_idx;
            }
        }
        float chosen_v = __shfl_sync(kMask, best, 0);
        int chosen_idx = __shfl_sync(kMask, best_idx, 0);
        if (lane == k) { my_v = chosen_v; my_i = chosen_idx; }
        if (k == K - 1) kth = chosen_v;
        int chosen_g = chosen_idx >> 5;
        int chosen_l = chosen_idx & 31;
        if (lane == chosen_l) used_mask |= (1u << chosen_g);
    }

    unsigned int my_key = (lane < K)
        ? ((my_v > kth ? 0u : (1u << 24)) | (unsigned int)(my_i))
        : 0xffffffffu;

    const unsigned TOPK_MASK = 0xffu;
    if (lane < K) {
        #pragma unroll
        for (int sz = 2; sz <= 8; sz <<= 1) {
            #pragma unroll
            for (int stride = sz >> 1; stride > 0; stride >>= 1) {
                unsigned int pkey = __shfl_xor_sync(TOPK_MASK, my_key, stride);
                float pv = __shfl_xor_sync(TOPK_MASK, my_v, stride);
                bool i_low = ((lane & stride) == 0);
                bool asc = ((lane & sz) == 0);
                bool take_min = (i_low == asc);
                bool swap = take_min ? (my_key > pkey) : (my_key < pkey);
                if (swap) { my_key = pkey; my_v = pv; }
            }
        }

        int final_i = (int)(my_key & 0xffu);
        float unbiased = my_v - bf2f(&bias[final_i]);
        float sum_val = unbiased;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            sum_val += __shfl_xor_sync(TOPK_MASK, sum_val, off);
        float inv = scale_val / sum_val;

        long long out_base = (long long)row * K;
        topk_idx[out_base + lane] = (long long)final_i;
        topk_w[out_base + lane] = unbiased * inv;
    }
}

}
"""

# ---- Library loading ----
_cuda = None
_nvrtc = None

def _libs():
    global _cuda, _nvrtc
    if _cuda is not None:
        return
    for n in ("libcuda.so.1", "libcuda.so"):
        try:
            _cuda = ctypes.CDLL(n, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            pass
    if _cuda is None:
        raise RuntimeError("libcuda load failed")
    for n in ("libnvrtc.so.12", "libnvrtc.so"):
        try:
            _nvrtc = ctypes.CDLL(n, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            pass
    if _nvrtc is None:
        raise RuntimeError("libnvrtc load failed")


_compiled = {}

def _get_route_fn(device_idx):
    if device_idx in _compiled:
        return _compiled[device_idx]
    _libs()

    _nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    _nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p)]
    _nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    _nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    _nvrtc.nvrtcGetCUBINSize.restype = ctypes.c_int
    _nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    _nvrtc.nvrtcGetCUBIN.restype = ctypes.c_int
    _nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    _nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int
    _nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    _cuda.cuModuleLoadData.restype = ctypes.c_int
    _cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    _cuda.cuModuleGetFunction.restype = ctypes.c_int
    _cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    _cuda.cuLaunchKernel.restype = ctypes.c_int
    _cuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]

    src = _ROUTE_CUDA_SRC.encode()
    prog = ctypes.c_void_p()
    _nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"route.cu", 0, None, None)
    opts = [b"--gpu-architecture=sm_100", b"--use_fast_math", b"-default-device"]
    opt_arr = (ctypes.c_char_p * len(opts))(*opts)
    r = _nvrtc.nvrtcCompileProgram(prog, len(opts), opt_arr)
    if r != 0:
        log_sz = ctypes.c_size_t()
        _nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(log_sz.value)
        _nvrtc.nvrtcGetProgramLog(prog, log_buf)
        raise RuntimeError(f"NVRTC compile failed ({r}): {log_buf.value.decode()}")

    cubin_sz = ctypes.c_size_t()
    _nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz))
    cubin = ctypes.create_string_buffer(cubin_sz.value)
    _nvrtc.nvrtcGetCUBIN(prog, cubin)
    _nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    mod = ctypes.c_void_p()
    _cuda.cuModuleLoadData(ctypes.byref(mod), cubin)
    fn = ctypes.c_void_p()
    _cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"route_topk8_norm")

    _compiled[device_idx] = fn
    return fn


# ---- cuBLASLt via ctypes for FP16 GEMM ----
CUBLAS_OP_T = 1
CUDA_R_16F = 2
CUDA_R_32F = 0
CUBLAS_COMPUTE_32F = 68
CUBLAS_COMPUTE_32F_FAST_16BF = 75
DESC_TRANSA = 3
PREF_MAX_WS_BYTES = 1
CUBLASLT_OK = 0

_WS_BYTES = 128 * 1024 * 1024  # 128MB workspace

class _LtAlgo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]

class _LtHeuristicResult(ctypes.Structure):
    _fields_ = [
        ("algo", _LtAlgo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]

_lt_lib = None
_lt_handle = None
_lt_workspace = None
_lt_plans = {}
_lt_init_done = False

_alpha_box = ctypes.c_float(1.0)
_beta_box = ctypes.c_float(0.0)
_alpha_ref = ctypes.byref(_alpha_box)
_beta_ref = ctypes.byref(_beta_box)

def _init_cublaslt():
    global _lt_lib, _lt_handle, _lt_workspace, _lt_init_done
    if _lt_init_done:
        return
    candidates = [
        "/usr/local/cuda/lib64/libcublasLt.so.13",
        "/usr/lib/x86_64-linux-gnu/libcublasLt.so.13",
        "libcublasLt.so.13",
        "/usr/local/cuda/lib64/libcublasLt.so.12",
        "libcublasLt.so.12",
        "libcublasLt.so",
    ]
    for path in candidates:
        try:
            _lt_lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            continue
    if _lt_lib is None:
        _lt_init_done = True
        return
    VP = ctypes.c_void_p
    _lt_lib.cublasLtCreate.argtypes = [ctypes.POINTER(VP)]
    _lt_lib.cublasLtCreate.restype = ctypes.c_int
    _lt_lib.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(VP), ctypes.c_int, ctypes.c_int]
    _lt_lib.cublasLtMatmulDescCreate.restype = ctypes.c_int
    _lt_lib.cublasLtMatmulDescSetAttribute.argtypes = [VP, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    _lt_lib.cublasLtMatmulDescSetAttribute.restype = ctypes.c_int
    _lt_lib.cublasLtMatrixLayoutCreate.argtypes = [ctypes.POINTER(VP), ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64]
    _lt_lib.cublasLtMatrixLayoutCreate.restype = ctypes.c_int
    _lt_lib.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(VP)]
    _lt_lib.cublasLtMatmulPreferenceCreate.restype = ctypes.c_int
    _lt_lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [VP, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    _lt_lib.cublasLtMatmulPreferenceSetAttribute.restype = ctypes.c_int
    _lt_lib.cublasLtMatmulPreferenceDestroy.argtypes = [VP]
    _lt_lib.cublasLtMatmulPreferenceDestroy.restype = ctypes.c_int
    _lt_lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [
        VP, VP, VP, VP, VP, VP, VP,
        ctypes.c_int, ctypes.POINTER(_LtHeuristicResult), ctypes.POINTER(ctypes.c_int)
    ]
    _lt_lib.cublasLtMatmulAlgoGetHeuristic.restype = ctypes.c_int
    _lt_lib.cublasLtMatmul.argtypes = [
        VP, VP, ctypes.c_void_p,
        ctypes.c_void_p, VP, ctypes.c_void_p, VP,
        ctypes.c_void_p, ctypes.c_void_p, VP,
        ctypes.c_void_p, VP,
        ctypes.POINTER(_LtAlgo),
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    ]
    _lt_lib.cublasLtMatmul.restype = ctypes.c_int
    h = ctypes.c_void_p()
    rc = _lt_lib.cublasLtCreate(ctypes.byref(h))
    if rc != CUBLASLT_OK:
        _lt_lib = None
        _lt_init_done = True
        return
    _lt_handle = h
    _lt_workspace = torch.empty(_WS_BYTES, dtype=torch.uint8, device='cuda')
    _lt_init_done = True

def _get_lt_plan(M, x_dq, w_dq, logits_buf):
    """Get or create + autotune cuBLASLt plan."""
    if M in _lt_plans:
        return _lt_plans[M]
    _init_cublaslt()
    if _lt_lib is None:
        _lt_plans[M] = None
        return None

    K = _HIDDEN
    N = _N_ROUTED

    desc = ctypes.c_void_p()
    rc = _lt_lib.cublasLtMatmulDescCreate(ctypes.byref(desc), CUBLAS_COMPUTE_32F_FAST_16BF, CUDA_R_32F)
    if rc != CUBLASLT_OK:
        _lt_plans[M] = None
        return None
    opA = ctypes.c_int(CUBLAS_OP_T)
    _lt_lib.cublasLtMatmulDescSetAttribute(desc, DESC_TRANSA, ctypes.byref(opA), ctypes.sizeof(opA))

    la = ctypes.c_void_p()
    _lt_lib.cublasLtMatrixLayoutCreate(ctypes.byref(la), CUDA_R_16F, K, N, K)
    lb = ctypes.c_void_p()
    _lt_lib.cublasLtMatrixLayoutCreate(ctypes.byref(lb), CUDA_R_16F, K, M, K)
    lc = ctypes.c_void_p()
    _lt_lib.cublasLtMatrixLayoutCreate(ctypes.byref(lc), CUDA_R_16F, N, M, N)

    pref = ctypes.c_void_p()
    _lt_lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
    ws = ctypes.c_size_t(_WS_BYTES)
    _lt_lib.cublasLtMatmulPreferenceSetAttribute(pref, PREF_MAX_WS_BYTES, ctypes.byref(ws), ctypes.sizeof(ws))

    NUM_CANDS = 32
    results = (_LtHeuristicResult * NUM_CANDS)()
    returned = ctypes.c_int(0)
    rc = _lt_lib.cublasLtMatmulAlgoGetHeuristic(
        _lt_handle, desc, la, lb, lc, lc, pref, NUM_CANDS, results, ctypes.byref(returned)
    )
    _lt_lib.cublasLtMatmulPreferenceDestroy(pref)

    if rc != CUBLASLT_OK or returned.value == 0:
        _lt_plans[M] = None
        return None

    ws_ptr = ctypes.c_void_p(_lt_workspace.data_ptr())
    ws_size = ctypes.c_size_t(_WS_BYTES)

    # Timed autotune
    w_ptr = ctypes.c_void_p(w_dq.data_ptr())
    x_ptr = ctypes.c_void_p(x_dq.data_ptr())
    c_ptr = ctypes.c_void_p(logits_buf.data_ptr())
    null_ptr = ctypes.c_void_p(0)

    best_idx = 0
    best_ms = float('inf')
    for i in range(returned.value):
        if results[i].state != CUBLASLT_OK or results[i].workspaceSize > _WS_BYTES:
            continue
        algo = _LtAlgo()
        for j in range(8):
            algo.data[j] = results[i].algo.data[j]
        algo_ref = ctypes.byref(algo)
        # warmup
        rc = _lt_lib.cublasLtMatmul(
            _lt_handle, desc, _alpha_ref,
            w_ptr, la, x_ptr, lb, _beta_ref,
            c_ptr, lc, c_ptr, lc,
            algo_ref, ws_ptr, ws_size, null_ptr,
        )
        if rc != CUBLASLT_OK:
            continue
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            _lt_lib.cublasLtMatmul(
                _lt_handle, desc, _alpha_ref,
                w_ptr, la, x_ptr, lb, _beta_ref,
                c_ptr, lc, c_ptr, lc,
                algo_ref, ws_ptr, ws_size, null_ptr,
            )
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end)
        if ms < best_ms:
            best_ms = ms
            best_idx = i

    algo = _LtAlgo()
    for j in range(8):
        algo.data[j] = results[best_idx].algo.data[j]

    plan = {
        "desc": desc, "la": la, "lb": lb, "lc": lc,
        "algo": algo, "algo_ref": ctypes.byref(algo),
        "ws_ptr": ws_ptr, "ws_size": ws_size,
    }
    _lt_plans[M] = plan
    return plan


# Static workspace cache
_workspace = {}

def _get_workspace(M, device):
    key = (M, device.index)
    if key in _workspace:
        return _workspace[key]

    x_dq = torch.empty(M, _HIDDEN, dtype=torch.float16, device=device)
    w_dq = torch.empty(_N_ROUTED, _HIDDEN, dtype=torch.float16, device=device)
    w_dq_t = w_dq.t()
    logits = torch.empty(M, _N_ROUTED, dtype=torch.float16, device=device)
    topk_idx = torch.empty(M, 8, dtype=torch.int64, device=device)
    topk_weight = torch.empty(M, 8, dtype=torch.float32, device=device)

    result = (x_dq, w_dq, w_dq_t, logits, topk_idx, topk_weight)
    _workspace[key] = result
    return result


_c_vp = ctypes.c_void_p


@torch.inference_mode()
def run(
    hidden_states,
    weight,
    e_score_correction_bias,
    scale_x,
    scale_w,
    routed_scaling_factor,
):
    M = hidden_states.shape[0]
    device = hidden_states.device

    x_dq, w_dq, w_dq_t, logits_buf, topk_idx, topk_weight = _get_workspace(M, device)

    BM = 16
    x_blocks = triton.cdiv(M, BM) * _KB
    w_blocks = _KB * (256 // 16)
    _qdq_xw_kernel[(x_blocks + w_blocks,)](
        hidden_states, scale_x, weight, scale_w, x_dq, w_dq, M, x_blocks,
        BLOCK_M=BM, W_BLOCK_N=16, num_warps=4, num_stages=3)

    # cuBLASLt GEMM with timed autotune
    plan = _get_lt_plan(M, x_dq, w_dq, logits_buf)
    if plan is not None and _lt_lib is not None:
        torch_ctx = torch.cuda.current_stream(device).cuda_stream
        _lt_lib.cublasLtMatmul(
            _lt_handle, plan["desc"], _alpha_ref,
            _c_vp(w_dq.data_ptr()), plan["la"],
            _c_vp(x_dq.data_ptr()), plan["lb"],
            _beta_ref,
            _c_vp(logits_buf.data_ptr()), plan["lc"],
            _c_vp(logits_buf.data_ptr()), plan["lc"],
            plan["algo_ref"],
            plan["ws_ptr"],
            plan["ws_size"], _c_vp(torch_ctx),
        )
    else:
        torch.mm(x_dq, w_dq_t, out=logits_buf)

    # Launch NVRTC routing kernel
    fn = _get_route_fn(device.index or 0)
    n_blocks = (M + 3) // 4
    torch_ctx = torch.cuda.current_stream(device).cuda_stream

    buf = struct.pack('QQQQfi',
        logits_buf.data_ptr(),
        topk_idx.data_ptr(),
        topk_weight.data_ptr(),
        e_score_correction_bias.data_ptr(),
        routed_scaling_factor,
        M)
    buf_ptr = ctypes.cast(ctypes.c_char_p(buf), ctypes.c_void_p)
    base = buf_ptr.value
    args = (_c_vp * 6)(
        _c_vp(base),
        _c_vp(base + 8),
        _c_vp(base + 16),
        _c_vp(base + 24),
        _c_vp(base + 32),
        _c_vp(base + 36),
    )

    _cuda.cuLaunchKernel(
        fn,
        n_blocks, 1, 1,
        128, 1, 1,
        0,
        _c_vp(torch_ctx),
        args,
        None)

    return topk_idx, topk_weight
