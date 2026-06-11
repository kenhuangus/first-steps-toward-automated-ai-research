# Copyright 2026 Recursive
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 MoE expert with SwiGLU gating: native PTX cvt.rn.satfinite.e2m1x2.f32 FP4 packing, one fused Triton kernel handles weight staging + scale reblocking outside the captured CUDA graph, SwiGLU computed in FP32 between the FP4 layers."""

import os
import ctypes
import ctypes.util

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

torch.set_grad_enabled(False)


_E2M1_MAX = 6.0
_E4M3_MAX = 448.0
_SF_VEC = 16


@triton.jit
def _silu_stacked_kernel_fp32(
    gateup_ptr,        # (M_pad, 2*I) fp32; gate = [:, :I], up = [:, I:2I]
    hidden_out_ptr,
    block_max_ptr,
    global_amax_ptr,
    x_global_ptr,
    gate_scale_ptr,
    up_scale_ptr,
    I: tl.constexpr,
    TWO_I: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    GROUP_BLOCKS: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    block_offs = tl.arange(0, GROUP_BLOCKS) + group * GROUP_BLOCKS
    inner = tl.arange(0, 16)
    elem_idx = block_offs[:, None] * 16 + inner[None, :]
    base = row * TWO_I  # stacked row stride is 2*I

    xg = tl.load(x_global_ptr).to(tl.float32)
    gs = tl.load(gate_scale_ptr).to(tl.float32)
    us = tl.load(up_scale_ptr).to(tl.float32)
    gscale = xg * gs
    uscale = xg * us

    g = tl.load(gateup_ptr + base + elem_idx).to(tl.float32) * gscale
    u = tl.load(gateup_ptr + base + I + elem_idx).to(tl.float32) * uscale
    silu = g * tl.sigmoid(g)
    hidden = silu * u
    tl.store(hidden_out_ptr + row * I + elem_idx, hidden)
    bm = tl.max(tl.abs(hidden), axis=1)
    tl.store(block_max_ptr + row * BLOCKS_K + block_offs, bm)
    program_max = tl.max(bm, axis=0)
    program_max_bits = program_max.to(tl.uint32, bitcast=True) & 0x7fffffff
    tl.atomic_max(global_amax_ptr, program_max_bits)


@triton.jit
def _pack_fused_scale_kernel(
    x_ptr,
    block_max_ptr,
    global_amax_u32_ptr,
    global_decode_out_ptr,
    out_u8_ptr,
    scale_blocked_u8_ptr,
    alpha_out_ptr,            # may be None; if set, writes alpha = global_decode * pre_global_scale_value
    pre_global_scale_ptr,     # may be None
    K: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    N_COL_BLOCKS: tl.constexpr,
    GROUP_BLOCKS: tl.constexpr,
    PAIRS: tl.constexpr,
    PROD: tl.constexpr,
    INV_E2M1: tl.constexpr,
    INLINE_BLOCKMAX: tl.constexpr,
    WRITE_ALPHA: tl.constexpr,  # whether to write alpha buffer
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    block_start = group * GROUP_BLOCKS

    ga_bits = tl.load(global_amax_u32_ptr)
    ga = ga_bits.to(tl.float32, bitcast=True)
    global_encode = tl.math.div_rn(PROD, ga)
    global_decode = tl.math.div_rn(1.0, global_encode)

    sb_offs = tl.arange(0, GROUP_BLOCKS)
    scale_cols = block_start + sb_offs

    inner = tl.arange(0, 16)
    elem_idx_2d = sb_offs[:, None] * 16 + inner[None, :]
    elem_base = row * K + block_start * 16
    x_2d_f32 = tl.load(x_ptr + elem_base + elem_idx_2d).to(tl.float32)

    if INLINE_BLOCKMAX:
        block_max = tl.max(tl.abs(x_2d_f32), axis=1)
    else:
        block_max = tl.load(block_max_ptr + row * BLOCKS_K + scale_cols)

    decode_pre = (block_max * INV_E2M1) * global_encode
    decode_fp8 = decode_pre.to(tl.float8e4nv)
    decode_f32 = decode_fp8.to(tl.float32)
    denom_per_block = decode_f32 * global_decode
    encode_per_block = tl.math.div_rn(
        tl.full([GROUP_BLOCKS], 1.0, dtype=tl.float32),
        denom_per_block,
    )

    scaled = x_2d_f32 * encode_per_block[:, None]
    scaled3 = tl.reshape(scaled, (GROUP_BLOCKS, 8, 2))
    v0_and_v1 = tl.split(scaled3)
    v0 = v0_and_v1[0]
    v1 = v0_and_v1[1]

    packed_byte = tl.inline_asm_elementwise(
        "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; cvt.u32.u8 $0, b; }",
        "=r,f,f",
        [v0, v1],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    pair_idx = tl.arange(0, 8)
    byte_offs_2d = sb_offs[:, None] * 8 + pair_idx[None, :]
    byte_base = row * (K // 2) + block_start * 8
    tl.store(out_u8_ptr + byte_base + byte_offs_2d, packed_byte.to(tl.uint8))

    decode_fp8_u8 = decode_fp8.to(tl.uint8, bitcast=True)
    row_block = row // 128
    row_in = row - row_block * 128
    dst_idx = (
        (row_block * N_COL_BLOCKS + (scale_cols // 4)) * 512
        + (row_in & 31) * 16
        + (row_in >> 5) * 4
        + (scale_cols & 3)
    )
    tl.store(scale_blocked_u8_ptr + dst_idx, decode_fp8_u8)

    if row == 0 and group == 0:
        tl.store(global_decode_out_ptr, global_decode)
        if WRITE_ALPHA:
            pre = tl.load(pre_global_scale_ptr).to(tl.float32)
            tl.store(alpha_out_ptr, global_decode * pre)


@triton.jit
def _x_amax_only_kernel(
    x_ptr,
    global_amax_ptr,
    K: tl.constexpr,
    BLOCKS_K: tl.constexpr,
    GROUP_BLOCKS: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    block_offs = tl.arange(0, GROUP_BLOCKS) + group * GROUP_BLOCKS
    inner = tl.arange(0, 16)
    elem_idx = block_offs[:, None] * 16 + inner[None, :]
    base = row * K
    vals = tl.load(x_ptr + base + elem_idx).to(tl.float32)
    abs_vals = tl.abs(vals)
    program_max = tl.max(abs_vals, axis=None)
    program_max_bits = program_max.to(tl.uint32, bitcast=True) & 0x7fffffff
    tl.atomic_max(global_amax_ptr, program_max_bits)


@triton.jit
def _fused_copy_scale_kernel(
    # All pointer args first
    gate_src,
    up_src,
    down_src,
    gu_dst,
    down_wt_dst,
    gate_scale_u8,
    up_scale_u8,
    down_scale_u8,
    gateup_scale_dst_u8,
    down_scale_dst_u8,
    amax_pair_ptr,
    # All constexpr args
    gate_n: tl.constexpr,
    up_n: tl.constexpr,
    total_n: tl.constexpr,
    COPY_BLOCK: tl.constexpr,
    gu_rows: tl.constexpr,
    gu_cols: tl.constexpr,
    gu_col_blocks: tl.constexpr,
    down_cols: tl.constexpr,
    down_col_blocks: tl.constexpr,
    gu_tiles: tl.constexpr,
    n_scale_tiles: tl.constexpr,
):
    pid = tl.program_id(0)

    # First n_scale_tiles CTAs do scale reblock work
    if pid < n_scale_tiles:
        tid = tl.arange(0, 128)
        cols = tl.arange(0, 4)
        if pid == 0:
            z = tl.full((), 0, tl.uint32)
            tl.store(amax_pair_ptr + 0, z)
            tl.store(amax_pair_ptr + 1, z)

        if pid < gu_tiles:
            row_block = pid // gu_col_blocks
            col_block = pid - row_block * gu_col_blocks
            row = row_block * 128 + tid
            src_row = row % gu_rows
            col_base = col_block * 4
            src_idx = src_row[:, None] * gu_cols + col_base + cols[None, :]
            gv = tl.load(gate_scale_u8 + src_idx)
            uv = tl.load(up_scale_u8 + src_idx)
            src = tl.where(row[:, None] < gu_rows, gv, uv)
            tile_base = pid * 512
            ri_lo = tid & 31
            ri_hi = tid >> 5
            dst_idx = tile_base + ri_lo[:, None] * 16 + ri_hi[:, None] * 4 + cols[None, :]
            tl.store(gateup_scale_dst_u8 + dst_idx, src)
        else:
            tile = pid - gu_tiles
            row_block = tile // down_col_blocks
            col_block = tile - row_block * down_col_blocks
            row = row_block * 128 + tid
            col_base = col_block * 4
            src_idx = row[:, None] * down_cols + col_base + cols[None, :]
            src = tl.load(down_scale_u8 + src_idx)
            tile_base = tile * 512
            ri_lo = tid & 31
            ri_hi = tid >> 5
            dst_idx = tile_base + ri_lo[:, None] * 16 + ri_hi[:, None] * 4 + cols[None, :]
            tl.store(down_scale_dst_u8 + dst_idx, src)
    else:
        # Remaining CTAs do weight copy work
        copy_pid = pid - n_scale_tiles
        offs = copy_pid * COPY_BLOCK + tl.arange(0, COPY_BLOCK)
        mask = offs < total_n
        gate_mask = offs < gate_n
        up_off = offs - gate_n
        up_mask = (offs >= gate_n) & (offs < gate_n + up_n)
        down_off = offs - gate_n - up_n
        down_mask = offs >= gate_n + up_n

        gv = tl.load(gate_src + offs, mask=mask & gate_mask, other=0)
        uv = tl.load(up_src + up_off, mask=mask & up_mask, other=0)
        dv = tl.load(down_src + down_off, mask=mask & down_mask, other=0)
        tl.store(gu_dst + offs, gv, mask=mask & gate_mask)
        tl.store(gu_dst + gate_n + up_off, uv, mask=mask & up_mask)
        tl.store(down_wt_dst + down_off, dv, mask=mask & down_mask)


_PROD = _E4M3_MAX * _E2M1_MAX
_INV_E2M1 = 1.0 / _E2M1_MAX


def _quantize_x_into(
    x_2d,
    block_max,
    packed_u8,
    x_scales_blocked_u8,
    global_amax_u32,
    x_global_decode,
):
    M, K = x_2d.shape
    BLOCKS_K = K // _SF_VEC
    # Process entire row in one block for x amax (fewer launches)
    GROUP = 128 if BLOCKS_K % 128 == 0 else (64 if BLOCKS_K % 64 == 0 else (32 if BLOCKS_K % 32 == 0 else 16))
    _x_amax_only_kernel[(M, BLOCKS_K // GROUP)](
        x_2d, global_amax_u32,
        K=K, BLOCKS_K=BLOCKS_K, GROUP_BLOCKS=GROUP,
        num_warps=4,
    )

    n_col_blocks = BLOCKS_K // 4
    # Process entire row in one block for pack (fewer launches)
    GROUPP = 128 if BLOCKS_K % 128 == 0 else (64 if BLOCKS_K % 64 == 0 else (32 if BLOCKS_K % 32 == 0 else 16))
    _pack_fused_scale_kernel[(M, BLOCKS_K // GROUPP)](
        x_2d, block_max, global_amax_u32, x_global_decode,
        packed_u8, x_scales_blocked_u8,
        x_2d, x_2d,   # placeholders for alpha_out, pre_global_scale; not used
        K=K, BLOCKS_K=BLOCKS_K, N_COL_BLOCKS=n_col_blocks,
        GROUP_BLOCKS=GROUPP, PAIRS=GROUPP * 8,
        PROD=_PROD, INV_E2M1=_INV_E2M1,
        INLINE_BLOCKMAX=True,
        WRITE_ALPHA=False,
        num_warps=4,
    )


def _quantize_hidden_into(
    hidden_2d,
    block_max,
    packed_u8,
    h_scales_blocked_u8,
    global_amax_u32,
    h_global_decode,
    down_alpha_buf,
    down_global_decode,
):
    M, K = hidden_2d.shape
    BLOCKS_K = K // _SF_VEC

    n_col_blocks = BLOCKS_K // 4
    GROUPP = 64 if BLOCKS_K % 64 == 0 else (32 if BLOCKS_K % 32 == 0 else 16)
    _pack_fused_scale_kernel[(M, BLOCKS_K // GROUPP)](
        hidden_2d, block_max, global_amax_u32, h_global_decode,
        packed_u8, h_scales_blocked_u8,
        down_alpha_buf, down_global_decode,
        K=K, BLOCKS_K=BLOCKS_K, N_COL_BLOCKS=n_col_blocks,
        GROUP_BLOCKS=GROUPP, PAIRS=GROUPP * 8,
        PROD=_PROD, INV_E2M1=_INV_E2M1,
        INLINE_BLOCKMAX=False,
        WRITE_ALPHA=True,
        num_warps=2,
    )


# ============================================================================
# cuBLASLt ctypes setup — FP4 GEMM via nvjet algos
# ============================================================================

CUDA_R_32F = 0
CUDA_R_16BF = 14
CUDA_R_4F_E2M1 = 33
CUBLAS_OP_N = 0
CUBLAS_OP_T = 1
CUBLAS_COMPUTE_32F = 68
DESC_POINTER_MODE = 2
DESC_TRANSA = 3
DESC_TRANSB = 4
DESC_A_SCALE_POINTER = 17
DESC_B_SCALE_POINTER = 18
DESC_A_SCALE_MODE = 31
DESC_B_SCALE_MODE = 32
SCALE_VEC16_UE4M3 = 1
POINTER_MODE_DEVICE = 1
LAYOUT_ORDER = 1
ORDER_ROW = 1
PREF_MAX_WS_BYTES = 1
PREF_MIN_ALIGNMENT_A_BYTES = 5
PREF_MIN_ALIGNMENT_B_BYTES = 6
PREF_MIN_ALIGNMENT_C_BYTES = 7
PREF_MIN_ALIGNMENT_D_BYTES = 8
OK = 0


def _load_cublaslt():
    cands = []
    try:
        torch_lib = os.path.join(os.path.dirname(os.path.realpath(torch.__file__)), "lib")
        if os.path.isdir(torch_lib):
            for fn in os.listdir(torch_lib):
                if fn.startswith("libcublasLt.so"):
                    cands.append(os.path.join(torch_lib, fn))
    except Exception:
        pass
    for name in ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"]:
        for prefix in ["/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"]:
            p = os.path.join(prefix, name)
            if os.path.isfile(p):
                cands.append(p)
    p = ctypes.util.find_library("cublasLt")
    if p:
        cands.append(p)
    seen = set()
    for c in cands:
        if c in seen:
            continue
        seen.add(c)
        try:
            return ctypes.CDLL(c, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
    return None


class LtAlgo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class LtHeuristicResult(ctypes.Structure):
    _fields_ = [
        ("algo", LtAlgo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


_LIB = _load_cublaslt()


def _setup(lib):
    lib.cublasLtCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cublasLtCreate.restype = ctypes.c_int
    lib.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
    lib.cublasLtMatmulDescCreate.restype = ctypes.c_int
    lib.cublasLtMatmulDescSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.cublasLtMatmulDescSetAttribute.restype = ctypes.c_int
    lib.cublasLtMatrixLayoutCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64]
    lib.cublasLtMatrixLayoutCreate.restype = ctypes.c_int
    lib.cublasLtMatrixLayoutSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.cublasLtMatrixLayoutSetAttribute.restype = ctypes.c_int
    lib.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cublasLtMatmulPreferenceCreate.restype = ctypes.c_int
    lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.cublasLtMatmulPreferenceSetAttribute.restype = ctypes.c_int
    lib.cublasLtMatmulPreferenceDestroy.argtypes = [ctypes.c_void_p]
    lib.cublasLtMatmulPreferenceDestroy.restype = ctypes.c_int
    lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(LtHeuristicResult), ctypes.POINTER(ctypes.c_int)
    ]
    lib.cublasLtMatmulAlgoGetHeuristic.restype = ctypes.c_int
    lib.cublasLtMatmul.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(LtAlgo),
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p
    ]
    lib.cublasLtMatmul.restype = ctypes.c_int


_HANDLE = None
if _LIB is not None:
    _setup(_LIB)
    _h = ctypes.c_void_p()
    if _LIB.cublasLtCreate(ctypes.byref(_h)) == OK:
        _HANDLE = _h.value


_WS_BYTES = 128 * 1024 * 1024
_WS_BUF = None
_WS_PTR = 0
_ALPHA_BUF = None
_ALPHA_PTR = None
_BETA_BUF = None
_BETA_PTR = None


def _ensure_lt_globals(device):
    global _WS_BUF, _WS_PTR, _ALPHA_BUF, _ALPHA_PTR, _BETA_BUF, _BETA_PTR
    if _WS_BUF is None:
        _WS_BUF = torch.empty(_WS_BYTES, dtype=torch.uint8, device=device)
        _WS_PTR = _WS_BUF.data_ptr()
        _ALPHA_BUF = torch.ones((1,), dtype=torch.float32, device=device)
        _ALPHA_PTR = ctypes.c_void_p(_ALPHA_BUF.data_ptr())
        _BETA_BUF = torch.zeros((1,), dtype=torch.float32, device=device)
        _BETA_PTR = ctypes.c_void_p(_BETA_BUF.data_ptr())


def _build_lt_plan(M, N, K, a_scale_ptr_init, b_scale_ptr_init, device,
                    a_ptr_init, b_ptr_init, c_ptr_init, c_dtype,
                    n_heur=24, n_reps=3):
    """Build a single (M, N, K) FP4 cuBLASLt plan and autotune."""
    _ensure_lt_globals(device)

    op_desc_p = ctypes.c_void_p()
    _LIB.cublasLtMatmulDescCreate(ctypes.byref(op_desc_p), CUBLAS_COMPUTE_32F, CUDA_R_32F)
    op_desc = op_desc_p.value
    opT = ctypes.c_int(CUBLAS_OP_T)
    opN = ctypes.c_int(CUBLAS_OP_N)
    _LIB.cublasLtMatmulDescSetAttribute(op_desc, DESC_TRANSA, ctypes.byref(opT), 4)
    _LIB.cublasLtMatmulDescSetAttribute(op_desc, DESC_TRANSB, ctypes.byref(opN), 4)
    sm = ctypes.c_int(SCALE_VEC16_UE4M3)
    _LIB.cublasLtMatmulDescSetAttribute(op_desc, DESC_A_SCALE_MODE, ctypes.byref(sm), 4)
    _LIB.cublasLtMatmulDescSetAttribute(op_desc, DESC_B_SCALE_MODE, ctypes.byref(sm), 4)
    pm = ctypes.c_int(POINTER_MODE_DEVICE)
    _LIB.cublasLtMatmulDescSetAttribute(op_desc, DESC_POINTER_MODE, ctypes.byref(pm), 4)
    a_p = ctypes.c_void_p(a_scale_ptr_init)
    b_p = ctypes.c_void_p(b_scale_ptr_init)
    _LIB.cublasLtMatmulDescSetAttribute(op_desc, DESC_A_SCALE_POINTER, ctypes.byref(a_p), 8)
    _LIB.cublasLtMatmulDescSetAttribute(op_desc, DESC_B_SCALE_POINTER, ctypes.byref(b_p), 8)

    a_layout = ctypes.c_void_p()
    _LIB.cublasLtMatrixLayoutCreate(ctypes.byref(a_layout), CUDA_R_4F_E2M1, K, M, K)
    b_layout = ctypes.c_void_p()
    _LIB.cublasLtMatrixLayoutCreate(ctypes.byref(b_layout), CUDA_R_4F_E2M1, K, N, K)
    c_layout = ctypes.c_void_p()
    _LIB.cublasLtMatrixLayoutCreate(ctypes.byref(c_layout), c_dtype, M, N, N)
    order = ctypes.c_int32(ORDER_ROW)
    _LIB.cublasLtMatrixLayoutSetAttribute(c_layout, LAYOUT_ORDER, ctypes.byref(order), 4)

    pref = ctypes.c_void_p()
    _LIB.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
    ws_size = ctypes.c_size_t(_WS_BYTES)
    _LIB.cublasLtMatmulPreferenceSetAttribute(pref, PREF_MAX_WS_BYTES, ctypes.byref(ws_size), 8)
    align = ctypes.c_uint32(32)
    _LIB.cublasLtMatmulPreferenceSetAttribute(pref, PREF_MIN_ALIGNMENT_A_BYTES, ctypes.byref(align), 4)
    _LIB.cublasLtMatmulPreferenceSetAttribute(pref, PREF_MIN_ALIGNMENT_B_BYTES, ctypes.byref(align), 4)
    _LIB.cublasLtMatmulPreferenceSetAttribute(pref, PREF_MIN_ALIGNMENT_C_BYTES, ctypes.byref(align), 4)
    _LIB.cublasLtMatmulPreferenceSetAttribute(pref, PREF_MIN_ALIGNMENT_D_BYTES, ctypes.byref(align), 4)

    NCAND = n_heur
    h_results = (LtHeuristicResult * NCAND)()
    returned = ctypes.c_int(0)
    rc = _LIB.cublasLtMatmulAlgoGetHeuristic(
        _HANDLE, op_desc,
        a_layout.value, b_layout.value, c_layout.value, c_layout.value,
        pref.value, NCAND,
        h_results, ctypes.byref(returned),
    )
    _LIB.cublasLtMatmulPreferenceDestroy(pref.value)
    if rc != OK or returned.value == 0:
        raise RuntimeError(f"cublasLt heuristic failed: rc={rc} returned={returned.value} M={M} N={N} K={K}")

    cuda_ctx_ptr = torch.cuda.current_stream().cuda_stream
    best_idx = 0
    best_ms = 1e30
    for i in range(returned.value):
        algo = LtAlgo()
        for j in range(8):
            algo.data[j] = h_results[i].algo.data[j]
        rc = _LIB.cublasLtMatmul(
            _HANDLE, op_desc,
            _ALPHA_PTR, a_ptr_init, a_layout.value,
            b_ptr_init, b_layout.value,
            _BETA_PTR, c_ptr_init, c_layout.value,
            c_ptr_init, c_layout.value,
            ctypes.byref(algo),
            _WS_PTR, _WS_BYTES,
            cuda_ctx_ptr,
        )
        if rc != OK:
            continue
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_reps):
            _LIB.cublasLtMatmul(
                _HANDLE, op_desc,
                _ALPHA_PTR, a_ptr_init, a_layout.value,
                b_ptr_init, b_layout.value,
                _BETA_PTR, c_ptr_init, c_layout.value,
                c_ptr_init, c_layout.value,
                ctypes.byref(algo),
                _WS_PTR, _WS_BYTES,
                cuda_ctx_ptr,
            )
        ev1.record()
        ev1.synchronize()
        ms = ev0.elapsed_time(ev1)
        if ms < best_ms:
            best_ms = ms
            best_idx = i

    algo = LtAlgo()
    for j in range(8):
        algo.data[j] = h_results[best_idx].algo.data[j]
    algo_ref = ctypes.byref(algo)

    return {
        'op_desc': op_desc,
        'a_layout': a_layout.value,
        'b_layout': b_layout.value,
        'c_layout': c_layout.value,
        'algo': algo,
        'algo_ref': algo_ref,
        'a_scale_ptr': a_scale_ptr_init,
        'b_scale_ptr': b_scale_ptr_init,
    }


def _lt_call(plan, a_ptr, b_ptr, c_ptr, ctx_ptr, alpha_ptr=None):
    ap = alpha_ptr if alpha_ptr is not None else _ALPHA_PTR
    _LIB.cublasLtMatmul(
        _HANDLE, plan['op_desc'],
        ap, a_ptr, plan['a_layout'],
        b_ptr, plan['b_layout'],
        _BETA_PTR, c_ptr, plan['c_layout'],
        c_ptr, plan['c_layout'],
        plan['algo_ref'],
        _WS_PTR, _WS_BYTES,
        ctx_ptr,
    )


def _pipeline(e):
    M_pad = e['M_pad']
    K = e['K']
    I = e['I']
    BLOCKS_I = I // _SF_VEC

    # 1. Quantize x
    _quantize_x_into(
        e['x_buf'], e['x_block_max'],
        e['x_fp4_u8'], e['x_scale_blk_u8'],
        e['amax_x_u32'], e['x_global_decode'],
    )

    # 2. STACKED gate+up GEMM via ctypes cuBLASLt FP4 (NVJet) — fp32 output.
    ctx_ptr = torch.cuda.current_stream().cuda_stream
    _lt_call(e['gateup_plan'],
             e['x_fp4_u8'].data_ptr(), e['guw_data_ptr'],
             e['gateup_raw'].data_ptr(), ctx_ptr)

    # 3. SiLU+mul — reads stacked gate/up; fp32 in/out
    GROUP_I = 256 if BLOCKS_I % 256 == 0 else (128 if BLOCKS_I % 128 == 0 else (64 if BLOCKS_I % 64 == 0 else (32 if BLOCKS_I % 32 == 0 else 16)))
    _silu_stacked_kernel_fp32[(M_pad, BLOCKS_I // GROUP_I)](
        e['gateup_raw'], e['hidden'], e['h_block_max'],
        e['amax_h_u32'],
        e['x_global_decode'],
        e['gate_global_decode'],
        e['up_global_decode'],
        I=I, TWO_I=2 * I, BLOCKS_K=BLOCKS_I, GROUP_BLOCKS=GROUP_I,
        num_warps=4,
    )

    # 4. Quantize hidden — also writes down_alpha = h_global_decode * down_global_decode
    _quantize_hidden_into(
        e['hidden'], e['h_block_max'],
        e['hidden_fp4_u8'], e['hidden_scale_blk_u8'],
        e['amax_h_u32'], e['h_global_decode'],
        e['down_alpha_buf'], e['down_global_decode'],
    )

    # 5. Down GEMM via ctypes cuBLASLt FP4 (NVJet) with device-ptr alpha = h_gd * d_gd
    ctx_ptr = torch.cuda.current_stream().cuda_stream
    _lt_call(e['down_plan'],
             e['hidden_fp4_u8'].data_ptr(), e['dw_data_ptr'],
             e['down_raw'].data_ptr(), ctx_ptr,
             alpha_ptr=e['down_alpha_ptr'])

    return e['down_raw']


_graph_cache = {}
_graph_pool = None


def _get_pool():
    global _graph_pool
    if _graph_pool is None:
        _graph_pool = torch.cuda.graph_pool_handle()
    return _graph_pool


def _refresh_weights(entry, gate_weight_fp4, gate_scale, up_weight_fp4, up_scale,
                     down_weight_fp4, down_scale):
    """Stage the per-call weight preprocessing.

    Stacks gate+up weights, stages the down weight, and copies all block
    scales into the staging buffers. Scale reblocking happens inside the
    captured CUDA graph to keep those two launches off the host dispatch.
    """
    guw_u8 = entry['sb_guw_u8']
    gate_u8 = gate_weight_fp4.view(torch.uint8).view(-1)
    up_u8 = up_weight_fp4.view(torch.uint8).view(-1)
    down_src_u8 = down_weight_fp4.view(torch.uint8).view(-1)
    gate_n = gate_u8.numel()
    up_n = up_u8.numel()
    total_n = gate_n + up_n + down_src_u8.numel()

    gs2d = gate_scale.squeeze(0)
    us2d = up_scale.squeeze(0)
    ds2d = down_scale.squeeze(0)
    gu_rows, gu_cols = gs2d.shape
    down_rows, down_cols = ds2d.shape
    gu_col_blocks = gu_cols // 4
    down_col_blocks = down_cols // 4
    gu_tiles = ((2 * gu_rows) // 128) * gu_col_blocks
    down_tiles = (down_rows // 128) * down_col_blocks
    n_scale_tiles = gu_tiles + down_tiles

    n_copy_blocks = triton.cdiv(total_n, 2048)
    total_grid = n_scale_tiles + n_copy_blocks

    _fused_copy_scale_kernel[(total_grid,)](
        # Pointer args in order
        gate_u8, up_u8, down_src_u8,
        guw_u8.view(-1), entry['sb_dw'].view(torch.uint8).view(-1),
        gs2d.view(torch.uint8),
        us2d.view(torch.uint8),
        ds2d.view(torch.uint8),
        entry['gateup_scale_blk_u8'],
        entry['down_scale_blk_u8'],
        entry['amax_pair'],
        # Constexpr args
        gate_n=gate_n, up_n=up_n, total_n=total_n,
        COPY_BLOCK=2048,
        gu_rows=gu_rows,
        gu_cols=gu_cols,
        gu_col_blocks=gu_col_blocks,
        down_cols=down_cols,
        down_col_blocks=down_col_blocks,
        gu_tiles=gu_tiles,
        n_scale_tiles=n_scale_tiles,
        num_warps=4,
    )


def _build_entry(M, K, I, M_pad, device, x_src, gate_weight_fp4, gate_scale,
                 up_weight_fp4, up_scale, down_weight_fp4, down_scale,
                 gate_gd, up_gd, down_gd):
    BLOCKS_K = K // _SF_VEC
    BLOCKS_I = I // _SF_VEC

    opts_bf16 = dict(device=device, dtype=torch.bfloat16)
    opts_f32 = dict(device=device, dtype=torch.float32)
    opts_byte = dict(device=device, dtype=torch.uint8)
    opts_u32 = dict(device=device, dtype=torch.uint32)

    x_buf = torch.empty((M_pad, K), **opts_bf16)
    if M_pad > M:
        x_buf.zero_()
    # stacked gate+up weight (1, 2I, K//2) and stacked scale (1, 2I, BLOCKS_K)
    sb_guw = torch.empty((1, 2 * I, K // 2), dtype=gate_weight_fp4.dtype, device=device)
    sb_gus = torch.empty((1, 2 * I, BLOCKS_K), dtype=gate_scale.dtype, device=device)
    sb_dw = torch.empty_like(down_weight_fp4)
    sb_ds = torch.empty_like(down_scale)
    gd_vec = torch.tensor([float(gate_gd), float(up_gd), float(down_gd)], **opts_f32)
    sb_gate_gd = gd_vec.narrow(0, 0, 1)
    sb_up_gd = gd_vec.narrow(0, 1, 1)
    sb_down_gd = gd_vec.narrow(0, 2, 1)

    sb_guw_u8 = sb_guw.view(torch.uint8)
    sb_gus_u8 = sb_gus.view(torch.uint8)

    if x_src is not None:
        x_buf[:x_src.shape[0]].copy_(x_src)

    gateup_scale_blk_u8 = torch.empty((2 * I * BLOCKS_K,), **opts_byte)
    down_scale_blk_u8 = torch.empty((K * BLOCKS_I,), **opts_byte)

    block_max = torch.empty((M_pad, BLOCKS_K), **opts_f32)
    h_block_max = torch.empty((M_pad, BLOCKS_I), **opts_f32)
    x_fp4_u8 = torch.empty((M_pad, K // 2), **opts_byte)
    x_scale_blk_u8 = torch.empty((M_pad * BLOCKS_K,), **opts_byte)
    hidden_fp4_u8 = torch.empty((M_pad, I // 2), **opts_byte)
    hidden_scale_blk_u8 = torch.empty((M_pad * BLOCKS_I,), **opts_byte)
    hidden = torch.empty((M_pad, I), **opts_f32)
    amax_pair = torch.zeros((2,), **opts_u32)
    amax_x_u32 = amax_pair.narrow(0, 0, 1)
    amax_h_u32 = amax_pair.narrow(0, 1, 1)
    x_global_decode = torch.empty((1,), **opts_f32)
    h_global_decode = torch.empty((1,), **opts_f32)
    down_alpha_buf = torch.empty((1,), **opts_f32)
    down_alpha_ptr = ctypes.c_void_p(down_alpha_buf.data_ptr())

    gateup_raw = torch.empty((M_pad, 2 * I), **opts_f32)
    down_raw = torch.empty((M_pad, K), **opts_bf16)

    dw_data_ptr = sb_dw.data_ptr()
    guw_data_ptr = sb_guw.data_ptr()

    _ensure_lt_globals(device)

    entry = {
        'M_pad': M_pad, 'K': K, 'I': I, 'M': M,
        'x_buf': x_buf,
        'sb_guw': sb_guw, 'sb_gus': sb_gus,
        'sb_guw_u8': sb_guw_u8, 'sb_gus_u8': sb_gus_u8,
        'sb_dw': sb_dw, 'sb_ds': sb_ds,
        'gd_vec': gd_vec,
        'gate_global_decode': sb_gate_gd,
        'up_global_decode': sb_up_gd,
        'down_global_decode': sb_down_gd,
        'dw_data_ptr': dw_data_ptr,
        'gateup_scale_blk_u8': gateup_scale_blk_u8,
        'down_scale_blk_u8': down_scale_blk_u8,
        'x_block_max': block_max,
        'h_block_max': h_block_max,
        'x_fp4_u8': x_fp4_u8,
        'x_scale_blk_u8': x_scale_blk_u8,
        'hidden_fp4_u8': hidden_fp4_u8,
        'hidden_scale_blk_u8': hidden_scale_blk_u8,
        'hidden': hidden,
        'down_raw': down_raw,
        'amax_pair': amax_pair,
        'amax_x_u32': amax_x_u32,
        'amax_h_u32': amax_h_u32,
        'x_global_decode': x_global_decode,
        'h_global_decode': h_global_decode,
        'down_alpha_buf': down_alpha_buf,
        'down_alpha_ptr': down_alpha_ptr,
        'gateup_raw': gateup_raw,
        'guw_data_ptr': guw_data_ptr,
    }

    # Populate the weight scratch buffers with the build-time inputs so the
    # autotune times on valid (non-NaN) bytes.
    _refresh_weights(entry, gate_weight_fp4, gate_scale, up_weight_fp4, up_scale,
                     down_weight_fp4, down_scale)
    # Zero the buffers the down-plan autotune reads but that haven't been
    # produced yet, so cuBLASLt times on valid bytes.
    hidden_fp4_u8.zero_()
    hidden_scale_blk_u8.zero_()

    _quantize_x_into(
        x_buf, block_max, x_fp4_u8, x_scale_blk_u8,
        amax_x_u32, x_global_decode,
    )

    gateup_plan = _build_lt_plan(
        M_pad, 2 * I, K,
        x_scale_blk_u8.data_ptr(),
        gateup_scale_blk_u8.data_ptr(),
        device,
        x_fp4_u8.data_ptr(), guw_data_ptr, gateup_raw.data_ptr(), CUDA_R_32F,
        n_heur=24, n_reps=3,
    )

    down_plan = _build_lt_plan(
        M_pad, K, I,
        hidden_scale_blk_u8.data_ptr(),
        down_scale_blk_u8.data_ptr(),
        device,
        hidden_fp4_u8.data_ptr(), dw_data_ptr, down_raw.data_ptr(), CUDA_R_16BF,
        n_heur=24, n_reps=3,
    )

    entry['gateup_plan'] = gateup_plan
    entry['down_plan'] = down_plan

    gd_pin = torch.empty(3, dtype=torch.float32, pin_memory=True)
    gd_pin[0] = float(gate_gd)
    gd_pin[1] = float(up_gd)
    gd_pin[2] = float(down_gd)

    for _ in range(7):
        _ = _pipeline(entry)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=_get_pool()):
        captured_out = _pipeline(entry)

    entry['g'] = g
    entry['out'] = captured_out
    entry['gd_pin'] = gd_pin
    return entry


def run(
    hidden_states,
    gate_weight_fp4,
    gate_scale,
    gate_global_decode,
    up_weight_fp4,
    up_scale,
    up_global_decode,
    down_weight_fp4,
    down_scale,
    down_global_decode,
):
    num_tokens, hidden_size = hidden_states.shape
    intermediate_size = gate_weight_fp4.shape[1]
    M = num_tokens

    pad_size = (128 - M % 128) % 128
    M_pad = M + pad_size

    K = hidden_size
    I = intermediate_size
    device = hidden_states.device

    key = (M_pad, K, I)
    entry = _graph_cache.get(key)
    if entry is None:
        x_flat = hidden_states
        if pad_size > 0:
            x_flat = F.pad(x_flat, (0, 0, 0, pad_size))
        entry = _build_entry(
            M, K, I, M_pad, device, x_flat,
            gate_weight_fp4, gate_scale,
            up_weight_fp4, up_scale,
            down_weight_fp4, down_scale,
            gate_global_decode, up_global_decode, down_global_decode,
        )
        _graph_cache[key] = entry

    # Copy this call's inputs into the captured-graph buffers.

    # 1. activation values
    x_buf = entry['x_buf']
    x_buf[:M].copy_(hidden_states)

    # 2. weight preprocessing (stacking + staging + scale swizzle).
    _refresh_weights(
        entry,
        gate_weight_fp4, gate_scale,
        up_weight_fp4, up_scale,
        down_weight_fp4, down_scale,
    )

    # 3. global-decode scalars
    gd_pin = entry['gd_pin']
    gd_pin[0] = float(gate_global_decode)
    gd_pin[1] = float(up_global_decode)
    gd_pin[2] = float(down_global_decode)
    entry['gd_vec'].copy_(gd_pin, non_blocking=True)

    # 4. run the captured compute on the freshly-rebound inputs
    entry['g'].replay()
    return entry['out'][:M]
