# Copyright 2026 Recursive
# SPDX-License-Identifier: Apache-2.0

"""Fused encoder RMSNorm to decoder cross-attention K/V projection: norm_weight absorbed into K_W/V_W and packed in one Triton kernel; zero-workspace cuBLASLt GEMM; as_strided produces the K/V views without a copy."""

import torch
import triton
import triton.language as tl
import ctypes
import ctypes.util as _ctypes_util
import os

torch.set_grad_enabled(False)

_scratch = {}
_lt_lib = None
_lt_handle = None
_lt_failed = False
_lt_gemms = {}

_OP_N = 0
_OP_T = 1
_R_32F = 0
_R_16F = 2
_COMP_32F = 74
_DESC_TRANSA = 3
_DESC_TRANSB = 4
_LAYOUT_ORDER = 1
_ORDER_ROW = 1
_PREF_MAX_WS = 1
_OK = 0
_WS_BYTES = 0
_ALPHA = ctypes.c_float(1.0)
_BETA = ctypes.c_float(0.0)


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _Heur(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


def _load_lt():
    global _lt_lib, _lt_handle, _lt_failed
    if _lt_failed:
        return None
    if _lt_lib is not None:
        return _lt_lib
    candidates = []
    try:
        torch_lib_dir = os.path.join(os.path.dirname(os.path.realpath(torch.__file__)), "lib")
        if os.path.isdir(torch_lib_dir):
            for name in os.listdir(torch_lib_dir):
                if name.startswith("libcublasLt.so"):
                    candidates.append(os.path.join(torch_lib_dir, name))
    except Exception:
        pass
    for name in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
        for prefix in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib"):
            path = os.path.join(prefix, name)
            if os.path.isfile(path):
                candidates.append(path)
    found = _ctypes_util.find_library("cublasLt")
    if found:
        candidates.append(found)
    seen = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        try:
            lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
        lib.cublasLtCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cublasLtCreate.restype = ctypes.c_int
        lib.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
        lib.cublasLtMatmulDescCreate.restype = ctypes.c_int
        lib.cublasLtMatmulDescSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        lib.cublasLtMatmulDescSetAttribute.restype = ctypes.c_int
        lib.cublasLtMatrixLayoutCreate.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int64,
        ]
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
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(_Heur),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.cublasLtMatmulAlgoGetHeuristic.restype = ctypes.c_int
        lib.cublasLtMatmul.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_Algo),
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.cublasLtMatmul.restype = ctypes.c_int
        handle = ctypes.c_void_p()
        if lib.cublasLtCreate(ctypes.byref(handle)) == _OK:
            _lt_lib = lib
            _lt_handle = handle
            return lib
    _lt_failed = True
    return None


class _LtGemm:
    __slots__ = ('lib', 'handle', 'desc', 'la', 'lb', 'lc', 'algo',
                 '_matmul_fn', '_alpha_ref', '_beta_ref', '_algo_ref', '_ws_size')

    def __init__(self, lib, handle, rows, cols, hidden):
        self.lib = lib
        self.handle = handle
        self._matmul_fn = lib.cublasLtMatmul
        self._alpha_ref = ctypes.byref(_ALPHA)
        self._beta_ref = ctypes.byref(_BETA)
        self._ws_size = ctypes.c_size_t(0)
        desc = ctypes.c_void_p()
        if lib.cublasLtMatmulDescCreate(ctypes.byref(desc), _COMP_32F, _R_32F) != _OK:
            self.algo = None
            return
        for attr, value in ((_DESC_TRANSA, _OP_N), (_DESC_TRANSB, _OP_T)):
            packed = ctypes.c_int(value)
            lib.cublasLtMatmulDescSetAttribute(desc, attr, ctypes.byref(packed), ctypes.sizeof(packed))
        self.desc = desc
        self.la = self._layout(rows, hidden, hidden)
        self.lb = self._layout(cols, hidden, hidden)
        self.lc = self._layout(rows, cols, cols)
        self.algo = self._pick()
        if self.algo is not None:
            self._algo_ref = ctypes.byref(self.algo)

    def _layout(self, rows, cols, lead):
        layout = ctypes.c_void_p()
        self.lib.cublasLtMatrixLayoutCreate(
            ctypes.byref(layout),
            _R_16F,
            ctypes.c_uint64(rows),
            ctypes.c_uint64(cols),
            ctypes.c_int64(lead),
        )
        order = ctypes.c_int(_ORDER_ROW)
        self.lib.cublasLtMatrixLayoutSetAttribute(layout, _LAYOUT_ORDER, ctypes.byref(order), ctypes.sizeof(order))
        return layout

    def _pick(self):
        pref = ctypes.c_void_p()
        self.lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
        max_ws = ctypes.c_size_t(_WS_BYTES)
        self.lib.cublasLtMatmulPreferenceSetAttribute(pref, _PREF_MAX_WS, ctypes.byref(max_ws), ctypes.sizeof(max_ws))
        heurs = (_Heur * 16)()
        returned = ctypes.c_int(0)
        status = self.lib.cublasLtMatmulAlgoGetHeuristic(
            self.handle,
            self.desc,
            self.la,
            self.lb,
            self.lc,
            self.lc,
            pref,
            16,
            heurs,
            ctypes.byref(returned),
        )
        self.lib.cublasLtMatmulPreferenceDestroy(pref)
        if status != _OK:
            return None
        for i in range(returned.value):
            if heurs[i].state == _OK and heurs[i].workspaceSize <= _WS_BYTES:
                return heurs[i].algo
        return None

    def __call__(self, a_ptr, b_ptr, c_ptr, q):
        if self.algo is None:
            return -1
        return self._matmul_fn(
            self.handle,
            self.desc,
            self._alpha_ref,
            a_ptr,
            self.la,
            b_ptr,
            self.lb,
            self._beta_ref,
            c_ptr,
            self.lc,
            c_ptr,
            self.lc,
            self._algo_ref,
            None,
            self._ws_size,
            ctypes.c_void_p(q),
        )


def _lt_mm(normalized, kv_w, projected):
    if normalized.dtype != torch.float16:
        torch.mm(normalized, kv_w.t(), out=projected)
        return
    lib = _load_lt()
    if lib is None:
        torch.mm(normalized, kv_w.t(), out=projected)
        return
    device = normalized.device
    rows = normalized.shape[0]
    hidden = normalized.shape[1]
    key = (device.index, rows, hidden)
    gemm = _lt_gemms.get(key)
    if gemm is None:
        gemm = _LtGemm(lib, _lt_handle, rows, 256, hidden)
        _lt_gemms[key] = gemm
    a_ptr = ctypes.c_void_p(normalized.data_ptr())
    b_ptr = ctypes.c_void_p(kv_w.data_ptr())
    c_ptr = ctypes.c_void_p(projected.data_ptr())
    q = torch.cuda.current_stream(device).cuda_stream
    if gemm(a_ptr, b_ptr, c_ptr, q) != _OK:
        torch.mm(normalized, kv_w.t(), out=projected)


@triton.jit
def rmsnorm_and_weightpack_kernel(
    X, OUT_NORM,
    K_W, V_W, NORM_W, OUT_KV,
    n_rmsnorm_rows,
    n_rmsnorm_blocks,
    eps,
    H: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused kernel: RMSNorm (no norm_weight multiply) + weight cat with norm_weight absorbed."""
    pid = tl.program_id(0)
    cols = tl.arange(0, H)
    is_rms = pid < n_rmsnorm_blocks
    eff_pid = tl.where(is_rms, pid, pid - n_rmsnorm_blocks)
    rows = eff_pid * BLOCK_M + tl.arange(0, BLOCK_M)

    if is_rms:
        mask = rows[:, None] < n_rmsnorm_rows
        x_native = tl.load(
            X + rows[:, None] * H + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_last",
        )
        x = x_native.to(tl.float32)
        sumsq = tl.sum(x * x, axis=1)
        inv_rms = tl.rsqrt(sumsq * (1.0 / H) + eps)
        y = (x * inv_rms[:, None]).to(tl.float16)
        tl.store(
            OUT_NORM + rows[:, None] * H + cols[None, :],
            y,
            mask=mask,
        )
    else:
        is_k = rows < 128
        k_idx = rows
        v_idx = rows - 128
        w = tl.load(NORM_W + cols, eviction_policy="evict_last").to(tl.float32)
        src_k = tl.load(
            K_W + k_idx[:, None] * H + cols[None, :],
            mask=is_k[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        src_v = tl.load(
            V_W + v_idx[:, None] * H + cols[None, :],
            mask=~is_k[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        src_k = (src_k * w[None, :]).to(tl.float16)
        src_v = (src_v * w[None, :]).to(tl.float16)
        val = tl.where(is_k[:, None], src_k, src_v)
        tl.store(
            OUT_KV + rows[:, None] * H + cols[None, :],
            val,
        )


def run(
    encoder_hidden_states: torch.Tensor,
    norm_weight: torch.Tensor,
    k_proj_weight: torch.Tensor,
    v_proj_weight: torch.Tensor,
    eps: float,
):
    batch_size, seq_len, hidden = encoder_hidden_states.shape
    n_rows = batch_size * seq_len
    dtype = encoder_hidden_states.dtype
    device = encoder_hidden_states.device

    if n_rows <= 768:
        block_m = 1
        warps = 8
    else:
        block_m = 2
        warps = 4

    key = (device, dtype, n_rows, hidden)
    cached = _scratch.get(key)
    if cached is None:
        normalized = torch.empty((n_rows, hidden), dtype=dtype, device=device)
        kv_w = torch.empty((256, hidden), dtype=dtype, device=device)
        projected = torch.empty((n_rows, 256), dtype=dtype, device=device)
        _scratch[key] = (normalized, kv_w, projected)
    else:
        normalized, kv_w, projected = cached

    n_rmsnorm_blocks = (n_rows + block_m - 1) // block_m
    n_cat_blocks = 256 // block_m
    total = n_rmsnorm_blocks + n_cat_blocks
    rmsnorm_and_weightpack_kernel[(total,)](
        encoder_hidden_states, normalized,
        k_proj_weight, v_proj_weight, norm_weight, kv_w,
        n_rows, n_rmsnorm_blocks,
        float(eps),
        H=hidden, BLOCK_M=block_m,
        num_warps=warps, num_stages=1,
    )

    _lt_mm(normalized, kv_w, projected)
    keys = projected.as_strided(
        (batch_size, 2, seq_len, 64),
        (seq_len * 256, 64, 256, 1),
        0,
    )
    values = projected.as_strided(
        (batch_size, 2, seq_len, 64),
        (seq_len * 256, 64, 256, 1),
        128,
    )
    return keys, values
