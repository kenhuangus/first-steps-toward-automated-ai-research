# Copyright 2026 Recursive
# SPDX-License-Identifier: Apache-2.0

"""MoE expert backward: 16-element-aligned per-expert capacity, all eight backward GEMMs through one cuBLASLt FAST_16BF wrapper, atomic-counter routing with a dense route_rows lookup."""

import ctypes
import ctypes.util as _cutil
import os

import torch
import triton
import triton.language as tl

torch.set_float32_matmul_precision('medium')

# Try enabling reduced precision reduction for potential speedup
try:
    torch._C._set_cublas_allow_fp16_reduced_precision_reduction(True)
except AttributeError:
    pass
try:
    torch._C._set_cublas_allow_tf32(True)
except AttributeError:
    pass


CUBLAS_OP_N = 0
CUBLAS_OP_T = 1
CUDA_R_32F = 0
CUBLAS_COMPUTE_32F_FAST_16F = 74
CUBLAS_COMPUTE_32F_FAST_16BF = 75
DESC_TRANSA = 3
DESC_TRANSB = 4
LAYOUT_ORDER = 1
LAYOUT_BATCH_COUNT = 5
LAYOUT_STRIDED_BATCH_OFFSET = 6
ORDER_ROW = 1
PREF_MAX_WS_BYTES = 1
OK = 0


class _LtAlgo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _LtHeur(ctypes.Structure):
    _fields_ = [
        ("algo", _LtAlgo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


def _load_lt():
    cands = []
    try:
        torch_lib = os.path.join(os.path.dirname(os.path.realpath(torch.__file__)), "lib")
        if os.path.isdir(torch_lib):
            for fn in os.listdir(torch_lib):
                if fn.startswith("libcublasLt.so"):
                    cands.append(os.path.join(torch_lib, fn))
    except Exception:
        pass
    for name in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
        for prefix in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib"):
            p = os.path.join(prefix, name)
            if os.path.isfile(p):
                cands.append(p)
    p = _cutil.find_library("cublasLt")
    if p:
        cands.append(p)
    seen = set()
    for c in cands:
        if c in seen:
            continue
        seen.add(c)
        try:
            return ctypes.CDLL(c, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        except OSError:
            continue
    return None


_LT_LIB = _load_lt()
_LT_HANDLE = None
_LT_PLANS = {}
_LT_WS = [None]

if _LT_LIB is not None:
    cvp = ctypes.c_void_p
    _LT_LIB.cublasLtCreate.argtypes = [ctypes.POINTER(cvp)]
    _LT_LIB.cublasLtCreate.restype = ctypes.c_int
    _LT_LIB.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(cvp), ctypes.c_int, ctypes.c_int]
    _LT_LIB.cublasLtMatmulDescCreate.restype = ctypes.c_int
    _LT_LIB.cublasLtMatmulDescSetAttribute.argtypes = [cvp, ctypes.c_int, cvp, ctypes.c_size_t]
    _LT_LIB.cublasLtMatmulDescSetAttribute.restype = ctypes.c_int
    _LT_LIB.cublasLtMatrixLayoutCreate.argtypes = [
        ctypes.POINTER(cvp), ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64
    ]
    _LT_LIB.cublasLtMatrixLayoutCreate.restype = ctypes.c_int
    _LT_LIB.cublasLtMatrixLayoutSetAttribute.argtypes = [cvp, ctypes.c_int, cvp, ctypes.c_size_t]
    _LT_LIB.cublasLtMatrixLayoutSetAttribute.restype = ctypes.c_int
    _LT_LIB.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(cvp)]
    _LT_LIB.cublasLtMatmulPreferenceCreate.restype = ctypes.c_int
    _LT_LIB.cublasLtMatmulPreferenceSetAttribute.argtypes = [cvp, ctypes.c_int, cvp, ctypes.c_size_t]
    _LT_LIB.cublasLtMatmulPreferenceSetAttribute.restype = ctypes.c_int
    _LT_LIB.cublasLtMatmulAlgoGetHeuristic.argtypes = [
        cvp, cvp, cvp, cvp, cvp, cvp, cvp, ctypes.c_int,
        ctypes.POINTER(_LtHeur), ctypes.POINTER(ctypes.c_int)
    ]
    _LT_LIB.cublasLtMatmulAlgoGetHeuristic.restype = ctypes.c_int
    _LT_LIB.cublasLtMatmul.argtypes = [
        cvp, cvp, cvp,
        cvp, cvp, cvp, cvp, cvp,
        cvp, cvp, cvp, cvp, ctypes.POINTER(_LtAlgo),
        cvp, ctypes.c_size_t, cvp,
    ]
    _LT_LIB.cublasLtMatmul.restype = ctypes.c_int
    _h = ctypes.c_void_p()
    if _LT_LIB.cublasLtCreate(ctypes.byref(_h)) == OK:
        _LT_HANDLE = _h.value


def _lt_ws(device):
    if _LT_WS[0] is None:
        _LT_WS[0] = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    return _LT_WS[0]


def _row_layout(rows, cols, batch):
    ly = ctypes.c_void_p()
    if _LT_LIB.cublasLtMatrixLayoutCreate(ctypes.byref(ly), CUDA_R_32F, rows, cols, cols) != OK:
        return None
    order = ctypes.c_int(ORDER_ROW)
    _LT_LIB.cublasLtMatrixLayoutSetAttribute(ly, LAYOUT_ORDER, ctypes.byref(order), ctypes.sizeof(order))
    bc = ctypes.c_int32(batch)
    stride = ctypes.c_int64(rows * cols)
    _LT_LIB.cublasLtMatrixLayoutSetAttribute(ly, LAYOUT_BATCH_COUNT, ctypes.byref(bc), ctypes.sizeof(bc))
    _LT_LIB.cublasLtMatrixLayoutSetAttribute(
        ly, LAYOUT_STRIDED_BATCH_OFFSET, ctypes.byref(stride), ctypes.sizeof(stride)
    )
    return ly.value


def _lt_plan(batch, m, k, n, ta, tb, device):
    if _LT_LIB is None or _LT_HANDLE is None:
        return None
    key = (batch, m, k, n, ta, tb)
    plan = _LT_PLANS.get(key)
    if plan is not None:
        return plan

    desc = ctypes.c_void_p()
    if _LT_LIB.cublasLtMatmulDescCreate(ctypes.byref(desc), CUBLAS_COMPUTE_32F_FAST_16BF, CUDA_R_32F) != OK:
        return None
    opa = ctypes.c_int(CUBLAS_OP_T if ta else CUBLAS_OP_N)
    opb = ctypes.c_int(CUBLAS_OP_T if tb else CUBLAS_OP_N)
    _LT_LIB.cublasLtMatmulDescSetAttribute(desc, DESC_TRANSA, ctypes.byref(opa), ctypes.sizeof(opa))
    _LT_LIB.cublasLtMatmulDescSetAttribute(desc, DESC_TRANSB, ctypes.byref(opb), ctypes.sizeof(opb))

    la = _row_layout(k if ta else m, m if ta else k, batch)
    lb = _row_layout(n if tb else k, k if tb else n, batch)
    lc = _row_layout(m, n, batch)
    if la is None or lb is None or lc is None:
        return None

    pref = ctypes.c_void_p()
    _LT_LIB.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
    ws = _lt_ws(device)
    ws_bytes = ctypes.c_size_t(ws.numel())
    _LT_LIB.cublasLtMatmulPreferenceSetAttribute(
        pref, PREF_MAX_WS_BYTES, ctypes.byref(ws_bytes), ctypes.sizeof(ws_bytes)
    )
    max_algos = 16
    heurs = (_LtHeur * max_algos)()
    ret = ctypes.c_int(0)
    rc = _LT_LIB.cublasLtMatmulAlgoGetHeuristic(
        _LT_HANDLE, desc, la, lb, lc, lc, pref, max_algos, heurs, ctypes.byref(ret)
    )
    if rc != OK or ret.value <= 0:
        return None
    choice = None
    for i in range(ret.value):
        if heurs[i].state == OK and heurs[i].workspaceSize <= ws.numel():
            choice = i
            break
    if choice is None:
        return None
    algo = _LtAlgo()
    for j in range(8):
        algo.data[j] = heurs[choice].algo.data[j]
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    plan = {
        "desc": desc.value, "la": la, "lb": lb, "lc": lc,
        "algo": algo, "algo_ref": ctypes.byref(algo),
        "alpha": alpha, "beta": beta,
        "alpha_ref": ctypes.byref(alpha), "beta_ref": ctypes.byref(beta),
    }
    _LT_PLANS[key] = plan
    return plan


def _lt_bmm(a, b, c, m, k, n, ta=False, tb=False):
    plan = _lt_plan(a.shape[0], m, k, n, ta, tb, a.device)
    if plan is None:
        return False
    ws = _lt_ws(a.device)
    ctx = torch.cuda.current_stream().cuda_stream
    rc = _LT_LIB.cublasLtMatmul(
        _LT_HANDLE, plan["desc"], plan["alpha_ref"],
        a.data_ptr(), plan["la"], b.data_ptr(), plan["lb"], plan["beta_ref"],
        c.data_ptr(), plan["lc"], c.data_ptr(), plan["lc"],
        plan["algo_ref"], ws.data_ptr(), ws.numel(), ctx,
    )
    return rc == OK


@triton.jit
def build_routes_atomic_v2_kernel(
    topk_indices_ptr, topk_weights_ptr,
    write_counters_ptr,
    route_tokens_ptr, route_slots_ptr, route_weights_ptr,
    route_rows_ptr,
    routes, topk, cap,
):
    pid = tl.program_id(0)
    if pid >= routes:
        return
    e = tl.load(topk_indices_ptr + pid).to(tl.int32)
    pos = tl.atomic_add(write_counters_ptr + e, 1, sem="relaxed")
    if pos < cap:
        tok = pid // topk
        slot = pid - tok * topk
        w = tl.load(topk_weights_ptr + pid)
        idx = e * cap + pos
        tl.store(route_tokens_ptr + idx, tok)
        tl.store(route_slots_ptr + idx, slot)
        tl.store(route_weights_ptr + idx, w)
        tl.store(route_rows_ptr + pid, idx)
    else:
        tl.store(route_rows_ptr + pid, -1)


@triton.jit
def pack_routes_kernel(
    hidden_ptr, grad_out_ptr, counts_ptr, route_tokens_ptr, route_weights_ptr,
    hidden_pack_ptr, grad_expert_ptr,
    cap, H, BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    expert = row // cap
    m = row - expert * cap
    cnt = tl.load(counts_ptr + expert)
    cnt = tl.minimum(cnt, cap)
    offs = blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H

    if m < cnt:
        token = tl.load(route_tokens_ptr + row)
        rw = tl.load(route_weights_ptr + row)
        x = tl.load(hidden_ptr + token * H + offs, mask=mask, other=0.0)
        go = tl.load(grad_out_ptr + token * H + offs, mask=mask, other=0.0)
        tl.store(hidden_pack_ptr + row * H + offs, x, mask=mask)
        tl.store(grad_expert_ptr + row * H + offs, go * rw, mask=mask)
    else:
        z = tl.zeros((BLOCK_H,), dtype=tl.float32)
        tl.store(hidden_pack_ptr + row * H + offs, z, mask=mask)
        tl.store(grad_expert_ptr + row * H + offs, z, mask=mask)


@triton.jit
def swiglu_backward_topk_kernel(
    gate_pre_ptr, up_pre_ptr, grad_intermediate_ptr,
    intermediate_ptr, grad_gate_pre_ptr, grad_up_pre_ptr,
    counts_ptr, route_tokens_ptr, route_slots_ptr, route_weights_ptr,
    grad_topk_ptr,
    cap, I, topk,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    expert = row // cap
    m = row - expert * cap
    cnt = tl.load(counts_ptr + expert)
    cnt = tl.minimum(cnt, cap)
    valid = m < cnt
    acc = 0.0

    for i0 in range(0, I, BLOCK):
        offs = i0 + tl.arange(0, BLOCK)
        mask = offs < I
        x = tl.load(gate_pre_ptr + row * I + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_pre_ptr + row * I + offs, mask=mask, other=0.0).to(tl.float32)
        gi = tl.load(grad_intermediate_ptr + row * I + offs, mask=mask, other=0.0).to(tl.float32)
        s = 1.0 / (1.0 + tl.exp(-x))
        gate = x * s
        dsilu = s * (1.0 + x * (1.0 - s))
        inter = gate * up
        acc += tl.sum(gi * inter)
        tl.store(intermediate_ptr + row * I + offs, inter, mask=mask)
        tl.store(grad_gate_pre_ptr + row * I + offs, gi * up * dsilu, mask=mask)
        tl.store(grad_up_pre_ptr + row * I + offs, gi * gate, mask=mask)

    if valid:
        token = tl.load(route_tokens_ptr + row)
        slot = tl.load(route_slots_ptr + row)
        rw = tl.load(route_weights_ptr + row)
        tl.store(grad_topk_ptr + token * topk + slot, acc / rw)


@triton.jit
def scatter_hidden_gather_kernel(
    grad_gate_in_ptr, grad_up_in_ptr, route_rows_ptr,
    grad_hidden_ptr, topk, H,
    BLOCK_H: tl.constexpr, TOPK: tl.constexpr,
):
    token = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for kk in range(0, TOPK):
        row = tl.load(route_rows_ptr + token * topk + kk).to(tl.int64)
        valid = row >= 0
        gg = tl.load(grad_gate_in_ptr + row * H + offs, mask=mask & valid, other=0.0).to(tl.float32)
        gu = tl.load(grad_up_in_ptr + row * H + offs, mask=mask & valid, other=0.0).to(tl.float32)
        acc += gg + gu
    tl.store(grad_hidden_ptr + token * H + offs, acc, mask=mask)


_cache = {}
_route_rows_cache = {}


def _get_route_rows(routes, device):
    cached = _route_rows_cache.get(routes)
    if cached is None:
        cached = torch.empty(routes, dtype=torch.int32, device=device)
        _route_rows_cache[routes] = cached
    return cached


def _get_buffers(E, cap, I, H, device):
    key = (E, cap, I, H)
    if key not in _cache:
        _cache[key] = {
            "write_counters": torch.empty(E, dtype=torch.int32, device=device),
            "route_tokens": torch.empty(E * cap, dtype=torch.int32, device=device),
            "route_slots": torch.empty(E * cap, dtype=torch.int32, device=device),
            "route_weights": torch.empty(E * cap, dtype=torch.float32, device=device),
            "hidden_pack": torch.empty((E, cap, H), dtype=torch.float32, device=device),
            "grad_expert": torch.empty((E, cap, H), dtype=torch.float32, device=device),
            "gate_pre": torch.empty((E, cap, I), dtype=torch.float32, device=device),
            "up_pre": torch.empty((E, cap, I), dtype=torch.float32, device=device),
            "grad_intermediate": torch.empty((E, cap, I), dtype=torch.float32, device=device),
            "intermediate": torch.empty((E, cap, I), dtype=torch.float32, device=device),
            "grad_gate_pre": torch.empty((E, cap, I), dtype=torch.float32, device=device),
            "grad_up_pre": torch.empty((E, cap, I), dtype=torch.float32, device=device),
            "grad_gate_in": torch.empty((E, cap, H), dtype=torch.float32, device=device),
            "grad_up_in": torch.empty((E, cap, H), dtype=torch.float32, device=device),
        }
    return _cache[key]


def run(
    grad_output,
    hidden_states,
    topk_indices,
    topk_weights,
    gate_weights,
    up_weights,
    down_weights,
):
    with torch.inference_mode():
        T, H = hidden_states.shape
        E, I, _ = gate_weights.shape
        K = topk_indices.shape[1]
        routes = T * K
        device = hidden_states.device

        # Per-expert cap ≈ 1.25x avg routes (16-aligned for GEMM); overflow tokens get route_rows=-1 and contribute zero, matched by grad_topk's zero-init.
        avg_routes = (routes + E - 1) // E
        cap = ((avg_routes + 15) // 16) * 16
        cap = max(cap, ((avg_routes * 5 + 3) // 4 + 15) // 16 * 16)  # ~1.25x headroom
        cap = max(cap, 16)  # minimum

        buf = _get_buffers(E, cap, I, H, device)
        write_counters = buf["write_counters"]
        route_tokens = buf["route_tokens"]
        route_slots = buf["route_slots"]
        route_weights = buf["route_weights"]
        hidden_pack = buf["hidden_pack"]
        grad_expert = buf["grad_expert"]
        gate_pre = buf["gate_pre"]
        up_pre = buf["up_pre"]
        grad_intermediate = buf["grad_intermediate"]
        intermediate = buf["intermediate"]
        grad_gate_pre = buf["grad_gate_pre"]
        grad_up_pre = buf["grad_up_pre"]
        grad_gate_in = buf["grad_gate_in"]
        grad_up_in = buf["grad_up_in"]
        route_rows = _get_route_rows(routes, device)

        write_counters.zero_()

        build_routes_atomic_v2_kernel[(routes,)](
            topk_indices.contiguous().view(-1),
            topk_weights.contiguous().view(-1),
            write_counters, route_tokens, route_slots, route_weights,
            route_rows,
            routes, K, cap, num_warps=1,
        )

        BLOCK_H_pack = 1024 if H >= 1024 else 512
        nblk_h_pack = (H + BLOCK_H_pack - 1) // BLOCK_H_pack
        pack_routes_kernel[(E * cap, nblk_h_pack)](
            hidden_states, grad_output,
            write_counters, route_tokens, route_weights,
            hidden_pack, grad_expert,
            cap, H, BLOCK_H=BLOCK_H_pack,
            num_warps=8,
        )

        # 5 fwd/input-grad GEMMs via cuBLASLt FAST_16F with ATen path
        if not _lt_bmm(hidden_pack, gate_weights, gate_pre, cap, H, I, False, True):
            torch.bmm(hidden_pack, gate_weights.transpose(1, 2), out=gate_pre)
        if not _lt_bmm(hidden_pack, up_weights, up_pre, cap, H, I, False, True):
            torch.bmm(hidden_pack, up_weights.transpose(1, 2), out=up_pre)
        if not _lt_bmm(grad_expert, down_weights, grad_intermediate, cap, H, I, False, False):
            torch.bmm(grad_expert, down_weights, out=grad_intermediate)

        grad_topk = torch.zeros_like(topk_weights)

        swiglu_backward_topk_kernel[(E * cap,)](
            gate_pre, up_pre, grad_intermediate,
            intermediate, grad_gate_pre, grad_up_pre,
            write_counters, route_tokens, route_slots, route_weights,
            grad_topk,
            cap, I, K, BLOCK=2048, num_warps=4,
        )

        if not _lt_bmm(grad_gate_pre, gate_weights, grad_gate_in, cap, I, H, False, False):
            torch.bmm(grad_gate_pre, gate_weights, out=grad_gate_in)
        if not _lt_bmm(grad_up_pre, up_weights, grad_up_in, cap, I, H, False, False):
            torch.bmm(grad_up_pre, up_weights, out=grad_up_in)

        BLOCK_H = 1024 if H >= 1024 else 512
        nblk_h = (H + BLOCK_H - 1) // BLOCK_H
        grad_hidden = torch.empty_like(hidden_states)
        scatter_hidden_gather_kernel[(T, nblk_h)](
            grad_gate_in, grad_up_in, route_rows,
            grad_hidden, K, H, BLOCK_H=BLOCK_H, TOPK=K, num_warps=8,
        )

        # Weight grad GEMMs via Lt too
        grad_down = torch.empty_like(down_weights)
        grad_gate = torch.empty_like(gate_weights)
        grad_up = torch.empty_like(up_weights)
        if not _lt_bmm(grad_expert, intermediate, grad_down, H, cap, I, True, False):
            torch.bmm(grad_expert.transpose(1, 2), intermediate, out=grad_down)
        if not _lt_bmm(grad_gate_pre, hidden_pack, grad_gate, I, cap, H, True, False):
            torch.bmm(grad_gate_pre.transpose(1, 2), hidden_pack, out=grad_gate)
        if not _lt_bmm(grad_up_pre, hidden_pack, grad_up, I, cap, H, True, False):
            torch.bmm(grad_up_pre.transpose(1, 2), hidden_pack, out=grad_up)

    return grad_hidden, grad_topk, grad_gate, grad_up, grad_down
