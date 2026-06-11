# Copyright 2026 Recursive
# Copyright 2024 Keller Jordan
# SPDX-License-Identifier: Apache-2.0
"""Custom kernels for fused attention-output repack.

An in-graph Triton op that combines the attention-output repack after
FlexAttention with per-head RMSNorm and a learnable per-head gain.
One program handles all four heads for a row tile, keeping the contiguous
output/gradient row in a single program.
"""

import typing

import torch
import triton
import triton.language as tl

from torch.library import triton_op, wrap_triton


def _next_pow2(n):
    return 1 << (n - 1).bit_length()


_BLOCK_M = 16
_BWD_BLOCK_M = 32


@triton.jit
def _attn_rms_repack_fwd_kernel(
    y_ptr, g_ptr, out_ptr,
    M: tl.constexpr, T: tl.constexpr, NH: tl.constexpr, HD: tl.constexpr,
    s_yb: tl.constexpr, s_yh: tl.constexpr, s_yt: tl.constexpr, s_yd: tl.constexpr,
    s_ob: tl.constexpr, s_ot: tl.constexpr, s_oc: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_HD: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_HD)
    b = rows // T
    t = rows - b * T
    mask = (rows[:, None] < M) & (cols[None, :] < HD)

    y_off = b[:, None] * s_yb + t[:, None] * s_yt + cols[None, :] * s_yd
    out_base = b[:, None] * s_ob + t[:, None] * s_ot + cols[None, :] * s_oc

    x = tl.load(y_ptr + y_off + 0 * s_yh, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=1) / HD
    rstd = tl.rsqrt(ms + eps)
    gain = tl.load(g_ptr + 0).to(tl.float32)
    out = x * rstd[:, None] * gain
    tl.store(out_ptr + out_base + 0 * HD * s_oc, out.to(out_ptr.dtype.element_ty), mask=mask)

    x = tl.load(y_ptr + y_off + 1 * s_yh, mask=mask & (NH > 1), other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=1) / HD
    rstd = tl.rsqrt(ms + eps)
    gain = tl.load(g_ptr + 1, mask=NH > 1, other=0.0).to(tl.float32)
    out = x * rstd[:, None] * gain
    tl.store(out_ptr + out_base + 1 * HD * s_oc, out.to(out_ptr.dtype.element_ty), mask=mask & (NH > 1))

    x = tl.load(y_ptr + y_off + 2 * s_yh, mask=mask & (NH > 2), other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=1) / HD
    rstd = tl.rsqrt(ms + eps)
    gain = tl.load(g_ptr + 2, mask=NH > 2, other=0.0).to(tl.float32)
    out = x * rstd[:, None] * gain
    tl.store(out_ptr + out_base + 2 * HD * s_oc, out.to(out_ptr.dtype.element_ty), mask=mask & (NH > 2))

    x = tl.load(y_ptr + y_off + 3 * s_yh, mask=mask & (NH > 3), other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=1) / HD
    rstd = tl.rsqrt(ms + eps)
    gain = tl.load(g_ptr + 3, mask=NH > 3, other=0.0).to(tl.float32)
    out = x * rstd[:, None] * gain
    tl.store(out_ptr + out_base + 3 * HD * s_oc, out.to(out_ptr.dtype.element_ty), mask=mask & (NH > 3))


@triton.jit
def _attn_rms_repack_bwd_kernel(
    grad_ptr, y_ptr, g_ptr, dy_ptr, dg_blocks_ptr,
    M: tl.constexpr, T: tl.constexpr, NH: tl.constexpr, HD: tl.constexpr,
    s_gb: tl.constexpr, s_gt: tl.constexpr, s_gc: tl.constexpr,
    s_yb: tl.constexpr, s_yh: tl.constexpr, s_yt: tl.constexpr, s_yd: tl.constexpr,
    s_dyb: tl.constexpr, s_dyh: tl.constexpr, s_dyt: tl.constexpr, s_dyd: tl.constexpr,
    eps: tl.constexpr, NB: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_HD: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_HD)
    b = rows // T
    t = rows - b * T
    mask = (rows[:, None] < M) & (cols[None, :] < HD)

    c = h * HD + cols
    grad_off = b[:, None] * s_gb + t[:, None] * s_gt + c[None, :] * s_gc
    y_off = b[:, None] * s_yb + h * s_yh + t[:, None] * s_yt + cols[None, :] * s_yd
    dy_off = b[:, None] * s_dyb + h * s_dyh + t[:, None] * s_dyt + cols[None, :] * s_dyd

    grad = tl.load(grad_ptr + grad_off, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(y_ptr + y_off, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=1) / HD
    rstd = tl.rsqrt(ms + eps)
    gain = tl.load(g_ptr + h).to(tl.float32)

    xhat = x * rstd[:, None]
    grad_norm = grad * gain
    cmean = tl.sum(grad_norm * xhat, axis=1) / HD
    dx = rstd[:, None] * (grad_norm - xhat * cmean[:, None])
    dg = tl.sum(tl.where(mask, grad * xhat, 0.0), axis=1)
    dg_block = tl.sum(dg, axis=0)

    tl.store(dy_ptr + dy_off, dx.to(dy_ptr.dtype.element_ty), mask=mask)
    tl.store(dg_blocks_ptr + h * NB + pid_m, dg_block)


@triton_op("ngpt::attn_rms_repack_fwd", mutates_args={})
def attn_rms_repack_fwd(yraw: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    B, NH, T, HD = yraw.shape
    M = B * T
    out = torch.empty((B, T, NH * HD), dtype=yraw.dtype, device=yraw.device)
    block_hd = _next_pow2(HD)
    grid = (triton.cdiv(M, _BLOCK_M),)
    wrap_triton(_attn_rms_repack_fwd_kernel)[grid](
        yraw, gain, out,
        M, T, NH, HD,
        yraw.stride(0), yraw.stride(1), yraw.stride(2), yraw.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        eps,
        BLOCK_M=_BLOCK_M, BLOCK_HD=block_hd,
    )
    return out


def _attn_rms_repack_backward(ctx, grad_out):
    yraw, gain = ctx.saved_tensors
    B, NH, T, HD = yraw.shape
    M = B * T
    dyraw = torch.empty_like(yraw)
    nblocks = triton.cdiv(M, _BWD_BLOCK_M)
    dg_blocks = torch.empty((NH, nblocks), dtype=torch.float32, device=yraw.device)
    block_hd = _next_pow2(HD)
    grid = (nblocks, NH)
    wrap_triton(_attn_rms_repack_bwd_kernel)[grid](
        grad_out, yraw, gain, dyraw, dg_blocks,
        M, T, NH, HD,
        grad_out.stride(0), grad_out.stride(1), grad_out.stride(2),
        yraw.stride(0), yraw.stride(1), yraw.stride(2), yraw.stride(3),
        dyraw.stride(0), dyraw.stride(1), dyraw.stride(2), dyraw.stride(3),
        ctx.eps, nblocks,
        BLOCK_M=_BWD_BLOCK_M, BLOCK_HD=block_hd,
    )
    return dyraw, dg_blocks.sum(dim=1).to(gain.dtype), None


def _attn_rms_repack_setup(ctx, inputs, output):
    yraw, gain, eps = inputs
    ctx.eps = eps
    ctx.save_for_backward(yraw, gain)


attn_rms_repack_fwd.register_autograd(_attn_rms_repack_backward, setup_context=_attn_rms_repack_setup)


def attn_rms_repack(yraw: torch.Tensor, gain: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return attn_rms_repack_fwd(yraw, gain, eps)


# ---------------------------------------------------------------------------
# Fused softcap + per-row-gain + cross-entropy.
#
# A naive path materializes the full [M, V] logits tensor in fp32 twice (the
# .float() cast and the tanh softcap pass) before F.cross_entropy. Those are
# the largest activations in the model (M=B*T ~= 65536, V=50304 -> ~13GB fp32).
# This op reads the bf16 lm_head output ONCE, applies the outer softcap
# c*tanh(z/c), multiplies a precomputed per-row gain g, and computes the CE loss
# with an fp32 online reduction over V -- never materializing the fp32 logits.
# Backward recomputes the cheap tanh softcap from the saved bf16 z (no GEMM
# recompute) and returns dz (to lm_head) and dg (to the per-row gain, whose own
# grad to the learnable bucket delta is left to PyTorch autograd).
# ---------------------------------------------------------------------------


@triton.jit
def _tanh(x):
    # This Triton build has no tl.tanh; compute it from exp in the overflow-safe
    # form tanh(x) = sign(x)*(1 - e^{-2|x|})/(1 + e^{-2|x|}) so e^{-2|x|} stays in
    # [0,1] for any x. fp32 throughout.
    ax = tl.abs(x)
    e = tl.exp(-2.0 * ax)
    y = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0.0, y, -y)


@triton.jit
def _softcap_ce_fwd_kernel(
    z_ptr, g_ptr, tgt_ptr, loss_ptr, lse_ptr,
    M: tl.constexpr, V: tl.constexpr, cap: tl.constexpr,
    s_zm: tl.constexpr, s_zv: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    # int64 row index so row*V (up to ~3.3e9) does not overflow int32 pointer math.
    row64 = row.to(tl.int64)
    g = tl.load(g_ptr + row).to(tl.float32)
    tgt = tl.load(tgt_ptr + row).to(tl.int64)
    inv_cap = 1.0 / cap

    # online max + sumexp over V (scaled logits = g * cap * tanh(z/cap))
    m = -float("inf")
    s = 0.0
    z_row = z_ptr + row64 * s_zm
    for off in range(0, V, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        cmask = cols < V
        cols64 = cols.to(tl.int64)
        z = tl.load(z_row + cols64 * s_zv, mask=cmask, other=0.0).to(tl.float32)
        sc = g * cap * _tanh(z * inv_cap)
        sc = tl.where(cmask, sc, -float("inf"))
        blk_m = tl.max(sc, axis=0)
        new_m = tl.maximum(m, blk_m)
        s = s * tl.exp(m - new_m) + tl.sum(tl.exp(sc - new_m), axis=0)
        m = new_m
    lse = m + tl.log(s)
    tl.store(lse_ptr + row, lse)

    # gather the target's scaled logit
    valid = tgt >= 0
    safe_tgt = tl.where(valid, tgt, 0)
    zt = tl.load(z_row + safe_tgt * s_zv).to(tl.float32)
    sct = g * cap * _tanh(zt * inv_cap)
    loss = tl.where(valid, lse - sct, 0.0)
    tl.store(loss_ptr + row, loss)


@triton.jit
def _softcap_ce_bwd_kernel(
    z_ptr, g_ptr, tgt_ptr, lse_ptr, gloss_ptr, dz_ptr, dg_ptr,
    M: tl.constexpr, V: tl.constexpr, cap: tl.constexpr,
    s_zm: tl.constexpr, s_zv: tl.constexpr,
    s_dzm: tl.constexpr, s_dzv: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    # int64 row index so row*V (up to ~3.3e9) does not overflow int32 pointer math.
    row64 = row.to(tl.int64)
    g = tl.load(g_ptr + row).to(tl.float32)
    tgt = tl.load(tgt_ptr + row).to(tl.int64)
    valid = tgt >= 0
    inv_cap = 1.0 / cap
    lse = tl.load(lse_ptr + row).to(tl.float32)
    # grad_loss already carries the 1/N_valid factor from the .sum()/N wrapper.
    gloss = tl.load(gloss_ptr + row).to(tl.float32)
    coef = tl.where(valid, gloss, 0.0)
    z_row = z_ptr + row64 * s_zm
    dz_row = dz_ptr + row64 * s_dzm

    dg_acc = 0.0
    for off in range(0, V, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        cmask = cols < V
        cols64 = cols.to(tl.int64)
        z = tl.load(z_row + cols64 * s_zv, mask=cmask, other=0.0).to(tl.float32)
        t = _tanh(z * inv_cap)
        sc = g * cap * t                      # scaled logit
        p = tl.exp(sc - lse)                  # softmax prob
        onehot = tl.where(cols == tgt, 1.0, 0.0)
        dsc = coef * (p - onehot)             # dL/d(scaled)
        # dscaled/dz = g * (1 - tanh^2(z/cap)); dscaled/dg = cap * tanh(z/cap)
        dz = dsc * g * (1.0 - t * t)
        dz = tl.where(cmask, dz, 0.0)
        tl.store(dz_row + cols64 * s_dzv, dz.to(dz_ptr.dtype.element_ty), mask=cmask)
        dg_acc += tl.sum(tl.where(cmask, dsc * cap * t, 0.0), axis=0)
    tl.store(dg_ptr + row, dg_acc)


@triton_op("ngpt::softcap_ce_fwd_lse", mutates_args={})
def softcap_ce_fwd(z: torch.Tensor, g: torch.Tensor, targets: torch.Tensor,
                   cap: float) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    M, V = z.shape
    loss = torch.empty((M,), dtype=torch.float32, device=z.device)
    lse = torch.empty((M,), dtype=torch.float32, device=z.device)
    block_v = 2048
    grid = (M,)
    wrap_triton(_softcap_ce_fwd_kernel)[grid](
        z, g, targets, loss, lse,
        M, V, float(cap),
        z.stride(0), z.stride(1),
        BLOCK_V=block_v,
    )
    return loss, lse


def _softcap_ce_backward(ctx, grad_loss, grad_lse):
    z, g, targets, lse = ctx.saved_tensors
    M, V = z.shape
    grad_loss = grad_loss.contiguous().to(torch.float32)
    dz = torch.empty_like(z)
    dg = torch.empty((M,), dtype=torch.float32, device=z.device)
    block_v = 2048
    grid = (M,)
    wrap_triton(_softcap_ce_bwd_kernel)[grid](
        z, g, targets, lse, grad_loss, dz, dg,
        M, V, float(ctx.cap),
        z.stride(0), z.stride(1),
        dz.stride(0), dz.stride(1),
        BLOCK_V=block_v,
    )
    return dz, dg.to(g.dtype), None, None


def _softcap_ce_setup(ctx, inputs, output):
    z, g, targets, cap = inputs
    loss, lse = output
    ctx.cap = cap
    ctx.save_for_backward(z, g, targets, lse)


softcap_ce_fwd.register_autograd(_softcap_ce_backward, setup_context=_softcap_ce_setup)


def softcap_cross_entropy(z: torch.Tensor, g: torch.Tensor, targets: torch.Tensor,
                          cap: float) -> torch.Tensor:
    """Fused outer-softcap + per-row gain + mean cross-entropy.

    z:        [M, V] bf16 raw logits (lm_head output, pre-softcap)
    g:        [M]    fp32 per-row scalar gain (1 + bound*tanh(delta[bucket]))
    targets:  [M]    int64 targets, -1 = ignore
    cap:      outer softcap constant (logits := cap*tanh(z/cap))
    returns:  scalar mean CE over non-ignored rows.
    """
    loss, _lse = softcap_ce_fwd(z, g, targets, cap)
    n_valid = (targets >= 0).sum().clamp_min(1)
    return loss.sum() / n_valid.to(loss.dtype)


# ---------------------------------------------------------------------------
# FP8 (e4m3) rowwise linear for the large MLP GEMMs.
#
# The 12 ReLU^2-MLP blocks run two bf16 GEMMs each (c_fc 768->3072 and c_proj
# 3072->768). On H100 the FP8 tensor cores run ~2x the bf16 throughput. This op
# casts activations (per-row amax) and weights (per-output-channel amax) to e4m3,
# runs torch._scaled_mm with fp32 accumulation, and returns a bf16 result. FP8 is
# used for the FORWARD GEMM only; the BACKWARD keeps bf16 GEMMs (grads stay full
# bf16 precision). lm_head + attention stay bf16 too.
# ---------------------------------------------------------------------------

_E4M3_MAX = 448.0


def _to_fp8_rowwise(x):
    # x: [M, K] (any float). Per-row (dim=1) amax scaling into e4m3.
    amax = x.abs().amax(dim=1, keepdim=True).to(torch.float32)
    scale = (amax / _E4M3_MAX).clamp_min(1e-12)  # so x/scale in [-448,448]
    x_fp8 = (x.to(torch.float32) / scale).to(torch.float8_e4m3fn)
    return x_fp8, scale  # scale: [M,1] fp32


class _Fp8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        # x: [M, K] bf16; w: [N, K] bf16 (Linear weight, out x in). Returns [M, N] bf16.
        ctx.save_for_backward(x, w)
        x_fp8, sa = _to_fp8_rowwise(x.contiguous())   # [M,K] e4m3, sa [M,1]
        w_fp8, sw = _to_fp8_rowwise(w.contiguous())   # [N,K] e4m3, sw [N,1]
        b = w_fp8.t()                                 # [K,N] column-major view
        sb = sw.t().contiguous()                      # [1,N] fp32
        out = torch._scaled_mm(x_fp8, b, scale_a=sa, scale_b=sb,
                               out_dtype=torch.bfloat16, use_fast_accum=True)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        # Keep gradients in bf16 for stability (FP8 forward only).
        x, w = ctx.saved_tensors
        g = grad_out
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = g.to(w.dtype) @ w                 # [M,N]@[N,K] -> [M,K]
        if ctx.needs_input_grad[1]:
            dw = g.reshape(-1, g.size(-1)).t().to(x.dtype) @ x.reshape(-1, x.size(-1))  # [N,M]@[M,K]->[N,K]
        return dx, dw


def fp8_linear(x, w):
    """FP8 (e4m3) rowwise linear: x @ w.t(), bf16 in/out, fp32-accum, bf16 backward.

    x: [..., K] bf16 activations. w: [N, K] bf16 Linear weight. Returns [..., N] bf16.
    """
    shp = x.shape
    x2d = x.reshape(-1, shp[-1])
    out = _Fp8Linear.apply(x2d, w)
    return out.view(*shp[:-1], w.size(0))
