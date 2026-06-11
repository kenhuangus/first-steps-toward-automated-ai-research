# Copyright 2026 Recursive
# SPDX-License-Identifier: Apache-2.0

"""Residual coupling flow block: one monolithic Triton kernel fuses weight transpose + bias staging + mask copy + input split per launch; per-shape CUDA Graph replay; channels-last when B*T >= 580, otherwise NCHW."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.set_grad_enabled(False)


# -----------------------------------------------------------------------------
# Channels-last fused residual update (one program per ROWS_PER_BLOCK BT rows).
# -----------------------------------------------------------------------------


@triton.jit
def _update_chlast_split_kernel(
    x0_ptr,          # (B*T, HALF) channels-last fp32
    x1_ptr,          # (B*T, HALF) channels-last fp32
    h_ptr,           # (B*T, HALF) channels-last fp32
    bias_ptr,        # (HALF,) fp32
    mask_ptr,        # (B, T) fp32 (broadcast over channels)
    sign,
    BT,
    T: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,  # next pow2 >= HALF
    ROWS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * ROWS_PER_BLOCK

    off = tl.arange(0, BLOCK_H)
    hmask = off < HALF

    bias_vals = tl.load(bias_ptr + off, mask=hmask, other=0.0)

    for r in tl.static_range(ROWS_PER_BLOCK):
        bt = base + r
        if bt < BT:
            b = bt // T
            t = bt % T
            m = tl.load(mask_ptr + b * T + t)

            x0_vals = tl.load(x0_ptr + bt * HALF + off, mask=hmask, other=0.0)
            x1_vals = tl.load(x1_ptr + bt * HALF + off, mask=hmask, other=0.0)
            h_vals = tl.load(h_ptr + bt * HALF + off, mask=hmask, other=0.0)

            x0_out = x0_vals * m
            x1_out = (x1_vals + sign * (h_vals + bias_vals)) * m

            tl.store(x0_ptr + bt * HALF + off, x0_out, mask=hmask)
            tl.store(x1_ptr + bt * HALF + off, x1_out, mask=hmask)


@triton.jit
def _update_chlast_split3_out_kernel(
    x0_ptr,          # (B*T, HALF) channels-last fp32
    x1_ptr,          # (B*T, HALF) channels-last fp32
    h0_ptr, h1_ptr, h2_ptr,   # three layer h outputs (B*T, HALF)
    b0_ptr, b1_ptr, b2_ptr,   # three layer conv2 biases (HALF,)
    mask_ptr,        # (B, T) fp32
    out_ptr,         # (B*T, 2*HALF) channels-last fp32
    sign,
    BT,
    T: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    """Combine the three later residual updates (layers 1,2,3) into one launch."""
    pid = tl.program_id(0)
    base = pid * ROWS_PER_BLOCK

    off = tl.arange(0, BLOCK_H)
    hmask = off < HALF

    bias0 = tl.load(b0_ptr + off, mask=hmask, other=0.0)
    bias1 = tl.load(b1_ptr + off, mask=hmask, other=0.0)
    bias2 = tl.load(b2_ptr + off, mask=hmask, other=0.0)

    for r in tl.static_range(ROWS_PER_BLOCK):
        bt = base + r
        if bt < BT:
            b = bt // T
            t = bt % T
            m = tl.load(mask_ptr + b * T + t)

            x0_vals = tl.load(x0_ptr + bt * HALF + off, mask=hmask, other=0.0)
            x1_vals = tl.load(x1_ptr + bt * HALF + off, mask=hmask, other=0.0)
            h0_vals = tl.load(h0_ptr + bt * HALF + off, mask=hmask, other=0.0)
            h1_vals = tl.load(h1_ptr + bt * HALF + off, mask=hmask, other=0.0)
            h2_vals = tl.load(h2_ptr + bt * HALF + off, mask=hmask, other=0.0)

            x0_out = x0_vals * m
            resid = (h0_vals + bias0) + (h1_vals + bias1) + (h2_vals + bias2)
            x1_out = (x1_vals + sign * resid) * m

            tl.store(out_ptr + bt * (HALF * 2) + off, x0_out, mask=hmask)
            tl.store(out_ptr + bt * (HALF * 2) + HALF + off, x1_out, mask=hmask)


def _launch_update_chlast_split3_out(x0_2d, x1_2d, h0, h1, h2, b0, b1, b2, x_mask, out_2d, sign):
    B, HALF, _, T = x0_2d.shape
    BT = B * T
    BLOCK_H = 128
    if BT <= 1024:
        rpb = 1
    elif BT <= 16384:
        rpb = 2
    elif BT <= 65536:
        rpb = 4
    elif BT <= 262144:
        rpb = 8
    else:
        rpb = 16
    grid = (triton.cdiv(BT, rpb),)
    _update_chlast_split3_out_kernel[grid](
        x0_2d, x1_2d, h0, h1, h2, b0, b1, b2, x_mask, out_2d, float(sign),
        BT, T=T, HALF=HALF, BLOCK_H=BLOCK_H,
        ROWS_PER_BLOCK=rpb, num_warps=2,
    )


def _launch_update_chlast_split(x0_2d, x1_2d, h_2d, bias, x_mask, sign):
    B, HALF, _, T = x0_2d.shape
    BT = B * T
    BLOCK_H = 128  # next pow2 >= 96
    if BT <= 1024:
        rpb = 1
    elif BT <= 16384:
        rpb = 2
    elif BT <= 65536:
        rpb = 4
    elif BT <= 262144:
        rpb = 8
    else:
        rpb = 16  # large BT - bigger blocks reduce program count
    grid = (triton.cdiv(BT, rpb),)
    _update_chlast_split_kernel[grid](
        x0_2d, x1_2d, h_2d, bias, x_mask, float(sign),
        BT, T=T, HALF=HALF, BLOCK_H=BLOCK_H,
        ROWS_PER_BLOCK=rpb, num_warps=2,
    )


# -----------------------------------------------------------------------------
# NCHW fused residual update.
# -----------------------------------------------------------------------------


@triton.jit
def _update_nchw_kernel(
    x_ptr, h_ptr, bias_ptr, mask_ptr,
    sign,
    B,
    C: tl.constexpr, HALF: tl.constexpr, T: tl.constexpr, BLOCK_T: tl.constexpr,
):
    bc = tl.program_id(0)
    tblk = tl.program_id(1)
    b = bc // C
    c = bc % C
    offs_t = tblk * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    mask_v = tl.load(mask_ptr + b * T + offs_t, mask=t_mask, other=0.0)
    x_off = (b * C + c) * T + offs_t
    x_v = tl.load(x_ptr + x_off, mask=t_mask, other=0.0)
    if c >= HALF:
        hc = c - HALF
        h_off = (b * HALF + hc) * T + offs_t
        h_v = tl.load(h_ptr + h_off, mask=t_mask, other=0.0)
        bias_v = tl.load(bias_ptr + hc)
        x_v = x_v + sign * (h_v + bias_v)
    x_v = x_v * mask_v
    tl.store(x_ptr + x_off, x_v, mask=t_mask)


def _launch_update_nchw(x_4d, h, bias, x_mask, sign):
    B, C, _, T = x_4d.shape
    HALF = C // 2
    if T <= 128:
        BLOCK_T = 128
    elif T <= 256:
        BLOCK_T = 256
    elif T <= 512:
        BLOCK_T = 512
    else:
        BLOCK_T = 1024
    grid = (B * C, triton.cdiv(T, BLOCK_T))
    _update_nchw_kernel[grid](
        x_4d, h, bias, x_mask, float(sign),
        B, C=C, HALF=HALF, T=T, BLOCK_T=BLOCK_T,
        num_warps=4,
    )


# -----------------------------------------------------------------------------
# Triton: pack 4 (O,I,K) weights into chlast-strided (O,I,1,K) tensors.
# -----------------------------------------------------------------------------


@triton.jit
def _pack12_bias_mask_split_chlast_kernel(
    # 4 (192, 96, 5) conv0
    s00, s01, s02, s03,
    # 4 (192, 192, 5) conv1
    s10, s11, s12, s13,
    # 4 (96, 192, 5) conv2
    s20, s21, s22, s23,
    # Weight destinations
    d00, d01, d02, d03,
    d10, d11, d12, d13,
    d20, d21, d22, d23,
    # Bias sources
    b00, b01, b02, b03,
    b10, b11, b12, b13,
    b20, b21, b22, b23,
    mask_src, x_src,
    # Bias and staging destinations
    db00, db01, db02, db03,
    db10, db11, db12, db13,
    db20, db21, db22, db23,
    mask_dst, x0_dst, x1_dst,
    BT,
    T: tl.constexpr,
    C: tl.constexpr,
    HALF: tl.constexpr,
    K: tl.constexpr,
    MAX_OK: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    pack_programs: tl.constexpr = 12 * MAX_OK

    if pid < pack_programs:
        which = pid // MAX_OK
        ok = pid - which * MAX_OK
        g = which // 4

        if g == 0:
            O_ = 192; I_ = 96
        elif g == 1:
            O_ = 192; I_ = 192
        else:
            O_ = 96; I_ = 192

        o = ok // K
        k = ok % K
        if o < O_:
            off_i = tl.arange(0, BLOCK_I)
            im = off_i < I_
            src_off = o * I_ * K + off_i * K + k
            dst_off = o * I_ * K + k * I_ + off_i

            if which == 0:
                v = tl.load(s00 + src_off, mask=im, other=0.0); tl.store(d00 + dst_off, v, mask=im)
            elif which == 1:
                v = tl.load(s01 + src_off, mask=im, other=0.0); tl.store(d01 + dst_off, v, mask=im)
            elif which == 2:
                v = tl.load(s02 + src_off, mask=im, other=0.0); tl.store(d02 + dst_off, v, mask=im)
            elif which == 3:
                v = tl.load(s03 + src_off, mask=im, other=0.0); tl.store(d03 + dst_off, v, mask=im)
            elif which == 4:
                v = tl.load(s10 + src_off, mask=im, other=0.0); tl.store(d10 + dst_off, v, mask=im)
            elif which == 5:
                v = tl.load(s11 + src_off, mask=im, other=0.0); tl.store(d11 + dst_off, v, mask=im)
            elif which == 6:
                v = tl.load(s12 + src_off, mask=im, other=0.0); tl.store(d12 + dst_off, v, mask=im)
            elif which == 7:
                v = tl.load(s13 + src_off, mask=im, other=0.0); tl.store(d13 + dst_off, v, mask=im)
            elif which == 8:
                v = tl.load(s20 + src_off, mask=im, other=0.0); tl.store(d20 + dst_off, v, mask=im)
            elif which == 9:
                v = tl.load(s21 + src_off, mask=im, other=0.0); tl.store(d21 + dst_off, v, mask=im)
            elif which == 10:
                v = tl.load(s22 + src_off, mask=im, other=0.0); tl.store(d22 + dst_off, v, mask=im)
            else:
                v = tl.load(s23 + src_off, mask=im, other=0.0); tl.store(d23 + dst_off, v, mask=im)
    else:
        spid = pid - pack_programs
        base = spid * BLOCK
        offs = base + tl.arange(0, BLOCK)

        BIAS_TOTAL: tl.constexpr = 4 * 192 + 4 * 192 + 4 * 96
        split_start = BIAS_TOTAL + BT
        split_total = BT * HALF

        if base >= split_start:
            local = offs - split_start
            sm = local < split_total
            hc = local % HALF
            bt = local // HALF
            t = bt % T
            b = bt // T
            x0_off = (b * C + hc) * T + t
            x1_off = (b * C + HALF + hc) * T + t
            x0v = tl.load(x_src + x0_off, mask=sm, other=0.0)
            x1v = tl.load(x_src + x1_off, mask=sm, other=0.0)
            tl.store(x0_dst + bt * HALF + hc, x0v, mask=sm)
            tl.store(x1_dst + bt * HALF + hc, x1v, mask=sm)
        elif base >= BIAS_TOTAL:
            ml = offs - BIAS_TOTAL
            mm = ml < BT
            mv = tl.load(mask_src + ml, mask=mm, other=0.0)
            tl.store(mask_dst + ml, mv, mask=mm)

            local = offs - split_start
            sm = (offs >= split_start) & (local < split_total)
            hc = local % HALF
            bt = local // HALF
            t = bt % T
            b = bt // T
            x0_off = (b * C + hc) * T + t
            x1_off = (b * C + HALF + hc) * T + t
            x0v = tl.load(x_src + x0_off, mask=sm, other=0.0)
            x1v = tl.load(x_src + x1_off, mask=sm, other=0.0)
            tl.store(x0_dst + bt * HALF + hc, x0v, mask=sm)
            tl.store(x1_dst + bt * HALF + hc, x1v, mask=sm)
        else:
            lo = offs
            m = lo < 192
            v = tl.load(b00 + lo, mask=m, other=0.0); tl.store(db00 + lo, v, mask=m)
            lo = offs - 192
            m = (lo >= 0) & (lo < 192)
            v = tl.load(b01 + lo, mask=m, other=0.0); tl.store(db01 + lo, v, mask=m)
            lo = offs - 384
            m = (lo >= 0) & (lo < 192)
            v = tl.load(b02 + lo, mask=m, other=0.0); tl.store(db02 + lo, v, mask=m)
            lo = offs - 576
            m = (lo >= 0) & (lo < 192)
            v = tl.load(b03 + lo, mask=m, other=0.0); tl.store(db03 + lo, v, mask=m)

            lo = offs - 768
            m = (lo >= 0) & (lo < 192)
            v = tl.load(b10 + lo, mask=m, other=0.0); tl.store(db10 + lo, v, mask=m)
            lo = offs - 960
            m = (lo >= 0) & (lo < 192)
            v = tl.load(b11 + lo, mask=m, other=0.0); tl.store(db11 + lo, v, mask=m)
            lo = offs - 1152
            m = (lo >= 0) & (lo < 192)
            v = tl.load(b12 + lo, mask=m, other=0.0); tl.store(db12 + lo, v, mask=m)
            lo = offs - 1344
            m = (lo >= 0) & (lo < 192)
            v = tl.load(b13 + lo, mask=m, other=0.0); tl.store(db13 + lo, v, mask=m)

            lo = offs - 1536
            m = (lo >= 0) & (lo < 96)
            v = tl.load(b20 + lo, mask=m, other=0.0); tl.store(db20 + lo, v, mask=m)
            lo = offs - 1632
            m = (lo >= 0) & (lo < 96)
            v = tl.load(b21 + lo, mask=m, other=0.0); tl.store(db21 + lo, v, mask=m)
            lo = offs - 1728
            m = (lo >= 0) & (lo < 96)
            v = tl.load(b22 + lo, mask=m, other=0.0); tl.store(db22 + lo, v, mask=m)
            lo = offs - 1824
            m = (lo >= 0) & (lo < 96)
            v = tl.load(b23 + lo, mask=m, other=0.0); tl.store(db23 + lo, v, mask=m)

            ml = offs - BIAS_TOTAL
            mm = (offs >= BIAS_TOTAL) & (ml < BT)
            mv = tl.load(mask_src + ml, mask=mm, other=0.0)
            tl.store(mask_dst + ml, mv, mask=mm)


def _pack12_weights_and_stage_chlast(w0_src, w1_src, w2_src, b0_src, b1_src, b2_src,
                                     x_mask, x, w0_dst, w1_dst, w2_dst,
                                     b0_dst, b1_dst, b2_dst, mask_dst, x0_dst, x1_dst):
    B, C, T = x.shape
    BT = B * T
    max_OK = 192 * 5
    block = 512
    stage_total = 4 * 192 + 4 * 192 + 4 * 96 + BT + BT * _HALF
    grid = (12 * max_OK + triton.cdiv(stage_total, block),)
    _pack12_bias_mask_split_chlast_kernel[grid](
        w0_src[0], w0_src[1], w0_src[2], w0_src[3],
        w1_src[0], w1_src[1], w1_src[2], w1_src[3],
        w2_src[0], w2_src[1], w2_src[2], w2_src[3],
        w0_dst[0], w0_dst[1], w0_dst[2], w0_dst[3],
        w1_dst[0], w1_dst[1], w1_dst[2], w1_dst[3],
        w2_dst[0], w2_dst[1], w2_dst[2], w2_dst[3],
        b0_src[0], b0_src[1], b0_src[2], b0_src[3],
        b1_src[0], b1_src[1], b1_src[2], b1_src[3],
        b2_src[0], b2_src[1], b2_src[2], b2_src[3],
        x_mask, x,
        b0_dst[0], b0_dst[1], b0_dst[2], b0_dst[3],
        b1_dst[0], b1_dst[1], b1_dst[2], b1_dst[3],
        b2_dst[0], b2_dst[1], b2_dst[2], b2_dst[3],
        mask_dst, x0_dst, x1_dst,
        BT, T=T, C=C, HALF=_HALF, K=5, MAX_OK=max_OK,
        BLOCK_I=256, BLOCK=block, num_warps=4,
    )


# -----------------------------------------------------------------------------
# Triton: pack NCHW weights (O,I,K) -> (O,I,1,K) plain layout + stage biases.
# -----------------------------------------------------------------------------


@triton.jit
def _pack12_bias_nchw_kernel(
    s00, s01, s02, s03,
    s10, s11, s12, s13,
    s20, s21, s22, s23,
    d00, d01, d02, d03,
    d10, d11, d12, d13,
    d20, d21, d22, d23,
    b00, b01, b02, b03,
    b10, b11, b12, b13,
    b20, b21, b22, b23,
    db00, db01, db02, db03,
    db10, db11, db12, db13,
    db20, db21, db22, db23,
    K: tl.constexpr,
    MAX_OIK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy 12 conv weights from (O,I,K) plain to (O,I,1,K) plain (same memory
    layout — straight elementwise copy) and stage 12 biases, all in one launch.

    Grid: (12 * ceil(MAX_OIK/BLOCK) + ceil(BIAS_TOTAL/BLOCK),)
    """
    pid = tl.program_id(0)
    blocks_per_w: tl.constexpr = (MAX_OIK + BLOCK - 1) // BLOCK
    w_programs: tl.constexpr = 12 * blocks_per_w

    if pid < w_programs:
        which = pid // blocks_per_w
        blk = pid - which * blocks_per_w
        g = which // 4
        if g == 0:
            N_ = 192 * 96 * K
        elif g == 1:
            N_ = 192 * 192 * K
        else:
            N_ = 96 * 192 * K
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_
        if which == 0:
            v = tl.load(s00 + offs, mask=m, other=0.0); tl.store(d00 + offs, v, mask=m)
        elif which == 1:
            v = tl.load(s01 + offs, mask=m, other=0.0); tl.store(d01 + offs, v, mask=m)
        elif which == 2:
            v = tl.load(s02 + offs, mask=m, other=0.0); tl.store(d02 + offs, v, mask=m)
        elif which == 3:
            v = tl.load(s03 + offs, mask=m, other=0.0); tl.store(d03 + offs, v, mask=m)
        elif which == 4:
            v = tl.load(s10 + offs, mask=m, other=0.0); tl.store(d10 + offs, v, mask=m)
        elif which == 5:
            v = tl.load(s11 + offs, mask=m, other=0.0); tl.store(d11 + offs, v, mask=m)
        elif which == 6:
            v = tl.load(s12 + offs, mask=m, other=0.0); tl.store(d12 + offs, v, mask=m)
        elif which == 7:
            v = tl.load(s13 + offs, mask=m, other=0.0); tl.store(d13 + offs, v, mask=m)
        elif which == 8:
            v = tl.load(s20 + offs, mask=m, other=0.0); tl.store(d20 + offs, v, mask=m)
        elif which == 9:
            v = tl.load(s21 + offs, mask=m, other=0.0); tl.store(d21 + offs, v, mask=m)
        elif which == 10:
            v = tl.load(s22 + offs, mask=m, other=0.0); tl.store(d22 + offs, v, mask=m)
        else:
            v = tl.load(s23 + offs, mask=m, other=0.0); tl.store(d23 + offs, v, mask=m)
    else:
        bpid = pid - w_programs
        offs = bpid * BLOCK + tl.arange(0, BLOCK)
        lo = offs
        m = lo < 192
        v = tl.load(b00 + lo, mask=m, other=0.0); tl.store(db00 + lo, v, mask=m)
        lo = offs - 192
        m = (lo >= 0) & (lo < 192)
        v = tl.load(b01 + lo, mask=m, other=0.0); tl.store(db01 + lo, v, mask=m)
        lo = offs - 384
        m = (lo >= 0) & (lo < 192)
        v = tl.load(b02 + lo, mask=m, other=0.0); tl.store(db02 + lo, v, mask=m)
        lo = offs - 576
        m = (lo >= 0) & (lo < 192)
        v = tl.load(b03 + lo, mask=m, other=0.0); tl.store(db03 + lo, v, mask=m)

        lo = offs - 768
        m = (lo >= 0) & (lo < 192)
        v = tl.load(b10 + lo, mask=m, other=0.0); tl.store(db10 + lo, v, mask=m)
        lo = offs - 960
        m = (lo >= 0) & (lo < 192)
        v = tl.load(b11 + lo, mask=m, other=0.0); tl.store(db11 + lo, v, mask=m)
        lo = offs - 1152
        m = (lo >= 0) & (lo < 192)
        v = tl.load(b12 + lo, mask=m, other=0.0); tl.store(db12 + lo, v, mask=m)
        lo = offs - 1344
        m = (lo >= 0) & (lo < 192)
        v = tl.load(b13 + lo, mask=m, other=0.0); tl.store(db13 + lo, v, mask=m)

        lo = offs - 1536
        m = (lo >= 0) & (lo < 96)
        v = tl.load(b20 + lo, mask=m, other=0.0); tl.store(db20 + lo, v, mask=m)
        lo = offs - 1632
        m = (lo >= 0) & (lo < 96)
        v = tl.load(b21 + lo, mask=m, other=0.0); tl.store(db21 + lo, v, mask=m)
        lo = offs - 1728
        m = (lo >= 0) & (lo < 96)
        v = tl.load(b22 + lo, mask=m, other=0.0); tl.store(db22 + lo, v, mask=m)
        lo = offs - 1824
        m = (lo >= 0) & (lo < 96)
        v = tl.load(b23 + lo, mask=m, other=0.0); tl.store(db23 + lo, v, mask=m)


def _pack12_weights_bias_nchw(w0_src, w1_src, w2_src, b0_src, b1_src, b2_src,
                              w0_dst, w1_dst, w2_dst, b0_dst, b1_dst, b2_dst):
    K = _K
    max_OIK = 192 * 192 * K
    block = 512
    blocks_per_w = (max_OIK + block - 1) // block
    bias_total = 4 * 192 + 4 * 192 + 4 * 96
    grid = (12 * blocks_per_w + triton.cdiv(bias_total, block),)
    _pack12_bias_nchw_kernel[grid](
        w0_src[0], w0_src[1], w0_src[2], w0_src[3],
        w1_src[0], w1_src[1], w1_src[2], w1_src[3],
        w2_src[0], w2_src[1], w2_src[2], w2_src[3],
        w0_dst[0], w0_dst[1], w0_dst[2], w0_dst[3],
        w1_dst[0], w1_dst[1], w1_dst[2], w1_dst[3],
        w2_dst[0], w2_dst[1], w2_dst[2], w2_dst[3],
        b0_src[0], b0_src[1], b0_src[2], b0_src[3],
        b1_src[0], b1_src[1], b1_src[2], b1_src[3],
        b2_src[0], b2_src[1], b2_src[2], b2_src[3],
        b0_dst[0], b0_dst[1], b0_dst[2], b0_dst[3],
        b1_dst[0], b1_dst[1], b1_dst[2], b1_dst[3],
        b2_dst[0], b2_dst[1], b2_dst[2], b2_dst[3],
        K=K, MAX_OIK=max_OIK, BLOCK=block, num_warps=4,
    )


# -----------------------------------------------------------------------------
# Shape-keyed CUDA graph cache (STRUCTURE only — weights re-staged per call).
# -----------------------------------------------------------------------------


_HALF = 96
_C = 192
_K = 5
_PADDING = (0, 2)

_graph_cache = {}  # key -> dict
_shared_w_bufs_chlast = None
_shared_b_bufs_chlast = None
_shared_pool = None
_l2_flush_buf = None

_shared_w_bufs_nchw = None
_shared_b_bufs_nchw = None


def _ensure_l2_flush_buf(device, dtype):
    global _l2_flush_buf
    if _l2_flush_buf is None:
        _l2_flush_buf = torch.empty(64 * 1024 * 1024, device=device, dtype=dtype)
    return _l2_flush_buf


def _ensure_shared_weight_buffers_chlast(device, dtype):
    """Allocate the channels-last weight and bias scratch buffers once."""
    global _shared_w_bufs_chlast, _shared_b_bufs_chlast, _shared_pool
    if _shared_w_bufs_chlast is not None:
        return
    if _shared_pool is None:
        _shared_pool = torch.cuda.graph_pool_handle()

    opts = {"device": device, "dtype": dtype}

    def make_w(O, I):
        return torch.empty_strided(
            (O, I, 1, _K), (I * _K, 1, I * _K, I), **opts)

    w0 = [make_w(192, 96) for _ in range(4)]
    w1 = [make_w(192, 192) for _ in range(4)]
    w2 = [make_w(96, 192) for _ in range(4)]
    _shared_w_bufs_chlast = (w0, w1, w2)

    b0 = [torch.empty(192, **opts) for _ in range(4)]
    b1 = [torch.empty(192, **opts) for _ in range(4)]
    b2 = [torch.empty(96, **opts) for _ in range(4)]
    _shared_b_bufs_chlast = (b0, b1, b2)


def _load_weights_and_stage_chlast(src_weights, src_biases, x_mask, x, mask_dst, x0_dst, x1_dst):
    w0_b, w1_b, w2_b = _shared_w_bufs_chlast
    b0_b, b1_b, b2_b = _shared_b_bufs_chlast
    _pack12_weights_and_stage_chlast(
        src_weights[0], src_weights[1], src_weights[2],
        src_biases[0], src_biases[1], src_biases[2],
        x_mask, x, w0_b, w1_b, w2_b, b0_b, b1_b, b2_b,
        mask_dst, x0_dst, x1_dst)


def _conv_chain_impl_chlast(x0_buf, x1_buf, x_mask, reverse, out_buf):
    """The chlast op body to be captured into a graph."""
    w0_b, w1_b, w2_b = _shared_w_bufs_chlast
    b0_b, b1_b, b2_b = _shared_b_bufs_chlast
    padding = _PADDING
    order = [3, 2, 1, 0] if reverse else [0, 1, 2, 3]
    sign = -1.0 if reverse else 1.0

    first_i = order[0]

    h0 = torch.cudnn_convolution_relu(x0_buf, w0_b[first_i], b0_b[first_i], (1, 1), padding, (1, 1), 1)
    h0 = torch.cudnn_convolution_relu(h0, w1_b[first_i], b1_b[first_i], (1, 1), padding, (1, 1), 1)
    h0 = F.conv2d(h0, w2_b[first_i], None, padding=padding)
    _launch_update_chlast_split(x0_buf, x1_buf, h0, b2_b[first_i], x_mask, sign)

    i1, i2, i3 = order[1], order[2], order[3]
    hh1 = torch.cudnn_convolution_relu(x0_buf, w0_b[i1], b0_b[i1], (1, 1), padding, (1, 1), 1)
    hh1 = torch.cudnn_convolution_relu(hh1, w1_b[i1], b1_b[i1], (1, 1), padding, (1, 1), 1)
    hh1 = F.conv2d(hh1, w2_b[i1], None, padding=padding)
    hh2 = torch.cudnn_convolution_relu(x0_buf, w0_b[i2], b0_b[i2], (1, 1), padding, (1, 1), 1)
    hh2 = torch.cudnn_convolution_relu(hh2, w1_b[i2], b1_b[i2], (1, 1), padding, (1, 1), 1)
    hh2 = F.conv2d(hh2, w2_b[i2], None, padding=padding)
    hh3 = torch.cudnn_convolution_relu(x0_buf, w0_b[i3], b0_b[i3], (1, 1), padding, (1, 1), 1)
    hh3 = torch.cudnn_convolution_relu(hh3, w1_b[i3], b1_b[i3], (1, 1), padding, (1, 1), 1)
    hh3 = F.conv2d(hh3, w2_b[i3], None, padding=padding)
    _launch_update_chlast_split3_out(
        x0_buf, x1_buf, hh1, hh2, hh3, b2_b[i1], b2_b[i2], b2_b[i3],
        x_mask, out_buf, sign)
    return out_buf


def _build_graph_chlast(B, T, reverse, device, dtype):
    cl = torch.channels_last
    HALF = _HALF
    BT = B * T

    x0_buf = torch.empty(B, HALF, 1, T, device=device, dtype=dtype).contiguous(memory_format=cl)
    x1_buf = torch.empty(B, HALF, 1, T, device=device, dtype=dtype).contiguous(memory_format=cl)
    out_buf = torch.empty(B, _C, 1, T, device=device, dtype=dtype).contiguous(memory_format=cl)
    mask_buf = torch.empty(B, 1, T, device=device, dtype=dtype)

    prev_bm = torch.backends.cudnn.benchmark
    if BT < 25000:
        torch.backends.cudnn.benchmark = True

    torch.cuda.synchronize()
    use_benchmark = torch.backends.cudnn.benchmark
    n_warmup = 32 if use_benchmark else 2
    flush_buf = _ensure_l2_flush_buf(device, dtype) if use_benchmark else None
    for _ in range(n_warmup):
        if flush_buf is not None:
            flush_buf.zero_()
        x0_buf.normal_(0, 1)
        x1_buf.normal_(0, 1)
        mask_buf.fill_(1.0)
        _ = _conv_chain_impl_chlast(x0_buf, x1_buf, mask_buf, reverse, out_buf)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=_shared_pool):
        out = _conv_chain_impl_chlast(x0_buf, x1_buf, mask_buf, reverse, out_buf)

    torch.backends.cudnn.benchmark = prev_bm
    return {"graph": g,
            "x0_buf": x0_buf, "x1_buf": x1_buf,
            "mask_buf": mask_buf, "out": out}


# -----------------------------------------------------------------------------
# NCHW graph capture (for B*T < 580 precision path).
# -----------------------------------------------------------------------------


def _ensure_shared_weight_buffers_nchw(device, dtype):
    """Allocate the NCHW weight and bias scratch buffers once."""
    global _shared_w_bufs_nchw, _shared_b_bufs_nchw, _shared_pool
    if _shared_w_bufs_nchw is not None:
        return
    if _shared_pool is None:
        _shared_pool = torch.cuda.graph_pool_handle()

    opts = {"device": device, "dtype": dtype}

    def make_w(O, I):
        return torch.empty((O, I, 1, _K), **opts)

    w0 = [make_w(192, 96) for _ in range(4)]
    w1 = [make_w(192, 192) for _ in range(4)]
    w2 = [make_w(96, 192) for _ in range(4)]
    _shared_w_bufs_nchw = (w0, w1, w2)

    b0 = [torch.empty(192, **opts) for _ in range(4)]
    b1 = [torch.empty(192, **opts) for _ in range(4)]
    b2 = [torch.empty(96, **opts) for _ in range(4)]
    _shared_b_bufs_nchw = (b0, b1, b2)


@triton.jit
def _update_nchw_3layer_kernel(
    x_ptr,
    h0_ptr, h1_ptr, h2_ptr,
    bias0_ptr, bias1_ptr, bias2_ptr,
    mask_ptr,
    sign,
    B,
    C: tl.constexpr, HALF: tl.constexpr, T: tl.constexpr, BLOCK_T: tl.constexpr,
):
    """Apply 3 residual updates at once for NCHW layout (layers 1,2,3 batched)."""
    bc = tl.program_id(0)
    tblk = tl.program_id(1)
    b = bc // C
    c = bc % C
    offs_t = tblk * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T
    mask_v = tl.load(mask_ptr + b * T + offs_t, mask=t_mask, other=0.0)
    x_off = (b * C + c) * T + offs_t
    x_v = tl.load(x_ptr + x_off, mask=t_mask, other=0.0)
    if c >= HALF:
        hc = c - HALF
        h_off = (b * HALF + hc) * T + offs_t
        h0_v = tl.load(h0_ptr + h_off, mask=t_mask, other=0.0)
        h1_v = tl.load(h1_ptr + h_off, mask=t_mask, other=0.0)
        h2_v = tl.load(h2_ptr + h_off, mask=t_mask, other=0.0)
        b0_v = tl.load(bias0_ptr + hc)
        b1_v = tl.load(bias1_ptr + hc)
        b2_v = tl.load(bias2_ptr + hc)
        resid = (h0_v + b0_v) + (h1_v + b1_v) + (h2_v + b2_v)
        x_v = x_v + sign * resid
    x_v = x_v * mask_v
    tl.store(x_ptr + x_off, x_v, mask=t_mask)


def _launch_update_nchw_3layer(x_4d, h0, h1, h2, bias0, bias1, bias2, x_mask, sign):
    B, C, _, T = x_4d.shape
    HALF = C // 2
    if T <= 128:
        BLOCK_T = 128
    elif T <= 256:
        BLOCK_T = 256
    elif T <= 512:
        BLOCK_T = 512
    else:
        BLOCK_T = 1024
    grid = (B * C, triton.cdiv(T, BLOCK_T))
    _update_nchw_3layer_kernel[grid](
        x_4d, h0, h1, h2, bias0, bias1, bias2, x_mask, float(sign),
        B, C=C, HALF=HALF, T=T, BLOCK_T=BLOCK_T,
        num_warps=4,
    )


def _conv_chain_impl_nchw(x_4d, x_mask, reverse):
    w0_b, w1_b, w2_b = _shared_w_bufs_nchw
    b0_b, b1_b, b2_b = _shared_b_bufs_nchw
    half = _HALF
    padding = _PADDING
    order = [3, 2, 1, 0] if reverse else [0, 1, 2, 3]
    sign = -1.0 if reverse else 1.0

    # Layer 0: must update x before layers 1-3
    first_i = order[0]
    x0_4d = x_4d.narrow(1, 0, half)
    h = torch.cudnn_convolution_relu(x0_4d, w0_b[first_i], b0_b[first_i], (1, 1), padding, (1, 1), 1)
    h = torch.cudnn_convolution_relu(h, w1_b[first_i], b1_b[first_i], (1, 1), padding, (1, 1), 1)
    h = F.conv2d(h, w2_b[first_i], None, padding=padding)
    _launch_update_nchw(x_4d, h, b2_b[first_i], x_mask, sign)

    # Layers 1,2,3: x0 is stable after layer 0 (mask*x0 = x0 for binary mask)
    i1, i2, i3 = order[1], order[2], order[3]
    x0_4d = x_4d.narrow(1, 0, half)  # re-narrow after update

    hh1 = torch.cudnn_convolution_relu(x0_4d, w0_b[i1], b0_b[i1], (1, 1), padding, (1, 1), 1)
    hh1 = torch.cudnn_convolution_relu(hh1, w1_b[i1], b1_b[i1], (1, 1), padding, (1, 1), 1)
    hh1 = F.conv2d(hh1, w2_b[i1], None, padding=padding)

    hh2 = torch.cudnn_convolution_relu(x0_4d, w0_b[i2], b0_b[i2], (1, 1), padding, (1, 1), 1)
    hh2 = torch.cudnn_convolution_relu(hh2, w1_b[i2], b1_b[i2], (1, 1), padding, (1, 1), 1)
    hh2 = F.conv2d(hh2, w2_b[i2], None, padding=padding)

    hh3 = torch.cudnn_convolution_relu(x0_4d, w0_b[i3], b0_b[i3], (1, 1), padding, (1, 1), 1)
    hh3 = torch.cudnn_convolution_relu(hh3, w1_b[i3], b1_b[i3], (1, 1), padding, (1, 1), 1)
    hh3 = F.conv2d(hh3, w2_b[i3], None, padding=padding)

    _launch_update_nchw_3layer(x_4d, hh1, hh2, hh3, b2_b[i1], b2_b[i2], b2_b[i3], x_mask, sign)
    return x_4d


def _build_graph_nchw(B, T, reverse, device, dtype):
    x_buf = torch.empty(B, _C, 1, T, device=device, dtype=dtype)
    mask_buf = torch.empty(B, 1, T, device=device, dtype=dtype)

    prev_bm = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = True

    torch.cuda.synchronize()
    flush_buf = _ensure_l2_flush_buf(device, dtype)
    for _ in range(16):
        flush_buf.zero_()
        x_buf.normal_(0, 1)
        mask_buf.fill_(1.0)
        _ = _conv_chain_impl_nchw(x_buf, mask_buf, reverse)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=_shared_pool):
        out = _conv_chain_impl_nchw(x_buf, mask_buf, reverse)

    torch.backends.cudnn.benchmark = prev_bm
    return {"graph": g, "x_buf": x_buf, "mask_buf": mask_buf, "out": out}


@triton.jit
def _stage_nchw_x_mask_kernel(
    x_src,
    mask_src,
    x_dst,
    mask_dst,
    X_TOTAL,
    M_TOTAL,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x_m = offs < X_TOTAL
    x_off = tl.where(x_m, offs, 0)
    xv = tl.load(x_src + x_off, mask=x_m, other=0.0)
    tl.store(x_dst + x_off, xv, mask=x_m)

    m_off_raw = offs - X_TOTAL
    m_m = (offs >= X_TOTAL) & (m_off_raw < M_TOTAL)
    m_off = tl.where(m_m, m_off_raw, 0)
    mv = tl.load(mask_src + m_off, mask=m_m, other=0.0)
    tl.store(mask_dst + m_off, mv, mask=m_m)


def _launch_stage_nchw_x_mask(x, x_mask, x_buf, mask_buf):
    B, C, T = x.shape
    x_total = B * C * T
    m_total = B * T
    block = 256
    grid = (triton.cdiv(x_total + m_total, block),)
    _stage_nchw_x_mask_kernel[grid](
        x, x_mask, x_buf, mask_buf,
        x_total, m_total, BLOCK=block, num_warps=4,
    )


def run(
    x, x_mask, reverse,
    transform_0_conv0_weight, transform_0_conv0_bias,
    transform_0_conv1_weight, transform_0_conv1_bias,
    transform_0_conv2_weight, transform_0_conv2_bias,
    transform_1_conv0_weight, transform_1_conv0_bias,
    transform_1_conv1_weight, transform_1_conv1_bias,
    transform_1_conv2_weight, transform_1_conv2_bias,
    transform_2_conv0_weight, transform_2_conv0_bias,
    transform_2_conv1_weight, transform_2_conv1_bias,
    transform_2_conv2_weight, transform_2_conv2_bias,
    transform_3_conv0_weight, transform_3_conv0_bias,
    transform_3_conv1_weight, transform_3_conv1_bias,
    transform_3_conv2_weight, transform_3_conv2_bias,
):
    B, C, T = x.shape
    use_chlast = (B * T) >= 580
    device = x.device
    dtype = x.dtype

    if use_chlast:
        return _run_chlast_graph(
            x, x_mask, reverse, device, dtype, B, T,
            (transform_0_conv0_weight, transform_1_conv0_weight,
             transform_2_conv0_weight, transform_3_conv0_weight),
            (transform_0_conv1_weight, transform_1_conv1_weight,
             transform_2_conv1_weight, transform_3_conv1_weight),
            (transform_0_conv2_weight, transform_1_conv2_weight,
             transform_2_conv2_weight, transform_3_conv2_weight),
            (transform_0_conv0_bias, transform_1_conv0_bias,
             transform_2_conv0_bias, transform_3_conv0_bias),
            (transform_0_conv1_bias, transform_1_conv1_bias,
             transform_2_conv1_bias, transform_3_conv1_bias),
            (transform_0_conv2_bias, transform_1_conv2_bias,
             transform_2_conv2_bias, transform_3_conv2_bias),
        )

    return _run_nchw_graph(
        x, x_mask, reverse, device, dtype, B, T,
        (transform_0_conv0_weight, transform_1_conv0_weight,
         transform_2_conv0_weight, transform_3_conv0_weight),
        (transform_0_conv1_weight, transform_1_conv1_weight,
         transform_2_conv1_weight, transform_3_conv1_weight),
        (transform_0_conv2_weight, transform_1_conv2_weight,
         transform_2_conv2_weight, transform_3_conv2_weight),
        (transform_0_conv0_bias, transform_1_conv0_bias,
         transform_2_conv0_bias, transform_3_conv0_bias),
        (transform_0_conv1_bias, transform_1_conv1_bias,
         transform_2_conv1_bias, transform_3_conv1_bias),
        (transform_0_conv2_bias, transform_1_conv2_bias,
         transform_2_conv2_bias, transform_3_conv2_bias),
    )


def _run_chlast_graph(x, x_mask, reverse, device, dtype, B, T,
                      w0_src, w1_src, w2_src, b0_src, b1_src, b2_src):
    _ensure_shared_weight_buffers_chlast(device, dtype)

    key = (B, T, reverse, dtype)
    if key not in _graph_cache:
        _graph_cache[key] = _build_graph_chlast(B, T, reverse, device, dtype)
    e = _graph_cache[key]

    # Stage the weights, biases, mask, and input into the graph's scratch
    # buffers.
    _load_weights_and_stage_chlast(
        (list(w0_src), list(w1_src), list(w2_src)),
        (list(b0_src), list(b1_src), list(b2_src)),
        x_mask, x, e["mask_buf"], e["x0_buf"], e["x1_buf"])

    e["graph"].replay()
    return e["out"].squeeze(2)


def _run_nchw_graph(x, x_mask, reverse, device, dtype, B, T,
                     w0_src, w1_src, w2_src, b0_src, b1_src, b2_src):
    _ensure_shared_weight_buffers_nchw(device, dtype)

    # Stage the weights and biases into the graph's scratch buffers.
    w0_b, w1_b, w2_b = _shared_w_bufs_nchw
    b0_b, b1_b, b2_b = _shared_b_bufs_nchw
    _pack12_weights_bias_nchw(
        list(w0_src), list(w1_src), list(w2_src),
        list(b0_src), list(b1_src), list(b2_src),
        w0_b, w1_b, w2_b, b0_b, b1_b, b2_b)

    key = ("nchw", B, T, reverse, dtype)
    if key not in _graph_cache:
        _graph_cache[key] = _build_graph_nchw(B, T, reverse, device, dtype)
    e = _graph_cache[key]
    _launch_stage_nchw_x_mask(x, x_mask, e["x_buf"], e["mask_buf"])
    e["graph"].replay()
    return e["out"].squeeze(2)
