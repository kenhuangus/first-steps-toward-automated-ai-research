# Copyright 2026 Recursive
# SPDX-License-Identifier: Apache-2.0

"""Joint transformer block with fused residual path: asymmetric two-stream Triton kernels for image and context modulation, exp2 + rcp.approx PTX softmax, CUDA-Graph capture with per-call input refresh via torch._foreach_copy_."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

import torch._dynamo.config
import torch._inductor.config
torch._dynamo.config.cache_size_limit = 256
torch._dynamo.config.accumulated_recompile_limit = 512
try:
    torch._dynamo.config.accumulated_cache_size_limit = 256
except AttributeError:
    pass

_INFER = torch.inference_mode()
_INFER.__enter__()


@triton.jit
def modulate_kernel(
    NORM_ptr, SHIFT_ptr, SCALE_ptr, OUT_ptr,
    S, D: tl.constexpr,
    stride_shift_b, stride_scale_b,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // S
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    base = pid * D
    n = tl.load(NORM_ptr + base + col, mask=mask, other=0.0)
    sh = tl.load(SHIFT_ptr + b * stride_shift_b + col, mask=mask, other=0.0)
    sc = tl.load(SCALE_ptr + b * stride_scale_b + col, mask=mask, other=0.0)
    sc_plus_1 = tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, 0f3F800000;", "=r,r", [sc],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    prod = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [n, sc_plus_1],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    out = tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [prod, sh],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(OUT_ptr + base + col, out, mask=mask)


def modulate(norm, shift, scale):
    B, S, D = norm.shape
    out = norm
    BLOCK_D = triton.next_power_of_2(D)
    modulate_kernel[(B*S,)](
        norm, shift, scale, out,
        S, D,
        shift.stride(0), scale.stride(0),
        BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=1,
    )
    return out


@triton.jit
def modulate_pair_kernel(
    NI_ptr, SHI_ptr, SCI_ptr,
    NC_ptr, SHC_ptr, SCC_ptr,
    S_img, S_ctx, ROWS_IMG,
    DI: tl.constexpr, DC: tl.constexpr,
    stride_shi_b, stride_sci_b,
    stride_shc_b, stride_scc_b,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    if pid < ROWS_IMG:
        b = pid // S_img
        base = pid * DI
        mask = col < DI
        n = tl.load(NI_ptr + base + col, mask=mask, other=0.0)
        sh = tl.load(SHI_ptr + b * stride_shi_b + col, mask=mask, other=0.0)
        sc = tl.load(SCI_ptr + b * stride_sci_b + col, mask=mask, other=0.0)
        sc1 = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, 0f3F800000;", "=r,r", [sc],
            dtype=tl.float32, is_pure=True, pack=1)
        prod = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=r,r,r", [n, sc1],
            dtype=tl.float32, is_pure=True, pack=1)
        out = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=r,r,r", [prod, sh],
            dtype=tl.float32, is_pure=True, pack=1)
        tl.store(NI_ptr + base + col, out, mask=mask)
    else:
        cpid = pid - ROWS_IMG
        b = cpid // S_ctx
        base = cpid * DC
        mask = col < DC
        n = tl.load(NC_ptr + base + col, mask=mask, other=0.0)
        sh = tl.load(SHC_ptr + b * stride_shc_b + col, mask=mask, other=0.0)
        sc = tl.load(SCC_ptr + b * stride_scc_b + col, mask=mask, other=0.0)
        sc1 = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, 0f3F800000;", "=r,r", [sc],
            dtype=tl.float32, is_pure=True, pack=1)
        prod = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=r,r,r", [n, sc1],
            dtype=tl.float32, is_pure=True, pack=1)
        out = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=r,r,r", [prod, sh],
            dtype=tl.float32, is_pure=True, pack=1)
        tl.store(NC_ptr + base + col, out, mask=mask)


def modulate_pair(norm_i, shift_i, scale_i, norm_c, shift_c, scale_c):
    Bi, S_img, DI = norm_i.shape
    Bc, S_ctx, DC = norm_c.shape
    rows_img = Bi * S_img
    rows_ctx = Bc * S_ctx
    BLOCK_D = triton.next_power_of_2(max(DI, DC))
    modulate_pair_kernel[(rows_img + rows_ctx,)](
        norm_i, shift_i, scale_i,
        norm_c, shift_c, scale_c,
        S_img, S_ctx, rows_img,
        DI, DC,
        shift_i.stride(0), scale_i.stride(0),
        shift_c.stride(0), scale_c.stride(0),
        BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=1,
    )
    return norm_i, norm_c


@triton.jit
def gated_add_kernel(
    RES_ptr, GATE_ptr, UPD_ptr, OUT_ptr,
    S, D: tl.constexpr,
    stride_gate_b,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // S
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    base = pid * D
    r = tl.load(RES_ptr + base + col, mask=mask, other=0.0)
    g = tl.load(GATE_ptr + b * stride_gate_b + col, mask=mask, other=0.0)
    u = tl.load(UPD_ptr + base + col, mask=mask, other=0.0)
    prod = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [g, u],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    out = tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [r, prod],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(OUT_ptr + base + col, out, mask=mask)


def gated_add(residual, gate, update):
    B, S, D = residual.shape
    out = update
    BLOCK_D = triton.next_power_of_2(D)
    gated_add_kernel[(B*S,)](
        residual, gate, update, out,
        S, D,
        gate.stride(0),
        BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=1,
    )
    return out


@triton.jit
def gated_add_pair_kernel(
    RI_ptr, GI_ptr, UI_ptr,
    RC_ptr, GC_ptr, UC_ptr,
    S_img, S_ctx, ROWS_IMG,
    DI: tl.constexpr, DC: tl.constexpr,
    stride_gi_b, stride_gc_b,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    if pid < ROWS_IMG:
        b = pid // S_img
        base = pid * DI
        mask = col < DI
        r = tl.load(RI_ptr + base + col, mask=mask, other=0.0)
        g = tl.load(GI_ptr + b * stride_gi_b + col, mask=mask, other=0.0)
        u = tl.load(UI_ptr + base + col, mask=mask, other=0.0)
        prod = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=r,r,r", [g, u],
            dtype=tl.float32, is_pure=True, pack=1)
        out = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=r,r,r", [r, prod],
            dtype=tl.float32, is_pure=True, pack=1)
        tl.store(UI_ptr + base + col, out, mask=mask)
    else:
        cpid = pid - ROWS_IMG
        b = cpid // S_ctx
        base = cpid * DC
        mask = col < DC
        r = tl.load(RC_ptr + base + col, mask=mask, other=0.0)
        g = tl.load(GC_ptr + b * stride_gc_b + col, mask=mask, other=0.0)
        u = tl.load(UC_ptr + base + col, mask=mask, other=0.0)
        prod = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=r,r,r", [g, u],
            dtype=tl.float32, is_pure=True, pack=1)
        out = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=r,r,r", [r, prod],
            dtype=tl.float32, is_pure=True, pack=1)
        tl.store(UC_ptr + base + col, out, mask=mask)


def gated_add_pair(res_i, gate_i, upd_i, res_c, gate_c, upd_c):
    Bi, S_img, DI = res_i.shape
    Bc, S_ctx, DC = res_c.shape
    rows_img = Bi * S_img
    rows_ctx = Bc * S_ctx
    BLOCK_D = triton.next_power_of_2(max(DI, DC))
    gated_add_pair_kernel[(rows_img + rows_ctx,)](
        res_i, gate_i, upd_i,
        res_c, gate_c, upd_c,
        S_img, S_ctx, rows_img,
        DI, DC,
        gate_i.stride(0), gate_c.stride(0),
        BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=1,
    )
    return upd_i, upd_c


@triton.jit
def joint_qkv_cat_kernel(
    QKVI_ptr, QKVC_ptr,
    Q_ptr, K_ptr, V_ptr,
    S_img, S_ctx, total_seq,
    D: tl.constexpr, D3: tl.constexpr,
    H: tl.constexpr, HD: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // total_seq
    s = pid % total_seq
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    h = col // HD
    d = col - h * HD
    out_off = ((b * H + h) * total_seq + s) * HD + d
    is_img = s < S_img
    if is_img:
        src_base = (b * S_img + s) * D3
        q = tl.load(QKVI_ptr + src_base + col, mask=mask, other=0.0)
        k = tl.load(QKVI_ptr + src_base + D + col, mask=mask, other=0.0)
        v = tl.load(QKVI_ptr + src_base + 2 * D + col, mask=mask, other=0.0)
    else:
        src_base = (b * S_ctx + (s - S_img)) * D3
        q = tl.load(QKVC_ptr + src_base + col, mask=mask, other=0.0)
        k = tl.load(QKVC_ptr + src_base + D + col, mask=mask, other=0.0)
        v = tl.load(QKVC_ptr + src_base + 2 * D + col, mask=mask, other=0.0)
    tl.store(Q_ptr + out_off, q, mask=mask)
    tl.store(K_ptr + out_off, k, mask=mask)
    tl.store(V_ptr + out_off, v, mask=mask)


def joint_qkv_cat(qkv_i, qkv_c, batch_size, S_img, S_ctx, total_seq, D):
    device = qkv_i.device
    dtype = qkv_i.dtype
    q = torch.empty(batch_size, NUM_HEADS, total_seq, HEAD_DIM, dtype=dtype, device=device)
    k = torch.empty(batch_size, NUM_HEADS, total_seq, HEAD_DIM, dtype=dtype, device=device)
    v = torch.empty(batch_size, NUM_HEADS, total_seq, HEAD_DIM, dtype=dtype, device=device)
    BLOCK_D = triton.next_power_of_2(D)
    joint_qkv_cat_kernel[(batch_size * total_seq,)](
        qkv_i, qkv_c, q, k, v,
        S_img, S_ctx, total_seq,
        D, 3 * D,
        NUM_HEADS, HEAD_DIM,
        BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=1,
    )
    return q, k, v


@triton.jit
def attn_transpose_split_kernel(
    A_ptr, AI_ptr, AC_ptr,
    S_img, S_ctx, total_seq,
    D: tl.constexpr, H: tl.constexpr, HD: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // total_seq
    s = pid % total_seq
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    h = col // HD
    d = col - h * HD
    src = ((b * H + h) * total_seq + s) * HD + d
    vals = tl.load(A_ptr + src, mask=mask, other=0.0)
    if s < S_img:
        dst = (b * S_img + s) * D + col
        tl.store(AI_ptr + dst, vals, mask=mask)
    else:
        cs = s - S_img
        dst = (b * S_ctx + cs) * D + col
        tl.store(AC_ptr + dst, vals, mask=mask)


def attn_transpose_split(out_a, batch_size, S_img, S_ctx, total_seq, D):
    device = out_a.device
    dtype = out_a.dtype
    attn_i = torch.empty((batch_size, S_img, D), dtype=dtype, device=device)
    attn_c = torch.empty((batch_size, S_ctx, D), dtype=dtype, device=device)
    BLOCK_D = triton.next_power_of_2(D)
    attn_transpose_split_kernel[(batch_size * total_seq,)](
        out_a, attn_i, attn_c,
        S_img, S_ctx, total_seq,
        D, NUM_HEADS, HEAD_DIM,
        BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=1,
    )
    return attn_i, attn_c


@triton.jit
def softmax_scaled_inplace_fast_kernel(
    X_ptr,
    M, N: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_N)
    mask = col < N
    base = row * N
    x = tl.load(X_ptr + base + col, mask=mask, other=-float('inf'))
    x = x * scale
    x_max = tl.max(x, axis=0)
    x = x - x_max
    e_x = tl.exp2(x * 1.4426950408889634)
    e_x = tl.where(mask, e_x, 0.0)
    sum_e = tl.sum(e_x, axis=0)
    inv_sum = tl.inline_asm_elementwise(
        "rcp.approx.f32 $0, $1;", "=r,r", [sum_e],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    out = e_x * inv_sum
    tl.store(X_ptr + base + col, out, mask=mask)


def softmax_scaled_inplace(x, scale):
    *prefix, N = x.shape
    M = 1
    for p in prefix:
        M *= p
    BLOCK_N = triton.next_power_of_2(N)
    nw = 1 if N <= 512 else (2 if N <= 640 else (4 if N <= 1024 else 8))
    softmax_scaled_inplace_fast_kernel[(M,)](
        x, M, N, scale=scale,
        BLOCK_N=BLOCK_N,
        num_warps=nw, num_stages=1,
    )
    return x


@triton.jit
def gelu_tanh_inplace_kernel(
    X_ptr, total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    x = tl.load(X_ptr + off, mask=mask, other=0.0)
    x3 = x * x * x
    inner = 0.7978845608028654 * (x + 0.044715 * x3)
    t = 2.0 / (1.0 + tl.exp(-2.0 * inner)) - 1.0
    out = 0.5 * x * (1.0 + t)
    tl.store(X_ptr + off, out, mask=mask)


def gelu_tanh_inplace(x):
    total = x.numel()
    BLOCK = 1024
    grid = (triton.cdiv(total, BLOCK),)
    gelu_tanh_inplace_kernel[grid](
        x, total, BLOCK=BLOCK,
        num_warps=4, num_stages=1,
    )
    return x


DIM = 1536
CONTEXT_DIM = 1152
NUM_HEADS = 24
HEAD_DIM = 64
SCALE_V = HEAD_DIM ** -0.5

CUDAGRAPH_M_MAX = 15000

_MOD_IMG = 6 * DIM
_MOD_CTX = 6 * CONTEXT_DIM
_MOD_ALL = _MOD_IMG + _MOD_CTX

_WEIGHT_SPEC = [
    ("norm1_all_weight", (_MOD_ALL, DIM)),
    ("norm1_all_bias", (_MOD_ALL,)),
    ("qkv_img_w", (3 * DIM, DIM)),
    ("qkv_img_b", (3 * DIM,)),
    ("qkv_ctx_w", (3 * DIM, CONTEXT_DIM)),
    ("qkv_ctx_b", (3 * DIM,)),
    ("to_out_weight", (DIM, DIM)),
    ("to_out_bias", (DIM,)),
    ("to_add_out_weight", (CONTEXT_DIM, DIM)),
    ("to_add_out_bias", (CONTEXT_DIM,)),
    ("ff_linear1_weight", (6144, DIM)),
    ("ff_linear1_bias", (6144,)),
    ("ff_linear2_weight", (DIM, 6144)),
    ("ff_linear2_bias", (DIM,)),
    ("ff_context_linear1_weight", (6144, CONTEXT_DIM)),
    ("ff_context_linear1_bias", (6144,)),
    ("ff_context_linear2_weight", (CONTEXT_DIM, 6144)),
    ("ff_context_linear2_bias", (CONTEXT_DIM,)),
]


_shared_pool = None
_shared_weight_bufs = None
_shared_bufs_dict = None
_graph_cache = {}

# Pre-build copy destination/source slice lists for batched weight refresh
_copy_dsts = None


def _impl_core_cg(
    hidden_states, encoder_hidden_states, temb,
    norm1_all_w, norm1_all_b,
    qkv_img_w, qkv_img_b,
    qkv_ctx_w, qkv_ctx_b,
    to_out_weight, to_out_bias,
    to_add_out_weight, to_add_out_bias,
    ff_linear1_weight, ff_linear1_bias,
    ff_linear2_weight, ff_linear2_bias,
    ff_context_linear1_weight, ff_context_linear1_bias,
    ff_context_linear2_weight, ff_context_linear2_bias,
):
    batch_size = hidden_states.shape[0]
    image_seq_len = hidden_states.shape[1]
    context_seq_len = encoder_hidden_states.shape[1]

    temb_silu = F.silu(temb)
    mod_all = F.linear(temb_silu, norm1_all_w, norm1_all_b)
    mod_params = mod_all[..., :_MOD_IMG]
    mod_params_c = mod_all[..., _MOD_IMG:]
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod_params.chunk(6, dim=-1)
    c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = mod_params_c.chunk(6, dim=-1)

    norm_h = F.layer_norm(hidden_states, (DIM,), eps=1e-6)
    norm_e = F.layer_norm(encoder_hidden_states, (CONTEXT_DIM,), eps=1e-6)
    norm_h, norm_e = modulate_pair(norm_h, shift_msa, scale_msa, norm_e, c_shift_msa, c_scale_msa)

    qkv_i = F.linear(norm_h, qkv_img_w, qkv_img_b)
    qkv_c = F.linear(norm_e, qkv_ctx_w, qkv_ctx_b)

    total_seq = image_seq_len + context_seq_len
    q, k, v = joint_qkv_cat(qkv_i, qkv_c, batch_size, image_seq_len, context_seq_len, total_seq, DIM)

    # Use bmm for attention instead of matmul -- may dispatch to different GEMM
    BH = batch_size * NUM_HEADS
    q_bm = q.reshape(BH, total_seq, HEAD_DIM)
    k_bm = k.reshape(BH, total_seq, HEAD_DIM)
    v_bm = v.reshape(BH, total_seq, HEAD_DIM)
    attn_w = torch.bmm(q_bm, k_bm.transpose(-2, -1))
    softmax_scaled_inplace(attn_w, SCALE_V)
    out_a = torch.bmm(attn_w, v_bm)
    out_a = out_a.view(batch_size, NUM_HEADS, total_seq, HEAD_DIM)
    attn_i_seq, attn_c_seq = attn_transpose_split(out_a, batch_size, image_seq_len, context_seq_len, total_seq, DIM)
    attn_i = F.linear(attn_i_seq, to_out_weight, to_out_bias)
    attn_c = F.linear(attn_c_seq, to_add_out_weight, to_add_out_bias)

    hs, es = gated_add_pair(hidden_states, gate_msa, attn_i, encoder_hidden_states, c_gate_msa, attn_c)

    norm_h2 = F.layer_norm(hs, (DIM,), eps=1e-6)
    norm_e2 = F.layer_norm(es, (CONTEXT_DIM,), eps=1e-6)
    norm_h2, norm_e2 = modulate_pair(norm_h2, shift_mlp, scale_mlp, norm_e2, c_shift_mlp, c_scale_mlp)

    f1 = F.linear(norm_h2, ff_linear1_weight, ff_linear1_bias)
    gelu_tanh_inplace(f1)
    fo = F.linear(f1, ff_linear2_weight, ff_linear2_bias)

    cf1 = F.linear(norm_e2, ff_context_linear1_weight, ff_context_linear1_bias)
    gelu_tanh_inplace(cf1)
    cfo = F.linear(cf1, ff_context_linear2_weight, ff_context_linear2_bias)

    hsf, esf = gated_add_pair(hs, gate_mlp, fo, es, c_gate_mlp, cfo)

    return esf, hsf


def _impl_eager(
    hidden_states, encoder_hidden_states, temb,
    norm1_weight, norm1_bias, norm1_context_weight, norm1_context_bias,
    to_q_weight, to_q_bias, to_k_weight, to_k_bias, to_v_weight, to_v_bias,
    add_q_proj_weight, add_q_proj_bias,
    add_k_proj_weight, add_k_proj_bias,
    add_v_proj_weight, add_v_proj_bias,
    to_out_weight, to_out_bias,
    to_add_out_weight, to_add_out_bias,
    ff_linear1_weight, ff_linear1_bias,
    ff_linear2_weight, ff_linear2_bias,
    ff_context_linear1_weight, ff_context_linear1_bias,
    ff_context_linear2_weight, ff_context_linear2_bias,
):
    batch_size = hidden_states.shape[0]
    image_seq_len = hidden_states.shape[1]
    context_seq_len = encoder_hidden_states.shape[1]

    temb_silu = F.silu(temb)
    mod_params = F.linear(temb_silu, norm1_weight, norm1_bias)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod_params.chunk(6, dim=-1)
    mod_params_c = F.linear(temb_silu, norm1_context_weight, norm1_context_bias)
    c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = mod_params_c.chunk(6, dim=-1)

    norm_h = F.layer_norm(hidden_states, (DIM,), eps=1e-6)
    norm_e = F.layer_norm(encoder_hidden_states, (CONTEXT_DIM,), eps=1e-6)
    norm_h = modulate(norm_h, shift_msa, scale_msa)
    norm_e = modulate(norm_e, c_shift_msa, c_scale_msa)

    q = F.linear(norm_h, to_q_weight, to_q_bias)
    k = F.linear(norm_h, to_k_weight, to_k_bias)
    v = F.linear(norm_h, to_v_weight, to_v_bias)
    cq = F.linear(norm_e, add_q_proj_weight, add_q_proj_bias)
    ck = F.linear(norm_e, add_k_proj_weight, add_k_proj_bias)
    cv = F.linear(norm_e, add_v_proj_weight, add_v_proj_bias)

    total_seq = image_seq_len + context_seq_len
    q = torch.cat([q, cq], dim=1).view(batch_size, total_seq, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    k = torch.cat([k, ck], dim=1).view(batch_size, total_seq, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    v = torch.cat([v, cv], dim=1).view(batch_size, total_seq, NUM_HEADS, HEAD_DIM).transpose(1, 2)

    attn_w = torch.matmul(q, k.transpose(-2, -1))
    softmax_scaled_inplace(attn_w, SCALE_V)
    out_a = torch.matmul(attn_w, v)
    attn_i_seq, attn_c_seq = attn_transpose_split(out_a, batch_size, image_seq_len, context_seq_len, total_seq, DIM)
    attn_i = F.linear(attn_i_seq, to_out_weight, to_out_bias)
    attn_c = F.linear(attn_c_seq, to_add_out_weight, to_add_out_bias)

    hs = gated_add(hidden_states, gate_msa, attn_i)
    es = gated_add(encoder_hidden_states, c_gate_msa, attn_c)

    norm_h2 = F.layer_norm(hs, (DIM,), eps=1e-6)
    norm_e2 = F.layer_norm(es, (CONTEXT_DIM,), eps=1e-6)
    norm_h2 = modulate(norm_h2, shift_mlp, scale_mlp)
    norm_e2 = modulate(norm_e2, c_shift_mlp, c_scale_mlp)

    f1 = F.linear(norm_h2, ff_linear1_weight, ff_linear1_bias)
    gelu_tanh_inplace(f1)
    fo = F.linear(f1, ff_linear2_weight, ff_linear2_bias)

    cf1 = F.linear(norm_e2, ff_context_linear1_weight, ff_context_linear1_bias)
    gelu_tanh_inplace(cf1)
    cfo = F.linear(cf1, ff_context_linear2_weight, ff_context_linear2_bias)

    hsf = gated_add(hs, gate_mlp, fo)
    esf = gated_add(es, c_gate_mlp, cfo)

    return esf, hsf


def _init_bufs(dtype, device):
    global _shared_pool, _shared_weight_bufs, _shared_bufs_dict, _copy_dsts
    _shared_pool = torch.cuda.graph_pool_handle()
    bufs_dict = {}
    for name, shape in _WEIGHT_SPEC:
        bufs_dict[name] = torch.empty(shape, dtype=dtype, device=device)
    _shared_weight_bufs = [bufs_dict[name] for name, _ in _WEIGHT_SPEC]
    _shared_bufs_dict = bufs_dict

    # Build destination slice list for batched weight copy
    b = bufs_dict
    _copy_dsts = [
        # norm1 stacking: img weight, ctx weight, img bias, ctx bias
        b["norm1_all_weight"][:_MOD_IMG],
        b["norm1_all_weight"][_MOD_IMG:],
        b["norm1_all_bias"][:_MOD_IMG],
        b["norm1_all_bias"][_MOD_IMG:],
        # QKV img stacking: q_w, k_w, v_w, q_b, k_b, v_b
        b["qkv_img_w"][:DIM],
        b["qkv_img_w"][DIM:2*DIM],
        b["qkv_img_w"][2*DIM:],
        b["qkv_img_b"][:DIM],
        b["qkv_img_b"][DIM:2*DIM],
        b["qkv_img_b"][2*DIM:],
        # QKV ctx stacking
        b["qkv_ctx_w"][:DIM],
        b["qkv_ctx_w"][DIM:2*DIM],
        b["qkv_ctx_w"][2*DIM:],
        b["qkv_ctx_b"][:DIM],
        b["qkv_ctx_b"][DIM:2*DIM],
        b["qkv_ctx_b"][2*DIM:],
        # Direct copies
        b["to_out_weight"], b["to_out_bias"],
        b["to_add_out_weight"], b["to_add_out_bias"],
        b["ff_linear1_weight"], b["ff_linear1_bias"],
        b["ff_linear2_weight"], b["ff_linear2_bias"],
        b["ff_context_linear1_weight"], b["ff_context_linear1_bias"],
        b["ff_context_linear2_weight"], b["ff_context_linear2_bias"],
    ]


def _build_graph(batch_size, image_seq_len, context_seq_len, dtype, device):
    global _shared_pool, _shared_weight_bufs, _shared_bufs_dict
    if _shared_weight_bufs is None:
        _init_bufs(dtype, device)

    bufs = _shared_bufs_dict

    hs_buf = torch.empty(batch_size, image_seq_len, DIM, dtype=dtype, device=device)
    es_buf = torch.empty(batch_size, context_seq_len, CONTEXT_DIM, dtype=dtype, device=device)
    temb_buf = torch.empty(batch_size, DIM, dtype=dtype, device=device)

    args = (
        hs_buf, es_buf, temb_buf,
        bufs["norm1_all_weight"], bufs["norm1_all_bias"],
        bufs["qkv_img_w"], bufs["qkv_img_b"],
        bufs["qkv_ctx_w"], bufs["qkv_ctx_b"],
        bufs["to_out_weight"], bufs["to_out_bias"],
        bufs["to_add_out_weight"], bufs["to_add_out_bias"],
        bufs["ff_linear1_weight"], bufs["ff_linear1_bias"],
        bufs["ff_linear2_weight"], bufs["ff_linear2_bias"],
        bufs["ff_context_linear1_weight"], bufs["ff_context_linear1_bias"],
        bufs["ff_context_linear2_weight"], bufs["ff_context_linear2_bias"],
    )

    for _ in range(12):
        _ = _impl_core_cg(*args)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=_shared_pool):
        out_e, out_h = _impl_core_cg(*args)

    return {
        "graph": g,
        "hs_buf": hs_buf,
        "es_buf": es_buf,
        "temb_buf": temb_buf,
        "out_e": out_e,
        "out_h": out_h,
        "input_dests": [hs_buf, es_buf, temb_buf],
    }


def run(
    hidden_states,
    encoder_hidden_states,
    temb,
    norm1_weight,
    norm1_bias,
    norm1_context_weight,
    norm1_context_bias,
    to_q_weight,
    to_q_bias,
    to_k_weight,
    to_k_bias,
    to_v_weight,
    to_v_bias,
    add_q_proj_weight,
    add_q_proj_bias,
    add_k_proj_weight,
    add_k_proj_bias,
    add_v_proj_weight,
    add_v_proj_bias,
    to_out_weight,
    to_out_bias,
    to_add_out_weight,
    to_add_out_bias,
    ff_linear1_weight,
    ff_linear1_bias,
    ff_linear2_weight,
    ff_linear2_bias,
    ff_context_linear1_weight,
    ff_context_linear1_bias,
    ff_context_linear2_weight,
    ff_context_linear2_bias,
):
    batch_size = hidden_states.shape[0]
    image_seq_len = hidden_states.shape[1]
    context_seq_len = encoder_hidden_states.shape[1]
    M_total = batch_size * (image_seq_len + context_seq_len)

    if M_total > CUDAGRAPH_M_MAX:
        return _impl_eager(
            hidden_states, encoder_hidden_states, temb,
            norm1_weight, norm1_bias, norm1_context_weight, norm1_context_bias,
            to_q_weight, to_q_bias, to_k_weight, to_k_bias, to_v_weight, to_v_bias,
            add_q_proj_weight, add_q_proj_bias,
            add_k_proj_weight, add_k_proj_bias,
            add_v_proj_weight, add_v_proj_bias,
            to_out_weight, to_out_bias,
            to_add_out_weight, to_add_out_bias,
            ff_linear1_weight, ff_linear1_bias,
            ff_linear2_weight, ff_linear2_bias,
            ff_context_linear1_weight, ff_context_linear1_bias,
            ff_context_linear2_weight, ff_context_linear2_bias,
        )

    key = (batch_size, image_seq_len, context_seq_len)
    e = _graph_cache.get(key)
    if e is None:
        e = _build_graph(batch_size, image_seq_len, context_seq_len, hidden_states.dtype, hidden_states.device)
        _graph_cache[key] = e

    # Single batched copy for all weights + activations
    srcs = [
        norm1_weight, norm1_context_weight,
        norm1_bias, norm1_context_bias,
        to_q_weight, to_k_weight, to_v_weight,
        to_q_bias, to_k_bias, to_v_bias,
        add_q_proj_weight, add_k_proj_weight, add_v_proj_weight,
        add_q_proj_bias, add_k_proj_bias, add_v_proj_bias,
        to_out_weight, to_out_bias,
        to_add_out_weight, to_add_out_bias,
        ff_linear1_weight, ff_linear1_bias,
        ff_linear2_weight, ff_linear2_bias,
        ff_context_linear1_weight, ff_context_linear1_bias,
        ff_context_linear2_weight, ff_context_linear2_bias,
    ]

    # Batch all weight copies + activation copies into minimal _foreach_copy_ calls
    all_dsts = _copy_dsts + e["input_dests"]
    all_srcs = srcs + [hidden_states, encoder_hidden_states, temb]
    torch._foreach_copy_(all_dsts, all_srcs)

    e["graph"].replay()

    return e["out_e"], e["out_h"]
