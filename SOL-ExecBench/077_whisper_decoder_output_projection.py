# Copyright 2026 Recursive
# SPDX-License-Identifier: Apache-2.0

"""Whisper decoder output projection: shape-conditioned dispatch (Triton GEMV for M=1, Triton small-M GEMM for M<=4, torch.compile einsum or eager torch.mm for larger M); torch.as_strided absorbs the implicit transpose without a copy."""
import torch
import torch._dynamo.config as dynamo_config
import torch._inductor.config as inductor_config
import triton
import triton.language as tl

# Enable TF32 for potentially faster compute on B200
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')

dynamo_config.cache_size_limit = 256
dynamo_config.accumulated_cache_size_limit = 1024
dynamo_config.recompile_limit = 256
dynamo_config.accumulated_recompile_limit = 1024
inductor_config.max_autotune = True
inductor_config.max_autotune_gemm = True
inductor_config.coordinate_descent_tuning = True
inductor_config.coordinate_descent_check_all_directions = True
inductor_config.epilogue_fusion = True
try:
    inductor_config.assume_aligned_inputs = True
except Exception:
    pass


@triton.jit
def _gemv_m1_kernel(
    A_ptr, B_ptr, C_ptr,
    N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K_POW2: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K_POW2)
    mask_k = offs_k < K
    a = tl.load(A_ptr + offs_k, mask=mask_k, other=0.0,
                eviction_policy="evict_last").to(tl.float32)
    b = tl.load(
        B_ptr + offs_n[:, None] * K + offs_k[None, :],
        mask=mask_n[:, None] & mask_k[None, :],
        other=0.0, eviction_policy="evict_first",
    ).to(tl.float32)
    acc = tl.sum(b * a[None, :], axis=1)
    tl.store(C_ptr + offs_n, acc.to(C_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _gemm_small_m_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc, allow_tf32=False)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    tl.store(
        C_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(C_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _einsum_impl(weight, hidden_pad):
    return torch.einsum('vk,mk->vm', weight, hidden_pad)


_compiled_einsum = torch.compile(
    _einsum_impl,
    mode="max-autotune-no-cudagraphs",
    dynamic=True,
    fullgraph=True,
)


def run(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    B, S, H = hidden_states.shape
    V = weight.shape[0]
    M = B * S

    if hidden_states.is_contiguous():
        hidden_flat = hidden_states.view(M, H)
    else:
        hidden_flat = hidden_states.reshape(M, H)

    if M == 1:
        out_1d = torch.empty(V, device=hidden_states.device, dtype=hidden_states.dtype)
        block_k_pow2 = triton.next_power_of_2(H)
        _gemv_m1_kernel[(triton.cdiv(V, 2),)](
            hidden_flat, weight, out_1d,
            V, K=H, BLOCK_N=2, BLOCK_K_POW2=block_k_pow2,
            num_warps=1, num_stages=3,
        )
        return out_1d.view(B, S, V)

    if M <= 4:
        out = torch.empty((M, V), device=hidden_states.device, dtype=hidden_states.dtype)
        _gemm_small_m_kernel[(triton.cdiv(V, 128),)](
            hidden_flat, weight, out,
            M, V, H,
            BLOCK_M=8, BLOCK_N=128, BLOCK_K=128,
            num_warps=8, num_stages=3,
        )
        return out.view(B, S, V)

    if M >= 128:
        align = 64
    else:
        align = 8
    M_pad = (M + align - 1) // align * align
    if M_pad == M:
        hidden_pad = hidden_flat
    else:
        hidden_pad = torch.empty((M_pad, H), device=hidden_states.device, dtype=hidden_states.dtype)
        hidden_pad[:M] = hidden_flat

    if M_pad >= 30000:
        # Use eager torch.mm for large M
        out_T = torch.mm(weight, hidden_pad.t())
    else:
        # einsum 'vk,mk->vm' which is equivalent to weight @ hidden_pad.T
        out_T = _compiled_einsum(weight, hidden_pad)
    return torch.as_strided(out_T, size=(B, S, V), stride=(S, 1, M_pad))
