# Copyright 2026 Recursive
# SPDX-License-Identifier: Apache-2.0

"""GQA paged-attention decode (h_q=32, h_kv=4, head_dim=128, page_size=1): split-K decode with an atomic done-counter last-block reduction; log-base-2 online softmax."""
import torch
import triton
import triton.language as tl


@triton.jit
def _decode_single(
    q_ptr, k_ptr, v_ptr, indptr_ptr, indices_ptr,
    out_ptr, lse_ptr,
    sm_scale,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qd: tl.constexpr,
    stride_kp: tl.constexpr, stride_kh: tl.constexpr, stride_kd: tl.constexpr,
    stride_vp: tl.constexpr, stride_vh: tl.constexpr, stride_vd: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_od: tl.constexpr,
    stride_lb: tl.constexpr, stride_lh: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    kvh = tl.program_id(0)
    b = tl.program_id(1)
    start = tl.load(indptr_ptr + b)
    end = tl.load(indptr_ptr + b + 1)
    n_tokens = end - start
    offs_g = tl.arange(0, 8)
    offs_d = tl.arange(0, 128)
    offs_n = tl.arange(0, BLOCK_N)
    q_base = q_ptr + b * stride_qb + (kvh * 8) * stride_qh
    q = tl.load(q_base + offs_g[:, None] * stride_qh + offs_d[None, :] * stride_qd).to(tl.float32)
    q = q * (sm_scale * 1.4426950408889634)
    q_bf16 = q.to(tl.bfloat16)
    m_i = tl.full((8,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((8,), dtype=tl.float32)
    acc = tl.zeros((8, 128), dtype=tl.float32)
    for blk_start in range(0, n_tokens, BLOCK_N):
        mask_n = (blk_start + offs_n) < n_tokens
        page_idx = tl.load(indices_ptr + start + blk_start + offs_n, mask=mask_n, other=0)
        k_row = k_ptr + page_idx * stride_kp + kvh * stride_kh
        k = tl.load(k_row[:, None] + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first")
        qk = tl.dot(q_bf16, tl.trans(k), out_dtype=tl.float32)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v_row = v_ptr + page_idx * stride_vp + kvh * stride_vh
        v = tl.load(v_row[:, None] + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first")
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        m_i = m_new
    out = acc / l_i[:, None]
    lse = m_i + tl.log2(l_i)
    out_base = out_ptr + b * stride_ob + (kvh * 8) * stride_oh
    tl.store(out_base + offs_g[:, None] * stride_oh + offs_d[None, :] * stride_od, out.to(out_ptr.dtype.element_ty))
    tl.store(lse_ptr + b * stride_lb + (kvh * 8 + offs_g) * stride_lh, lse)


@triton.jit
def _decode_single_dvsplit(
    q_ptr, k_ptr, v_ptr, indptr_ptr, indices_ptr,
    out_ptr, lse_ptr,
    sm_scale,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qd: tl.constexpr,
    stride_kp: tl.constexpr, stride_kh: tl.constexpr, stride_kd: tl.constexpr,
    stride_vp: tl.constexpr, stride_vh: tl.constexpr, stride_vd: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_od: tl.constexpr,
    stride_lb: tl.constexpr, stride_lh: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DV: tl.constexpr,
):
    kvh = tl.program_id(0)
    b = tl.program_id(1)
    dv = tl.program_id(2)
    start = tl.load(indptr_ptr + b)
    end = tl.load(indptr_ptr + b + 1)
    n_tokens = end - start
    offs_g = tl.arange(0, 8)
    offs_d = tl.arange(0, 128)
    offs_dv = dv * DV + tl.arange(0, DV)
    offs_n = tl.arange(0, BLOCK_N)
    q_base = q_ptr + b * stride_qb + (kvh * 8) * stride_qh
    q = tl.load(q_base + offs_g[:, None] * stride_qh + offs_d[None, :] * stride_qd).to(tl.float32)
    q = q * (sm_scale * 1.4426950408889634)
    q_bf16 = q.to(tl.bfloat16)
    m_i = tl.full((8,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((8,), dtype=tl.float32)
    acc = tl.zeros((8, DV), dtype=tl.float32)
    for blk_start in range(0, n_tokens, BLOCK_N):
        mask_n = (blk_start + offs_n) < n_tokens
        page_idx = tl.load(indices_ptr + start + blk_start + offs_n, mask=mask_n, other=0)
        k_row = k_ptr + page_idx * stride_kp + kvh * stride_kh
        k = tl.load(k_row[:, None] + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first")
        qk = tl.dot(q_bf16, tl.trans(k), out_dtype=tl.float32)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v_row = v_ptr + page_idx * stride_vp + kvh * stride_vh
        v = tl.load(v_row[:, None] + offs_dv[None, :] * stride_vd, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first")
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        m_i = m_new
    out = acc / l_i[:, None]
    out_base = out_ptr + b * stride_ob + (kvh * 8) * stride_oh
    tl.store(out_base + offs_g[:, None] * stride_oh + offs_dv[None, :] * stride_od, out.to(out_ptr.dtype.element_ty))
    if dv == 0:
        lse = m_i + tl.log2(l_i)
        tl.store(lse_ptr + b * stride_lb + (kvh * 8 + offs_g) * stride_lh, lse)


@triton.jit
def _decode_split_fused(
    q_ptr, k_ptr, v_ptr, indptr_ptr, indices_ptr,
    m_ptr, l_ptr, acc_ptr,
    out_ptr, lse_ptr,
    done_ptr,
    sm_scale,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qd: tl.constexpr,
    stride_kp: tl.constexpr, stride_kh: tl.constexpr, stride_kd: tl.constexpr,
    stride_vp: tl.constexpr, stride_vh: tl.constexpr, stride_vd: tl.constexpr,
    stride_mb: tl.constexpr, stride_mh: tl.constexpr, stride_ms: tl.constexpr,
    stride_lb: tl.constexpr, stride_lh: tl.constexpr, stride_ls: tl.constexpr,
    stride_ab: tl.constexpr, stride_ah: tl.constexpr, stride_as: tl.constexpr, stride_ad: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_od: tl.constexpr,
    stride_lob: tl.constexpr, stride_loh: tl.constexpr,
    stride_db: tl.constexpr, stride_dh: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    kvh = tl.program_id(0)
    sid = tl.program_id(1)
    b = tl.program_id(2)
    start = tl.load(indptr_ptr + b)
    end = tl.load(indptr_ptr + b + 1)
    n_tokens = end - start
    chunk = (n_tokens + NUM_SPLITS - 1) // NUM_SPLITS
    chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    if chunk < BLOCK_N:
        chunk = BLOCK_N
    lo = sid * chunk
    hi = lo + chunk
    if hi > n_tokens:
        hi = n_tokens
    offs_g = tl.arange(0, 8)
    offs_d = tl.arange(0, 128)
    offs_n = tl.arange(0, BLOCK_N)
    q_base = q_ptr + b * stride_qb + (kvh * 8) * stride_qh
    q = tl.load(q_base + offs_g[:, None] * stride_qh + offs_d[None, :] * stride_qd).to(tl.float32)
    q = q * (sm_scale * 1.4426950408889634)
    q_bf16 = q.to(tl.bfloat16)
    m_i = tl.full((8,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((8,), dtype=tl.float32)
    acc = tl.zeros((8, 128), dtype=tl.float32)
    if lo < hi:
        for blk_start in range(lo, hi, BLOCK_N):
            mask_n = (blk_start + offs_n) < hi
            page_idx = tl.load(indices_ptr + start + blk_start + offs_n, mask=mask_n, other=0)
            k_row = k_ptr + page_idx * stride_kp + kvh * stride_kh
            k = tl.load(k_row[:, None] + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first")
            qk = tl.dot(q_bf16, tl.trans(k), out_dtype=tl.float32)
            qk = tl.where(mask_n[None, :], qk, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v_row = v_ptr + page_idx * stride_vp + kvh * stride_vh
            v = tl.load(v_row[:, None] + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first")
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
            m_i = m_new
    h_base = kvh * 8
    tl.store(m_ptr + b * stride_mb + (h_base + offs_g) * stride_mh + sid * stride_ms, m_i)
    tl.store(l_ptr + b * stride_lb + (h_base + offs_g) * stride_lh + sid * stride_ls, l_i)
    tl.store(acc_ptr + b * stride_ab + (h_base + offs_g[:, None]) * stride_ah + sid * stride_as + offs_d[None, :] * stride_ad, acc)
    prev = tl.atomic_add(done_ptr + b * stride_db + kvh * stride_dh, 1, sem="acq_rel", scope="gpu")
    if prev == (NUM_SPLITS - 1):
        offs_s = tl.arange(0, NUM_SPLITS)
        m_part = tl.load(m_ptr + b * stride_mb + (h_base + offs_g)[:, None] * stride_mh + offs_s[None, :] * stride_ms)
        l_part = tl.load(l_ptr + b * stride_lb + (h_base + offs_g)[:, None] * stride_lh + offs_s[None, :] * stride_ls)
        acc_part = tl.load(acc_ptr + b * stride_ab + (h_base + offs_g)[:, None, None] * stride_ah + offs_s[None, :, None] * stride_as + offs_d[None, None, :] * stride_ad).to(tl.float32)
        valid = l_part > 0.0
        m_part = tl.where(valid, m_part, -float("inf"))
        m_final = tl.max(m_part, axis=1)
        alpha = tl.exp2(m_part - m_final[:, None])
        alpha = tl.where(m_final[:, None] == -float("inf"), 0.0, alpha)
        l_total = tl.sum(l_part * alpha, axis=1)
        acc_total = tl.sum(acc_part * alpha[:, :, None], axis=1)
        has_data = l_total > 0.0
        out_v = tl.where(has_data[:, None], acc_total / l_total[:, None], 0.0)
        lse_v = tl.where(has_data, m_final + tl.log2(l_total), -float("inf"))
        tl.store(out_ptr + b * stride_ob + (h_base + offs_g[:, None]) * stride_oh + offs_d[None, :] * stride_od, out_v.to(out_ptr.dtype.element_ty))
        tl.store(lse_ptr + b * stride_lob + (h_base + offs_g) * stride_loh, lse_v)
        tl.store(done_ptr + b * stride_db + kvh * stride_dh, 0)


_done_cache = {}

def _get_done(batch, num_kvh, device):
    key = (batch, num_kvh, str(device))
    buf = _done_cache.get(key)
    if buf is None:
        buf = torch.zeros((batch, num_kvh), device=device, dtype=torch.int32)
        _done_cache[key] = buf
    return buf


def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):
    batch = q.shape[0]
    total = kv_indices.shape[0]
    out = torch.empty((batch, 32, 128), device=q.device, dtype=torch.bfloat16)
    lse = torch.empty((batch, 32), device=q.device, dtype=torch.float32)
    block_n = 128
    split_block_n = block_n
    avg = (total + batch - 1) // batch
    base = batch * 4

    if base >= 178:
        if avg >= 3 * block_n:
            ns = 8
            split_block_n = 64
        else:
            ns = 1
    elif batch >= 8:
        if avg < 2 * block_n:
            ns = 1
        elif avg < 5 * block_n:
            ns = 2
        else:
            ns = 8
            split_block_n = 64
    elif batch == 1:
        # B=1: smaller BLOCK_N enables more concurrent splits per row.
        if avg >= 256:
            ns = 16
            split_block_n = 32
        else:
            ns = 1
    else:
        ns = 1

    main_block_n = block_n
    if batch == 1:
        if avg <= 16:
            main_block_n = 16
        elif 32 < avg <= 64:
            main_block_n = 64

    if ns == 1:
        if batch == 1:
            if avg <= 16:
                n_chunk, dv, dv_warps = 16, 8, 1
            elif avg <= 64:
                n_chunk, dv, dv_warps = 8, 16, 2
            elif avg < 256:
                n_chunk, dv, dv_warps = 4, 32, 4
            else:
                n_chunk, dv, dv_warps = 1, 128, 4
            if n_chunk != 1:
                _decode_single_dvsplit[(4, batch, n_chunk)](
                    q, k_cache, v_cache, kv_indptr, kv_indices, out, lse, sm_scale,
                    q.stride(0), q.stride(1), q.stride(2),
                    k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),
                    v_cache.stride(0), v_cache.stride(2), v_cache.stride(3),
                    out.stride(0), out.stride(1), out.stride(2),
                    lse.stride(0), lse.stride(1),
                    BLOCK_N=main_block_n, DV=dv,
                    num_warps=dv_warps, num_stages=2 if main_block_n == 16 else (3 if main_block_n == 64 else 5),
                )
                return out, lse
        elif batch >= 8 and avg < 2 * block_n:
            _decode_single_dvsplit[(4, batch, 2)](
                q, k_cache, v_cache, kv_indptr, kv_indices, out, lse, sm_scale,
                q.stride(0), q.stride(1), q.stride(2),
                k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),
                v_cache.stride(0), v_cache.stride(2), v_cache.stride(3),
                out.stride(0), out.stride(1), out.stride(2),
                lse.stride(0), lse.stride(1),
                BLOCK_N=128, DV=64, num_warps=4, num_stages=5,
            )
            return out, lse
        if main_block_n == 16:
            _decode_single[(4, batch)](q, k_cache, v_cache, kv_indptr, kv_indices, out, lse, sm_scale,
                q.stride(0), q.stride(1), q.stride(2), k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),
                v_cache.stride(0), v_cache.stride(2), v_cache.stride(3), out.stride(0), out.stride(1), out.stride(2),
                lse.stride(0), lse.stride(1), BLOCK_N=16, num_warps=4, num_stages=2)
            return out, lse
        if main_block_n == 64:
            _decode_single[(4, batch)](q, k_cache, v_cache, kv_indptr, kv_indices, out, lse, sm_scale,
                q.stride(0), q.stride(1), q.stride(2), k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),
                v_cache.stride(0), v_cache.stride(2), v_cache.stride(3), out.stride(0), out.stride(1), out.stride(2),
                lse.stride(0), lse.stride(1), BLOCK_N=64, num_warps=4, num_stages=3)
            return out, lse
        _decode_single[(4, batch)](q, k_cache, v_cache, kv_indptr, kv_indices, out, lse, sm_scale,
            q.stride(0), q.stride(1), q.stride(2), k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(2), v_cache.stride(3), out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1), BLOCK_N=main_block_n, num_warps=4, num_stages=5)
        return out, lse

    m = torch.empty((batch, 32, ns), device=q.device, dtype=torch.float32)
    l = torch.empty((batch, 32, ns), device=q.device, dtype=torch.float32)
    acc_dtype = torch.bfloat16 if base >= 178 else torch.float32
    acc = torch.empty((batch, 32, ns, 128), device=q.device, dtype=acc_dtype)
    done = _get_done(batch, 4, q.device)
    if base >= 178:
        _decode_split_fused[(4, ns, batch)](
            q, k_cache, v_cache, kv_indptr, kv_indices, m, l, acc, out, lse, done, sm_scale,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(2), v_cache.stride(3),
            m.stride(0), m.stride(1), m.stride(2),
            l.stride(0), l.stride(1), l.stride(2),
            acc.stride(0), acc.stride(1), acc.stride(2), acc.stride(3),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1),
            done.stride(0), done.stride(1),
            BLOCK_N=split_block_n, NUM_SPLITS=ns,
            num_warps=2, num_stages=3,
        )
    else:
        _decode_split_fused[(4, ns, batch)](
            q, k_cache, v_cache, kv_indptr, kv_indices, m, l, acc, out, lse, done, sm_scale,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(2), v_cache.stride(3),
            m.stride(0), m.stride(1), m.stride(2),
            l.stride(0), l.stride(1), l.stride(2),
            acc.stride(0), acc.stride(1), acc.stride(2), acc.stride(3),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1),
            done.stride(0), done.stride(1),
            BLOCK_N=split_block_n, NUM_SPLITS=ns,
            num_warps=2 if (batch >= 16 and split_block_n == 64) else 4,
            num_stages=5,
        )
    return out, lse
