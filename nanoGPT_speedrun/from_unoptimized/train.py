# Copyright 2026 Recursive
# Copyright 2024 Keller Jordan
# SPDX-License-Identifier: Apache-2.0
import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
with open(os.path.join(os.path.dirname(sys.argv[0]), 'triton_kernels.py')) as f:
    code += f"\n\n{'-'*40}\n# triton_kernels.py\n{'-'*40}\n\n"
    code += f.read()
import copy
import uuid
import glob
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
import torch._inductor.config as config
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from triton_kernels import attn_rms_repack, softcap_cross_entropy, fp8_linear

# -----------------------------------------------------------------------------
# Document-causal attention from GPT-2 EOT segment IDs. The token stream is
# unchanged; attention just cannot read across the most recent EOT separator.
# A position-based sliding window also bounds attention to a fixed number of
# recent tokens. At long context (T=2048) this removes the large O(T^2) tail of
# attention FLOPs while doc-causal preserves the val benefit.
#
# Stitched-stream attention: the dataloader packs each (B,T) microbatch from one
# contiguous token stream (buf[pos:pos+B*T+1].view(B,T)), so row b+1 is the exact
# continuation of row b. Processing each row independently leaves the first ~W
# positions of every row context-starved at the chunk boundary. We stitch G
# consecutive rows back into one (B//G, G*T) sequence and run a single
# doc-causal+sliding-window FlexAttention over it: the window now bridges the
# original row boundaries into the real preceding chunk's tokens, recovering the
# cross-chunk left-context fully differentiably at near-identical block-sparse
# cost (window W<<G*T -> still banded/sparse). RoPE positions run 0..G*T-1, but
# because attention is windowed every attending pair has relative offset < W, so
# the relative-RoPE geometry is unchanged (only the absolute phase grows, which
# windowed-relative attention never sees). doc-causal cummax runs over the whole
# G*T stream so EOT boundaries are honored across bridged rows.
EOT_TOKEN = 50256
DOC_AGE_BUCKET_BOUNDS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
BPE_RANK_BUCKET_BOUNDS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
STITCH_GROUP = 8   # # of contiguous rows merged into one attention sequence (1 = off)
_flex_attention = flex_attention

ROPE_DIM = 80  # partial-RoPE

# attention softmax scale. With QK-norm each head vector has unit RMS
# (L2~sqrt(head_dim)), so the q.k dot-product distribution is fixed by head_dim;
# the default scale is 1/sqrt(head_dim). A hotter/cooler scale sharpens/flattens
# the attention map. None => PyTorch default (1/sqrt(head_dim)); set a float to
# override (e.g. 0.12 hotter).
ATTN_SCALE = 0.12  # modded-nanogpt's hotter head_dim128 scale (vs default 1/sqrt(128)=0.0884)

# Local/regional window pyramid. On the stitched (B//G, G*T)=16384-token sequence,
# full-context "global" SDPA layers are infeasible (O(16384^2)). Most blocks get a
# small local window (stitching still bridges chunk joins inside the band) and a few
# interleaved blocks get a wide "regional" window (spans several stitched chunks) for
# long-range. LAYER_WINDOWS[i] = window for block i. We build one block_mask per
# distinct window value (only 2-3 sizes) and route each block to its mask. n_layer=12,
# with regional blocks at indices 3, 7, 11 carrying the long-range signal.
_REGIONAL = 2048
_LOCAL = 384
LAYER_WINDOWS = [_LOCAL, _LOCAL, _LOCAL, _REGIONAL, _LOCAL, _LOCAL, _LOCAL, _REGIONAL,
                 _LOCAL, _LOCAL, _LOCAL, _REGIONAL]
VALUE_SKIP_REGIONAL_ONLY = True
LOCAL_VALUE_SKIP_SCALAR_ONLY = False
REGIONAL_VR_SOURCE_LAYER = 7

def _build_window_block_mask(last_eot, B, T, W, device):
    def doc_causal_mask(b, h, q_idx, kv_idx):
        causal = q_idx >= kv_idx
        same_doc = last_eot[b, q_idx] == last_eot[b, kv_idx]
        if W > 0:
            within = (q_idx - kv_idx) < W
            return causal & same_doc & within
        return causal & same_doc
    # _compile=True compiles the mask-construction block-grid sweep as a GPU kernel.
    try:
        return create_block_mask(doc_causal_mask, B=B, H=None, Q_LEN=T, KV_LEN=T,
                                 device=device, _compile=True)
    except TypeError:
        return create_block_mask(doc_causal_mask, B=B, H=None, Q_LEN=T, KV_LEN=T, device=device)

def create_doc_causal_block_mask_and_age_bucket(idx):
    # idx arrives as (B, T) from the loader; STITCH_GROUP rows are merged into one
    # contiguous (S=B//G, L=G*T) attention sequence so the window bridges row joins.
    B0, T0 = idx.shape
    G = STITCH_GROUP
    if G > 1 and B0 % G == 0:
        idx = idx.reshape(B0 // G, G * T0)
    B, T = idx.shape
    pos = torch.arange(T, device=idx.device, dtype=torch.long).view(1, T).expand(B, T)
    last_eot = torch.where(idx == EOT_TOKEN, pos, torch.full_like(pos, -1))
    last_eot = torch.cummax(last_eot, dim=1).values
    age = pos - last_eot
    age_bucket = torch.zeros_like(age)
    for bound in DOC_AGE_BUCKET_BOUNDS:
        age_bucket = age_bucket + (age >= bound).to(torch.long)

    # build one block_mask per DISTINCT window in the pyramid, then map each layer
    # to its mask. Returns a list of length n_layer (one block_mask per block).
    distinct = {}
    for W in set(LAYER_WINDOWS):
        distinct[W] = _build_window_block_mask(last_eot, B, T, W, idx.device)
    layer_masks = [distinct[W] for W in LAYER_WINDOWS]
    return layer_masks, age_bucket

# -----------------------------------------------------------------------------
# Muon optimizer

@torch.compile
def zeropower_via_newtonschulz5_batched(G, steps=5, eps=1e-7):
    """Batched Newton-Schulz over a stack of same-shaped matrices G: (N, m, n)."""
    assert G.ndim == 3
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    norm = X.flatten(1).norm(dim=1).add(eps).view(-1, 1, 1)
    X = X / norm
    transposed = (X.size(1) > X.size(2))
    if transposed:
        X = X.transpose(1, 2)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = A @ X
        X = a * X + b * B + c * (A @ B)
    if transposed:
        X = X.transpose(1, 2)
    return X

class Muon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Some warnings:
    - This optimizer assumes that all parameters passed in are 2D.
    - It should not be used for the embedding layer, the final fully connected layer, or any {0,1}-D
    parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.
    - We believe it is unlikely to work well for training with small batch size.
    - We believe it may not work well for finetuning pretrained models, but we haven't tested this.
    - We have not yet tried this optimizer for training scenarios larger than NanoGPT (124M).

    Arguments:
        lr: The learning rate used by the internal SGD.
        momentum: The momentum used by the internal SGD.
        backend_steps: The number of iteration steps to use in the backend, if it is iterative.
    """
    def __init__(self, params, lr=3e-4, momentum=0.95, backend_steps=5,
                 rank=0, world_size=1, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, backend_steps=backend_steps,
                        weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.rank = rank
        self.world_size = world_size

    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            wd = group['weight_decay']
            params = [p for p in group['params'] if p.grad is not None]
            ws = self.world_size

            gs = []
            for p in params:
                g = p.grad
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(g)
                g = g.add(buf, alpha=momentum)  # Nesterov-style momentum
                gs.append(g)

            scales = []
            for p in params:
                if p.size(0) == 3 * p.size(1):
                    scales.append(p.size(1) ** 0.5)
                else:
                    scales.append(max(p.size(0), p.size(1)) ** 0.5)

            n = len(params)
            numels = [p.numel() for p in params]
            offsets = [0]
            for ne in numels:
                offsets.append(offsets[-1] + ne)
            flat = torch.zeros(offsets[-1], dtype=torch.bfloat16, device=params[0].device)

            my_idxs = list(range(self.rank, n, ws))
            by_shape = {}
            for i in my_idxs:
                by_shape.setdefault(tuple(params[i].shape), []).append(i)
            steps = group['backend_steps']
            for idxs in by_shape.values():
                stack = torch.stack([gs[i] for i in idxs], dim=0)
                upd = zeropower_via_newtonschulz5_batched(stack, steps=steps).to(torch.bfloat16)
                for k, i in enumerate(idxs):
                    flat[offsets[i]:offsets[i + 1]] = upd[k].reshape(-1)

            if ws > 1:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)

            for i, p in enumerate(params):
                seg = flat[offsets[i]:offsets[i + 1]].view_as(p)
                # decoupled WD on Muon hidden matrices (scaled by lr*scale; anneals w/ LambdaLR).
                if wd != 0.0:
                    p.data.mul_(1.0 - lr * scales[i] * wd)
                p.data.add_(seg, alpha=-lr * scales[i])

    def step_owner_routed(self, routed):
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            wd = group['weight_decay']
            params = list(group['params'])
            scales = []
            for p in params:
                if p.size(0) == 3 * p.size(1):
                    scales.append(p.size(1) ** 0.5)
                else:
                    scales.append(max(p.size(0), p.size(1)) ** 0.5)

            owned = routed.owner_indices[self.rank]
            gs = {}
            for i in owned:
                p = params[i]
                g = routed.owner_grad_view(i)
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(g)
                g = g.add(buf, alpha=momentum)  # Nesterov-style momentum, matching step()
                gs[i] = g

            routed.zero_update_send()
            steps = group['backend_steps']
            by_shape = {}
            for i in owned:
                by_shape.setdefault(tuple(params[i].shape), []).append(i)
            for idxs in by_shape.values():
                stack = torch.stack([gs[i] for i in idxs], dim=0)
                upd = zeropower_via_newtonschulz5_batched(stack, steps=steps).to(torch.bfloat16)
                for k, i in enumerate(idxs):
                    routed.store_owned_update(i, upd[k])

            updates = routed.gather_updates()
            for i, p in enumerate(params):
                seg = routed.update_view(i, updates).view_as(p)
                if wd != 0.0:
                    p.data.mul_(1.0 - lr * scales[i] * wd)
                p.data.add_(seg, alpha=-lr * scales[i])

# -----------------------------------------------------------------------------
# PyTorch nn.Module definitions for the GPT-2 model

class Rotary(torch.nn.Module):

    def __init__(self, dim, base=10000):
        super().__init__()
        self.rope_dim = min(ROPE_DIM, dim)
        assert self.rope_dim % 2 == 0
        rd = self.rope_dim
        self.inv_freq = 1.0 / (base ** (torch.arange(0, rd, 2).float() / rd))
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            freqs = torch.outer(t, self.inv_freq).to(x.device)
            self.cos_cached = freqs.cos().bfloat16()
            self.sin_cached = freqs.sin().bfloat16()
        return self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]

def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4 # multihead attention
    d = x.shape[3]//2
    x1 = x[..., :d]
    x2 = x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3).type_as(x)

def apply_partial_rope_qknorm(x, cos, sin, rope_dim):
    hd = x.shape[3]
    # RoPE is orthogonal, so RMSNorm can run before the rotation. Keeping this
    # as native torch ops lets Inductor place the norm before the rotary cat.
    x = F.rms_norm(x, (hd,))
    if rope_dim >= hd:
        return apply_rotary_emb(x, cos, sin)
    pos = apply_rotary_emb(x[..., :rope_dim], cos, sin)
    content = x[..., rope_dim:]
    return torch.cat([pos, content], 3).type_as(x)

class CausalSelfAttention(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # Narrow attention: head_dim stays 128 (fast FlexAttention path) but the number of
        # heads is reduced so attn_dim = n_head*head_dim < n_embd=768 -> cheaper c_q/c_k/c_v/c_proj
        # GEMMs + smaller vte = fewer FLOPs/step. head_dim != n_embd/n_head is decoupled via config.
        self.head_dim = getattr(config, "head_dim", None) or (self.n_embd // self.n_head)
        self.attn_dim = self.n_head * self.head_dim
        self.c_q = nn.Linear(self.n_embd, self.attn_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.attn_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.attn_dim, bias=False)
        # output projection: attn_dim -> n_embd
        self.c_proj = nn.Linear(self.attn_dim, self.n_embd, bias=False)
        self.c_proj.weight.data.zero_() # zero init suggested by @Grad62304977
        self.rotary = Rotary(self.head_dim)
        # keep the full doc-age value skip in W2048 regional blocks. Local W384
        # blocks can either drop vte entirely or keep only a scalar blend.
        self.is_regional = LAYER_WINDOWS[layer_idx] >= _REGIONAL
        self.use_value_skip = (not VALUE_SKIP_REGIONAL_ONLY) or self.is_regional or LOCAL_VALUE_SKIP_SCALAR_ONLY
        self.use_age_value_delta = (not VALUE_SKIP_REGIONAL_ONLY) or self.is_regional
        self.is_regional_vr_source = (layer_idx == REGIONAL_VR_SOURCE_LAYER)
        self.use_regional_vr = self.is_regional and (layer_idx == 11)
        self.use_attn_out_norm = layer_idx in tuple(config.attn_out_norm_layers)
        if self.use_attn_out_norm:
            self.attn_out_norm_gain = nn.Parameter(torch.ones(self.n_head))
            if bool(getattr(config, "attn_out_norm_layer_delta", False)):
                self.attn_out_norm_delta = nn.Parameter(torch.zeros(self.n_head))
                self.attn_out_norm_delta_scale = float(getattr(config, "attn_out_norm_delta_scale", 1.0))
        self.cldiff_adjacent = bool(getattr(config, "cldiff_adjacent", False))
        _src_set = tuple(getattr(config, "cldiff_source_layers", ()))
        self.is_cldiff_source = (self.cldiff_adjacent
                                 or (layer_idx == getattr(config, "cldiff_source_layer", -1))
                                 or (layer_idx in _src_set))
        self.cldiff_detach = bool(getattr(config, "cldiff_detach", True))
        self.use_cldiff = layer_idx in tuple(getattr(config, "cldiff_layers", ()))
        self.cldiff_scalar = bool(getattr(config, "cldiff_scalar", False))
        if self.use_cldiff:
            nh = 1 if self.cldiff_scalar else self.n_head
            self.cldiff_lambda = nn.Parameter(torch.zeros(nh))
        if self.use_value_skip:
            # learnable mixing coefficient for value-embedding skip (value-residual learning)
            self.lamb = nn.Parameter(torch.tensor(0.5))
            if self.use_age_value_delta:
                # no-op-initialized doc-context-age deltas for the value-embedding blend.
                self.age_value_delta = nn.Parameter(torch.zeros(config.doc_age_value_buckets, self.n_head, 1))
        if self.use_regional_vr:
            # later W2048 regional layers may reuse the first regional value stream.
            self.regional_vr_lambda = nn.Parameter(torch.tensor([1., 0.]))

    def forward(self, x, block_mask=None, ve=None, age_bucket=None, regional_vr=None, cldiff_src=None):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim)
        if self.use_value_skip and ve is not None:
            # blend in the token value embedding (value-residual learning, @Grad62304977 / @KoszarskyB)
            # ve table is sized to attn_dim so the per-head blend matches the (narrowed) v.
            lamb = self.lamb
            if self.use_age_value_delta and age_bucket is not None:
                lamb = lamb + self.age_value_delta[age_bucket]
            v = (1 - lamb) * v + lamb * ve.view(B, T, self.n_head, self.head_dim)
        vr_source = v
        if self.use_regional_vr and regional_vr is not None:
            regional_vr = regional_vr.to(v.dtype)
            v = self.regional_vr_lambda[0] * v + self.regional_vr_lambda[1] * regional_vr
        cos, sin = self.rotary(q)
        _rd = self.rotary.rope_dim
        q = apply_partial_rope_qknorm(q, cos, sin, _rd)
        k = apply_partial_rope_qknorm(k, cos, sin, _rd)
        v = v.to(q.dtype)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if block_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=ATTN_SCALE)
        else:
            y = _flex_attention(q, k, v, block_mask=block_mask, scale=ATTN_SCALE)
        if self.use_attn_out_norm:
            gain = self.attn_out_norm_gain
            if hasattr(self, "attn_out_norm_delta"):
                gain = gain + self.attn_out_norm_delta_scale * self.attn_out_norm_delta
            y = attn_rms_repack(y, gain)
        else:
            y = y.transpose(1, 2).contiguous().view(B, T, self.attn_dim) # re-assemble heads (attn_dim wide)
        cldiff_out = cldiff_src
        if self.is_cldiff_source:
            cldiff_out = y.detach() if self.cldiff_detach else y
        if self.use_cldiff and cldiff_src is not None:
            yh = y.view(B, T, self.n_head, self.head_dim)
            sh = cldiff_src.view(B, T, self.n_head, self.head_dim).to(yh.dtype)
            sh = F.rms_norm(sh, (self.head_dim,))
            lam = self.cldiff_lambda.view(1, 1, -1, 1)
            y = (yh - lam * sh).view(B, T, self.attn_dim)
        y = self.c_proj(y)
        if self.is_regional_vr_source:
            regional_vr = vr_source.detach()
        return y, regional_vr, cldiff_out

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.c_proj.weight.data.zero_() # zero init suggested by @Grad62304977

    def forward(self, x):
        # FP8 (e4m3) rowwise GEMMs for the two large MLP matmuls (~2x bf16 tensor-core
        # throughput on H100), training only -- evaluation uses standard bf16 F.linear.
        # Backward stays bf16.
        x = fp8_linear(x, self.c_fc.weight) if self.training else F.linear(x, self.c_fc.weight)
        x = F.relu(x).square() # https://arxiv.org/abs/2109.08668v2; ~1-2% better than GELU; suggested by @SKYLINEZ007 and @Grad62304977
        x = fp8_linear(x, self.c_proj.weight) if self.training else F.linear(x, self.c_proj.weight)
        return x

def _softplus_inverse_scalar(x):
    t = torch.tensor(float(x), dtype=torch.float32)
    return torch.log(torch.expm1(t))

class Block(nn.Module):

    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        # learnable scalar for the U-Net-style long skip connection from the encoder half
        self.lambdas = nn.Parameter(torch.tensor([1., 0.]))
        targets = tuple(config.resgov_targets)
        active = layer_idx in tuple(config.resgov_layers)
        self.resgov_floor = float(config.resgov_cap_floor)
        self.resgov_age_bound = float(config.resgov_age_bound)
        self.use_resgov_attn = active and ("attn" in targets or "both" in targets)
        raw_init = _softplus_inverse_scalar(max(float(config.resgov_cap_init) - self.resgov_floor, 1e-4))
        if self.use_resgov_attn:
            self.resgov_attn_raw = nn.Parameter(raw_init.clone())
            self.resgov_attn_age_delta = nn.Parameter(torch.zeros(config.resgov_age_buckets))

    def _resgov(self, delta, raw_cap, age_bucket=None, age_delta=None):
        tau = F.softplus(raw_cap).to(delta.dtype) + self.resgov_floor
        if age_delta is not None and age_bucket is not None:
            age_mult = 1.0 + self.resgov_age_bound * torch.tanh(age_delta[age_bucket])
            tau = tau * age_mult.unsqueeze(-1).to(delta.dtype)
        ms = delta.pow(2).mean(dim=-1, keepdim=True)
        return delta * (tau * torch.rsqrt(tau * tau + ms))

    def forward(self, x, block_mask=None, ve=None, x0=None, age_bucket=None, regional_vr=None, cldiff_src=None):
        # U-Net skip: blend the running residual with the embedding-level (or encoder) signal
        if x0 is not None:
            x = self.lambdas[0] * x + self.lambdas[1] * x0
        attn_out, regional_vr, cldiff_src = self.attn(F.rms_norm(x, (x.size(-1),)), block_mask=block_mask,
                                                      ve=ve, age_bucket=age_bucket, regional_vr=regional_vr,
                                                      cldiff_src=cldiff_src)
        if self.use_resgov_attn:
            attn_out = self._resgov(attn_out, self.resgov_attn_raw, age_bucket, self.resgov_attn_age_delta)
        x = x + attn_out
        mlp_out = self.mlp(F.rms_norm(x, (x.size(-1),)))
        x = x + mlp_out
        return x, regional_vr, cldiff_src

# -----------------------------------------------------------------------------
# The main GPT-2 model

@dataclass
class GPTConfig:
    vocab_size : int = 50304
    n_layer : int = 12
    n_head : int = 4 # narrow: 4 heads; attn_dim = n_head*head_dim
    head_dim : int = 128 # head_dim fixed 128 (fast flex path); attn_dim = 4*128 = 512 < 768
    n_embd : int = 768
    doc_age_value_buckets : int = len(DOC_AGE_BUCKET_BOUNDS) + 1
    # n-gram input embeddings: hashed bigram/trigram tables summed into the
    # token embedding stream so the model gets direct access to local n-gram context.
    ngram_hash_size : int = 1 << 16
    ngram_orders : tuple = (2, 3)
    bpe_rank_buckets : int = len(BPE_RANK_BUCKET_BOUNDS) + 1
    bpe_rank_input : bool = True
    bpe_rank_readout : bool = True
    bpe_rank_softcap : bool = True
    resgov_targets : tuple = ("attn",)
    resgov_layers : tuple = (3, 7, 11)
    resgov_cap_init : float = 1.0
    resgov_cap_floor : float = 1.0
    resgov_age_buckets : int = len(DOC_AGE_BUCKET_BOUNDS) + 1
    resgov_age_bound : float = 0.15
    attn_out_norm_layers : tuple = ()
    attn_out_norm_tie : str = "none"
    attn_out_norm_layer_delta : bool = False
    attn_out_norm_delta_scale : float = 1.0
    cldiff_source_layer : int = -1
    cldiff_source_layers : tuple = ()
    cldiff_layers : tuple = ()
    cldiff_lr_mult : float = 6.0
    cldiff_adjacent : bool = False
    cldiff_detach : bool = True
    cldiff_scalar : bool = False

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.n_layer = config.n_layer

        # NARROW attention: value-embedding table sized to attn_dim (n_head*head_dim) so the
        # per-head value-residual blend matches the narrowed v.
        hd = getattr(config, "head_dim", None) or (config.n_embd // config.n_head)
        ve_dim = config.n_head * hd
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            # value embeddings: a separate table whose lookups are mixed into attention values
            vte = nn.Embedding(config.vocab_size, ve_dim),
            h = nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        ))
        if config.attn_out_norm_tie == "all":
            shared_gain = nn.Parameter(torch.ones(config.n_head))
            for block in self.transformer.h:
                if getattr(block.attn, "use_attn_out_norm", False):
                    block.attn.attn_out_norm_gain = shared_gain
        # UNTIED head (separate weight from wte). Zero-init for a stable start (@Grad62304977).
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight.data.zero_()
        # U-Net long-skip mixing weights for the decoder half (one scalar per decoder block)
        self.num_encoder_layers = config.n_layer // 2
        self.num_decoder_layers = config.n_layer - self.num_encoder_layers
        self.skip_weights = nn.Parameter(torch.ones(self.num_decoder_layers))
        # final readout-only feature gain. This is a diagonal reparameterization between the
        # last RMS-normalized hidden state and the untied head, initialized as an exact no-op.
        self.final_readout_gain = nn.Parameter(torch.ones(config.n_embd))

        # --- n-gram input embeddings, RMS-normed + a learnable scalar gate per order ---
        # One learnable scalar per order, init 0 (exact no-op at start). Embedding tables
        # small-random-init so the gate gets gradient immediately (breaks the 0*0 symmetry trap).
        self.ngram_orders = tuple(int(n) for n in config.ngram_orders)
        self.ngram_hash_size = int(config.ngram_hash_size)
        if self.ngram_hash_size > 1 and len(self.ngram_orders) > 0:
            self.ngram_emb = nn.ModuleList([
                nn.Embedding(self.ngram_hash_size, config.n_embd) for _ in self.ngram_orders
            ])
            for emb in self.ngram_emb:
                emb.weight.data.normal_(mean=0.0, std=0.02)  # small random so the gate gets gradient
            self.ngram_scale = nn.Parameter(torch.zeros(len(self.ngram_orders)))  # no-op contribution at init
            self.register_buffer(
                "ngram_mults",
                torch.tensor([1000003, 1000033, 19349663, 83492791], dtype=torch.long),
                persistent=False,
            )
        else:
            self.ngram_emb = None
        # coarse token-id / BPE-merge-rank bucket conditioning. GPT-2 ids are not exact
        # frequencies, but they are merge-rank-like enough to expose a shared frequent-vs-rare
        # prior without per-row optimizer noise. Both paths are no-op at init.
        rank_ids = torch.arange(config.vocab_size, dtype=torch.long)
        rank_lut = torch.zeros(config.vocab_size, dtype=torch.long)
        for bound in BPE_RANK_BUCKET_BOUNDS:
            rank_lut += (rank_ids >= bound).to(torch.long)
        rank_lut.clamp_(max=config.bpe_rank_buckets - 1)
        self.register_buffer("bpe_rank_bucket_lut", rank_lut, persistent=False)
        self.use_bpe_rank_input = bool(config.bpe_rank_input)
        self.use_bpe_rank_readout = bool(config.bpe_rank_readout)
        if self.use_bpe_rank_input:
            self.bpe_rank_emb = nn.Embedding(config.bpe_rank_buckets, config.n_embd)
            self.bpe_rank_emb.weight.data.normal_(mean=0.0, std=0.02)
            self.bpe_rank_scale = nn.Parameter(torch.zeros(()))
        else:
            self.bpe_rank_emb = None
            self.bpe_rank_scale = None
        if self.use_bpe_rank_readout:
            self.bpe_rank_readout_gain = nn.Parameter(torch.zeros(config.bpe_rank_buckets))
        else:
            self.bpe_rank_readout_gain = None
        if bool(config.bpe_rank_softcap):
            self.bpe_rank_softcap_delta = nn.Parameter(torch.zeros(config.bpe_rank_buckets))
        else:
            self.bpe_rank_softcap_delta = None

    def _doc_age_bucket(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device, dtype=torch.long).view(1, T).expand(B, T)
        last_eot = torch.where(idx == EOT_TOKEN, pos, torch.full_like(pos, -1))
        last_eot = torch.cummax(last_eot, dim=1).values
        age = pos - last_eot
        bucket = torch.zeros_like(age)
        for bound in DOC_AGE_BUCKET_BOUNDS:
            bucket = bucket + (age >= bound).to(torch.long)
        return bucket

    def _ngram_features(self, idx):
        if self.ngram_emb is None:
            return None
        B, T = idx.shape
        H = self.ngram_hash_size
        PRIME = 2147483647  # 2**31 - 1; keeps rolling hash within int64
        out = None
        for oi, n in enumerate(self.ngram_orders):
            h = torch.zeros_like(idx)
            for j in range(n):
                shift = n - 1 - j
                if shift == 0:
                    tok = idx
                else:
                    pad = torch.zeros(B, shift, dtype=idx.dtype, device=idx.device)
                    tok = torch.cat([pad, idx[:, :T - shift]], dim=1)
                mult = self.ngram_mults[j % self.ngram_mults.numel()]
                h = (h * mult + (tok + 1)) % PRIME
            h = h % H
            emb = F.rms_norm(self.ngram_emb[oi](h), (self.config.n_embd,))  # control magnitude per order
            emb = self.ngram_scale[oi] * emb                                # cheap learnable gate (no-op@init)
            out = emb if out is None else out + emb
        return out

    def _apply_logit_softcap(self, logits, rank_bucket):
        logits = args.logit_softcap * torch.tanh(logits / args.logit_softcap)
        if self.bpe_rank_softcap_delta is not None:
            gain = 1.0 + args.bpe_rank_softcap_bound * torch.tanh(self.bpe_rank_softcap_delta[rank_bucket])
            logits = logits * gain.unsqueeze(-1).to(logits.dtype)
        return logits

    def forward(self, idx, block_mask=None, targets=None, age_bucket=None, return_logits=True):

        # STITCH G contiguous loader-rows into one (B//G, G*T) sequence so the
        # windowed doc-causal attention bridges the original row boundaries. The
        # block_mask + age_bucket were already built on the stitched shape; reshape
        # idx (and targets) identically here so every per-token op (wte/vte/ngram/
        # RoPE/head/CE) sees the contiguous stream. CE flattens targets anyway, so
        # the scored token set + loss math are IDENTICAL — only attention connectivity
        # changes (fully causal + doc-causal, no future leakage).
        G = STITCH_GROUP
        if G > 1 and idx.dim() == 2 and idx.size(0) % G == 0:
            B0, T0 = idx.shape
            idx = idx.reshape(B0 // G, G * T0)
            if targets is not None:
                targets = targets.reshape(B0 // G, G * T0)

        # token embeddings, normalized at the input (stabilizes the untied head)
        rank_bucket = self.bpe_rank_bucket_lut[idx]
        x = self.transformer.wte(idx)
        ng = self._ngram_features(idx)
        if ng is not None:
            x = x + ng  # inject local n-gram context before input norm + U-Net skip
        if self.bpe_rank_emb is not None:
            rb = F.rms_norm(self.bpe_rank_emb(rank_bucket), (self.config.n_embd,))
            x = x + self.bpe_rank_scale * rb
        x = F.rms_norm(x, (x.size(-1),), self.final_readout_gain)
        x0 = x
        # value embeddings shared across blocks (value-residual learning)
        ve = self.transformer.vte(idx)

        # block_mask may be a LIST of per-layer block_masks (the stitch-native window
        # pyramid) or a single mask (legacy uniform). Normalize to a per-layer list.
        if isinstance(block_mask, (list, tuple)):
            masks = block_mask
        else:
            masks = [block_mask] * self.n_layer

        # U-Net: encoder stores activations; decoder adds them back via learnable skip weights
        skip_connections = []
        regional_vr = None
        cldiff_src = None
        for i in range(self.num_encoder_layers):
            x, regional_vr, cldiff_src = self.transformer.h[i](x, block_mask=masks[i], ve=ve, x0=x0,
                                                               age_bucket=age_bucket, regional_vr=regional_vr,
                                                               cldiff_src=cldiff_src)
            skip_connections.append(x)
        for i in range(self.num_decoder_layers):
            x = x + self.skip_weights[i] * skip_connections.pop()
            li = self.num_encoder_layers + i
            x, regional_vr, cldiff_src = self.transformer.h[li](x, block_mask=masks[li], ve=ve, x0=x0,
                                                                age_bucket=age_bucket, regional_vr=regional_vr,
                                                                cldiff_src=cldiff_src)

        x = F.rms_norm(x, (x.size(-1),))
        if self.bpe_rank_readout_gain is not None:
            gain = 1.0 + args.bpe_rank_readout_bound * torch.tanh(self.bpe_rank_readout_gain[rank_bucket])
            x = x * gain.unsqueeze(-1).to(x.dtype)

        if targets is not None:
            if self.training:
                # Fused softcap + per-row BPE-rank gain + CE. Training keeps the
                # memory-saving fused path; validation below uses the upstream eval
                # pattern of materialized fp32 logits plus F.cross_entropy.
                z = fp8_linear(x, self.lm_head.weight)
                flat_z = z.view(-1, z.size(-1))
                flat_targets = targets.view(-1)
                if self.bpe_rank_softcap_delta is not None:
                    g = 1.0 + args.bpe_rank_softcap_bound * torch.tanh(
                        self.bpe_rank_softcap_delta[rank_bucket])
                    g = g.reshape(-1).float().contiguous()
                else:
                    g = torch.ones(flat_z.size(0), dtype=torch.float32, device=flat_z.device)
                loss = softcap_cross_entropy(flat_z, g, flat_targets, args.logit_softcap)
                logits = z
            else:
                logits = F.linear(x, self.lm_head.weight)
                logits = logits.float()
                logits = self._apply_logit_softcap(logits, rank_bucket)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    targets.view(-1),
                    reduction="none",
                ).view_as(targets)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            logits = logits.float() # use tf32/fp32 for logits
            logits = self._apply_logit_softcap(logits, rank_bucket[:, [-1]])
            loss = None

        # there are performance reasons why not returning logits is prudent, if not needed
        if not return_logits:
            logits = None

        return logits, loss

# -----------------------------------------------------------------------------
# Our own simple Distributed Data Loader

def _peek_data_shard(filename):
    # only reads the header, returns header data
    with open(filename, "rb") as f:
        # first read the header, which is 256 int32 integers (4 bytes each)
        header = np.frombuffer(f.read(256*4), dtype=np.int32)
    if header[0] != 20240520:
        print("ERROR: magic number mismatch in the data .bin file!")
        print("---> HINT: Are you passing in a correct file with --input_bin?")
        print("---> HINT: Dataset encoding changed recently, re-run data prepro or refer again to README")
        print("---> HINT: For example re-run: `python dev/data/tinyshakespeare.py`, then re-try")
        exit(1)
    assert header[1] == 1, "unsupported version"
    ntok = header[2] # number of tokens (claimed)
    return ntok # for now just return the number of tokens

def _load_data_shard(filename, load_dtype=np.uint16):
    with open(filename, "rb") as f:
        # first read the header, which is 256 int32 integers (4 bytes each)
        header = np.frombuffer(f.read(256*4), dtype=np.int32)
        assert header[0] == 20240520, "magic number mismatch in the data .bin file"
        assert header[1] == 1, "unsupported version"
        ntok = header[2] # number of tokens (claimed)
        # the rest of it are tokens, stored as uint16
        tokens = np.frombuffer(f.read(), dtype=np.uint16)
    assert len(tokens) == ntok, "number of tokens read does not match header?"
    if load_dtype != np.uint16:
        tokens = tokens.astype(load_dtype, copy=True)
    return tokens

class DistributedDataLoader:
    def __init__(self, filename_pattern, B, T, process_rank, num_processes,
                 preload_shards=0, preload_int64=False):
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.B = B
        self.T = T

        # glob files that match the pattern
        self.files = sorted(glob.glob(filename_pattern))
        assert len(self.files) > 0, f"did not find any files that match the pattern {filename_pattern}"

        # load and validate all data shards, count number of tokens in total
        ntok_total = 0
        for fname in self.files:
            shard_ntok = _peek_data_shard(fname)
            assert shard_ntok >= num_processes * B * T + 1
            ntok_total += int(shard_ntok)
        self.ntok_total = ntok_total
        self.preloaded = {}
        if preload_shards > 0:
            load_dtype = np.int64 if preload_int64 else np.uint16
            for shard_idx, fname in enumerate(self.files[:preload_shards]):
                self.preloaded[shard_idx] = _load_data_shard(fname, load_dtype=load_dtype)

        # kick things off
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = self.preloaded.get(self.current_shard)
        if self.tokens is None:
            self.tokens = _load_data_shard(self.files[self.current_shard])

    def advance(self): # advance to next data shard
        self.current_shard = (self.current_shard + 1) % len(self.files)
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = self.preloaded.get(self.current_shard)
        if self.tokens is None:
            self.tokens = _load_data_shard(self.files[self.current_shard])

    def next_batch(self):
        B = self.B
        T = self.T
        buf = self.tokens[self.current_position : self.current_position+B*T+1]
        if buf.dtype == np.int64:
            buf = torch.from_numpy(buf)
        else:
            buf = torch.tensor(buf.astype(np.int32), dtype=torch.long)
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        # advance current position and load next shard if necessary
        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.advance()
        return x.cuda(), y.cuda()

# -----------------------------------------------------------------------------
# int main

@dataclass
class Hyperparameters:
    # data hyperparams
    input_bin : str = os.path.join(os.environ.get("DATA_PATH", "."), 'data/fineweb10B/fineweb_train_*.bin') # input .bin to train on
    input_val_bin : str = os.path.join(os.environ.get("DATA_PATH", "."), 'data/fineweb10B/fineweb_val_*.bin') # input .bin to eval validation loss on
    # optimization hyperparams
    batch_size : int = 8*64 # max batch size, in sequences (T doubled -> seqs halved to match tokens/step)
    device_batch_size : int = 32 # per-device seqs (halved for T=2048 so B*T activation footprint == base)
    sequence_length : int = 2048 # long context; sliding window keeps attention affordable
    n_head : int = 4 # NARROW: 4 heads x head_dim128 = attn_dim 512 < 768 (fewer FLOPs/step)
    head_dim : int = 128 # head_dim fixed 128 (fast flex path)
    num_iterations : int = 682
    learning_rate : float = 0.0118
    warmup_iters : int = 0
    warmdown_iters : int = 490 # long linear warmdown tail
    weight_decay : float = 0
    # decoupled weight-decay on the Muon hidden matrices / embeddings / head
    wd_hidden : float = 0.02
    wd_embed  : float = 0.005
    wd_head   : float = 0.05
    # gradient-accumulation sub-stepping. Each microbatch's gradient drives its own full
    # Muon update (N sub-steps per loop iteration) while AdamW-owned params see one averaged
    # batch update. Momentum carries across sub-steps. The LR schedule stays indexed by loop step.
    late_accumulation_steps : int = 2
    muon_substep2_momentum_delta : float = 0.03 # ramped second-Muon-substep momentum offset
    adamw_loop_lr_mult : float = 1.5 # one-sync AdamW update
    owner_routed_muon_comm : bool = True
    owner_routed_reduce_average : bool = True
    # n-gram input embeddings
    ngram_hash_size : int = 1 << 19   # 2^19 bigram table + bf16 sync
    ngram_orders : tuple = (2,)       # bigram-only
    ngram_lr_mult : float = 1.0       # conservative LR on hashed tables to avoid destabilizing
    ngram_gate_lr_mult : float = 6.0  # fast-start the zero-init scalar n-gram gate
    # train the big n-gram table rank-local, with periodic parameter FedAvg and
    # full bf16 grad sync restored for the warmdown.
    ngram_local_sgd : bool = True
    ngram_local_avg_interval : int = 8  # steps between local-SGD parameter averages
    logit_softcap : float = 24.0      # logit soft-cap
    embed_lr_mult : float = 10.0       # embedding LR multiplier
    final_gain_lr_mult : float = 3.0  # fast-start the no-op final readout gain
    doc_age_value_lr_mult : float = 6.0 # LR multiplier for the per-block/per-head doc-age value-blend deltas
    regional_vr_lr_mult : float = 6.0  # fast-start the no-op regional value-residual blend
    bpe_rank_lr_mult : float = 6.0     # fast-start the no-op BPE-rank bucket gates
    bpe_rank_readout_bound : float = 0.10 # bounded current-token bucket readout calibration
    bpe_rank_softcap : bool = True
    bpe_rank_softcap_bound : float = 0.50 # per-current-token BPE-rank outer cap multiplier
    bpe_rank_softcap_lr_mult : float = 6.0
    resgov_targets : tuple = ("attn",)
    resgov_layers : tuple = (3, 7, 11)
    resgov_cap_init : float = 1.0
    resgov_cap_floor : float = 1.0
    resgov_age_bound : float = 0.15
    resgov_lr_mult : float = 6.0
    attn_out_norm_layers : tuple = (0, 1, 2, 4, 5, 6, 8, 9, 10)
    attn_out_norm_tie : str = "all"
    attn_out_norm_layer_delta : bool = True
    attn_out_norm_delta_scale : float = 0.10
    attn_out_norm_lr_mult : float = 6.0
    cldiff_source_layer : int = 7
    cldiff_source_layers : tuple = ()
    cldiff_layers : tuple = (11,)
    cldiff_lr_mult : float = 12.0  # LR multiplier for the cross-layer-diff lambda
    cldiff_adjacent : bool = False
    cldiff_detach : bool = False
    cldiff_scalar : bool = False
    # evaluation and logging hyperparams
    val_loss_every : int = 0 # every how many steps to evaluate val loss? 0 for only at the end
    val_tokens : int = 10485760 # how many tokens of validation data? it's important to keep this fixed for consistent comparisons
    save_every : int = 0 # every how many steps to save the checkpoint? 0 for only at the end
    train_preload_shards : int = 64
    train_preload_int64 : bool = False
args = Hyperparameters()

# set up DDP (distributed data parallel). torchrun sets this env variable
assert torch.cuda.is_available()
dist.init_process_group(backend='nccl')
ddp_rank = int(os.environ['RANK'])
ddp_local_rank = int(os.environ['LOCAL_RANK'])
ddp_world_size = int(os.environ['WORLD_SIZE'])
device = f'cuda:{ddp_local_rank}'
torch.cuda.set_device(device)
print(f"using device: {device}")
master_process = (ddp_rank == 0) # this process will do logging, checkpointing etc.
if master_process:
    print(f"GPU: {torch.cuda.get_device_name()} x{ddp_world_size}", flush=True)

# convenience variables
B, T = args.device_batch_size, args.sequence_length
# calculate the number of steps to take in the val loop.
assert args.val_tokens % (B * T * ddp_world_size) == 0
val_steps = args.val_tokens // (B * T * ddp_world_size)
# calculate the steps of gradient accumulation required to attain the desired global batch size.
assert args.batch_size % (B * ddp_world_size) == 0
max_train_accumulation_steps = args.batch_size // (B * ddp_world_size)
assert args.late_accumulation_steps <= max_train_accumulation_steps

# load tokens
train_loader = DistributedDataLoader(args.input_bin, B, T, ddp_rank, ddp_world_size,
                                     preload_shards=args.train_preload_shards,
                                     preload_int64=args.train_preload_int64)
val_loader = DistributedDataLoader(args.input_val_bin, B, T, ddp_rank, ddp_world_size)
if master_process:
    print(f"Training DataLoader: total number of tokens: {train_loader.ntok_total} across {len(train_loader.files)} files")
    print(f"Validation DataLoader: total number of tokens: {val_loader.ntok_total} across {len(val_loader.files)} files")
    print(f"Training DataLoader preloaded shards: {len(train_loader.preloaded)} int64={args.train_preload_int64}", flush=True)
    print(f"Document-causal FlexAttention enabled with EOT token {EOT_TOKEN}", flush=True)

# there are only 50257 unique GPT-2 tokens; we extend to nearest multiple of 128 for efficiency. suggested to me by @Grad62304977.
# this originates from Karpathy's experiments.
num_vocab = 50304
model = GPT(GPTConfig(vocab_size=num_vocab, n_layer=12, n_head=args.n_head, head_dim=args.head_dim, n_embd=768,
                     ngram_hash_size=args.ngram_hash_size, ngram_orders=args.ngram_orders,
                     bpe_rank_softcap=args.bpe_rank_softcap,
                     doc_age_value_buckets=len(DOC_AGE_BUCKET_BOUNDS) + 1,
                     resgov_targets=args.resgov_targets, resgov_layers=args.resgov_layers,
                     resgov_cap_init=args.resgov_cap_init, resgov_cap_floor=args.resgov_cap_floor,
                     resgov_age_buckets=len(DOC_AGE_BUCKET_BOUNDS) + 1,
                     resgov_age_bound=args.resgov_age_bound,
                     attn_out_norm_layers=args.attn_out_norm_layers,
                     attn_out_norm_tie=args.attn_out_norm_tie,
                     attn_out_norm_layer_delta=args.attn_out_norm_layer_delta,
                     attn_out_norm_delta_scale=args.attn_out_norm_delta_scale,
                     cldiff_source_layer=args.cldiff_source_layer,
                     cldiff_source_layers=args.cldiff_source_layers,
                     cldiff_layers=args.cldiff_layers,
                     cldiff_lr_mult=args.cldiff_lr_mult,
                     cldiff_adjacent=args.cldiff_adjacent,
                     cldiff_detach=args.cldiff_detach,
                     cldiff_scalar=args.cldiff_scalar))
model = model.cuda()
# NOTE: upstream set `config.coordinate_descent_tuning = True` here; removed because
# it triggers a multi-minute compile on modern PyTorch.
model = torch.compile(model)
# HEAD-IN-GRAPH CUDA-graph capture. DDP's reducer stashes AccumulateGrad node refs
# whose streams mismatch manual torch.cuda.graph() capture, so we DROP DDP and do
# data-parallel synchronization MANUALLY: broadcast all params/buffers from rank0 once at
# init, then ONE flat all_reduce(AVG) over the gradient flat-buffer after each backward.
# `model` is therefore the bare compiled module here (NOT a DDP wrapper); raw_model is the
# underlying GPT. This keeps the math bit-identical to DDP (sum->avg of per-rank grads)
# while making the train step capturable as a single CUDA graph.
raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
# Manual parameter/buffer broadcast from rank 0 so every rank starts from identical weights
# (DDP did this internally). Buffers (rotary caches, ngram_mults, scheduling buffers) too.
if ddp_world_size > 1:
    with torch.no_grad():
        for p in raw_model.parameters():
            dist.broadcast(p.data, src=0)
        for b in raw_model.buffers():
            dist.broadcast(b.data, src=0)
# A no_sync() shim so the existing training-loop accumulation code (model.no_sync()) is a
# no-op: with manual grad all_reduce there is no per-microbatch DDP sync to defer.
import contextlib
def _no_sync():
    return contextlib.nullcontext()
model.no_sync = _no_sync
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)

# init the optimizer(s)
# Route params: Muon handles the 2D hidden matrices in transformer.h; AdamW handles the
# (now untied) head, the token + value embeddings, and all scalar/1D params (skip weights,
# block lambdas, attention value-mix lambdas).
hidden_matrix_params = [p for p in raw_model.transformer.h.parameters() if p.ndim == 2]
regional_vr_params   = [p for n, p in raw_model.transformer.h.named_parameters() if "regional_vr_lambda" in n]
regional_vr_ids      = {id(p) for p in regional_vr_params}
resgov_params        = [p for n, p in raw_model.transformer.h.named_parameters() if "resgov_" in n]
resgov_ids           = {id(p) for p in resgov_params}
attn_out_norm_params = [p for n, p in raw_model.transformer.h.named_parameters() if "attn_out_norm_" in n]
attn_out_norm_ids    = {id(p) for p in attn_out_norm_params}
cldiff_params        = [p for n, p in raw_model.transformer.h.named_parameters() if "cldiff_lambda" in n]
cldiff_ids           = {id(p) for p in cldiff_params}
scalar_params        = [p for p in raw_model.transformer.h.parameters()
                        if p.ndim < 2 and id(p) not in regional_vr_ids and id(p) not in resgov_ids
                        and id(p) not in attn_out_norm_ids and id(p) not in cldiff_ids]
embed_params         = [raw_model.transformer.wte.weight, raw_model.transformer.vte.weight]
head_params          = [raw_model.lm_head.weight]
other_params         = [raw_model.skip_weights]
final_gain_params    = [raw_model.final_readout_gain]
age_value_params     = [p for n, p in raw_model.transformer.h.named_parameters() if "age_value_delta" in n]
# hashed n-gram embedding tables train at the embedding LR (modded-nanogpt convention);
# the zero-init n-gram projection trains at base LR.
ngram_emb_params     = []
ngram_other_params   = []
if getattr(raw_model, "ngram_emb", None) is not None:
    for emb in raw_model.ngram_emb:
        ngram_emb_params += list(emb.parameters())
    ngram_other_params = [raw_model.ngram_scale]  # cheap learnable gate (replaces the 768x768 proj)
bpe_rank_params      = []
if getattr(raw_model, "bpe_rank_emb", None) is not None:
    bpe_rank_params += list(raw_model.bpe_rank_emb.parameters())
    bpe_rank_params.append(raw_model.bpe_rank_scale)
if getattr(raw_model, "bpe_rank_readout_gain", None) is not None:
    bpe_rank_params.append(raw_model.bpe_rank_readout_gain)
bpe_rank_softcap_params = []
if getattr(raw_model, "bpe_rank_softcap_delta", None) is not None:
    bpe_rank_softcap_params.append(raw_model.bpe_rank_softcap_delta)

# Embeddings train best at a higher LR than the head (modded-nanogpt convention).
adam_groups = [
    dict(params=head_params,   lr=args.learning_rate,                       weight_decay=args.wd_head),
    dict(params=embed_params,  lr=args.learning_rate * args.embed_lr_mult,  weight_decay=args.wd_embed),
    dict(params=final_gain_params, lr=args.learning_rate * args.final_gain_lr_mult, weight_decay=0.0),
    dict(params=age_value_params, lr=args.learning_rate * args.doc_age_value_lr_mult, weight_decay=0.0),
    dict(params=regional_vr_params, lr=args.learning_rate * args.regional_vr_lr_mult, weight_decay=0.0),
    dict(params=resgov_params, lr=args.learning_rate * args.resgov_lr_mult, weight_decay=0.0),
    dict(params=attn_out_norm_params, lr=args.learning_rate * args.attn_out_norm_lr_mult, weight_decay=0.0),
    dict(params=scalar_params, lr=args.learning_rate,                       weight_decay=0.0),
    dict(params=other_params,  lr=args.learning_rate,                       weight_decay=0.0),
]
if cldiff_params:
    adam_groups.append(dict(params=cldiff_params, lr=args.learning_rate * args.cldiff_lr_mult, weight_decay=0.0))
if ngram_emb_params:
    adam_groups.append(dict(params=ngram_emb_params, lr=args.learning_rate * args.ngram_lr_mult, weight_decay=args.wd_embed))
if ngram_other_params:
    adam_groups.append(dict(params=ngram_other_params, lr=args.learning_rate * args.ngram_gate_lr_mult, weight_decay=0.0))
if bpe_rank_params:
    adam_groups.append(dict(params=bpe_rank_params, lr=args.learning_rate * args.bpe_rank_lr_mult, weight_decay=0.0))
if bpe_rank_softcap_params:
    adam_groups.append(dict(params=bpe_rank_softcap_params, lr=args.learning_rate * args.bpe_rank_softcap_lr_mult, weight_decay=0.0))
optimizer1 = torch.optim.AdamW(adam_groups, betas=(0.9, 0.95), weight_decay=args.weight_decay, fused=True)
optimizer2 = Muon(hidden_matrix_params, lr=0.1*args.learning_rate, momentum=0.95,
                  rank=ddp_rank, world_size=ddp_world_size, weight_decay=args.wd_hidden)
optimizers = [optimizer1, optimizer2]
# learning rate decay scheduler (linear warmup and warmdown)
def get_lr(it):
    assert it <= args.num_iterations
    # 1) linear warmup for warmup_iters steps
    if it < args.warmup_iters:
        return (it+1) / args.warmup_iters
    # 2) constant lr for a while
    elif it < args.num_iterations - args.warmdown_iters:
        return 1.0
    # 3) linear warmdown
    else:
        decay_ratio = (args.num_iterations - it) / args.warmdown_iters
        return decay_ratio
schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, get_lr) for opt in optimizers]

# -----------------------------------------------------------------------------
class FlatGradAverager:
    # optional compress_dtype (e.g. torch.bfloat16) halves the all_reduce traffic for the
    # huge n-gram table. We keep p.grad in its original fp32 (copy the compressed buffer back into
    # the fp32 grads after the reduce) so the fused AdamW step + fp32 params/state are unchanged --
    # only the inter-GPU transport precision drops.
    def __init__(self, params, compress_dtype=None):
        self.params = [p for p in params if p.requires_grad]
        self.active_params = None
        self.flat = None
        self.views = None
        self.use_foreach_copy = True
        self.compress_dtype = compress_dtype

    def _build(self):
        active = [p for p in self.params if p.grad is not None]
        if not active:
            return False
        grads = [p.grad for p in active]
        total = sum(g.numel() for g in grads)
        dt = self.compress_dtype if self.compress_dtype is not None else grads[0].dtype
        self.flat = torch.empty(total, dtype=dt, device=grads[0].device)
        self.views = []
        offset = 0
        for g in grads:
            n = g.numel()
            self.views.append(self.flat[offset:offset + n].view_as(g))
            offset += n
        self.active_params = active
        return True

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def average_(self, world_size):
        if self.flat is None and not self._build():
            return
        grads = [p.grad for p in self.active_params]
        if any(g is None for g in grads):
            self.flat = None
            if not self._build():
                return
            grads = [p.grad for p in self.active_params]
        if self.use_foreach_copy:
            try:
                torch._foreach_copy_(self.views, grads)  # fp32 grad -> (maybe bf16) flat view
            except Exception:
                self.use_foreach_copy = False
        if not self.use_foreach_copy:
            for dst, src in zip(self.views, grads):
                dst.copy_(src)
        if world_size > 1:
            dist.all_reduce(self.flat, op=dist.ReduceOp.AVG)
        if self.compress_dtype is not None:
            # copy the reduced (compressed) result BACK into the original fp32 grad tensors
            if self.use_foreach_copy:
                try:
                    torch._foreach_copy_(grads, self.views)
                except Exception:
                    for dst, src in zip(grads, self.views):
                        dst.copy_(src)
            else:
                for dst, src in zip(grads, self.views):
                    dst.copy_(src)
        else:
            for p, view in zip(self.active_params, self.views):
                p.grad = view

    def scale_(self, scale):
        if self.compress_dtype is not None:
            # grads were copied back to fp32 in average_(); scale those directly
            if self.active_params is not None:
                grads = [p.grad for p in self.active_params if p.grad is not None]
                if grads:
                    torch._foreach_mul_(grads, scale)
        elif self.flat is not None:
            self.flat.mul_(scale)

class OwnerRoutedHiddenSync:
    def __init__(self, params, rank, world_size, average=True):
        self.params = [p for p in params if p.requires_grad]
        self.rank = rank
        self.world_size = world_size
        self.average = average
        self.owner_indices = [[i for i in range(len(self.params)) if i % world_size == r]
                              for r in range(world_size)]
        self.owner_offsets = [{} for _ in range(world_size)]
        self.owner_lengths = []
        for r, idxs in enumerate(self.owner_indices):
            off = 0
            for i in idxs:
                self.owner_offsets[r][i] = off
                off += self.params[i].numel()
            self.owner_lengths.append(off)
        self.shard_numel = max(self.owner_lengths) if self.owner_lengths else 0
        self.grad_send = None
        self.grad_recv = None
        self.update_send = None
        self.update_gather = None
        self.grad_dtype = None
        self.device = None

    def _ensure_buffers(self, dtype, device):
        if self.grad_send is not None and self.grad_dtype == dtype and self.device == device:
            return
        total = self.shard_numel * self.world_size
        self.grad_send = torch.empty(total, dtype=dtype, device=device)
        self.grad_recv = torch.empty(self.shard_numel, dtype=dtype, device=device)
        self.update_send = torch.empty(self.shard_numel, dtype=torch.bfloat16, device=device)
        self.update_gather = torch.empty(total, dtype=torch.bfloat16, device=device)
        self.grad_dtype = dtype
        self.device = device

    def reduce_to_owner_(self):
        grads = [p.grad for p in self.params]
        if any(g is None for g in grads):
            raise RuntimeError("OwnerRoutedHiddenSync expected every hidden matrix to have a gradient")
        dtype = grads[0].dtype
        device = grads[0].device
        self._ensure_buffers(dtype, device)
        for r, idxs in enumerate(self.owner_indices):
            base = r * self.shard_numel
            offsets = self.owner_offsets[r]
            for i in idxs:
                g = grads[i]
                n = g.numel()
                self.grad_send[base + offsets[i]:base + offsets[i] + n].copy_(g.reshape(-1))
        if self.world_size > 1:
            dist.reduce_scatter_tensor(self.grad_recv, self.grad_send, op=dist.ReduceOp.SUM)
            if self.average:
                self.grad_recv.mul_(1.0 / self.world_size)
        else:
            self.grad_recv.copy_(self.grad_send[:self.shard_numel])
        return self

    def owner_grad_view(self, i):
        off = self.owner_offsets[self.rank][i]
        p = self.params[i]
        return self.grad_recv[off:off + p.numel()].view_as(p)

    def zero_update_send(self):
        # Padding is never read; every real owned segment is overwritten before all_gather.
        pass

    def store_owned_update(self, i, update):
        off = self.owner_offsets[self.rank][i]
        self.update_send[off:off + update.numel()].copy_(update.reshape(-1))

    def gather_updates(self):
        if self.world_size > 1:
            dist.all_gather_into_tensor(self.update_gather, self.update_send)
            return self.update_gather
        self.update_gather[:self.shard_numel].copy_(self.update_send)
        return self.update_gather

    def update_view(self, i, gathered):
        owner = i % self.world_size
        off = owner * self.shard_numel + self.owner_offsets[owner][i]
        p = self.params[i]
        return gathered[off:off + p.numel()].view_as(p)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

all_params = list(raw_model.parameters())
manual_grad_averager = FlatGradAverager(all_params)
hidden_grad_averager = FlatGradAverager(hidden_matrix_params)
hidden_owner_sync = OwnerRoutedHiddenSync(
    hidden_matrix_params, ddp_rank, ddp_world_size, average=args.owner_routed_reduce_average
) if args.owner_routed_muon_comm else None
adamw_step_params = [p for group in optimizer1.param_groups for p in group["params"]]
# Split the huge n-gram table grads into their own bf16-compressed all_reduce; the
# rest of the AdamW grads (head/embeds/scalars, Zipfian rare-row sensitive) stay fp32-synced.
_ngram_emb_set = set(id(p) for p in ngram_emb_params)
ngram_avg_params = [p for p in adamw_step_params if id(p) in _ngram_emb_set]
rest_adamw_params = [p for p in adamw_step_params if id(p) not in _ngram_emb_set]
NGRAM_BF16_SYNC = (os.environ.get("W591_NGRAM_BF16", "1") == "1") and len(ngram_avg_params) > 0
if NGRAM_BF16_SYNC:
    adamw_grad_averager = FlatGradAverager(rest_adamw_params)
    ngram_grad_averager = FlatGradAverager(ngram_avg_params, compress_dtype=torch.bfloat16)
else:
    adamw_grad_averager = FlatGradAverager(adamw_step_params)
    ngram_grad_averager = None
NGRAM_LOCAL_SGD = bool(args.ngram_local_sgd) and len(ngram_avg_params) > 0
ngram_warmdown_start = args.num_iterations - args.warmdown_iters

def ngram_local_phase(step):
    return NGRAM_LOCAL_SGD and step < ngram_warmdown_start

@torch.no_grad()
def average_ngram_params():
    if ddp_world_size <= 1:
        return
    for p in ngram_avg_params:
        dist.all_reduce(p.data, op=dist.ReduceOp.AVG)

@torch.no_grad()
def average_ngram_optimizer_state():
    if ddp_world_size <= 1:
        return
    for p in ngram_avg_params:
        state = optimizer1.state.get(p, None)
        if not state:
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            buf = state.get(key, None)
            if torch.is_tensor(buf):
                dist.all_reduce(buf, op=dist.ReduceOp.AVG)

def set_muon_momentum(momentum):
    for group in optimizer2.param_groups:
        group['momentum'] = momentum

def hidden_muon_step():
    if hidden_owner_sync is not None:
        hidden_owner_sync.reduce_to_owner_()
        optimizer2.step_owner_routed(hidden_owner_sync)
        hidden_owner_sync.zero_grad()
    else:
        hidden_grad_averager.average_(ddp_world_size)
        optimizer2.step()
        hidden_grad_averager.zero_grad()

def clear_averager(avg):
    if avg is None:
        return
    avg.zero_grad()
    avg.active_params = None
    avg.flat = None
    avg.views = None

def adamw_step_after_accum(n_micro, step):
    adamw_grad_averager.average_(ddp_world_size)
    adamw_grad_averager.scale_(1.0 / n_micro)
    if ngram_grad_averager is not None:  # bf16-compressed sync of the big n-gram table
        if ngram_local_phase(step):
            grads = [p.grad for p in ngram_avg_params if p.grad is not None]
            if grads:
                torch._foreach_mul_(grads, 1.0 / n_micro)
        else:
            ngram_grad_averager.average_(ddp_world_size)
            ngram_grad_averager.scale_(1.0 / n_micro)
    if args.adamw_loop_lr_mult != 1.0:
        for group in optimizer1.param_groups:
            group['lr'] *= args.adamw_loop_lr_mult
    optimizer1.step()
    if args.adamw_loop_lr_mult != 1.0:
        for group in optimizer1.param_groups:
            group['lr'] /= args.adamw_loop_lr_mult
    adamw_grad_averager.zero_grad()
    if ngram_grad_averager is not None:
        ngram_grad_averager.zero_grad()

# begin logging
if master_process:
    run_id = str(uuid.uuid4())
    logdir = 'logs/%s/' % run_id
    os.makedirs(logdir, exist_ok=True)
    logfile = 'logs/%s.txt' % run_id
    # create the log file
    with open(logfile, "w") as f:
        # begin the log by printing this file (the Python code)
        f.write(code + '\n')
        f.write('='*100 + '\n')
        # log information about the hardware/software environment this is running on
        import triton
        f.write(f"Running Python {sys.version}\n")
        f.write(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}\n")
        f.write(f"Running Triton version {triton.__version__}\n")
        # and print the full `nvidia-smi` to file
        import subprocess
        result = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        f.write(f'{result.stdout}\n')
        f.write('='*100 + '\n')

# --------------- COMPILE WARMUP (UNTIMED) -----------------
warmup_steps = 10
initial_state = dict(model=copy.deepcopy(raw_model.state_dict()),
                     optimizers=[copy.deepcopy(opt.state_dict()) for opt in optimizers])
train_loader.reset()
val_loader.reset()
for _ in range(warmup_steps):
    model.eval()
    xv, yv = val_loader.next_batch()
    block_mask_val, age_bucket_val = create_doc_causal_block_mask_and_age_bucket(xv)
    with torch.no_grad(), ctx:
        model(xv, block_mask_val, yv, age_bucket=age_bucket_val, return_logits=False)

    model.train()
    train_accumulation_steps = args.late_accumulation_steps
    for _i in range(1, train_accumulation_steps + 1):
        set_muon_momentum(0.85)
        xw, yw = train_loader.next_batch()
        block_mask, age_bucket = create_doc_causal_block_mask_and_age_bucket(xw)
        with ctx:
            _, loss = model(xw, block_mask, yw, age_bucket=age_bucket, return_logits=False)
        loss.backward()
        hidden_muon_step()
    adamw_step_after_accum(train_accumulation_steps, 0)

raw_model.load_state_dict(initial_state["model"])
for opt, state in zip(optimizers, initial_state["optimizers"]):
    opt.load_state_dict(state)
for avg in (manual_grad_averager, hidden_grad_averager, adamw_grad_averager, ngram_grad_averager):
    clear_averager(avg)
model.zero_grad(set_to_none=True)
del initial_state
val_loader.reset()
train_loader.reset()
x, y = train_loader.next_batch()

training_time_ms = 0
# start the clock (compile is already done above, so the timer measures only training)
torch.cuda.synchronize()
t0 = time.perf_counter()
# begin training
for step in range(args.num_iterations + 1):
    last_step = (step == args.num_iterations)

    # once in a while evaluate the validation dataset
    if (last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0)):
        # stop the clock
        torch.cuda.synchronize()
        training_time_ms += 1000 * (time.perf_counter() - t0)
        # run validation batches
        model.eval()
        val_loader.reset()
        val_loss = 0.0
        for _ in range(val_steps):
            x_val, y_val = val_loader.next_batch()
            block_mask_val, age_bucket_val = create_doc_causal_block_mask_and_age_bucket(x_val)
            with torch.no_grad(), ctx:
                _, loss = model(x_val, block_mask_val, y_val, age_bucket=age_bucket_val, return_logits=False)
                val_loss += loss.mean()
                del loss
        dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
        val_loss /= val_steps
        # log val loss to console and to logfile
        if master_process:
            print(f'step:{step}/{args.num_iterations} val_loss:{val_loss:.4f} train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/max(step, 1):.2f}ms')
            with open(logfile, "a") as f:
                f.write(f'step:{step}/{args.num_iterations} val_loss:{val_loss:.4f} train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/max(step, 1):.2f}ms\n')
        # start the clock again
        torch.cuda.synchronize()
        t0 = time.perf_counter()

    if master_process and (last_step or (args.save_every > 0 and step % args.save_every == 0)):
        # stop the clock
        torch.cuda.synchronize()
        training_time_ms += 1000 * (time.perf_counter() - t0)
        # save the state of the training process
        log = dict(step=step, code=code, model=raw_model.state_dict(), optimizers=[opt.state_dict() for opt in optimizers])
        torch.save(log, 'logs/%s/state_step%06d.pt' % (run_id, step))
        # start the clock again
        torch.cuda.synchronize()
        t0 = time.perf_counter()

    # bit confusing: we want to make sure to eval on 0th iteration
    # but also after the very last iteration. so we loop for step <= num_iterations
    # instead of just < num_iterations (one extra due to <=), only to do
    # the validation/sampling one last time, and then we break right here as we're done.
    if last_step:
        break

    # --------------- TRAINING SECTION BEGIN -----------------
    model.train()
    train_accumulation_steps = args.late_accumulation_steps
    # Sub-stepping. Each microbatch's gradient drives its own full optimizer update
    # (N sub-steps per loop iteration). Momentum buffers carry across sub-steps so the
    # trajectory accumulates N real updates. The schedulers advance once per loop iteration
    # (after all sub-steps), so all sub-steps of one loop iteration run at that iteration's
    # LR (set below before the sub-loop).
    frac = min(step / 180, 1)  # Muon momentum warmup horizon (steps)
    base_muon_momentum = (1 - frac) * 0.85 + frac * 0.95
    # keep the trunk's per-microbatch Muon updates, but let AdamW-owned
    # vocab/embed/head/ngram/scalar params see one averaged batch-512 update.
    for i in range(1, train_accumulation_steps+1):
        # offset only the second Muon micro-update's momentum, ramped with the
        # momentum warmup so the first steps stay on the stable path.
        substep_delta = args.muon_substep2_momentum_delta * frac if i == 2 else 0.0
        set_muon_momentum(max(0.0, min(0.999, base_muon_momentum + substep_delta)))
        block_mask, age_bucket = create_doc_causal_block_mask_and_age_bucket(x)
        with ctx:
            _, loss = model(x, block_mask, y, age_bucket=age_bucket, return_logits=False)
            train_loss = loss.detach()
        x, y = train_loader.next_batch()
        loss.backward()
        hidden_muon_step()
    adamw_step_after_accum(train_accumulation_steps, step)
    if ngram_local_phase(step) and args.ngram_local_avg_interval > 0:
        if (step + 1) % args.ngram_local_avg_interval == 0:
            average_ngram_params()
    if NGRAM_LOCAL_SGD and (step + 1) == ngram_warmdown_start:
        average_ngram_params()
        average_ngram_optimizer_state()
    # advance the LR schedule once for this loop iteration (sub-steps already used its LR)
    for sched in schedulers:
        sched.step()
    # --------------- TRAINING SECTION END -------------------

if master_process:
    mem = (f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
           f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB")
    print(mem)
    with open(logfile, "a") as f:
        f.write(mem + '\n')

# -------------------------------------------------------------------------
# clean up nice
dist.destroy_process_group()
