// Copyright 2026 Recursive
// SPDX-License-Identifier: Apache-2.0

// DeepSeek-V3-style group-limited top-K routing as one warp-per-row CUTLASS device functor; bit-packed (score, expert_index) key so a single __reduce_max_sync per top-K iteration decodes both; PDL with the preceding cuBLASLt GEMM.

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cutlass/cutlass.h>
#include <cutlass/device_kernel.h>

#include <cstdint>
#include <tuple>

#ifndef CHECK_CUDA
#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be CUDA")
#endif

namespace {

// All route values are sigmoid + bias + ROUTE_SHIFT >= 0 by construction, so
// __float_as_uint gives a directly orderable key.
constexpr float ROUTE_SHIFT = 16.0f;
constexpr uint32_t TOP8_VALUE_MASK = 0xffffff00u;

CUTLASS_DEVICE uint32_t make_top8_key(uint32_t shifted_route_bits, int expert_idx) {
  return (shifted_route_bits & TOP8_VALUE_MASK) | (uint32_t)(255 - expert_idx);
}

// ---- device-kernel functor implementing route_topk8_norm ----
struct RouteTopk8Op {
  struct Params {
    const __nv_bfloat16* logits;
    int64_t* topk_idx;
    float* topk_w;
    const __nv_bfloat16* bias;
    float scale;
    int T;
  };
  using SharedStorage = char;

  CUTLASS_DEVICE void operator()(Params const& p, SharedStorage&) const {
    // PDL serialization is sufficient; no grid-dependency sync needed here.
    constexpr int E = 256;
    constexpr int G = 8;
    constexpr int PG = 32;
    constexpr int K = 8;
    constexpr unsigned MASK = 0xffffffffu;
    constexpr float NEG_INF = -INFINITY;

    const int warp_in_block = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int row           = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= p.T) return;

    const __nv_bfloat16* row_ptr = p.logits + (int64_t)row * E;
    uint32_t route_bits[G];  // orderable bits of sigmoid + bias + ROUTE_SHIFT
    constexpr float LOG2E = 1.4426950408889634f;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
      const int e = g * PG + lane;
      const float v = __bfloat162float(row_ptr[e]);
      const float s = 1.0f / (1.0f + exp2f(-v * LOG2E));
      const float route = s + __bfloat162float(p.bias[e]) + ROUTE_SHIFT;
      route_bits[g] = __float_as_uint(route);
    }

    float group_scores[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
      const uint32_t vu = route_bits[g];
      const uint32_t firstu = __reduce_max_sync(MASK, vu);
      const uint32_t restu = (vu < firstu) ? vu : 0u;
      const uint32_t secondu = __reduce_max_sync(MASK, restu);
      group_scores[g] = __uint_as_float(firstu) + __uint_as_float(secondu);
    }

    float v0 = NEG_INF, v1 = NEG_INF, v2 = NEG_INF, v3 = NEG_INF;
    int   i0 = 8,        i1 = 9,        i2 = 10,       i3 = 11;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
      const float v = group_scores[g];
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
    uint32_t cval[4];
    int cidx[4];
    cidx[0] = i0 * PG + lane; cval[0] = make_top8_key(route_bits[i0], cidx[0]);
    cidx[1] = i1 * PG + lane; cval[1] = make_top8_key(route_bits[i1], cidx[1]);
    cidx[2] = i2 * PG + lane; cval[2] = make_top8_key(route_bits[i2], cidx[2]);
    cidx[3] = i3 * PG + lane; cval[3] = make_top8_key(route_bits[i3], cidx[3]);

    float my_v = NEG_INF;
    int my_i = E;
    float kth = NEG_INF;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      uint32_t lane_best = cval[0];
      #pragma unroll
      for (int j = 1; j < 4; ++j) {
        const uint32_t v = cval[j];
        if (v > lane_best) lane_best = v;
      }
      const uint32_t best_key = __reduce_max_sync(MASK, lane_best);
      const int best_idx = 255 - (int)(best_key & 0xffu);
      const float best_v = __uint_as_float(best_key & TOP8_VALUE_MASK);

      if (lane == k) {
        my_v = best_v;
        my_i = best_idx;
      }
      if (k == K - 1) kth = best_v;

      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (cidx[j] == best_idx) cval[j] = 0u;
      }
    }

    constexpr unsigned TOPK_MASK = 0xffu;
    if (lane < K) {
      const uint32_t my_key = (my_v > kth ? 0u : (1u << 24)) | (uint32_t)my_i;
      int my_rank = 0;
      #pragma unroll
      for (int src = 0; src < K; ++src) {
        const uint32_t src_key = __shfl_sync(TOPK_MASK, my_key, src);
        if (src_key < my_key) ++my_rank;
      }

      const float unbiased = my_v - ROUTE_SHIFT - __bfloat162float(p.bias[my_i]);
      float sum = unbiased;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(TOPK_MASK, sum, off);
      }
      const float inv = p.scale / sum;
      const int64_t out_base = (int64_t)row * K;
      p.topk_idx[out_base + my_rank] = (int64_t)my_i;
      p.topk_w[out_base + my_rank] = unbiased * inv;
    }
  }
};

template <typename Op>
inline void launch_kernel_pdl(dim3 grid, dim3 block, cudaStream_t stream,
                              typename Op::Params const& params) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  auto st = cudaLaunchKernelEx(&cfg, &cutlass::Kernel<Op>, params);
  TORCH_CHECK(st == cudaSuccess, "PDL launch failed: ", cudaGetErrorString(st));
}

}  // anonymous namespace

std::tuple<torch::Tensor, torch::Tensor> run(
    torch::Tensor hidden_states,
    torch::Tensor weight,
    torch::Tensor expert_bias,
    double routed_scaling_factor) {
  CHECK_CUDA(hidden_states);
  CHECK_CUDA(weight);
  CHECK_CUDA(expert_bias);

  const int T = static_cast<int>(hidden_states.size(0));
  const int H = static_cast<int>(hidden_states.size(1));
  constexpr int E = 256;

  c10::cuda::CUDAGuard guard(hidden_states.device());

  auto opts = hidden_states.options();
  auto logits = at::empty({T, E}, opts.dtype(at::kBFloat16));
  auto topk_idx = at::empty({T, 8}, opts.dtype(at::kLong));
  auto topk_w = at::empty({T, 8}, opts.dtype(at::kFloat));

  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const float alpha = 1.0f, beta = 0.0f;
  cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      E, T, H,
      &alpha,
      weight.data_ptr(), CUDA_R_16BF, H,
      hidden_states.data_ptr(), CUDA_R_16BF, H,
      &beta,
      logits.data_ptr(), CUDA_R_16BF, E,
      CUBLAS_COMPUTE_32F_FAST_16BF, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

  constexpr int WARPS_PER_BLOCK = 2;  // TPB=64, one warp per row.
  constexpr int THREADS         = WARPS_PER_BLOCK * 32;
  const int blocks = (T + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
  auto stream = at::cuda::getCurrentCUDAStream();

  RouteTopk8Op::Params params;
  params.logits = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
  params.topk_idx = topk_idx.data_ptr<int64_t>();
  params.topk_w = topk_w.data_ptr<float>();
  params.bias = reinterpret_cast<const __nv_bfloat16*>(expert_bias.data_ptr<at::BFloat16>());
  params.scale = static_cast<float>(routed_scaling_factor);
  params.T = T;

  launch_kernel_pdl<RouteTopk8Op>(dim3(blocks), dim3(THREADS), stream, params);

  return std::make_tuple(topk_idx, topk_w);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "Group-limited top-k routing (CUTLASS functor + PDL)");
}
