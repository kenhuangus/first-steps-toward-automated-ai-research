// Copyright 2026 Recursive
// SPDX-License-Identifier: Apache-2.0

// Fused Linear-GELU-GRN-Linear: absorbs the GRN affine into W2 on every forward pass; GEMM2 runs as strided-batched cuBLASLt with CUBLASLT_EPILOGUE_BIAS consuming the absorbed bias.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <dlfcn.h>

#include <algorithm>
#include <mutex>
#include <unordered_map>

#define CUBLASLT_CHECK(x)                                                    \
  do {                                                                       \
    auto _st = (x);                                                          \
    TORCH_CHECK(_st == CUBLAS_STATUS_SUCCESS, "cuBLASLt error: ", (int)_st); \
  } while (0)

namespace {

// ========== dlopen sm100 cuBLASLt shim ==========
namespace dyn {

typedef cublasStatus_t (*pf_create)(cublasLtHandle_t*);
typedef cublasStatus_t (*pf_descCreate)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
typedef cublasStatus_t (*pf_descSet)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
typedef cublasStatus_t (*pf_layoutCreate)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
typedef cublasStatus_t (*pf_layoutSet)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t);
typedef cublasStatus_t (*pf_prefCreate)(cublasLtMatmulPreference_t*);
typedef cublasStatus_t (*pf_prefSet)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
typedef cublasStatus_t (*pf_prefDestroy)(cublasLtMatmulPreference_t);
typedef cublasStatus_t (*pf_heuristic)(cublasLtHandle_t, cublasLtMatmulDesc_t,
                                       cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                       cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                       cublasLtMatmulPreference_t, int,
                                       cublasLtMatmulHeuristicResult_t*, int*);
typedef cublasStatus_t (*pf_matmul)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*,
                                    const void*, cublasLtMatrixLayout_t,
                                    const void*, cublasLtMatrixLayout_t,
                                    const void*, const void*, cublasLtMatrixLayout_t,
                                    void*, cublasLtMatrixLayout_t,
                                    const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

struct Fns {
  void* handle = nullptr;
  pf_create create = nullptr;
  pf_descCreate descCreate = nullptr;
  pf_descSet descSet = nullptr;
  pf_layoutCreate layoutCreate = nullptr;
  pf_layoutSet layoutSet = nullptr;
  pf_prefCreate prefCreate = nullptr;
  pf_prefSet prefSet = nullptr;
  pf_prefDestroy prefDestroy = nullptr;
  pf_heuristic heuristic = nullptr;
  pf_matmul matmul = nullptr;
  bool ok = false;
};

inline Fns& fns() { static Fns f; return f; }

inline bool init_lt() {
  Fns& f = fns();
  if (f.ok) return true;
  const char* cands[] = {
    "/usr/local/cuda/lib64/libcublasLt.so.13",
    "/usr/lib/x86_64-linux-gnu/libcublasLt.so.13",
    "libcublasLt.so.13",
    "/usr/local/cuda/lib64/libcublasLt.so.12",
    "/usr/lib/x86_64-linux-gnu/libcublasLt.so.12",
    "libcublasLt.so.12",
    "libcublasLt.so",
  };
  for (auto p : cands) {
    void* h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!h) continue;
    f.handle = h;
    f.create        = (pf_create)        dlsym(h, "cublasLtCreate");
    f.descCreate    = (pf_descCreate)    dlsym(h, "cublasLtMatmulDescCreate");
    f.descSet       = (pf_descSet)       dlsym(h, "cublasLtMatmulDescSetAttribute");
    f.layoutCreate  = (pf_layoutCreate)  dlsym(h, "cublasLtMatrixLayoutCreate");
    f.layoutSet     = (pf_layoutSet)     dlsym(h, "cublasLtMatrixLayoutSetAttribute");
    f.prefCreate    = (pf_prefCreate)    dlsym(h, "cublasLtMatmulPreferenceCreate");
    f.prefSet       = (pf_prefSet)       dlsym(h, "cublasLtMatmulPreferenceSetAttribute");
    f.prefDestroy   = (pf_prefDestroy)   dlsym(h, "cublasLtMatmulPreferenceDestroy");
    f.heuristic     = (pf_heuristic)     dlsym(h, "cublasLtMatmulAlgoGetHeuristic");
    f.matmul        = (pf_matmul)        dlsym(h, "cublasLtMatmul");
    if (f.create && f.descCreate && f.descSet &&
        f.layoutCreate && f.layoutSet && f.prefCreate && f.prefSet && f.prefDestroy &&
        f.heuristic && f.matmul) {
      f.ok = true;
      return true;
    }
    dlclose(h);
    f.handle = nullptr;
  }
  return false;
}

inline cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) {
    Fns& f = fns();
    cublasStatus_t st = f.ok ? f.create(&h) : ::cublasLtCreate(&h);
    (void)st;
  }
  return h;
}

inline cublasStatus_t lt_descCreate(cublasLtMatmulDesc_t* d, cublasComputeType_t c, cudaDataType_t t) {
  return fns().ok ? fns().descCreate(d, c, t) : ::cublasLtMatmulDescCreate(d, c, t);
}
inline cublasStatus_t lt_descSet(cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t a, const void* v, size_t s) {
  return fns().ok ? fns().descSet(d, a, v, s) : ::cublasLtMatmulDescSetAttribute(d, a, v, s);
}
inline cublasStatus_t lt_layoutCreate(cublasLtMatrixLayout_t* l, cudaDataType_t t, uint64_t r, uint64_t c, int64_t ld) {
  return fns().ok ? fns().layoutCreate(l, t, r, c, ld) : ::cublasLtMatrixLayoutCreate(l, t, r, c, ld);
}
inline cublasStatus_t lt_layoutSet(cublasLtMatrixLayout_t l, cublasLtMatrixLayoutAttribute_t a, const void* v, size_t s) {
  return fns().ok ? fns().layoutSet(l, a, v, s) : ::cublasLtMatrixLayoutSetAttribute(l, a, v, s);
}
inline cublasStatus_t lt_prefCreate(cublasLtMatmulPreference_t* p) {
  return fns().ok ? fns().prefCreate(p) : ::cublasLtMatmulPreferenceCreate(p);
}
inline cublasStatus_t lt_prefSet(cublasLtMatmulPreference_t p, cublasLtMatmulPreferenceAttributes_t a, const void* v, size_t s) {
  return fns().ok ? fns().prefSet(p, a, v, s) : ::cublasLtMatmulPreferenceSetAttribute(p, a, v, s);
}
inline cublasStatus_t lt_prefDestroy(cublasLtMatmulPreference_t p) {
  return fns().ok ? fns().prefDestroy(p) : ::cublasLtMatmulPreferenceDestroy(p);
}
inline cublasStatus_t lt_heuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t op,
                                cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
                                cublasLtMatrixLayout_t c, cublasLtMatrixLayout_t d,
                                cublasLtMatmulPreference_t pref, int req,
                                cublasLtMatmulHeuristicResult_t* res, int* ret) {
  return fns().ok
    ? fns().heuristic(h, op, a, b, c, d, pref, req, res, ret)
    : ::cublasLtMatmulAlgoGetHeuristic(h, op, a, b, c, d, pref, req, res, ret);
}
inline cublasStatus_t lt_matmul(cublasLtHandle_t h, cublasLtMatmulDesc_t op,
                             const void* alpha,
                             const void* A, cublasLtMatrixLayout_t Adesc,
                             const void* B, cublasLtMatrixLayout_t Bdesc,
                             const void* beta,
                             const void* C, cublasLtMatrixLayout_t Cdesc,
                             void* D, cublasLtMatrixLayout_t Ddesc,
                             const cublasLtMatmulAlgo_t* algo,
                             void* ws, size_t ws_size, cudaStream_t s) {
  return fns().ok
    ? fns().matmul(h, op, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, ws, ws_size, s)
    : ::cublasLtMatmul(h, op, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, ws, ws_size, s);
}

}  // namespace dyn

static void* g_workspace = nullptr;
static constexpr size_t WORKSPACE_BYTES = 32 * 1024 * 1024;
inline void* get_workspace() {
  if (!g_workspace) cudaMalloc(&g_workspace, WORKSPACE_BYTES);
  return g_workspace;
}

struct LtPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulHeuristicResult_t heur{};
};

struct ScratchBuffers {
  at::Tensor x_h16, w1_h16, b1_h16, sumsq, y_h16, w2_b_h, b_eff, out_2d;
  __half *p_x_h16, *p_w1_h16, *p_b1_h16, *p_y_h16, *p_w2_b_h;
  float *p_sumsq, *p_b_eff, *p_out_2d;
};

struct ShapeState {
  ScratchBuffers sb;
  LtPlan gemm1_plan;
  LtPlan gemm2_plan;
  bool initialized = false;
};

inline ShapeState& get_state(int64_t M, int64_t DIM, int64_t HIDDEN, int64_t B, int64_t HW,
                             const at::TensorOptions& opt_f32) {
  static std::unordered_map<int64_t, ShapeState> cache;
  static std::mutex m;
  int64_t key = (M << 30) ^ (DIM << 15) ^ (B << 5) ^ HIDDEN;
  std::lock_guard<std::mutex> lock(m);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;

  ShapeState& st = cache[key];
  auto opt_h16 = opt_f32.dtype(at::kHalf);

  st.sb.x_h16 = at::empty({M, DIM}, opt_h16);
  st.sb.w1_h16 = at::empty({HIDDEN, DIM}, opt_h16);
  st.sb.b1_h16 = at::empty({HIDDEN}, opt_h16);
  st.sb.sumsq = at::empty({B, HIDDEN}, opt_f32);
  st.sb.y_h16 = at::empty({M, HIDDEN}, opt_h16);
  st.sb.w2_b_h = at::empty({B, DIM, HIDDEN}, opt_h16);
  st.sb.b_eff = at::empty({DIM}, opt_f32);
  st.sb.out_2d = at::empty({M, DIM}, opt_f32);

  st.sb.p_x_h16 = reinterpret_cast<__half*>(st.sb.x_h16.data_ptr());
  st.sb.p_w1_h16 = reinterpret_cast<__half*>(st.sb.w1_h16.data_ptr());
  st.sb.p_b1_h16 = reinterpret_cast<__half*>(st.sb.b1_h16.data_ptr());
  st.sb.p_y_h16 = reinterpret_cast<__half*>(st.sb.y_h16.data_ptr());
  st.sb.p_w2_b_h = reinterpret_cast<__half*>(st.sb.w2_b_h.data_ptr());
  st.sb.p_sumsq = st.sb.sumsq.data_ptr<float>();
  st.sb.p_b_eff = st.sb.b_eff.data_ptr<float>();
  st.sb.p_out_2d = st.sb.out_2d.data_ptr<float>();

  // Use dlopen'd sm100 cuBLASLt handle
  dyn::init_lt();
  auto h = dyn::lt_handle();

  // GEMM1 plan with bias
  {
    auto& plan = st.gemm1_plan;
    CUBLASLT_CHECK(dyn::lt_descCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op_a = CUBLAS_OP_T, op_b = CUBLAS_OP_N;
    dyn::lt_descSet(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    dyn::lt_descSet(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    dyn::lt_descSet(plan.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    cudaDataType_t bdt = CUDA_R_16F;
    dyn::lt_descSet(plan.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt));
    void* bias_ptr = (void*)st.sb.p_b1_h16;
    dyn::lt_descSet(plan.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    dyn::lt_layoutCreate(&plan.la, CUDA_R_16F, DIM, HIDDEN, DIM);
    dyn::lt_layoutCreate(&plan.lb, CUDA_R_16F, DIM, M, DIM);
    dyn::lt_layoutCreate(&plan.lc, CUDA_R_16F, HIDDEN, M, HIDDEN);

    cublasLtMatmulPreference_t pref = nullptr;
    dyn::lt_prefCreate(&pref);
    size_t ws = WORKSPACE_BYTES;
    dyn::lt_prefSet(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t cand[8]; int returned = 0;
    dyn::lt_heuristic(h, plan.op, plan.la, plan.lb, plan.lc, plan.lc, pref, 8, cand, &returned);
    dyn::lt_prefDestroy(pref);
    TORCH_CHECK(returned > 0, "no cuBLASLt heuristic for GEMM1");
    plan.heur = (returned > 1) ? cand[1] : cand[0];
  }

  // Batched GEMM2 plan with bias
  {
    auto& plan = st.gemm2_plan;
    CUBLASLT_CHECK(dyn::lt_descCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op_a = CUBLAS_OP_T, op_b = CUBLAS_OP_N;
    dyn::lt_descSet(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    dyn::lt_descSet(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    dyn::lt_descSet(plan.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    cudaDataType_t bdt = CUDA_R_32F;
    dyn::lt_descSet(plan.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt));
    void* bias_ptr = (void*)st.sb.p_b_eff;
    dyn::lt_descSet(plan.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    dyn::lt_layoutCreate(&plan.la, CUDA_R_16F, HIDDEN, DIM, HIDDEN);
    dyn::lt_layoutCreate(&plan.lb, CUDA_R_16F, HIDDEN, HW, HIDDEN);
    dyn::lt_layoutCreate(&plan.lc, CUDA_R_32F, DIM, HW, DIM);
    int32_t bc = (int32_t)B;
    int64_t sa = DIM*HIDDEN, sb2 = HIDDEN*HW, sc = DIM*HW;
    dyn::lt_layoutSet(plan.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    dyn::lt_layoutSet(plan.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
    dyn::lt_layoutSet(plan.lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    dyn::lt_layoutSet(plan.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb2, sizeof(sb2));
    dyn::lt_layoutSet(plan.lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    dyn::lt_layoutSet(plan.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));

    cublasLtMatmulPreference_t pref = nullptr;
    dyn::lt_prefCreate(&pref);
    size_t ws = WORKSPACE_BYTES;
    dyn::lt_prefSet(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t cand[8]; int returned = 0;
    dyn::lt_heuristic(h, plan.op, plan.la, plan.lb, plan.lc, plan.lc, pref, 8, cand, &returned);
    dyn::lt_prefDestroy(pref);
    TORCH_CHECK(returned > 0, "no cuBLASLt heuristic for GEMM2");
    plan.heur = cand[0];
  }

  st.initialized = true;
  return st;
}

// =============================================================================
// Kernels
// =============================================================================
__global__ void setup_no_w2_kernel(
    const float* __restrict__ x_in, __half* __restrict__ x_out, int64_t nx_8,
    const float* __restrict__ w1_in, __half* __restrict__ w1_out, int64_t nw1_4,
    const float* __restrict__ b1_in, __half* __restrict__ b1_out, int64_t nb1,
    float* __restrict__ sumsq, int64_t n_sumsq) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const float4* x_in4 = reinterpret_cast<const float4*>(x_in);
  int4* x_out4 = reinterpret_cast<int4*>(x_out);
  for (int64_t i = tid; i < nx_8; i += stride) {
    float4 va = x_in4[i*2], vb = x_in4[i*2+1];
    __half2 a01 = __floats2half2_rn(va.x, va.y), a23 = __floats2half2_rn(va.z, va.w);
    __half2 b01 = __floats2half2_rn(vb.x, vb.y), b23 = __floats2half2_rn(vb.z, vb.w);
    int4 packed;
    packed.x = *reinterpret_cast<int*>(&a01); packed.y = *reinterpret_cast<int*>(&a23);
    packed.z = *reinterpret_cast<int*>(&b01); packed.w = *reinterpret_cast<int*>(&b23);
    x_out4[i] = packed;
  }
  const float4* w1_in4 = reinterpret_cast<const float4*>(w1_in);
  uint2* w1_out4 = reinterpret_cast<uint2*>(w1_out);
  for (int64_t i = tid; i < nw1_4; i += stride) {
    float4 v = w1_in4[i];
    __half2 v01 = __floats2half2_rn(v.x, v.y), v23 = __floats2half2_rn(v.z, v.w);
    uint2 packed; packed.x = *reinterpret_cast<uint32_t*>(&v01); packed.y = *reinterpret_cast<uint32_t*>(&v23);
    w1_out4[i] = packed;
  }
  for (int64_t i = tid; i < nb1; i += stride) b1_out[i] = __float2half(b1_in[i]);
  for (int64_t i = tid; i < n_sumsq; i += stride) sumsq[i] = 0.0f;
}

template <int HW_PER_BLOCK, int COL_THREADS, int COLS_PER_THREAD>
__global__ __launch_bounds__(COL_THREADS * HW_PER_BLOCK, (HW_PER_BLOCK > 32 ? 2 : 4))
void gelu_inplace_sumsq_h16_kernel(
    __half* __restrict__ y, float* __restrict__ sumsq, int HW, int HIDDEN) {
  const int pid_b = blockIdx.x, pid_hw = blockIdx.y, pid_c = blockIdx.z;
  const int tid_hw = threadIdx.y, tid_c = threadIdx.x;
  constexpr int CPB = COL_THREADS * COLS_PER_THREAD;
  const int col0 = pid_c * CPB + tid_c * COLS_PER_THREAD;
  const int row = pid_hw * HW_PER_BLOCK + tid_hw;
  if (col0 >= HIDDEN) return;
  float acc[COLS_PER_THREAD];
  #pragma unroll
  for (int i = 0; i < COLS_PER_THREAD; ++i) acc[i] = 0.0f;
  if (row < HW) {
    const int64_t off = (int64_t)pid_b*HW*HIDDEN + (int64_t)row*HIDDEN + col0;
    __half h[COLS_PER_THREAD];
    if (col0+COLS_PER_THREAD <= HIDDEN)
      *reinterpret_cast<int4*>(h) = *reinterpret_cast<const int4*>(y+off);
    else for (int i=0;i<COLS_PER_THREAD;++i) h[i]=(col0+i<HIDDEN)?y[off+i]:__float2half(0.0f);
    #pragma unroll
    for (int i=0;i<COLS_PER_THREAD;++i) {
      float x=__half2float(h[i]), x2=x*x;
      float t=__tanhf(0.7978845608028654f*x*(1.0f+0.044715f*x2));
      float g=0.5f*x*(1.0f+t); acc[i]=g*g; h[i]=__float2half(g);
    }
    if (col0+COLS_PER_THREAD<=HIDDEN)
      *reinterpret_cast<int4*>(y+off)=*reinterpret_cast<const int4*>(h);
    else for(int i=0;i<COLS_PER_THREAD;++i) if(col0+i<HIDDEN) y[off+i]=h[i];
  }
  extern __shared__ float sm[];
  for(int i=0;i<COLS_PER_THREAD;++i) sm[tid_hw*CPB+tid_c*COLS_PER_THREAD+i]=acc[i];
  __syncthreads();
  if(tid_hw==0){
    float total[COLS_PER_THREAD]; for(int i=0;i<COLS_PER_THREAD;++i) total[i]=0.0f;
    for(int r=0;r<HW_PER_BLOCK;++r) for(int i=0;i<COLS_PER_THREAD;++i) total[i]+=sm[r*CPB+tid_c*COLS_PER_THREAD+i];
    for(int i=0;i<COLS_PER_THREAD;++i) if(col0+i<HIDDEN&&total[i]!=0.0f) atomicAdd(sumsq+(int64_t)pid_b*HIDDEN+col0+i,total[i]);
  }
}

template <int ROW_THREADS, int COL_THREADS, int COLS_PER_THREAD>
__global__ __launch_bounds__(ROW_THREADS * COL_THREADS)
void gelu_sumsq_fullhw_kernel(
    __half* __restrict__ y, float* __restrict__ sumsq, int HW, int HIDDEN) {
  const int pid_b = blockIdx.x, pid_c = blockIdx.y;
  const int tid_r = threadIdx.y, tid_c = threadIdx.x;
  constexpr int CPB = COL_THREADS * COLS_PER_THREAD;
  const int col0 = pid_c * CPB + tid_c * COLS_PER_THREAD;
  if (col0 >= HIDDEN) return;
  float acc[COLS_PER_THREAD];
  #pragma unroll
  for (int i = 0; i < COLS_PER_THREAD; ++i) acc[i] = 0.0f;
  for (int row = tid_r; row < HW; row += ROW_THREADS) {
    const int64_t off = (int64_t)pid_b*HW*HIDDEN + (int64_t)row*HIDDEN + col0;
    __half h[COLS_PER_THREAD];
    if (col0+COLS_PER_THREAD <= HIDDEN)
      *reinterpret_cast<int4*>(h) = *reinterpret_cast<const int4*>(y+off);
    else for (int i=0;i<COLS_PER_THREAD;++i) h[i]=(col0+i<HIDDEN)?y[off+i]:__float2half(0.0f);
    #pragma unroll
    for (int i=0;i<COLS_PER_THREAD;++i) {
      float x=__half2float(h[i]), x2=x*x;
      float t=__tanhf(0.7978845608028654f*x*(1.0f+0.044715f*x2));
      float g=0.5f*x*(1.0f+t); acc[i]+=g*g; h[i]=__float2half(g);
    }
    if (col0+COLS_PER_THREAD<=HIDDEN)
      *reinterpret_cast<int4*>(y+off)=*reinterpret_cast<const int4*>(h);
    else for(int i=0;i<COLS_PER_THREAD;++i) if(col0+i<HIDDEN) y[off+i]=h[i];
  }
  extern __shared__ float sm[];
  for(int i=0;i<COLS_PER_THREAD;++i) sm[tid_r*CPB+tid_c*COLS_PER_THREAD+i]=acc[i];
  __syncthreads();
  if(tid_r==0){
    float total[COLS_PER_THREAD];
    #pragma unroll
    for(int i=0;i<COLS_PER_THREAD;++i) total[i]=0.0f;
    for(int r=0;r<ROW_THREADS;++r)
      for(int i=0;i<COLS_PER_THREAD;++i) total[i]+=sm[r*CPB+tid_c*COLS_PER_THREAD+i];
    for(int i=0;i<COLS_PER_THREAD;++i) if(col0+i<HIDDEN) sumsq[(int64_t)pid_b*HIDDEN+col0+i]=total[i];
  }
}

template <int ROW_THREADS, int COL_THREADS>
__global__ __launch_bounds__(ROW_THREADS * COL_THREADS)
void gelu_sumsq_fullhw_c4_kernel(
    __half* __restrict__ y, float* __restrict__ sumsq, int HW, int HIDDEN) {
  constexpr int COLS_PER_THREAD = 4;
  constexpr int CPB = COL_THREADS * COLS_PER_THREAD;
  const int pid_b = blockIdx.x, pid_c = blockIdx.y;
  const int tid_r = threadIdx.y, tid_c = threadIdx.x;
  const int col0 = pid_c * CPB + tid_c * COLS_PER_THREAD;
  if (col0 >= HIDDEN) return;
  float acc[COLS_PER_THREAD];
  #pragma unroll
  for (int i = 0; i < COLS_PER_THREAD; ++i) acc[i] = 0.0f;
  for (int row = tid_r; row < HW; row += ROW_THREADS) {
    const int64_t off = (int64_t)pid_b * HW * HIDDEN + (int64_t)row * HIDDEN + col0;
    __half h[COLS_PER_THREAD];
    if (col0 + COLS_PER_THREAD <= HIDDEN)
      *reinterpret_cast<uint2*>(h) = *reinterpret_cast<const uint2*>(y + off);
    else
      for (int i = 0; i < COLS_PER_THREAD; ++i)
        h[i] = (col0 + i < HIDDEN) ? y[off + i] : __float2half(0.0f);
    #pragma unroll
    for (int i = 0; i < COLS_PER_THREAD; ++i) {
      float x = __half2float(h[i]), x2 = x * x;
      float t = __tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x2));
      float g = 0.5f * x * (1.0f + t);
      acc[i] += g * g;
      h[i] = __float2half(g);
    }
    if (col0 + COLS_PER_THREAD <= HIDDEN)
      *reinterpret_cast<uint2*>(y + off) = *reinterpret_cast<const uint2*>(h);
    else
      for (int i = 0; i < COLS_PER_THREAD; ++i)
        if (col0 + i < HIDDEN) y[off + i] = h[i];
  }
  extern __shared__ float sm[];
  for (int i = 0; i < COLS_PER_THREAD; ++i)
    sm[tid_r * CPB + tid_c * COLS_PER_THREAD + i] = acc[i];
  __syncthreads();
  if (tid_r == 0) {
    float total[COLS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < COLS_PER_THREAD; ++i) total[i] = 0.0f;
    for (int r = 0; r < ROW_THREADS; ++r)
      for (int i = 0; i < COLS_PER_THREAD; ++i)
        total[i] += sm[r * CPB + tid_c * COLS_PER_THREAD + i];
    for (int i = 0; i < COLS_PER_THREAD; ++i)
      if (col0 + i < HIDDEN) sumsq[(int64_t)pid_b * HIDDEN + col0 + i] = total[i];
  }
}

template <int BLOCK_, int HIDDEN_>
__global__ __launch_bounds__(BLOCK_, 16)
void fused_w2_bias_inv_f32_kernel(
    const float* __restrict__ w2_f32, const float* __restrict__ sumsq,
    const float* __restrict__ grn_w, const float* __restrict__ grn_b,
    const float* __restrict__ bias2, __half* __restrict__ w2_b_h,
    float* __restrict__ b_eff, float eps, int B, int DIM) {
  constexpr int VEC=8, HIDDEN=HIDDEN_;
  const int pid_b=blockIdx.x, pid_n=blockIdx.y, tid=threadIdx.x, col=tid*VEC;
  const float4* sq4=reinterpret_cast<const float4*>(sumsq+(int64_t)pid_b*HIDDEN);
  float4 ss0=__ldg(sq4+tid*2), ss1=__ldg(sq4+tid*2+1);
  float n[VEC]; n[0]=sqrtf(ss0.x);n[1]=sqrtf(ss0.y);n[2]=sqrtf(ss0.z);n[3]=sqrtf(ss0.w);
  n[4]=sqrtf(ss1.x);n[5]=sqrtf(ss1.y);n[6]=sqrtf(ss1.z);n[7]=sqrtf(ss1.w);
  float ls=0.0f; for(int i=0;i<VEC;++i) ls+=n[i];
  unsigned mask=0xffffffffu; float v=ls;
  v+=__shfl_xor_sync(mask,v,16);v+=__shfl_xor_sync(mask,v,8);
  v+=__shfl_xor_sync(mask,v,4);v+=__shfl_xor_sync(mask,v,2);v+=__shfl_xor_sync(mask,v,1);
  __shared__ float ws2[2]; if((tid&31)==0) ws2[tid>>5]=v; __syncthreads();
  float s_inv=1.0f/((ws2[0]+ws2[1])/(float)HIDDEN+eps);
  const float4* gw4=reinterpret_cast<const float4*>(grn_w);
  float4 gw0=__ldg(gw4+tid*2),gw1=__ldg(gw4+tid*2+1);
  float gw[VEC]; gw[0]=gw0.x;gw[1]=gw0.y;gw[2]=gw0.z;gw[3]=gw0.w;
  gw[4]=gw1.x;gw[5]=gw1.y;gw[6]=gw1.z;gw[7]=gw1.w;
  float gb[VEC]={0,0,0,0,0,0,0,0};
  const bool wb=(b_eff!=nullptr)&&(pid_b==0);
  if(wb){const float4* gb4=reinterpret_cast<const float4*>(grn_b);
    float4 g0=__ldg(gb4+tid*2),g1=__ldg(gb4+tid*2+1);
    gb[0]=g0.x;gb[1]=g0.y;gb[2]=g0.z;gb[3]=g0.w;gb[4]=g1.x;gb[5]=g1.y;gb[6]=g1.z;gb[7]=g1.w;}
  const float4* w2r=reinterpret_cast<const float4*>(w2_f32+(int64_t)pid_n*HIDDEN+col);
  float4 wf0=__ldg(w2r),wf1=__ldg(w2r+1);
  float wf[VEC]; wf[0]=wf0.x;wf[1]=wf0.y;wf[2]=wf0.z;wf[3]=wf0.w;
  wf[4]=wf1.x;wf[5]=wf1.y;wf[6]=wf1.z;wf[7]=wf1.w;
  __half oh[VEC]; float bc2=0.0f;
  for(int i=0;i<VEC;++i){float sc=gw[i]*(n[i]*s_inv)+1.0f; oh[i]=__float2half(sc*wf[i]); if(wb) bc2+=gb[i]*wf[i];}
  *reinterpret_cast<int4*>(w2_b_h+(int64_t)pid_b*DIM*HIDDEN+(int64_t)pid_n*HIDDEN+col)=*reinterpret_cast<const int4*>(oh);
  if(wb){float bv=bc2;
    bv+=__shfl_xor_sync(mask,bv,16);bv+=__shfl_xor_sync(mask,bv,8);
    bv+=__shfl_xor_sync(mask,bv,4);bv+=__shfl_xor_sync(mask,bv,2);bv+=__shfl_xor_sync(mask,bv,1);
    __shared__ float wb2[2]; if((tid&31)==0) wb2[tid>>5]=bv; __syncthreads();
    if(tid==0) b_eff[pid_n]=wb2[0]+wb2[1]+bias2[pid_n];}
}

}  // namespace

torch::Tensor run(
    torch::Tensor hidden_states,
    torch::Tensor pwconv1_weight,
    torch::Tensor pwconv1_bias,
    torch::Tensor grn_weight,
    torch::Tensor grn_bias,
    torch::Tensor pwconv2_weight,
    torch::Tensor pwconv2_bias,
    double eps) {
  at::InferenceMode inf_guard;
  const at::cuda::OptionalCUDAGuard guard(hidden_states.device());

  const int64_t B=hidden_states.size(0), H=hidden_states.size(1);
  const int64_t W=hidden_states.size(2), DIM=hidden_states.size(3);
  const int64_t HIDDEN=pwconv1_weight.size(0), HW=H*W, M=B*HW;
  const float eps_f=(float)eps;
  cudaStream_t cur = at::cuda::getCurrentCUDAStream();

  auto x = hidden_states.contiguous();
  auto opt_f32 = x.options().dtype(at::kFloat);
  auto& st = get_state(M, DIM, HIDDEN, B, HW, opt_f32);
  auto& sb = st.sb;
  void* ws = get_workspace();

  float* x_ptr = x.data_ptr<float>();
  float* w1_ptr = pwconv1_weight.data_ptr<float>();
  float* b1_ptr = pwconv1_bias.data_ptr<float>();
  float* w2_ptr = pwconv2_weight.data_ptr<float>();
  float* b2_ptr = pwconv2_bias.data_ptr<float>();
  float* gw_ptr = grn_weight.data_ptr<float>();
  float* gb_ptr = grn_bias.data_ptr<float>();

  // Step 1: cast + zero
  {
    int64_t nx_8=M*DIM/8, nw1_4=HIDDEN*DIM/4;
    int blocks=(int)std::min<int64_t>(8192,(std::max({nx_8,nw1_4,(int64_t)HIDDEN,B*HIDDEN})+255)/256);
    setup_no_w2_kernel<<<blocks,256,0,cur>>>(x_ptr,sb.p_x_h16,nx_8,w1_ptr,sb.p_w1_h16,nw1_4,b1_ptr,sb.p_b1_h16,HIDDEN,sb.p_sumsq,(B>=32)?0:B*HIDDEN);
  }

  // Step 2: GEMM1 via dlopen'd cuBLASLt
  const float one_f=1.0f, zero_f=0.0f;
  {
    auto& plan = st.gemm1_plan;
    auto h = dyn::lt_handle();
    dyn::lt_matmul(h, plan.op, &one_f,
                   sb.p_w1_h16, plan.la, sb.p_x_h16, plan.lb, &zero_f,
                   sb.p_y_h16, plan.lc, sb.p_y_h16, plan.lc,
                   &plan.heur.algo, ws, WORKSPACE_BYTES, cur);
  }

  // GELU + sumsq
  {
    constexpr int CT=16,CPT=8,CPB=128;
    if(B>=32){
      constexpr int CPB4 = CT * 4;
      if(HW <= 512){constexpr int RT=32;
        int hidden_tiles = (HIDDEN + CPB - 1) / CPB;
        dim3 grid(B,hidden_tiles), block(CT,RT);
        gelu_sumsq_fullhw_kernel<RT,CT,CPT><<<grid,block,RT*CPB*4,cur>>>(sb.p_y_h16,sb.p_sumsq,(int)HW,(int)HIDDEN);
      }else if(HW < 3136){constexpr int RT=64;
        int hidden_tiles = (HIDDEN + CPB4 - 1) / CPB4;
        dim3 grid(B,hidden_tiles), block(CT,RT);
        gelu_sumsq_fullhw_c4_kernel<RT,CT><<<grid,block,RT*CPB4*4,cur>>>(sb.p_y_h16,sb.p_sumsq,(int)HW,(int)HIDDEN);
      }else{constexpr int RT=64;
        int hidden_tiles = (HIDDEN + CPB - 1) / CPB;
        dim3 grid(B,hidden_tiles), block(CT,RT);
        gelu_sumsq_fullhw_kernel<RT,CT,CPT><<<grid,block,RT*CPB*4,cur>>>(sb.p_y_h16,sb.p_sumsq,(int)HW,(int)HIDDEN);
      }
    }else if(B<=4&&HW>=3136){constexpr int HPB=64;
      dim3 grid(B,(HW+HPB-1)/HPB,(HIDDEN+CPB-1)/CPB), block(CT,HPB);
      gelu_inplace_sumsq_h16_kernel<HPB,CT,CPT><<<grid,block,HPB*CPB*4,cur>>>(sb.p_y_h16,sb.p_sumsq,(int)HW,(int)HIDDEN);
    }else if(B<=4&&HW>=784){constexpr int HPB=48;
      dim3 grid(B,(HW+HPB-1)/HPB,(HIDDEN+CPB-1)/CPB), block(CT,HPB);
      gelu_inplace_sumsq_h16_kernel<HPB,CT,CPT><<<grid,block,HPB*CPB*4,cur>>>(sb.p_y_h16,sb.p_sumsq,(int)HW,(int)HIDDEN);
    }else{constexpr int HPB=32;
      dim3 grid(B,(HW+HPB-1)/HPB,(HIDDEN+CPB-1)/CPB), block(CT,HPB);
      gelu_inplace_sumsq_h16_kernel<HPB,CT,CPT><<<grid,block,HPB*CPB*4,cur>>>(sb.p_y_h16,sb.p_sumsq,(int)HW,(int)HIDDEN);
    }
  }

  // Step 3: W2 prep
  fused_w2_bias_inv_f32_kernel<64,512><<<dim3(B,DIM),64,0,cur>>>(w2_ptr,sb.p_sumsq,gw_ptr,gb_ptr,b2_ptr,sb.p_w2_b_h,sb.p_b_eff,eps_f,(int)B,(int)DIM);

  // Step 4: GEMM2 via dlopen'd cuBLASLt
  {
    auto& plan = st.gemm2_plan;
    auto h = dyn::lt_handle();
    dyn::lt_matmul(h, plan.op, &one_f,
                   sb.p_w2_b_h, plan.la, sb.p_y_h16, plan.lb, &zero_f,
                   sb.p_out_2d, plan.lc, sb.p_out_2d, plan.lc,
                   &plan.heur.algo, ws, WORKSPACE_BYTES, cur);
  }

  return sb.out_2d.view({B,H,W,DIM});
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
