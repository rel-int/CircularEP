#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

// Fixed geometry of the recursive 9x9 Sudoku ring (C=120, r_t=2, r_c=2, m=13)
static constexpr int P_DIM   = 81;
static constexpr int P_PAD   = 96;   // 16-aligned for Tensor Cores
static constexpr int C_DIM   = 120;  // 8-aligned (30 lanes x 4 elems/lane)
static constexpr int DT_DIM  = 162;
static constexpr int DT_PAD  = 176;  // 16-aligned for Tensor Cores
static constexpr int DC_DIM  = 240;  // 16-aligned
static constexpr int M_FREE  = 13;
static constexpr int D_STATE = P_DIM * C_DIM; // 9720 (divisible by 8)
static constexpr int N_CLS   = 9;
static constexpr int F_POS   = 27;

static constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
static constexpr float GELU_K         = 0.044715f;

// Exact power-of-2 scale for FP16 Tensor Core GEMMs on O(beta) nudged deltas
static constexpr float S_NUDG     = 128.0f;
static constexpr float INV_S_NUDG = 1.0f / 128.0f;

// Storage of the nudged state. 0: dh_t/dh_c only as FP16*128, BF16 momentums.
// 1 (default): FP32 master dh_t/dh_c (x128) + FP32 momentums; the FP16 deltas are GEMM inputs only.
#ifndef REC_FP32_MASTER
#define REC_FP32_MASTER 1
#endif
#if REC_FP32_MASTER
typedef float mom_store_t;
#else
typedef __nv_bfloat16 mom_store_t;
#endif

// ---------------------- cuBLASLt global state & algo cache ----------------------
static cublasLtHandle_t g_lt = nullptr;
static void* g_ws = nullptr;
static void* g_ws_b = nullptr;
static size_t g_ws_size = 32 * 1024 * 1024;
static cudaStream_t g_stream_b = nullptr;
static cudaEvent_t g_ev_a = nullptr;
static cudaEvent_t g_ev_b = nullptr;
static int* g_h_count = nullptr;
static int g_autotune_mode = 0;

struct GemmKey {
    int M, N, K;
    int ep;       // 0=default, 1=bias, 2=gelu_bias
    int hasC;
    int transA;
    int transB;
    int in_type;  // 0=fp16, 2=fp32 (true IEEE FP32, never TF32)
    int out_type; // 0=fp16, 2=fp32
    int batch;    // 1 = standard GEMM, >1 = strided batched
    int64_t strideA, strideB, strideD;
    bool operator==(const GemmKey& o) const {
        return M == o.M && N == o.N && K == o.K && ep == o.ep && hasC == o.hasC &&
               transA == o.transA && transB == o.transB && in_type == o.in_type && out_type == o.out_type &&
               batch == o.batch && strideA == o.strideA && strideB == o.strideB && strideD == o.strideD;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix((uint32_t)k.M); mix((uint32_t)k.N); mix((uint32_t)k.K); mix((uint32_t)k.ep); mix((uint32_t)k.hasC);
        mix((uint32_t)k.transA); mix((uint32_t)k.transB); mix((uint32_t)k.in_type); mix((uint32_t)k.out_type);
        mix((uint32_t)k.batch); mix((uint64_t)k.strideA); mix((uint64_t)k.strideB); mix((uint64_t)k.strideD);
        return (size_t)h;
    }
};

struct CachedGemm {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t layB, layA, layC, layD;
    cublasLtMatmulAlgo_t algo;
    bool valid;
};

static std::unordered_map<GemmKey, CachedGemm, GemmKeyHash> g_gemm_cache;

static inline cudaDataType_t to_cuda_dt(int t) {
    return (t == 0) ? CUDA_R_16F : CUDA_R_32F;
}

// Row-major D[M, N] = alpha * op(A)[M, K] @ op(B)[K, N] + beta * C[M, N] (+ bias[N])
// Supports strided batched GEMM when batch > 1 (strideA/strideB/strideD in elements).
static void lt_gemm_ex(
    int M, int N, int K,
    const void* A, const void* B, const void* C, const void* bias, void* D,
    float alpha, float beta, int ep_mode, int transA, int transB,
    int in_type, int out_type, int batch, int64_t strideA, int64_t strideB, int64_t strideD,
    cudaStream_t stream, void* ws = nullptr
) {
    if (M <= 0 || N <= 0 || K <= 0 || batch <= 0) return;
    GemmKey key{M, N, K, ep_mode, (C != nullptr && beta != 0.0f) ? 1 : 0, transA, transB, in_type, out_type,
                batch, strideA, strideB, strideD};
    auto it = g_gemm_cache.find(key);
    if (it == g_gemm_cache.end()) {
        CachedGemm cg{};
        cudaDataType_t dt_in = to_cuda_dt(in_type);
        cudaDataType_t dt_out = to_cuda_dt(out_type);
        cublasLtMatmulDescCreate(&cg.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t op1 = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op2 = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(cg.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op1, sizeof(op1));
        cublasLtMatmulDescSetAttribute(cg.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op2, sizeof(op2));
        cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_DEFAULT;
        if (ep_mode == 1) ep = CUBLASLT_EPILOGUE_BIAS;
        else if (ep_mode == 2) ep = CUBLASLT_EPILOGUE_GELU_BIAS;
        cublasLtMatmulDescSetAttribute(cg.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
        if (bias) {
            cublasLtMatmulDescSetAttribute(cg.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
        }
        if (!transB) cublasLtMatrixLayoutCreate(&cg.layB, dt_in, N, K, N);
        else         cublasLtMatrixLayoutCreate(&cg.layB, dt_in, K, N, K);
        if (!transA) cublasLtMatrixLayoutCreate(&cg.layA, dt_in, K, M, K);
        else         cublasLtMatrixLayoutCreate(&cg.layA, dt_in, M, K, M);
        cublasLtMatrixLayoutCreate(&cg.layC, dt_out, N, M, N);
        cublasLtMatrixLayoutCreate(&cg.layD, dt_out, N, M, N);

        if (batch > 1) {
            cublasLtMatrixLayoutSetAttribute(cg.layB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(cg.layB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB, sizeof(strideB));
            cublasLtMatrixLayoutSetAttribute(cg.layA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(cg.layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof(strideA));
            cublasLtMatrixLayoutSetAttribute(cg.layC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(cg.layC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideD, sizeof(strideD));
            cublasLtMatrixLayoutSetAttribute(cg.layD, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(cg.layD, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideD, sizeof(strideD));
        }

        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_ws_size, sizeof(g_ws_size));
        cublasLtMatmulHeuristicResult_t res[8];
        int returned = 0;
        int n_req = g_autotune_mode ? 8 : 1;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            g_lt, cg.desc, cg.layB, cg.layA, cg.layC, cg.layD, pref, n_req, res, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        cg.valid = (st == CUBLAS_STATUS_SUCCESS && returned > 0);
        if (cg.valid) {
            cg.algo = res[0].algo;
            if (g_autotune_mode && returned > 1) {
                const void* Cptr = (C && beta != 0.0f) ? C : D;
                float best_ms = 1e9f;
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                for (int r = 0; r < returned; ++r) {
                    cublasStatus_t chk = cublasLtMatmul(
                        g_lt, cg.desc, &alpha, B, cg.layB, A, cg.layA, &beta,
                        Cptr, cg.layC, D, cg.layD, &res[r].algo, g_ws, g_ws_size, stream);
                    if (chk != CUBLAS_STATUS_SUCCESS) continue;
                    cudaStreamSynchronize(stream);
                    cudaEventRecord(e0, stream);
                    for (int rep = 0; rep < 6; ++rep) {
                        cublasLtMatmul(
                            g_lt, cg.desc, &alpha, B, cg.layB, A, cg.layA, &beta,
                            Cptr, cg.layC, D, cg.layD, &res[r].algo, g_ws, g_ws_size, stream);
                    }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 1e9f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (ms < best_ms) { best_ms = ms; cg.algo = res[r].algo; }
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
        }
        it = g_gemm_cache.emplace(key, cg).first;
    }
    CachedGemm& cg = it->second;
    if (bias) {
        cublasLtMatmulDescSetAttribute(cg.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    }
    cublasLtMatmul(
        g_lt, cg.desc, &alpha, B, cg.layB, A, cg.layA, &beta,
        (C && beta != 0.0f) ? C : D, cg.layC, D, cg.layD,
        cg.valid ? &cg.algo : nullptr, ws ? ws : g_ws, g_ws_size, stream
    );
}

static inline void lt_gemm(
    int M, int N, int K,
    const void* A, const void* B, const void* C, const void* bias, void* D,
    float alpha, float beta, int ep_mode, int transA, int transB,
    int in_type, int out_type, cudaStream_t stream, void* ws = nullptr
) {
    lt_gemm_ex(M, N, K, A, B, C, bias, D, alpha, beta, ep_mode, transA, transB,
               in_type, out_type, 1, 0, 0, 0, stream, ws);
}

// ---------------------- Warp & vector I/O helpers (C=120: 30 lanes x 4 elems) ----------------------
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ int warp_sum_int(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float gelu_tanh_f(float u) {
    return 0.5f * u * (1.0f + tanhf(SQRT_2_OVER_PI * (u + GELU_K * u * u * u)));
}

__device__ __forceinline__ float gelu_tanh_grad_f(float u) {
    float u2 = u * u;
    float t = tanhf(SQRT_2_OVER_PI * (u + GELU_K * u * u2));
    return 0.5f * (1.0f + t) + 0.5f * u * (1.0f - t * t) * (SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_K * u2));
}

__device__ __forceinline__ float act_temp_f(float x, float act_t, float inv_t) {
    return gelu_tanh_f(x * act_t) * inv_t;
}

__device__ __forceinline__ float act_temp_grad_f(float x, float act_t) {
    return gelu_tanh_grad_f(x * act_t);
}

// Fused value + derivative with a single Hopper sm_90 hardware tanh.approx.f32
__device__ __forceinline__ float act_temp_val_approx(float x, float act_t) {
    float u = x * act_t;
    float k = SQRT_2_OVER_PI * (u + GELU_K * u * u * u);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(k));
    return x * (0.5f * (1.0f + t));
}

__device__ __forceinline__ void act_temp_val_and_grad(float x, float act_t, float& val, float& grad) {
    float u = x * act_t;
    float u2 = u * u;
    float k = SQRT_2_OVER_PI * (u + GELU_K * u * u2);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(k));
    float h = 0.5f * (1.0f + t);
    val  = x * h;
    grad = fmaf(0.5f * u * (1.0f - t * t), SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_K * u2), h);
}

__device__ __forceinline__ void load4_h16(const half* ptr, int lane, float out[4]) {
    if (lane < 30) {
        uint2 v = reinterpret_cast<const uint2*>(ptr)[lane];
        const half2* h = reinterpret_cast<const half2*>(&v);
        float2 f0 = __half22float2(h[0]);
        float2 f1 = __half22float2(h[1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
    }
}

__device__ __forceinline__ void store4_h16(half* ptr, int lane, const float in[4]) {
    if (lane < 30) {
        uint2 v;
        half2* h = reinterpret_cast<half2*>(&v);
        h[0] = __floats2half2_rn(in[0], in[1]);
        h[1] = __floats2half2_rn(in[2], in[3]);
        reinterpret_cast<uint2*>(ptr)[lane] = v;
    }
}

__device__ __forceinline__ void load4_f32(const float* ptr, int lane, float out[4]) {
    if (lane < 30) {
        float4 v = reinterpret_cast<const float4*>(ptr)[lane];
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    } else {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
    }
}

__device__ __forceinline__ void store4_f32(float* ptr, int lane, const float in[4]) {
    if (lane < 30) {
        reinterpret_cast<float4*>(ptr)[lane] = make_float4(in[0], in[1], in[2], in[3]);
    }
}

__device__ __forceinline__ void load4_bf16(const __nv_bfloat16* ptr, int lane, float out[4]) {
    if (lane < 30) {
        uint2 v = reinterpret_cast<const uint2*>(ptr)[lane];
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(h[0]);
        float2 f1 = __bfloat1622float2(h[1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else {
        out[0] = out[1] = out[2] = out[3] = 0.0f;
    }
}

__device__ __forceinline__ void store4_bf16(__nv_bfloat16* ptr, int lane, const float in[4]) {
    if (lane < 30) {
        uint2 v;
        __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v);
        h[0] = __floats2bfloat162_rn(in[0], in[1]);
        h[1] = __floats2bfloat162_rn(in[2], in[3]);
        reinterpret_cast<uint2*>(ptr)[lane] = v;
    }
}

__device__ __forceinline__ void load4_mom(const __nv_bfloat16* p, int lane, float o[4]) { load4_bf16(p, lane, o); }
__device__ __forceinline__ void load4_mom(const float* p, int lane, float o[4]) { load4_f32(p, lane, o); }
__device__ __forceinline__ void store4_mom(__nv_bfloat16* p, int lane, const float i[4]) { store4_bf16(p, lane, i); }
__device__ __forceinline__ void store4_mom(float* p, int lane, const float i[4]) { store4_f32(p, lane, i); }

__device__ __forceinline__ int32_t quantize4_i8(const float in[4], float inv_sc) {
    int8_t q[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int v = __float2int_rn(in[k] * inv_sc);
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        q[k] = (int8_t)v;
    }
    return *reinterpret_cast<const int32_t*>(q);
}

__device__ __forceinline__ void store4_i8(int8_t* ptr, int lane, int32_t packed) {
    if (lane < 30) {
        reinterpret_cast<int32_t*>(ptr)[lane] = packed;
    }
}

__device__ __forceinline__ void acc4_i8(const int8_t* ptr, int lane, float sc, float acc[4]) {
    if (lane < 30) {
        int32_t p = reinterpret_cast<const int32_t*>(ptr)[lane];
        const int8_t* q = reinterpret_cast<const int8_t*>(&p);
        acc[0] += sc * (float)q[0];
        acc[1] += sc * (float)q[1];
        acc[2] += sc * (float)q[2];
        acc[3] += sc * (float)q[3];
    }
}

// Warp-level non-affine LayerNorm on C=120 (in-place on out[4]), returning inv_std
__device__ __forceinline__ float ln120_inplace(float v[4], int lane, float norm_eps) {
    float sm = (lane < 30) ? (v[0] + v[1] + v[2] + v[3]) : 0.0f;
    float mu = warp_sum(sm) * (1.0f / (float)C_DIM);
    float sq = 0.0f;
    if (lane < 30) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { v[k] -= mu; sq += v[k] * v[k]; }
    }
    float inv_std = rsqrtf(warp_sum(sq) * (1.0f / (float)C_DIM) + norm_eps);
    if (lane < 30) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] *= inv_std;
    }
    return inv_std;
}

// Warp-level LayerNorm backward on C=120 given normalized u[4], inv_std, and incoming gu[4]
__device__ __forceinline__ void ln120_bwd(const float u[4], float inv_std, const float gu[4], int lane, float out[4]) {
    float s1 = 0.0f, s2 = 0.0f;
    if (lane < 30) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            s1 += gu[k];
            s2 += gu[k] * u[k];
        }
    }
    float m1 = warp_sum(s1) * (1.0f / (float)C_DIM);
    float m2 = warp_sum(s2) * (1.0f / (float)C_DIM);
    if (lane < 30) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[k] = inv_std * (gu[k] - m1 - u[k] * m2);
        }
    }
}

// ---------------------- General utility / weight prep / embed kernels ----------------------
__global__ void k_prep_weights(
    const float* __restrict__ Wt1, const float* __restrict__ Wt2,
    const float* __restrict__ Wc1, const float* __restrict__ Wc2,
    half* __restrict__ Wt1_u_pad, half* __restrict__ Wt2_u_pad,
    half* __restrict__ Wc1_u,     half* __restrict__ Wc2_u
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    // Wt1: (81, 162) -> (96, 176)
    for (int idx = tid; idx < P_PAD * DT_PAD; idx += stride) {
        int r = idx / DT_PAD, c = idx - r * DT_PAD;
        float v = (r < P_DIM && c < DT_DIM) ? Wt1[r * DT_DIM + c] : 0.0f;
        Wt1_u_pad[idx] = __float2half(v);
    }
    // Wt2: (162, 81) -> (176, 96)
    for (int idx = tid; idx < DT_PAD * P_PAD; idx += stride) {
        int r = idx / P_PAD, c = idx - r * P_PAD;
        float v = (r < DT_DIM && c < P_DIM) ? Wt2[r * P_DIM + c] : 0.0f;
        Wt2_u_pad[idx] = __float2half(v);
    }
    // Wc1: (120, 240)
    for (int idx = tid; idx < C_DIM * DC_DIM; idx += stride) {
        Wc1_u[idx] = __float2half(Wc1[idx]);
    }
    // Wc2: (240, 120)
    for (int idx = tid; idx < DC_DIM * C_DIM; idx += stride) {
        Wc2_u[idx] = __float2half(Wc2[idx]);
    }
}

__global__ void k_ln_f32_w(const float* __restrict__ in, float* __restrict__ out, float norm_eps, int n_rows) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    float v[4];
    load4_f32(in + (size_t)row * C_DIM, lane, v);
    ln120_inplace(v, lane, norm_eps);
    store4_f32(out + (size_t)row * C_DIM, lane, v);
}

// Compute x_inj_f32 = Ws[px] + pos_emb[p] + y_wy
__global__ void k_embed_combine_w(
    const uint8_t* __restrict__ px,      // (B, 81)
    const float* __restrict__ Ws,        // (37, 120)
    const float* __restrict__ pos_emb,   // (81, 120) = pos_oh @ Ws[10:] + bs
    const float* __restrict__ y_wy,      // (B, 81, 120) = LN(y_carry) @ Wy
    float* __restrict__ x_inj_f32,       // (B, 81, 120)
    int B
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * P_DIM) return;
    int p = row % P_DIM;
    int digit = (int)px[row];
    float wd[4], pe[4], yw[4], out[4];
    load4_f32(Ws + (size_t)digit * C_DIM, lane, wd);
    load4_f32(pos_emb + (size_t)p * C_DIM, lane, pe);
    load4_f32(y_wy + (size_t)row * C_DIM, lane, yw);
    #pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = wd[k] + pe[k] + yw[k];
    store4_f32(x_inj_f32 + (size_t)row * C_DIM, lane, out);
}

// ---------------------- Exact FP32 Free-phase Anderson kernels (zero-transpose!) ----------------------
// Add bt2[p] to each row (i, p) of t_act (Ba, 81, 120) and apply LN in-place!
__global__ void k_bias_ln_f32_w(
    float* __restrict__ t_act,
    const float* __restrict__ bt2,
    float norm_eps,
    int Ba
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= Ba * P_DIM) return;
    int p = row % P_DIM;
    float bp = bt2[p];
    float v[4];
    load4_f32(t_act + (size_t)row * C_DIM, lane, v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) v[k] += bp;
    ln120_inplace(v, lane, norm_eps);
    store4_f32(t_act + (size_t)row * C_DIM, lane, v);
}

// Cold start step 0: f0 = x_inj_f32 + s0_bias_f32, g0 = f0 (since x0 = 0), M0 = aa_beta*f0 + (1-aa_beta)*0
__global__ void k_init_cold0_f32_w(
    const float* __restrict__ x_inj_f32,
    const float* __restrict__ s0_bias_f32, // (120,)
    float* __restrict__ F_f32,             // (B, 81, 13, 120) stores M_j = aa_beta*F_j + (1-aa_beta)*X_j
    float* __restrict__ G_f32,             // (B, 81, 13, 120)
    float* __restrict__ f_act,             // (B, 81, 120)
    float* __restrict__ x_inj_act,         // (B, 81, 120)
    int* __restrict__ active_idx,
    int B,
    float aa_beta
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * P_DIM) return;
    if (lane == 0 && (row % P_DIM == 0)) active_idx[row / P_DIM] = row / P_DIM;

    float xi[4], sb[4], fv[4], mv[4];
    load4_f32(x_inj_f32 + (size_t)row * C_DIM, lane, xi);
    load4_f32(s0_bias_f32, lane, sb);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        fv[k] = xi[k] + sb[k];
        mv[k] = aa_beta * fv[k];
    }

    store4_f32(x_inj_act + (size_t)row * C_DIM, lane, xi);
    store4_f32(f_act     + (size_t)row * C_DIM, lane, fv);
    size_t hist_off = ((size_t)row * M_FREE) * C_DIM;
    store4_f32(F_f32 + hist_off, lane, mv);
    store4_f32(G_f32 + hist_off, lane, fv);
}

// Warm start prep: copy s_warm -> x_act, u_act = LN(s_warm), x_inj_f32 -> x_inj_act, init active_idx
__global__ void k_init_warm_prep_f32_w(
    const float* __restrict__ s_warm,
    const float* __restrict__ x_inj_f32,
    float* __restrict__ x_act,
    float* __restrict__ u_act,
    float* __restrict__ x_inj_act,
    int* __restrict__ active_idx,
    float norm_eps,
    int B
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * P_DIM) return;
    if (lane == 0 && (row % P_DIM == 0)) active_idx[row / P_DIM] = row / P_DIM;

    float xv[4], xi[4];
    load4_f32(s_warm + (size_t)row * C_DIM, lane, xv);
    load4_f32(x_inj_f32 + (size_t)row * C_DIM, lane, xi);
    store4_f32(x_act + (size_t)row * C_DIM, lane, xv);
    store4_f32(x_inj_act + (size_t)row * C_DIM, lane, xi);
    ln120_inplace(xv, lane, norm_eps);
    store4_f32(u_act + (size_t)row * C_DIM, lane, xv);
}

// Warm start step 0 store: add bc2 + x_inj_act to f_act, write back f_act, store F[0]=f, G[0]=f-x_act
__global__ void k_init_warm0_store_f32_w(
    float* __restrict__ f_act,
    const float* __restrict__ x_act,
    const float* __restrict__ bc2,
    const float* __restrict__ x_inj_act,
    float* __restrict__ F_f32,
    float* __restrict__ G_f32,
    int B,
    float aa_beta
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * P_DIM) return;

    float one_m_beta = 1.0f - aa_beta;
    float fv[4], xv[4], b2[4], xi[4], gn[4], mv[4];
    load4_f32(f_act     + (size_t)row * C_DIM, lane, fv);
    load4_f32(x_act     + (size_t)row * C_DIM, lane, xv);
    load4_f32(bc2,                             lane, b2);
    load4_f32(x_inj_act + (size_t)row * C_DIM, lane, xi);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        fv[k] += b2[k] + xi[k];
        gn[k] = fv[k] - xv[k];
        mv[k] = fmaf(aa_beta, fv[k], one_m_beta * xv[k]);
    }
    store4_f32(f_act + (size_t)row * C_DIM, lane, fv);
    size_t hist_off = ((size_t)row * M_FREE) * C_DIM;
    store4_f32(F_f32 + hist_off, lane, mv);
    store4_f32(G_f32 + hist_off, lane, gn);
}

// Warmup steps k = 1 .. M_FREE-1: add bc2 + x_inj_act to f_nxt, store M[slot], G[slot], gn2, x2
__global__ void k_warm_store_f32_w(
    float* __restrict__ f_nxt,
    const float* __restrict__ f_prev,
    const float* __restrict__ bc2,
    const float* __restrict__ x_inj_act,
    float* __restrict__ F_f32,
    float* __restrict__ G_f32,
    const int* __restrict__ active_idx,
    float* __restrict__ d_gn2,
    float* __restrict__ d_x2,
    int slot,
    int Ba,
    float aa_beta
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= Ba * P_DIM) return;
    int i = row / P_DIM;
    int p = row - i * P_DIM;
    int b = active_idx[i];
    size_t bp = (size_t)b * P_DIM + p;

    float one_m_beta = 1.0f - aa_beta;
    float fv[4], xv[4], b2[4], xi[4], gn[4], mv[4];
    load4_f32(f_nxt     + (size_t)row * C_DIM, lane, fv);
    load4_f32(f_prev    + (size_t)row * C_DIM, lane, xv);
    load4_f32(bc2,                             lane, b2);
    load4_f32(x_inj_act + (size_t)row * C_DIM, lane, xi);

    float gn2 = 0.0f, x2 = 0.0f;
    if (lane < 30) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            fv[k] += b2[k] + xi[k];
            gn[k] = fv[k] - xv[k];
            mv[k] = fmaf(aa_beta, fv[k], one_m_beta * xv[k]);
            gn2 += gn[k] * gn[k];
            x2  += xv[k] * xv[k];
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) { fv[k] = 0.0f; gn[k] = 0.0f; mv[k] = 0.0f; }
    }
    float row_gn2 = warp_sum(gn2);
    float row_x2  = warp_sum(x2);

    store4_f32(f_nxt + (size_t)row * C_DIM, lane, fv);
    size_t hist_off = (bp * M_FREE + slot) * C_DIM;
    store4_f32(F_f32 + hist_off, lane, mv);
    store4_f32(G_f32 + hist_off, lane, gn);
    if (lane == 0) {
        atomicAdd(d_gn2 + i, row_gn2);
        atomicAdd(d_x2  + i, row_x2);
    }
}

// Initial exact FP32 Gram matrix (91 upper-triangular entries per board)
__global__ void k_init_gram_f32(
    const float* __restrict__ G_f32,
    float* __restrict__ gram,
    const int* __restrict__ active_idx
) {
    __shared__ float s_part[8][91];
    int i = blockIdx.x;
    int b = active_idx[i];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float acc[91];
    #pragma unroll
    for (int t = 0; t < 91; ++t) acc[t] = 0.0f;

    for (int p = wid; p < P_DIM; p += 8) {
        size_t bp = (size_t)b * P_DIM + p;
        const float* G_base = G_f32 + bp * M_FREE * C_DIM;
        float g[M_FREE][4];
        #pragma unroll
        for (int j = 0; j < M_FREE; ++j) {
            load4_f32(G_base + (size_t)j * C_DIM, lane, g[j]);
        }
        if (lane < 30) {
            int idx = 0;
            #pragma unroll
            for (int j1 = 0; j1 < M_FREE; ++j1) {
                #pragma unroll
                for (int j2 = j1; j2 < M_FREE; ++j2) {
                    acc[idx++] += g[j1][0]*g[j2][0] + g[j1][1]*g[j2][1] + g[j1][2]*g[j2][2] + g[j1][3]*g[j2][3];
                }
            }
        }
    }

    for (int t = 0; t < 91; ++t) {
        float ws = warp_sum(acc[t]);
        if (lane == 0) s_part[wid][t] = ws;
    }
    __syncthreads();

    int tid = threadIdx.x;
    if (tid < 91) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_part[w][tid];
        int j1 = 0, rem = tid;
        while (rem >= (M_FREE - j1)) { rem -= (M_FREE - j1); j1++; }
        int j2 = j1 + rem;
        float* gb = gram + b * M_FREE * M_FREE;
        gb[j1 * M_FREE + j2] = tot;
        gb[j2 * M_FREE + j1] = tot;
    }
}

// Exact FP32 Anderson mix + LayerNorm: x = sum_j a[j] * F[b,p,j], u = LN(x)
__global__ void k_anderson_mix_ln_f32_w(
    const float* __restrict__ F_f32,    // (B, 81, 13, 120)
    const float* __restrict__ a_board,  // (B, 13)
    const int* __restrict__ active_idx,
    float* __restrict__ x_act,          // (Ba, 81, 120)
    float* __restrict__ u_act,          // (Ba, 81, 120)
    float norm_eps,
    int Ba
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= Ba * P_DIM) return;

    int i = row / P_DIM;
    int p = row - i * P_DIM;
    int b = active_idx[i];

    float a[M_FREE];
    const float* a_ptr = a_board + b * M_FREE;
    #pragma unroll
    for (int j = 0; j < M_FREE; ++j) a[j] = a_ptr[j];

    size_t bp = (size_t)b * P_DIM + p;
    const float* F_base = F_f32 + (bp * M_FREE) * C_DIM;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (lane < 30) {
        #pragma unroll
        for (int j = 0; j < M_FREE; ++j) {
            float4 fj = reinterpret_cast<const float4*>(F_base + (size_t)j * C_DIM)[lane];
            float aj = a[j];
            acc[0] = fmaf(aj, fj.x, acc[0]);
            acc[1] = fmaf(aj, fj.y, acc[1]);
            acc[2] = fmaf(aj, fj.z, acc[2]);
            acc[3] = fmaf(aj, fj.w, acc[3]);
        }
    }

    store4_f32(x_act + (size_t)row * C_DIM, lane, acc);
    ln120_inplace(acc, lane, norm_eps);
    store4_f32(u_act + (size_t)row * C_DIM, lane, acc);
}

// Exact FP32 residual update + Gram row dot products:
// Adds bc2 + x_inj_act to f_act, writes back f_act, updates F[slot] & G[slot], computes G[j] . gn
__global__ void k_g_update_gram_dot_f32_w(
    float* __restrict__ f_act,
    const float* __restrict__ x_act,
    const float* __restrict__ bc2,
    const float* __restrict__ x_inj_act,
    float* __restrict__ F_f32,
    float* __restrict__ G_f32,
    const int* __restrict__ active_idx,
    float* __restrict__ r_accum,
    float* __restrict__ d_gn2,
    float* __restrict__ d_x2,
    int slot,
    int Ba,
    float aa_beta
) {
    int i = blockIdx.x;
    int chunk = blockIdx.y; // 0..8 -> 9 rows each (saturates all 132 H100 SMs even at Ba=16!)
    int b = active_idx[i];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float one_m_beta = 1.0f - aa_beta;
    float b2[4];
    load4_f32(bc2, lane, b2);

    float acc_r[M_FREE];
    #pragma unroll
    for (int j = 0; j < M_FREE; ++j) acc_r[j] = 0.0f;
    float acc_gn2 = 0.0f, acc_x2 = 0.0f;

    int p_start = chunk * 9;
    int p_end = p_start + 9;
    for (int p = p_start + wid; p < p_end; p += 8) {
        size_t row = (size_t)i * P_DIM + p;
        size_t bp = (size_t)b * P_DIM + p;

        float fv[4], xv[4], xi[4], gn[4], mv[4];
        load4_f32(f_act     + row * C_DIM, lane, fv);
        load4_f32(x_act     + row * C_DIM, lane, xv);
        load4_f32(x_inj_act + row * C_DIM, lane, xi);

        if (lane < 30) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                fv[k] += b2[k] + xi[k];
                gn[k] = fv[k] - xv[k];
                mv[k] = fmaf(aa_beta, fv[k], one_m_beta * xv[k]);
                acc_gn2 = fmaf(gn[k], gn[k], acc_gn2);
                acc_x2  = fmaf(xv[k], xv[k], acc_x2);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { fv[k] = 0.0f; gn[k] = 0.0f; mv[k] = 0.0f; }
        }

        store4_f32(f_act + row * C_DIM, lane, fv);
        float* F_base = F_f32 + bp * M_FREE * C_DIM;
        float* G_base = G_f32 + bp * M_FREE * C_DIM;
        store4_f32(F_base + (size_t)slot * C_DIM, lane, mv);
        store4_f32(G_base + (size_t)slot * C_DIM, lane, gn);

        if (lane < 30) {
            #pragma unroll
            for (int j = 0; j < M_FREE; ++j) {
                if (j == slot) {
                    acc_r[slot] += gn[0]*gn[0] + gn[1]*gn[1] + gn[2]*gn[2] + gn[3]*gn[3];
                } else {
                    float4 gj = reinterpret_cast<const float4*>(G_base + (size_t)j * C_DIM)[lane];
                    acc_r[j] += gj.x*gn[0] + gj.y*gn[1] + gj.z*gn[2] + gj.w*gn[3];
                }
            }
        }
    }

    __shared__ float s_red[8][M_FREE + 2];
    #pragma unroll
    for (int j = 0; j < M_FREE; ++j) {
        float ws = warp_sum(acc_r[j]);
        if (lane == 0) s_red[wid][j] = ws;
    }
    {
        float wgn = warp_sum(acc_gn2);
        float wx2 = warp_sum(acc_x2);
        if (lane == 0) { s_red[wid][M_FREE] = wgn; s_red[wid][M_FREE + 1] = wx2; }
    }
    __syncthreads();

    int tid = threadIdx.x;
    if (tid < M_FREE + 2) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w][tid];
        if (tid < M_FREE)           atomicAdd(r_accum + i * M_FREE + tid, tot);
        else if (tid == M_FREE)     atomicAdd(d_gn2 + i, tot);
        else                        atomicAdd(d_x2  + i, tot);
    }
}

__global__ void k_finalize_gram_conv_cholesky(
    float* __restrict__ gram,
    float* __restrict__ r_accum,
    float* __restrict__ d_gn2,
    float* __restrict__ d_x2,
    float* __restrict__ a_board,
    const int* __restrict__ active_idx,
    int* __restrict__ conv_flag,
    int slot,
    float skip_tol2,
    int B_act,
    double lam,
    int write_gram,
    int do_cholesky
) {
    int wid_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * 4 + wid_in_block;
    if (i >= B_act) return;

    int b = active_idx[i];
    float* G = gram + b * M_FREE * M_FREE;

    if (write_gram) {
        float* ri = r_accum + i * M_FREE;
        if (lane < M_FREE) {
            float v = ri[lane];
            G[slot * M_FREE + lane] = v;
            G[lane * M_FREE + slot] = v;
            ri[lane] = 0.0f;
        }
    }
    if (conv_flag && lane == 0) {
        float gn2 = d_gn2[i];
        float x2  = d_x2[i];
        d_gn2[i] = 0.0f;
        d_x2[i]  = 0.0f;
        conv_flag[i] = (gn2 < skip_tol2 * (x2 + 1e-40f)) ? 1 : 0;
    }
    __syncwarp();
    if (!do_cholesky) return;

    __shared__ double s_A[4][M_FREE][M_FREE];
    __shared__ double s_z[4][M_FREE];

    for (int idx = lane; idx < M_FREE * M_FREE; idx += 32) {
        int r = idx / M_FREE, col = idx % M_FREE;
        s_A[wid_in_block][r][col] = (double)G[idx];
    }
    __syncwarp();
    double diag_val = (lane < M_FREE) ? s_A[wid_in_block][lane][lane] : 0.0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) diag_val += __shfl_xor_sync(0xffffffff, diag_val, off);
    double scale = diag_val / (double)M_FREE + 1e-12;
    double inv_scale = 1.0 / scale;

    for (int idx = lane; idx < M_FREE * M_FREE; idx += 32) {
        int r = idx / M_FREE, col = idx % M_FREE;
        double v = s_A[wid_in_block][r][col] * inv_scale;
        if (r == col) v += lam;
        s_A[wid_in_block][r][col] = v;
    }
    __syncwarp();

    for (int j = 0; j < M_FREE; ++j) {
        if (lane == 0) {
            double s = s_A[wid_in_block][j][j];
            for (int k = 0; k < j; ++k) {
                double ljk = s_A[wid_in_block][j][k];
                s -= ljk * ljk;
            }
            s_A[wid_in_block][j][j] = sqrt(s > 1e-30 ? s : 1e-30);
        }
        __syncwarp();
        double ljj = s_A[wid_in_block][j][j];
        if (lane > j && lane < M_FREE) {
            double s = s_A[wid_in_block][lane][j];
            for (int k = 0; k < j; ++k) {
                s -= s_A[wid_in_block][lane][k] * s_A[wid_in_block][j][k];
            }
            s_A[wid_in_block][lane][j] = s / ljj;
        }
        __syncwarp();
    }

    if (lane == 0) {
        for (int r = 0; r < M_FREE; ++r) {
            double s = 1.0;
            for (int k = 0; k < r; ++k) s -= s_A[wid_in_block][r][k] * s_z[wid_in_block][k];
            s_z[wid_in_block][r] = s / s_A[wid_in_block][r][r];
        }
        double zsum = 0.0;
        for (int r = M_FREE - 1; r >= 0; --r) {
            double s = s_z[wid_in_block][r];
            for (int k = r + 1; k < M_FREE; ++k) s -= s_A[wid_in_block][k][r] * s_z[wid_in_block][k];
            s /= s_A[wid_in_block][r][r];
            s_z[wid_in_block][r] = s;
            zsum += s;
        }
        double inv_zsum = 1.0 / zsum;
        for (int r = 0; r < M_FREE; ++r) {
            a_board[b * M_FREE + r] = (float)(s_z[wid_in_block][r] * inv_zsum);
        }
    }
}

__global__ void k_compact_meta(
    const int* __restrict__ active_in,
    const int* __restrict__ conv_flag,
    int* __restrict__ active_out,
    int* __restrict__ keep_src_pos,
    int* __restrict__ done_dst_board,
    int* __restrict__ done_src_pos,
    int* __restrict__ d_counts,
    int B_act
) {
    if (threadIdx.x == 0) {
        int n_keep = 0, n_done = 0;
        for (int i = 0; i < B_act; ++i) {
            if (conv_flag[i]) {
                done_dst_board[n_done] = active_in[i];
                done_src_pos[n_done] = i;
                n_done++;
            } else {
                active_out[n_keep] = active_in[i];
                keep_src_pos[n_keep] = i;
                n_keep++;
            }
        }
        d_counts[0] = n_keep;
        d_counts[1] = n_done;
    }
}

__global__ void k_scatter_done_f32(
    const float* __restrict__ src_buf,
    float* __restrict__ s_final,
    const int* __restrict__ done_dst_board,
    const int* __restrict__ done_src_pos
) {
    int j = blockIdx.x;
    int dst_b = done_dst_board[j];
    int src_i = done_src_pos[j];
    const float4* s = reinterpret_cast<const float4*>(src_buf + (size_t)src_i * D_STATE);
    float4* d = reinterpret_cast<float4*>(s_final + (size_t)dst_b * D_STATE);
    for (int idx = threadIdx.x; idx < D_STATE / 4; idx += blockDim.x) d[idx] = s[idx];
}

__global__ void k_compact_boards_f32(
    const float* __restrict__ x_inj_full,
    float* __restrict__ x_inj_act,
    const float* __restrict__ src_opt,
    float* __restrict__ dst_opt,
    const int* __restrict__ active_new,
    const int* __restrict__ keep_src_pos
) {
    int i = blockIdx.x;
    int b = active_new[i];
    const float4* xi_src = reinterpret_cast<const float4*>(x_inj_full + (size_t)b * D_STATE);
    float4* xi_dst = reinterpret_cast<float4*>(x_inj_act + (size_t)i * D_STATE);
    const int n4 = D_STATE / 4;
    for (int idx = threadIdx.x; idx < n4; idx += blockDim.x) xi_dst[idx] = xi_src[idx];
    if (src_opt && dst_opt) {
        int old_i = keep_src_pos[i];
        const float4* s4 = reinterpret_cast<const float4*>(src_opt + (size_t)old_i * D_STATE);
        float4* d4 = reinterpret_cast<float4*>(dst_opt + (size_t)i * D_STATE);
        for (int idx = threadIdx.x; idx < n4; idx += blockDim.x) d4[idx] = s4[idx];
    }
}

__global__ void k_scatter_final_f32(
    const float* __restrict__ src_buf,
    float* __restrict__ s_final,
    const int* __restrict__ active_idx
) {
    int i = blockIdx.x;
    int b = active_idx[i];
    const float4* s = reinterpret_cast<const float4*>(src_buf + (size_t)i * D_STATE);
    float4* d = reinterpret_cast<float4*>(s_final + (size_t)b * D_STATE);
    for (int idx = threadIdx.x; idx < D_STATE / 4; idx += blockDim.x) d[idx] = s[idx];
}

// ---------------------- FP32 exact block_sweep & base-residual kernels ----------------------
__global__ void k_ln_tr_f32(const float* __restrict__ in, float* __restrict__ out_u, float* __restrict__ out_uT, float norm_eps) {
    __shared__ float sm[P_DIM][C_DIM + 1];
    int b = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const float* ib = in + (size_t)b * D_STATE;
    float* ob_u = out_u ? (out_u + (size_t)b * D_STATE) : nullptr;
    for (int p = wid; p < P_DIM; p += 8) {
        float v[4];
        load4_f32(ib + (size_t)p * C_DIM, lane, v);
        ln120_inplace(v, lane, norm_eps);
        if (ob_u) store4_f32(ob_u + (size_t)p * C_DIM, lane, v);
        if (lane < 30) {
            int c0 = lane * 4;
            sm[p][c0]     = v[0];
            sm[p][c0 + 1] = v[1];
            sm[p][c0 + 2] = v[2];
            sm[p][c0 + 3] = v[3];
        }
    }
    __syncthreads();
    float* ob_T = out_uT + (size_t)b * D_STATE;
    for (int idx = threadIdx.x; idx < D_STATE; idx += blockDim.x) {
        int c = idx / P_DIM;
        int p = idx - c * P_DIM;
        ob_T[idx] = sm[p][c];
    }
}

__global__ void k_tr_f32_add_bias(const float* __restrict__ in_T, const float* __restrict__ bias, float* __restrict__ out) {
    __shared__ float sm[P_DIM][C_DIM + 1];
    int b = blockIdx.x;
    const float* ib = in_T + (size_t)b * D_STATE;
    for (int idx = threadIdx.x; idx < D_STATE; idx += blockDim.x) {
        int c = idx / P_DIM;
        int p = idx - c * P_DIM;
        sm[p][c] = ib[idx] + bias[p];
    }
    __syncthreads();
    float* ob = out + (size_t)b * D_STATE;
    for (int idx = threadIdx.x; idx < D_STATE; idx += blockDim.x) {
        int p = idx / C_DIM;
        int c = idx - p * C_DIM;
        ob[idx] = sm[p][c];
    }
}

__global__ void k_bias_act_f32(
    float* __restrict__ x,          // in-place (or pre out)
    float* __restrict__ act_out,    // may alias x
    const float* __restrict__ bias, // (D,)
    int D, int n_rows, float act_t, float inv_t
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * D;
    int stride = gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int d = idx % D;
        float pre = x[idx] + bias[d];
        if (act_out != x) x[idx] = pre;
        act_out[idx] = act_temp_f(pre, act_t, inv_t);
    }
}

__global__ void k_add_bias_xinj_f32(
    float* __restrict__ s,
    const float* __restrict__ bias,  // (C_DIM,)
    const float* __restrict__ x_inj, // (B, 81, 120)
    int n_rows
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    float sv[4], bv[4], xv[4];
    load4_f32(s + (size_t)row * C_DIM, lane, sv);
    load4_f32(bias, lane, bv);
    load4_f32(x_inj + (size_t)row * C_DIM, lane, xv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) sv[k] += bv[k] + xv[k];
    store4_f32(s + (size_t)row * C_DIM, lane, sv);
}

// ---------------------- Prune selection & gather kernels ----------------------
// Compute solved[b] = all_p(argmax_q(readout(psi, y_carry[b, p])) == py[b, p])
// 1 block per board (B blocks, 256 threads = 8 warps)
__global__ void k_eval_solved(
    const float* __restrict__ y_carry,  // (B, 81, 120)
    const uint8_t* __restrict__ py,     // (B, 81)
    const float* __restrict__ g_head,   // (120,)
    const float* __restrict__ b_head,   // (120,)
    const float* __restrict__ V,        // (120, 9)
    const float* __restrict__ c_bias,   // (9,)
    int* __restrict__ solved_out        // (B,)
) {
    __shared__ float s_V[C_DIM][N_CLS];
    __shared__ float s_g[C_DIM];
    __shared__ float s_b[C_DIM];
    __shared__ float s_c[N_CLS];
    __shared__ int s_ok;

    int b = blockIdx.x;
    for (int idx = threadIdx.x; idx < C_DIM * N_CLS; idx += blockDim.x) {
        int c = idx / N_CLS, q = idx - c * N_CLS;
        s_V[c][q] = V[idx];
    }
    if (threadIdx.x < C_DIM) { s_g[threadIdx.x] = g_head[threadIdx.x]; s_b[threadIdx.x] = b_head[threadIdx.x]; }
    if (threadIdx.x < N_CLS) s_c[threadIdx.x] = c_bias[threadIdx.x];
    if (threadIdx.x == 0) s_ok = 1;
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const float* yb = y_carry + (size_t)b * D_STATE;
    const uint8_t* pyb = py + (size_t)b * P_DIM;

    for (int p = wid; p < P_DIM; p += 8) {
        float v[4];
        load4_f32(yb + (size_t)p * C_DIM, lane, v);
        ln120_inplace(v, lane, 1e-5f);
        float h[4];
        if (lane < 30) {
            int c0 = lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) h[k] = v[k] * s_g[c0 + k] + s_b[c0 + k];
        } else {
            h[0] = h[1] = h[2] = h[3] = 0.0f;
        }
        int best_q = 0;
        float best_l = -1e30f;
        #pragma unroll
        for (int q = 0; q < N_CLS; ++q) {
            float dot = 0.0f;
            if (lane < 30) {
                int c0 = lane * 4;
                dot = h[0] * s_V[c0][q] + h[1] * s_V[c0 + 1][q] +
                      h[2] * s_V[c0 + 2][q] + h[3] * s_V[c0 + 3][q];
            }
            float lg = warp_sum(dot) + s_c[q];
            if (lg > best_l) { best_l = lg; best_q = q; }
        }
        if (lane == 0 && best_q != (int)pyb[p]) atomicAnd(&s_ok, 0);
    }
    __syncthreads();
    if (threadIdx.x == 0) solved_out[b] = s_ok;
}

// Exact replica of recursive.ep._prune_select given JAX's `pos = permutation(ksel, B)`
__global__ void k_prune_select_rows(
    const int* __restrict__ solved,  // (B,)
    const int* __restrict__ pos,     // (B,)
    int* __restrict__ rows_out,      // (K,)
    int B, int K, int n_keep
) {
    if (threadIdx.x != 0) return;
    int u_pos[512];
    int s_pos[512];
    int cu[512];
    int cs[512];
    int keys[512];
    int idx[512];
    for (int i = 0; i < B; ++i) { u_pos[i] = 0; s_pos[i] = 0; }
    for (int i = 0; i < B; ++i) {
        int p = pos[i];
        int u = solved[i] ? 0 : 1;
        u_pos[p] = u;
        s_pos[p] = 1 - u;
    }
    int su = 0, ss = 0;
    for (int i = 0; i < B; ++i) {
        cu[i] = su; su += u_pos[i];
        cs[i] = ss; ss += s_pos[i];
    }
    for (int i = 0; i < B; ++i) {
        int p = pos[i];
        if (solved[i]) {
            int rs = cs[p];
            keys[i] = (rs < n_keep) ? (rs - n_keep) : (K + rs);
        } else {
            keys[i] = cu[p];
        }
        idx[i] = i;
    }
    // Stable sort by keys[i], take first K (B <= 256, insertion sort is <1 us)
    for (int i = 1; i < B; ++i) {
        int ki = keys[i], ii = idx[i];
        int j = i - 1;
        while (j >= 0 && keys[j] > ki) {
            keys[j + 1] = keys[j];
            idx[j + 1] = idx[j];
            --j;
        }
        keys[j + 1] = ki;
        idx[j + 1] = ii;
    }
    for (int i = 0; i < K; ++i) rows_out[i] = idx[i];
}

// Gather B_n rows of a 2D array [B, stride_elems] into [B_n, stride_elems]
__global__ void k_gather_rows_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int* __restrict__ rows,
    int stride_elems
) {
    int i = blockIdx.x;
    int r = rows[i];
    const float* s = src + (size_t)r * stride_elems;
    float* d = dst + (size_t)i * stride_elems;
    for (int idx = threadIdx.x; idx < stride_elems; idx += blockDim.x) d[idx] = s[idx];
}

__global__ void k_gather_rows_u8(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int* __restrict__ rows,
    int stride_elems
) {
    int i = blockIdx.x;
    int r = rows[i];
    const uint8_t* s = src + (size_t)r * stride_elems;
    uint8_t* d = dst + (size_t)i * stride_elems;
    for (int idx = threadIdx.x; idx < stride_elems; idx += blockDim.x) d[idx] = s[idx];
}

// Compute base residual r = z0 - pred, plus optionally accumulate ||r||^2 into d_efree
__global__ void k_sub_norm2_f32(
    const float* __restrict__ z0,
    const float* __restrict__ pred,
    float* __restrict__ r_out,
    float* __restrict__ d_norm2, // nullable
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float s = 0.0f;
    for (int i = tid; i < n; i += stride) {
        float rv = z0[i] - pred[i];
        if (r_out) r_out[i] = rv;
        s += rv * rv;
    }
    if (d_norm2) {
        s = warp_sum(s);
        if ((threadIdx.x & 31) == 0) atomicAdd(d_norm2, s);
    }
}

// ---------------------- Delta Heavy-Ball Nudged Kernels (CUDA Graphable!) ----------------------
// Vectorized 2-elems/thread residual kernel for h_t (B2*120 blocks x 88 threads):
// reads dh_t_pad_h16 directly (FP16*128, zero separate FP32 dh_t!)
// Pack (pre0, z0) into interleaved float2 with optional column zero-padding (ONCE pre-loop)
// Pack (pre0, r0 * S_NUDG) into compact half2 (4 B/elem instead of 8 B/elem float2!
// Saves 20.8 MB/step HBM3 traffic with exact first-order cancellation: r = r0 + dh - (act(p0 + dpre) - act(p0))).
__global__ void k_pack_pre_r0_pad(
    const float* __restrict__ pre0,
    const float* __restrict__ r0,
    half2* __restrict__ pre_r0_pad,
    int n_rows, int D, int D_pad
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * D_pad;
    int stride = gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int r = idx / D_pad;
        int d = idx - r * D_pad;
        if (d < D) {
            size_t off = (size_t)r * D + d;
            float r0s = fminf(fmaxf(r0[off] * S_NUDG, -65000.0f), 65000.0f);
            pre_r0_pad[idx] = __floats2half2_rn(pre0[off], r0s);
        } else {
            pre_r0_pad[idx] = __floats2half2_rn(0.0f, 0.0f);
        }
    }
}

// 128-bit int4 vectorized +/-beta-paired 1D residual kernel for h_t (padded to DT_PAD) and h_c (DC_DIM):
// Processes 8 elements per thread per iteration with coalesced 16-byte loads/stores!
__global__ void k_nudg_res_h_vec(
    const half2* __restrict__ pre_r0,  // (Bn * R * D_pad) packed (pre0, r0*S_NUDG)
    const half* __restrict__ dh_h16,   // (2 * Bn * R * D_pad) scaled by S_NUDG
    const half* __restrict__ dpre_h16, // (2 * Bn * R * D_pad) scaled by S_NUDG
    half* __restrict__ r_h16,          // (2 * Bn * R * D_pad) scaled by S_NUDG
    half* __restrict__ r_act_h16,      // (2 * Bn * R * D_pad) scaled by S_NUDG
    int N_vec8, float act_t
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    const int4* pr4   = reinterpret_cast<const int4*>(pre_r0); // 4 half2s = 4 elems per int4 (2 int4s = 8 elems)
    const int4* dh4   = reinterpret_cast<const int4*>(dh_h16);
    const int4* dp4   = reinterpret_cast<const int4*>(dpre_h16);
    int4* r4          = reinterpret_cast<int4*>(r_h16);
    int4* ra4         = reinterpret_cast<int4*>(r_act_h16);

    for (int i = tid; i < N_vec8; i += stride) {
        int4 pr_a = pr4[2 * i];
        int4 pr_b = pr4[2 * i + 1];
        const half2* pr_p = reinterpret_cast<const half2*>(&pr_a);
        const half2* pr_q = reinterpret_cast<const half2*>(&pr_b);

        float p0[8], r0s[8], a0[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __half22float2(pr_p[k]);
            p0[k] = f.x; r0s[k] = f.y;
            a0[k] = act_temp_val_approx(f.x, act_t);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __half22float2(pr_q[k]);
            p0[4 + k] = f.x; r0s[4 + k] = f.y;
            a0[4 + k] = act_temp_val_approx(f.x, act_t);
        }

        // +beta half (index i) and -beta half (index i + N_vec8)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int idx = i + h * N_vec8;
            int4 dhv = dh4[idx];
            int4 dpv = dp4[idx];
            const half2* dhp = reinterpret_cast<const half2*>(&dhv);
            const half2* dpp = reinterpret_cast<const half2*>(&dpv);
            int4 rv, rav;
            half2* rp  = reinterpret_cast<half2*>(&rv);
            half2* rap = reinterpret_cast<half2*>(&rav);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 dh2 = __half22float2(dhp[k]);
                float2 dp2 = __half22float2(dpp[k]);
                float av0, gv0, av1, gv1;
                act_temp_val_and_grad(fmaf(dp2.x, INV_S_NUDG, p0[2 * k]),     act_t, av0, gv0);
                act_temp_val_and_grad(fmaf(dp2.y, INV_S_NUDG, p0[2 * k + 1]), act_t, av1, gv1);
                float rv0 = fmaf(a0[2 * k]     - av0, S_NUDG, r0s[2 * k]     + dh2.x);
                float rv1 = fmaf(a0[2 * k + 1] - av1, S_NUDG, r0s[2 * k + 1] + dh2.y);
                rp[k]  = __floats2half2_rn(rv0, rv1);
                rap[k] = __floats2half2_rn(rv0 * gv0, rv1 * gv1);
            }
            r4[idx]  = rv;
            ra4[idx] = rav;
        }
    }
}

// Zero-transpose +/-beta-paired residual kernel for t (0 SMEM!):
// Reads dt_hat_pad (B2, 96, 120), writes r2_pad (B2, 96, 120) directly (rows 81..95 stay zero!)
__global__ void k_nudg_res_t(
    const float* __restrict__ r2_0,       // (Bn, 81, 120)
    const float* __restrict__ dt,         // (B2, 81, 120)
    const half* __restrict__ dt_hat_pad,  // (B2, 96, 120) scaled by S_NUDG
    half* __restrict__ r2_pad,            // (B2, 96, 120) scaled by S_NUDG
    int Bn
) {
    int row0 = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int N_rows = Bn * P_DIM;
    if (row0 >= N_rows) return;
    int b0 = row0 / P_DIM;
    int p  = row0 - b0 * P_DIM;
    size_t off_u0 = (size_t)row0 * C_DIM;
    size_t off_um = (size_t)(row0 + N_rows) * C_DIM;
    size_t off_pp = ((size_t)b0 * P_PAD + p) * C_DIM;
    size_t off_pm = ((size_t)(b0 + Bn) * P_PAD + p) * C_DIM;

    float r20[4], dtv[4], dth[4], out[4];
    load4_f32(r2_0 + off_u0, lane, r20);

    load4_f32(dt + off_u0, lane, dtv);
    load4_h16(dt_hat_pad + off_pp, lane, dth);
    #pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = (r20[k] + dtv[k]) * S_NUDG - dth[k];
    store4_h16(r2_pad + off_pp, lane, out);

    load4_f32(dt + off_um, lane, dtv);
    load4_h16(dt_hat_pad + off_pm, lane, dth);
    #pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = (r20[k] + dtv[k]) * S_NUDG - dth[k];
    store4_h16(r2_pad + off_pm, lane, out);
}

// +/-beta-paired residual kernel for s: loads r4_0 ONCE per +/- pair!
__global__ void k_nudg_res_s(
    const float* __restrict__ r4_0,   // (Bn, 81, 120)
    const float* __restrict__ ds,     // (B2, 81, 120)
    const half* __restrict__ ds_hat,  // (B2, 81, 120) scaled by S_NUDG
    half* __restrict__ r4_h16,        // (B2, 81, 120) scaled by S_NUDG
    int Bn
) {
    int row0 = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int N_rows = Bn * P_DIM;
    if (row0 >= N_rows) return;
    size_t offp = (size_t)row0 * C_DIM;
    size_t offm = (size_t)(row0 + N_rows) * C_DIM;

    float r40[4], dsv[4], dsh[4], out[4];
    load4_f32(r4_0 + offp, lane, r40);

    load4_f32(ds + offp, lane, dsv);
    load4_h16(ds_hat + offp, lane, dsh);
    #pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = (r40[k] + dsv[k]) * S_NUDG - dsh[k];
    store4_h16(r4_h16 + offp, lane, out);

    load4_f32(ds + offm, lane, dsv);
    load4_h16(ds_hat + offm, lane, dsh);
    #pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = (r40[k] + dsv[k]) * S_NUDG - dsh[k];
    store4_h16(r4_h16 + offm, lane, out);
}

// Vectorized 1D int4 (8 elems/thread = 16-byte coalesced) heavy-ball update for h_t (padded) & h_c
__global__ void k_nudg_upd_h_vec(
    const half* __restrict__ r_h16,        // (N_elems) scaled, 8-aligned
    const half* __restrict__ bwd_h16,      // (N_elems) scaled, 8-aligned
    mom_store_t* __restrict__ mo,          // (N_elems), 8-aligned
    half* __restrict__ dh_h16,             // (N_elems) scaled, updated in-place, 8-aligned
    float* __restrict__ dhm,               // (N_elems) FP32 master (scaled), REC_FP32_MASTER only
    int N_vec8, float mom, float lr_h
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    const int4* r4  = reinterpret_cast<const int4*>(r_h16);
    const int4* bw4 = reinterpret_cast<const int4*>(bwd_h16);
    int4* dh4       = reinterpret_cast<int4*>(dh_h16);
    float neg_lr_inv = -lr_h * INV_S_NUDG;

    for (int i = tid; i < N_vec8; i += stride) {
        int4 rv  = r4[i];
        int4 bwv = bw4[i];
        const half2* rp  = reinterpret_cast<const half2*>(&rv);
        const half2* bwp = reinterpret_cast<const half2*>(&bwv);
#if REC_FP32_MASTER
        float4* mo4 = reinterpret_cast<float4*>(mo) + 2 * (size_t)i;
        float4* dm4 = reinterpret_cast<float4*>(dhm) + 2 * (size_t)i;
        float4 ma = mo4[0], mb = mo4[1], da = dm4[0], db = dm4[1];
        float m[8] = {ma.x, ma.y, ma.z, ma.w, mb.x, mb.y, mb.z, mb.w};
        float d[8] = {da.x, da.y, da.z, da.w, db.x, db.y, db.z, db.w};
        int4 dhv;
        half2* dhp = reinterpret_cast<half2*>(&dhv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 r  = __half22float2(rp[k]);
            float2 bw = __half22float2(bwp[k]);
            m[2 * k]     = fmaf(mom, m[2 * k],     neg_lr_inv * (r.x - bw.x));
            m[2 * k + 1] = fmaf(mom, m[2 * k + 1], neg_lr_inv * (r.y - bw.y));
            d[2 * k]     = fmaf(m[2 * k],     S_NUDG, d[2 * k]);
            d[2 * k + 1] = fmaf(m[2 * k + 1], S_NUDG, d[2 * k + 1]);
            dhp[k] = __floats2half2_rn(d[2 * k], d[2 * k + 1]);
        }
        mo4[0] = make_float4(m[0], m[1], m[2], m[3]); mo4[1] = make_float4(m[4], m[5], m[6], m[7]);
        dm4[0] = make_float4(d[0], d[1], d[2], d[3]); dm4[1] = make_float4(d[4], d[5], d[6], d[7]);
        dh4[i] = dhv;
#else
        int4* mo4 = reinterpret_cast<int4*>(mo);
        int4 mov = mo4[i];
        int4 dhv = dh4[i];
        __nv_bfloat162* mop = reinterpret_cast<__nv_bfloat162*>(&mov);
        half2* dhp          = reinterpret_cast<half2*>(&dhv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 r  = __half22float2(rp[k]);
            float2 bw = __half22float2(bwp[k]);
            float2 m  = __bfloat1622float2(mop[k]);
            float2 dh = __half22float2(dhp[k]);
            float m0 = fmaf(mom, m.x, neg_lr_inv * (r.x - bw.x));
            float m1 = fmaf(mom, m.y, neg_lr_inv * (r.y - bw.y));
            mop[k] = __floats2bfloat162_rn(m0, m1);
            dhp[k] = __floats2half2_rn(fmaf(m0, S_NUDG, dh.x), fmaf(m1, S_NUDG, dh.y));
        }
        mo4[i] = mov;
        dh4[i] = dhv;
#endif
    }
}

// +/-beta-paired heavy-ball update for t (loads t0 and ut0 ONCE per +/- pair; reads padded r2_pad directly!)
__global__ void k_nudg_upd_t(
    const float* __restrict__ t0,        // (Bn, 81, 120)
    const float* __restrict__ ut0,       // (Bn, 81, 120)
    const half* __restrict__ r2_pad,     // (B2, 96, 120) scaled
    const half* __restrict__ d_ut_h16,   // (B2, 81, 120) scaled
    float* __restrict__ dt,              // (B2, 81, 120)
    mom_store_t* __restrict__ mo_t,      // (B2, 81, 120)
    half* __restrict__ du_t_h16,         // (B2, 81, 120) scaled
    int Bn, float norm_eps, float mom, float lr_h
) {
    int row0 = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int N_rows = Bn * P_DIM;
    if (row0 >= N_rows) return;
    int b0 = row0 / P_DIM;
    int p  = row0 - b0 * P_DIM;
    size_t off0 = (size_t)row0 * C_DIM;

    float t0v[4], ut0v[4];
    load4_f32(t0 + off0, lane, t0v);
    load4_f32(ut0 + off0, lane, ut0v);

    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        size_t off   = (size_t)(row0 + half_idx * N_rows) * C_DIM;
        size_t off_p = ((size_t)(b0 + half_idx * Bn) * P_PAD + p) * C_DIM;
        float dtv[4], r2v[4], dutv[4], mtv[4], tcur[4], d_t_e[4];
        load4_f32(dt + off, lane, dtv);
        load4_h16(r2_pad + off_p, lane, r2v);
        load4_h16(d_ut_h16 + off, lane, dutv);
        load4_mom(mo_t + off, lane, mtv);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            tcur[k] = t0v[k] + dtv[k];
            r2v[k] *= INV_S_NUDG;
            dutv[k] *= INV_S_NUDG;
        }
        float inv_t = ln120_inplace(tcur, lane, norm_eps);
        ln120_bwd(tcur, inv_t, dutv, lane, d_t_e);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g = r2v[k] - d_t_e[k];
            mtv[k] = fmaf(mom, mtv[k], -lr_h * g);
            dtv[k] += mtv[k];
            tcur[k] = t0v[k] + dtv[k];
        }
        store4_mom(mo_t + off, lane, mtv);
        store4_f32(dt + off, lane, dtv);

        ln120_inplace(tcur, lane, norm_eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) tcur[k] = (tcur[k] - ut0v[k]) * S_NUDG;
        store4_h16(du_t_h16 + off, lane, tcur);
    }
}

// Zero-transpose high-occupancy +/-beta-paired heavy-ball update for s (1 warp per (b0, p) row!):
// Reads padded d_us_pad (B2, 96, 120) and writes padded du_s_pad (B2, 96, 120) directly (rows 81..95 stay zero!).
__global__ void __launch_bounds__(256, 3) k_nudg_upd_s_rows(
    const float* __restrict__ s0,          // (Bn, 81, 120)
    const float* __restrict__ us0,         // (Bn, 81, 120)
    const half* __restrict__ r4_h16,       // (B2, 81, 120) scaled
    const half* __restrict__ d_us_pad,     // (B2, 96, 120) scaled
    half* __restrict__ du_s_pad,           // (B2, 96, 120) scaled
    const uint8_t* __restrict__ yr,        // (Bn, 81)
    const float* __restrict__ g_head,      // (120,)
    const float* __restrict__ b_head,      // (120,)
    const float* __restrict__ V,           // (120, 9)
    const float* __restrict__ c_bias,      // (9,)
    float* __restrict__ ds,                // (B2, 81, 120)
    mom_store_t* __restrict__ mo_s,        // (B2, 81, 120)
    int Bn, float beta_val, float norm_eps, float mom, float lr_h
) {
    __shared__ __align__(16) float s_V[N_CLS][C_DIM];
    __shared__ __align__(16) float s_g[C_DIM];
    __shared__ __align__(16) float s_b[C_DIM];
    __shared__ float s_c[N_CLS];

    for (int idx = threadIdx.x; idx < C_DIM * N_CLS; idx += blockDim.x) {
        int c = idx / N_CLS, q = idx - c * N_CLS;
        s_V[q][c] = V[idx];
    }
    if (threadIdx.x < C_DIM) { s_g[threadIdx.x] = g_head[threadIdx.x]; s_b[threadIdx.x] = b_head[threadIdx.x]; }
    if (threadIdx.x < N_CLS) s_c[threadIdx.x] = c_bias[threadIdx.x];
    __syncthreads();

    int row0 = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int N_rows = Bn * P_DIM;
    if (row0 >= N_rows) return;
    int b0 = row0 / P_DIM;
    int p  = row0 - b0 * P_DIM;
    size_t off0 = (size_t)row0 * C_DIM;

    float4 g4 = (lane < 30) ? reinterpret_cast<const float4*>(s_g)[lane] : make_float4(0, 0, 0, 0);
    float4 b4 = (lane < 30) ? reinterpret_cast<const float4*>(s_b)[lane] : make_float4(0, 0, 0, 0);
    int target = (int)yr[row0];

    float s0v[4], us0v[4];
    load4_f32(s0 + off0, lane, s0v);
    load4_f32(us0 + off0, lane, us0v);

    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        float beta_signed = (half_idx == 0) ? beta_val : -beta_val;
        size_t off   = (size_t)(row0 + half_idx * N_rows) * C_DIM;
        size_t off_p = ((size_t)(b0 + half_idx * Bn) * P_PAD + p) * C_DIM;

        float dsv[4], s_raw[4], sc[4];
        load4_f32(ds + off, lane, dsv);

        float sm_s = 0.0f;
        if (lane < 30) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { s_raw[k] = s0v[k] + dsv[k]; sm_s += s_raw[k]; }
        } else {
            s_raw[0] = s_raw[1] = s_raw[2] = s_raw[3] = 0.0f;
        }
        float mu = warp_sum(sm_s) * (1.0f / (float)C_DIM);
        float sq = 0.0f;
        if (lane < 30) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { sc[k] = s_raw[k] - mu; sq += sc[k] * sc[k]; }
        } else {
            sc[0] = sc[1] = sc[2] = sc[3] = 0.0f;
        }
        float var = warp_sum(sq) * (1.0f / (float)C_DIM);
        float inv_in = rsqrtf(var + norm_eps);
        float inv_rd = rsqrtf(var + 1e-5f);

        float gu[4], u_tmp[4], g_acc[4];
        load4_h16(d_us_pad + off_p, lane, gu);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            gu[k] *= INV_S_NUDG;
            u_tmp[k] = sc[k] * inv_in;
        }
        ln120_bwd(u_tmp, inv_in, gu, lane, g_acc); // g_acc = d_s_e

        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        if (lane < 30) {
            u_tmp[0] = sc[0] * inv_rd; u_tmp[1] = sc[1] * inv_rd;
            u_tmp[2] = sc[2] * inv_rd; u_tmp[3] = sc[3] * inv_rd;
            h0 = fmaf(u_tmp[0], g4.x, b4.x);
            h1 = fmaf(u_tmp[1], g4.y, b4.y);
            h2 = fmaf(u_tmp[2], g4.z, b4.z);
            h3 = fmaf(u_tmp[3], g4.w, b4.w);
        }

        float lg[N_CLS];
        #pragma unroll
        for (int q = 0; q < N_CLS; ++q) {
            if (lane < 30) {
                float4 v4 = reinterpret_cast<const float4*>(s_V[q])[lane];
                lg[q] = fmaf(h0, v4.x, fmaf(h1, v4.y, fmaf(h2, v4.z, h3 * v4.w)));
            } else {
                lg[q] = 0.0f;
            }
        }
        #pragma unroll
        for (int off_s = 16; off_s > 0; off_s >>= 1) {
            #pragma unroll
            for (int q = 0; q < N_CLS; ++q) lg[q] += __shfl_xor_sync(0xffffffff, lg[q], off_s);
        }
        float max_l = -1e30f;
        #pragma unroll
        for (int q = 0; q < N_CLS; ++q) { lg[q] += s_c[q]; max_l = fmaxf(max_l, lg[q]); }
        float sum_e = 0.0f;
        #pragma unroll
        for (int q = 0; q < N_CLS; ++q) { lg[q] = __expf(lg[q] - max_l); sum_e += lg[q]; }
        float inv_se = 1.0f / sum_e;
        #pragma unroll
        for (int q = 0; q < N_CLS; ++q) {
            lg[q] = (lg[q] * inv_se - ((q == target) ? 1.0f : 0.0f)) * (1.0f / (float)P_DIM);
        }

        if (lane < 30) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (int q = 0; q < N_CLS; ++q) {
                float4 v4 = reinterpret_cast<const float4*>(s_V[q])[lane];
                float lq = lg[q];
                a0 = fmaf(lq, v4.x, a0); a1 = fmaf(lq, v4.y, a1);
                a2 = fmaf(lq, v4.z, a2); a3 = fmaf(lq, v4.w, a3);
            }
            gu[0] = a0 * g4.x; gu[1] = a1 * g4.y; gu[2] = a2 * g4.z; gu[3] = a3 * g4.w;
        } else {
            gu[0] = gu[1] = gu[2] = gu[3] = 0.0f;
        }
        ln120_bwd(u_tmp, inv_rd, gu, lane, sc); // sc = gC_s

        float r4v[4], msv[4];
        load4_h16(r4_h16 + off, lane, r4v);
        load4_mom(mo_s + off, lane, msv);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g = fmaf(beta_signed, sc[k], r4v[k] * INV_S_NUDG - g_acc[k]);
            msv[k] = fmaf(mom, msv[k], -lr_h * g);
            dsv[k] += msv[k];
            s_raw[k] += msv[k];
        }
        store4_mom(mo_s + off, lane, msv);
        store4_f32(ds + off, lane, dsv);

        ln120_inplace(s_raw, lane, norm_eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) s_raw[k] = (s_raw[k] - us0v[k]) * S_NUDG;
        store4_h16(du_s_pad + off_p, lane, s_raw);
    }
}

// Unpack dh_t_pad_h16 (B2, 120, 176) -> dh_t (B2, 120, 162) FP32 (unscaled)
__global__ void k_unpack_pad_h16_to_f32(const half* __restrict__ in_pad, float* __restrict__ out, int n_rows, int D, int D_pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * D;
    int stride = gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int r = idx / D;
        int c = idx - r * D;
        out[idx] = __half2float(in_pad[(size_t)r * D_pad + c]) * INV_S_NUDG;
    }
}

// Unpack the FP32 master (scaled, padded) -> unscaled FP32 (REC_FP32_MASTER)
__global__ void k_unpack_pad_f32(const float* __restrict__ in_pad, float* __restrict__ out, int n_rows, int D, int D_pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * D;
    int stride = gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int r = idx / D;
        int c = idx - r * D;
        out[idx] = in_pad[(size_t)r * D_pad + c] * INV_S_NUDG;
    }
}

// Add bs[C] in-place to [n_rows, C]
__global__ void k_add_bias_c_f32(float* __restrict__ mat, const float* __restrict__ bias, int n_rows) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    float v[4], b[4];
    load4_f32(mat + (size_t)row * C_DIM, lane, v);
    load4_f32(bias, lane, b);
    #pragma unroll
    for (int k = 0; k < 4; ++k) v[k] += b[k];
    store4_f32(mat + (size_t)row * C_DIM, lane, v);
}

// ---------------------- Exact FP32 Contrastive EP Grad, VarPen, Readout CE, Answer Update ----------------------
// Compute us_pm = LN(s0 + ds), du_s_pm_T = (us_pm - us0)^T, us_pm_T = us_pm^T (1 block per board, B2 blocks)
__global__ void k_ep_ln_tr_delta(
    const float* __restrict__ base0,    // (Bn, 81, 120) s0 or t0
    const float* __restrict__ u0,       // (Bn, 81, 120) us0 or ut0
    const float* __restrict__ dz,       // (B2, 81, 120) ds or dt
    float* __restrict__ u_out,          // (B2, 81, 120) nullable
    float* __restrict__ du_out,         // (B2, 81, 120) nullable
    float* __restrict__ u_T_out,        // (B2, 120, 81) nullable
    float* __restrict__ du_T_out,       // (B2, 120, 81) nullable
    int Bn, float norm_eps
) {
    __shared__ float sm[P_DIM][C_DIM + 1];
    int b = blockIdx.x;
    int b0 = (b < Bn) ? b : (b - Bn);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const float* b0_p = base0 + (size_t)b0 * D_STATE;
    const float* u0_p = u0    + (size_t)b0 * D_STATE;
    const float* dz_p = dz    + (size_t)b  * D_STATE;
    float* uo_p  = u_out  ? (u_out  + (size_t)b * D_STATE) : nullptr;
    float* duo_p = du_out ? (du_out + (size_t)b * D_STATE) : nullptr;

    for (int p = wid; p < P_DIM; p += 8) {
        size_t off = (size_t)p * C_DIM;
        float v[4], d[4], u0v[4], du[4];
        load4_f32(b0_p + off, lane, v);
        load4_f32(dz_p + off, lane, d);
        load4_f32(u0_p + off, lane, u0v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] += d[k];
        ln120_inplace(v, lane, norm_eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) du[k] = v[k] - u0v[k];
        if (uo_p)  store4_f32(uo_p + off, lane, v);
        if (duo_p) store4_f32(duo_p + off, lane, du);
        if (u_T_out && lane < 30) {
            int c0 = lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) sm[p][c0 + k] = v[k];
        }
    }
    if (u_T_out) {
        __syncthreads();
        float* uT_p = u_T_out + (size_t)b * D_STATE;
        for (int idx = threadIdx.x; idx < D_STATE; idx += blockDim.x) {
            int c = idx / P_DIM;
            int p = idx - c * P_DIM;
            uT_p[idx] = sm[p][c];
        }
    }
    if (du_T_out) {
        __syncthreads();
        for (int p = wid; p < P_DIM; p += 8) {
            size_t off = (size_t)p * C_DIM;
            float u0v[4];
            load4_f32(u0_p + off, lane, u0v);
            if (lane < 30) {
                int c0 = lane * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) sm[p][c0 + k] -= u0v[k];
            }
        }
        __syncthreads();
        float* duT_p = du_T_out + (size_t)b * D_STATE;
        for (int idx = threadIdx.x; idx < D_STATE; idx += blockDim.x) {
            int c = idx / P_DIM;
            int p = idx - c * P_DIM;
            duT_p[idx] = sm[p][c];
        }
    }
}

// Parallel 1-block-per-row kernel for z_pm = z0 + dz and e_s = sign * sc * r * act'(pre)
// Launch: <<<B2 * R, D>>> (completely coalesced!)
__global__ void k_ep_e_act(
    const float* __restrict__ z0,      // (Bn, R, D)
    const float* __restrict__ pre0,    // (Bn, R, D)
    const float* __restrict__ act0,    // (Bn, R, D)
    const float* __restrict__ r0,      // (Bn, R, D)
    const float* __restrict__ dz,      // (B2, R, D)
    const float* __restrict__ dpre,    // (B2, R, D)
    float* __restrict__ z_pm_out,      // (B2, R, D)
    float* __restrict__ e_s_out,       // (B2, R, D)
    int Bn, int R, int D, float sc, float act_t, float inv_t
) {
    int row = blockIdx.x;
    int b = row / R;
    int r = row - b * R;
    int b0 = (b < Bn) ? b : (b - Bn);
    float sgn = (b < Bn) ? sc : -sc;
    int d = threadIdx.x;
    if (d >= D) return;
    size_t off0 = ((size_t)b0 * R + r) * D + d;
    size_t off  = (size_t)row * D + d;
    float dzv = dz[off];
    z_pm_out[off] = z0[off0] + dzv;
    float pre = pre0[off0] + dpre[off];
    float rv = (r0[off0] + dzv) - (act_temp_f(pre, act_t, inv_t) - act0[off0]);
    e_s_out[off] = sgn * rv * act_temp_grad_f(pre, act_t);
}

// Compute signed scaled r2_pm_T = sign * sc * ((r2_0 + dt)^T - dt_hat_T) (1 block per board, B2 blocks)
__global__ void k_ep_r2_T(
    const float* __restrict__ r2_0,     // (Bn, 81, 120)
    const float* __restrict__ dt,       // (B2, 81, 120)
    const float* __restrict__ dt_hat_T, // (B2, 120, 81)
    float* __restrict__ r2_s_T_out,     // (B2, 120, 81)
    int Bn, float sc
) {
    __shared__ float sm[P_DIM][C_DIM + 1];
    int b = blockIdx.x;
    int b0 = (b < Bn) ? b : (b - Bn);
    float sgn = (b < Bn) ? sc : -sc;
    const float* r20_b = r2_0 + (size_t)b0 * D_STATE;
    const float* dt_b  = dt   + (size_t)b  * D_STATE;
    for (int idx = threadIdx.x; idx < D_STATE; idx += blockDim.x) {
        int p = idx / C_DIM;
        int c = idx - p * C_DIM;
        sm[p][c] = r20_b[idx] + dt_b[idx];
    }
    __syncthreads();
    const float* dth = dt_hat_T + (size_t)b * D_STATE;
    float* out = r2_s_T_out + (size_t)b * D_STATE;
    for (int idx = threadIdx.x; idx < D_STATE; idx += blockDim.x) {
        int c = idx / P_DIM;
        int p = idx - c * P_DIM;
        out[idx] = sgn * (sm[p][c] - dth[idx]);
    }
}

// Parallel column sum: <<<64, D>>> (each of 64 blocks reduces a stripe of rows and atomicAdds into out[D])
__global__ void k_col_sum_f32(const float* __restrict__ mat, float* __restrict__ out, int N_rows, int D) {
    int d = threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int r = blockIdx.x; r < N_rows; r += gridDim.x) {
        s += mat[(size_t)r * D + d];
    }
    atomicAdd(out + d, s);
}

__global__ void k_ep_r4_and_diff(
    const float* __restrict__ r4_0,    // (Bn, 81, 120)
    const float* __restrict__ ds,      // (B2, 81, 120)
    const float* __restrict__ ds_hat,  // (B2, 81, 120)
    float* __restrict__ r4_s_pm,       // (B2, 81, 120)
    float* __restrict__ r4_diff,       // (Bn, 81, 120)
    int Bn, float sc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = Bn * D_STATE;
    int stride = gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        size_t off_m = (size_t)total + idx;
        float r0v = r4_0[idx];
        float rp = sc * ((r0v + ds[idx]) - ds_hat[idx]);
        float rm = -sc * ((r0v + ds[off_m]) - ds_hat[off_m]);
        r4_s_pm[idx] = rp;
        r4_s_pm[off_m] = rm;
        r4_diff[idx] = rp + rm;
    }
}

// Parallel stem grad: <<<P_DIM, C_DIM>>> (81 blocks x 120 threads, outputs zeroed before launch)
__global__ void k_ep_stem_grad(
    const float* __restrict__ r4_diff, // (Bn, 81, 120)
    const uint8_t* __restrict__ pxr,   // (Bn, 81)
    float* __restrict__ g_Ws,          // (37, 120) - accumulates rows 0..9
    float* __restrict__ g_bs,          // (120,)
    float* __restrict__ g_bc2,         // (120,)
    float* __restrict__ r4_p_sum,      // (81, 120)
    int Bn
) {
    int p = blockIdx.x;
    int c = threadIdx.x;
    if (p >= P_DIM || c >= C_DIM) return;
    float dsum[10];
    #pragma unroll
    for (int d = 0; d < 10; ++d) dsum[d] = 0.0f;
    float ps = 0.0f;
    for (int b = 0; b < Bn; ++b) {
        float v = r4_diff[((size_t)b * P_DIM + p) * C_DIM + c];
        int dig = (int)pxr[(size_t)b * P_DIM + p];
        dsum[dig] += v;
        ps += v;
    }
    r4_p_sum[(size_t)p * C_DIM + c] = ps;
    #pragma unroll
    for (int d = 0; d < 10; ++d) {
        if (dsum[d] != 0.0f) atomicAdd(g_Ws + (size_t)d * C_DIM + c, dsum[d]);
    }
    atomicAdd(g_bs + c, ps);
    atomicAdd(g_bc2 + c, ps);
}

__global__ void k_var_pen_derivs(
    const float* __restrict__ t_pred,     // (B, 81, 120)
    const float* __restrict__ s_pred,     // (B, 81, 120)
    float* __restrict__ d_t_pred_T,       // (B, 120, 81)
    float* __restrict__ d_s_pred,         // (B, 81, 120)
    int B, float var_pen, float var_target
) {
    __shared__ float sm[P_DIM][C_DIM + 1];
    int b = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float coeff = -2.0f * var_pen / ((float)B * (float)P_DIM * (float)C_DIM);

    const float* tb = t_pred + (size_t)b * D_STATE;
    const float* sb = s_pred + (size_t)b * D_STATE;
    float* dsb = d_s_pred + (size_t)b * D_STATE;

    for (int p = wid; p < P_DIM; p += 8) {
        size_t off = (size_t)p * C_DIM;
        float v[4];
        load4_f32(tb + off, lane, v);
        float sm_v = (lane < 30) ? (v[0] + v[1] + v[2] + v[3]) : 0.0f;
        float mu = warp_sum(sm_v) * (1.0f / (float)C_DIM);
        float sq = 0.0f;
        if (lane < 30) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { v[k] -= mu; sq += v[k] * v[k]; }
        }
        float var = warp_sum(sq) * (1.0f / (float)C_DIM);
        float scale = (var < var_target) ? (coeff * (var_target - var)) : 0.0f;
        if (lane < 30) {
            int c0 = lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) sm[p][c0 + k] = scale * v[k];
        }

        load4_f32(sb + off, lane, v);
        sm_v = (lane < 30) ? (v[0] + v[1] + v[2] + v[3]) : 0.0f;
        mu = warp_sum(sm_v) * (1.0f / (float)C_DIM);
        sq = 0.0f;
        if (lane < 30) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) { v[k] -= mu; sq += v[k] * v[k]; }
        }
        var = warp_sum(sq) * (1.0f / (float)C_DIM);
        scale = (var < var_target) ? (coeff * (var_target - var)) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] *= scale;
        store4_f32(dsb + off, lane, v);
    }
    __syncthreads();
    float* dtb = d_t_pred_T + (size_t)b * D_STATE;
    for (int idx = threadIdx.x; idx < D_STATE; idx += blockDim.x) {
        int c = idx / P_DIM;
        int p = idx - c * P_DIM;
        dtb[idx] = sm[p][c];
    }
}

__global__ void k_ce_grad_psi(
    const float* __restrict__ s_free,   // (B, 81, 120)
    const uint8_t* __restrict__ py,     // (B, 81)
    const float* __restrict__ g_head,   // (120,)
    const float* __restrict__ b_head,   // (120,)
    const float* __restrict__ V,        // (120, 9)
    const float* __restrict__ c_bias,   // (9,)
    float* __restrict__ g_g_head,       // (120,)
    float* __restrict__ g_b_head,       // (120,)
    float* __restrict__ g_V,            // (120, 9)
    float* __restrict__ g_c,            // (9,)
    float* __restrict__ d_loss,         // (1,)
    int B
) {
    __shared__ float s_V[C_DIM][N_CLS];
    __shared__ float s_g[C_DIM];
    __shared__ float s_b[C_DIM];
    __shared__ float s_c[N_CLS];
    __shared__ float acc_g[C_DIM];
    __shared__ float acc_b[C_DIM];
    __shared__ float acc_V[C_DIM][N_CLS];
    __shared__ float acc_c[N_CLS];
    __shared__ float acc_loss;

    int b = blockIdx.x;
    for (int idx = threadIdx.x; idx < C_DIM * N_CLS; idx += blockDim.x) {
        int c = idx / N_CLS, q = idx - c * N_CLS;
        s_V[c][q] = V[idx];
        acc_V[c][q] = 0.0f;
    }
    if (threadIdx.x < C_DIM) {
        s_g[threadIdx.x] = g_head[threadIdx.x];
        s_b[threadIdx.x] = b_head[threadIdx.x];
        acc_g[threadIdx.x] = 0.0f;
        acc_b[threadIdx.x] = 0.0f;
    }
    if (threadIdx.x < N_CLS) { s_c[threadIdx.x] = c_bias[threadIdx.x]; acc_c[threadIdx.x] = 0.0f; }
    if (threadIdx.x == 0) acc_loss = 0.0f;
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float inv_BP = 1.0f / ((float)B * (float)P_DIM);
    const float* sb = s_free + (size_t)b * D_STATE;
    const uint8_t* pyb = py + (size_t)b * P_DIM;

    for (int p = wid; p < P_DIM; p += 8) {
        float u[4];
        load4_f32(sb + (size_t)p * C_DIM, lane, u);
        ln120_inplace(u, lane, 1e-5f);
        float h[4];
        if (lane < 30) {
            int c0 = lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) h[k] = u[k] * s_g[c0 + k] + s_b[c0 + k];
        } else {
            h[0] = h[1] = h[2] = h[3] = 0.0f;
        }
        float lg[N_CLS];
        float max_l = -1e30f;
        #pragma unroll
        for (int q = 0; q < N_CLS; ++q) {
            float dot = 0.0f;
            if (lane < 30) {
                int c0 = lane * 4;
                dot = h[0] * s_V[c0][q] + h[1] * s_V[c0 + 1][q] +
                      h[2] * s_V[c0 + 2][q] + h[3] * s_V[c0 + 3][q];
            }
            lg[q] = warp_sum(dot) + s_c[q];
            max_l = fmaxf(max_l, lg[q]);
        }
        float sum_e = 0.0f;
        #pragma unroll
        for (int q = 0; q < N_CLS; ++q) sum_e += expf(lg[q] - max_l);
        float lse = max_l + logf(sum_e);
        int target = (int)pyb[p];
        if (lane == 0) atomicAdd(&acc_loss, (lse - lg[target]) * inv_BP);

        float dl[N_CLS];
        #pragma unroll
        for (int q = 0; q < N_CLS; ++q) {
            dl[q] = (expf(lg[q] - lse) - ((q == target) ? 1.0f : 0.0f)) * inv_BP;
        }
        if (lane == 0) {
            #pragma unroll
            for (int q = 0; q < N_CLS; ++q) atomicAdd(&acc_c[q], dl[q]);
        }
        if (lane < 30) {
            int c0 = lane * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float dh = 0.0f;
                #pragma unroll
                for (int q = 0; q < N_CLS; ++q) {
                    dh += dl[q] * s_V[c0 + k][q];
                    atomicAdd(&acc_V[c0 + k][q], h[k] * dl[q]);
                }
                atomicAdd(&acc_g[c0 + k], dh * u[k]);
                atomicAdd(&acc_b[c0 + k], dh);
            }
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < C_DIM * N_CLS; idx += blockDim.x) {
        int c = idx / N_CLS, q = idx - c * N_CLS;
        atomicAdd(g_V + idx, acc_V[c][q]);
    }
    if (threadIdx.x < C_DIM) {
        atomicAdd(g_g_head + threadIdx.x, acc_g[threadIdx.x]);
        atomicAdd(g_b_head + threadIdx.x, acc_b[threadIdx.x]);
    }
    if (threadIdx.x < N_CLS) atomicAdd(g_c + threadIdx.x, acc_c[threadIdx.x]);
    if (threadIdx.x == 0) atomicAdd(d_loss, acc_loss);
}

__global__ void k_answer_update_dy(
    const float* __restrict__ y_old,
    const float* __restrict__ s_free,
    float* __restrict__ y_new,
    float* __restrict__ d_dy,
    int B, float y_rate
) {
    __shared__ float s_d2[8], s_n2[8];
    int b = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const float* yo = y_old + (size_t)b * D_STATE;
    const float* sf = s_free + (size_t)b * D_STATE;
    float* yn = y_new + (size_t)b * D_STATE;
    float d2 = 0.0f, n2 = 0.0f;
    float omr = 1.0f - y_rate;
    for (int idx = threadIdx.x; idx < D_STATE; idx += blockDim.x) {
        float yov = yo[idx];
        float ynv = (y_rate == 1.0f) ? sf[idx] : (omr * yov + y_rate * sf[idx]);
        yn[idx] = ynv;
        float df = ynv - yov;
        d2 += df * df;
        n2 += ynv * ynv;
    }
    d2 = warp_sum(d2);
    n2 = warp_sum(n2);
    if (lane == 0) { s_d2[wid] = d2; s_n2[wid] = n2; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float td = 0.0f, tn = 0.0f;
        for (int w = 0; w < 8; ++w) { td += s_d2[w]; tn += s_n2[w]; }
        atomicAdd(d_dy, (sqrtf(td) / (sqrtf(tn) + 1e-12f)) / (float)B);
    }
}

// ---------------------- 15-leaf Adam + Per-Leaf LR Scale + Spectral Projection + EMA ----------------------
struct ParamList15 {
    float* p[15];
    const float* g[15];
    float* m[15];
    float* v[15];
    float* out_p[15];
    float* ema[15];
    float lr_scale[15];
    int n[15];
};

__global__ void k_grad_norm_sq15(ParamList15 pl, float* __restrict__ d_gnorm_sq) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float s_th = 0.0f, s_ps = 0.0f;
    for (int t = 0; t < 15; ++t) {
        const float* gp = pl.g[t];
        int nt = pl.n[t];
        float loc = 0.0f;
        for (int i = tid; i < nt; i += stride) {
            float gv = gp[i];
            loc += gv * gv;
        }
        if (t < 11) s_th += loc;
        else        s_ps += loc;
    }
    s_th = warp_sum(s_th);
    s_ps = warp_sum(s_ps);
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(d_gnorm_sq + 0, s_th + s_ps);
        atomicAdd(d_gnorm_sq + 1, s_th);
    }
}

__global__ void k_adam_blend15(
    ParamList15 pl,
    const float* __restrict__ d_gnorm_sq,
    float clip, float wd, float b1, float b2, float eps,
    float lr, float inv_bc1, float inv_bc2, int inplace
) {
    float g_norm = sqrtf(d_gnorm_sq[0]);
    float clip_scale = (g_norm > clip) ? (clip / (g_norm + 1e-30f)) : 1.0f;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float one_m_b1 = 1.0f - b1;
    float one_m_b2 = 1.0f - b2;

    for (int t = 0; t < 15; ++t) {
        float* pp = pl.p[t];
        const float* gp = pl.g[t];
        float* mp = pl.m[t];
        float* vp = pl.v[t];
        float* op = inplace ? pp : pl.out_p[t];
        float neg_lr_s = -lr * pl.lr_scale[t];
        int nt = pl.n[t];
        for (int i = tid; i < nt; i += stride) {
            float pv = pp[i];
            float gv = gp[i] * clip_scale + wd * pv;
            float mk = b1 * mp[i] + one_m_b1 * gv;
            float vk = b2 * vp[i] + one_m_b2 * (gv * gv);
            if (inplace) {
                mp[i] = mk;
                vp[i] = vk;
            }
            float m_hat = mk * inv_bc1;
            float v_hat = vk * inv_bc2;
            op[i] = pv + neg_lr_s * (m_hat / (sqrtf(v_hat) + eps));
        }
    }
}

__global__ void k_ema_update15(ParamList15 pl, float decay) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float omd = 1.0f - decay;
    for (int t = 0; t < 15; ++t) {
        const float* pp = pl.out_p[t];
        float* ep = pl.ema[t];
        if (!ep) continue;
        int nt = pl.n[t];
        for (int i = tid; i < nt; i += stride) {
            ep[i] = decay * ep[i] + omd * pp[i];
        }
    }
}

struct MixMats4 {
    float* W[4];
    const float* v0[4];
    int M[4];
    int N[4];
};

__global__ void k_project_spectral4(MixMats4 mm, float cap, int n_iter) {
    int id = blockIdx.x;
    float* W = mm.W[id];
    const float* v0 = mm.v0[id];
    int M = mm.M[id];
    int N = mm.N[id];

    __shared__ float s_v[256];
    __shared__ float s_u[256];
    __shared__ float s_red[8];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid < N) s_v[tid] = v0[tid];
    __syncthreads();

    auto norm_vec = [&](float* vec, int len) -> float {
        float loc = (tid < len) ? (vec[tid] * vec[tid]) : 0.0f;
        loc = warp_sum(loc);
        if (lane == 0) s_red[wid] = loc;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_red[0] = sqrtf(tot);
        }
        __syncthreads();
        return s_red[0];
    };

    float nv = norm_vec(s_v, N);
    if (tid < N) s_v[tid] /= (nv + 1e-12f);
    __syncthreads();

    for (int it = 0; it < n_iter; ++it) {
        if (tid < M) {
            const float* row = W + (size_t)tid * N;
            float acc = 0.0f;
            for (int j = 0; j < N; ++j) acc += row[j] * s_v[j];
            s_u[tid] = acc;
        }
        __syncthreads();
        float nu = norm_vec(s_u, M);
        if (tid < M) s_u[tid] /= (nu + 1e-12f);
        __syncthreads();

        if (tid < N) {
            float acc = 0.0f;
            for (int r = 0; r < M; ++r) acc += W[(size_t)r * N + tid] * s_u[r];
            s_v[tid] = acc;
        }
        __syncthreads();
        nv = norm_vec(s_v, N);
        if (tid < N) s_v[tid] /= (nv + 1e-12f);
        __syncthreads();
    }

    if (tid < M) {
        const float* row = W + (size_t)tid * N;
        float acc = 0.0f;
        for (int j = 0; j < N; ++j) acc += row[j] * s_v[j];
        s_u[tid] = acc;
    }
    __syncthreads();
    float sigma = norm_vec(s_u, M);
    float scale = fminf(1.0f, cap / (sigma + 1e-8f));
    if (scale < 1.0f) {
        int tot = M * N;
        for (int idx = tid; idx < tot; idx += blockDim.x) W[idx] *= scale;
    }
}

// ---------------------- CUDA Graph Cache for Nudged Heavy-Ball Loop ----------------------
struct NudgGraphKey {
    int Bn;
    int chunk_steps;
    float beta, lr_h, mom, norm_eps, act_t;
    uintptr_t p_key;
    bool operator==(const NudgGraphKey& o) const {
        return Bn == o.Bn && chunk_steps == o.chunk_steps &&
               beta == o.beta && lr_h == o.lr_h && mom == o.mom &&
               norm_eps == o.norm_eps && act_t == o.act_t && p_key == o.p_key;
    }
};

struct NudgGraphKeyHash {
    size_t operator()(const NudgGraphKey& k) const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix((uint64_t)k.Bn); mix((uint64_t)k.chunk_steps);
        mix((uint64_t)k.p_key);
        uint32_t fb;
        memcpy(&fb, &k.beta, 4); mix(fb);
        memcpy(&fb, &k.lr_h, 4); mix(fb);
        memcpy(&fb, &k.mom, 4); mix(fb);
        memcpy(&fb, &k.norm_eps, 4); mix(fb);
        memcpy(&fb, &k.act_t, 4); mix(fb);
        return (size_t)h;
    }
};

static std::unordered_map<NudgGraphKey, cudaGraphExec_t, NudgGraphKeyHash> g_nudg_graphs;

// ---------------------- Internal C++ helpers ----------------------
static inline void run_one_sweep_fp32_from_u(
    int Ba,
    const float* Wt1, const float* bt1,
    const float* Wt2, const float* bt2,
    const float* Wc1, const float* bc1,
    const float* Wc2,
    const float* u_act,
    float* h_t, float* t_act, float* h_c, float* f_out,
    float norm_eps, float act_t, float inv_t, cudaStream_t stream
) {
    int Ba_pad = Ba;
    if      (Ba <= 8)   Ba_pad = 8;
    else if (Ba <= 16)  Ba_pad = 16;
    else if (Ba <= 32)  Ba_pad = 32;
    else if (Ba <= 64)  Ba_pad = 64;
    else if (Ba <= 96)  Ba_pad = 96;
    else if (Ba <= 128) Ba_pad = 128;

    // 1. h_t (Ba, 120, 162) = act(u_act^T @ Wt1 + bt1) [zero transpose, exact FP32!]
    lt_gemm_ex(C_DIM, DT_DIM, P_DIM, u_act, Wt1, nullptr, nullptr, h_t, 1.0f, 0.0f, 0, 1, 0, 2, 2,
               Ba_pad, (int64_t)P_DIM * C_DIM, 0, (int64_t)C_DIM * DT_DIM, stream);
    k_bias_act_f32<<<(Ba * C_DIM * DT_DIM + 255) / 256, 256, 0, stream>>>(h_t, h_t, bt1, DT_DIM, Ba * C_DIM, act_t, inv_t);

    // 2. t_act (Ba, 81, 120) = LN((h_t @ Wt2 + bt2)^T) = LN(Wt2^T @ h_t^T + bt2) [zero transpose, exact FP32!]
    lt_gemm_ex(P_DIM, C_DIM, DT_DIM, Wt2, h_t, nullptr, nullptr, t_act, 1.0f, 0.0f, 0, 1, 1, 2, 2,
               Ba_pad, 0, (int64_t)C_DIM * DT_DIM, (int64_t)P_DIM * C_DIM, stream);
    k_bias_ln_f32_w<<<(Ba * P_DIM + 7) / 8, 256, 0, stream>>>(t_act, bt2, norm_eps, Ba);

    // 3. h_c (Ba, 81, 240) = act(t_act @ Wc1 + bc1)
    lt_gemm(Ba_pad * P_DIM, DC_DIM, C_DIM, t_act, Wc1, nullptr, nullptr, h_c, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_bias_act_f32<<<(Ba * P_DIM * DC_DIM + 255) / 256, 256, 0, stream>>>(h_c, h_c, bc1, DC_DIM, Ba * P_DIM, act_t, inv_t);

    // 4. f_out (Ba, 81, 120) = h_c @ Wc2 (bc2 + x_inj_act fused into the following store/gram kernel!)
    lt_gemm(Ba_pad * P_DIM, C_DIM, DC_DIM, h_c, Wc2, nullptr, nullptr, f_out, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
}

static void run_block_sweep_fp32(
    int B,
    const float* Wt1, const float* bt1,
    const float* Wt2, const float* bt2,
    const float* Wc1, const float* bc1,
    const float* Wc2, const float* bc2,
    const float* x_inj, const float* s_in,
    float* ht_out, float* t_out, float* hc_out, float* s_out,
    float* tmp_u, float* tmp_uT, float* tmp_tT,
    float norm_eps, float act_t, float inv_t, cudaStream_t stream
) {
    k_ln_tr_f32<<<B, 256, 0, stream>>>(s_in, nullptr, tmp_uT, norm_eps);
    lt_gemm(B * C_DIM, DT_DIM, P_DIM, tmp_uT, Wt1, nullptr, nullptr, ht_out, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_bias_act_f32<<<(B * C_DIM * DT_DIM + 255) / 256, 256, 0, stream>>>(ht_out, ht_out, bt1, DT_DIM, B * C_DIM, act_t, inv_t);

    lt_gemm(B * C_DIM, P_DIM, DT_DIM, ht_out, Wt2, nullptr, nullptr, tmp_tT, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_tr_f32_add_bias<<<B, 256, 0, stream>>>(tmp_tT, bt2, t_out);

    k_ln_f32_w<<<(B * P_DIM + 7) / 8, 256, 0, stream>>>(t_out, tmp_u, norm_eps, B * P_DIM);
    lt_gemm(B * P_DIM, DC_DIM, C_DIM, tmp_u, Wc1, nullptr, nullptr, hc_out, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_bias_act_f32<<<(B * P_DIM * DC_DIM + 255) / 256, 256, 0, stream>>>(hc_out, hc_out, bc1, DC_DIM, B * P_DIM, act_t, inv_t);

    lt_gemm(B * P_DIM, C_DIM, DC_DIM, hc_out, Wc2, nullptr, nullptr, s_out, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_add_bias_xinj_f32<<<(B * P_DIM + 7) / 8, 256, 0, stream>>>(s_out, bc2, x_inj, B * P_DIM);
}

static void emit_one_nudg_step(
    int Bn, float beta, float lr_h, float mom, float norm_eps, float act_t, float inv_t,
    const half* Wt1_u_pad, const half* Wt2_u_pad, const half* Wc1_u, const half* Wc2_u,
    const float* g_head, const float* b_head, const float* V, const float* c_bias,
    const uint8_t* yr,
    const float* s0, const float* t0, const float* us0, const float* ut0,
    const half2* pre_z_ht0_pad, const half2* pre_z_hc0,
    const float* r2_0, const float* r4_0,
    float* dt, float* ds,
    mom_store_t* mo_ht_pad, mom_store_t* mo_t, mom_store_t* mo_hc, mom_store_t* mo_s,
    float* dhm_ht_pad, float* dhm_hc,
    half* du_s_pad_h16, half* dh_t_pad_h16, half* du_t_h16, half* dh_c_h16,
    half* dpre_ht_pad_h16, half* dt_hat_pad_h16, half* dpre_hc_h16, half* ds_hat_h16,
    half* r1_pad_h16, half* r1_act_pad_h16, half* r2_pad_h16,
    half* r3_h16, half* r3_act_h16, half* r4_h16,
    half* bwd_ht_pad_h16, half* bwd_hc_h16, half* d_us_pad_h16, half* d_ut_h16,
    cudaStream_t stream
) {
    int B2 = 2 * Bn;
    int n_ht_vec8_bn = Bn * C_DIM * (DT_PAD / 8);
    int n_hc_vec8_bn = Bn * P_DIM * (DC_DIM / 8);
    int n_ht_vec8    = B2 * C_DIM * (DT_PAD / 8);
    int n_hc_vec8    = B2 * P_DIM * (DC_DIM / 8);
    int n_rows_bn    = Bn * P_DIM;
    constexpr int64_t STRIDE_PAD_PC = (int64_t)P_PAD * C_DIM;
    constexpr int64_t STRIDE_HT_PAD = (int64_t)C_DIM * DT_PAD;

    // Fork channel-half pipeline onto g_stream_b so Tensor Core GEMMs & elementwise kernels overlap!
    cudaEventRecord(g_ev_a, stream);
    cudaStreamWaitEvent(g_stream_b, g_ev_a, 0);

    // Stream A (token half — ZERO transposes via strided batched GEMMs on (B2, 96, 120)!)
    lt_gemm_ex(C_DIM, DT_PAD, P_PAD,  du_s_pad_h16, Wt1_u_pad, nullptr, nullptr, dpre_ht_pad_h16, 1.0f, 0.0f, 0, 1, 0, 0, 0,
               B2, STRIDE_PAD_PC, 0, STRIDE_HT_PAD, stream, g_ws);
    k_nudg_res_h_vec<<<528, 256, 0, stream>>>(pre_z_ht0_pad, dh_t_pad_h16, dpre_ht_pad_h16, r1_pad_h16, r1_act_pad_h16, n_ht_vec8_bn, act_t);
    lt_gemm_ex(P_PAD, C_DIM, DT_PAD,  Wt1_u_pad, r1_act_pad_h16, nullptr, nullptr, d_us_pad_h16,  1.0f, 0.0f, 0, 0, 1, 0, 0,
               B2, 0, STRIDE_HT_PAD, STRIDE_PAD_PC, stream, g_ws);

    lt_gemm_ex(P_PAD, C_DIM, DT_PAD,  Wt2_u_pad, dh_t_pad_h16, nullptr, nullptr, dt_hat_pad_h16,  1.0f, 0.0f, 0, 1, 1, 0, 0,
               B2, 0, STRIDE_HT_PAD, STRIDE_PAD_PC, stream, g_ws);
    k_nudg_res_t<<<(n_rows_bn + 7) / 8, 256, 0, stream>>>(r2_0, dt, dt_hat_pad_h16, r2_pad_h16, Bn);
    lt_gemm_ex(C_DIM, DT_PAD, P_PAD,  r2_pad_h16, Wt2_u_pad, nullptr, nullptr, bwd_ht_pad_h16,    1.0f, 0.0f, 0, 1, 1, 0, 0,
               B2, STRIDE_PAD_PC, 0, STRIDE_HT_PAD, stream, g_ws);

    // Stream B (channel half): Wc1 -> res_hc -> Wc1^T, Wc2 -> res_s -> Wc2^T
    lt_gemm(B2 * P_DIM, DC_DIM, C_DIM,  du_t_h16,     Wc1_u,     nullptr, nullptr, dpre_hc_h16,      1.0f, 0.0f, 0, 0, 0, 0, 0, g_stream_b, g_ws_b);
    k_nudg_res_h_vec<<<528, 256, 0, g_stream_b>>>(pre_z_hc0, dh_c_h16, dpre_hc_h16, r3_h16, r3_act_h16, n_hc_vec8_bn, act_t);
    lt_gemm(B2 * P_DIM, C_DIM,  DC_DIM, r3_act_h16,     Wc1_u,     nullptr, nullptr, d_ut_h16,       1.0f, 0.0f, 0, 0, 1, 0, 0, g_stream_b, g_ws_b);

    lt_gemm(B2 * P_DIM, C_DIM,  DC_DIM, dh_c_h16,     Wc2_u,     nullptr, nullptr, ds_hat_h16,       1.0f, 0.0f, 0, 0, 0, 0, 0, g_stream_b, g_ws_b);
    k_nudg_res_s<<<(n_rows_bn + 7) / 8, 256, 0, g_stream_b>>>(r4_0, ds, ds_hat_h16, r4_h16, Bn);
    lt_gemm(B2 * P_DIM, DC_DIM, C_DIM,  r4_h16,         Wc2_u,     nullptr, nullptr, bwd_hc_h16,     1.0f, 0.0f, 0, 0, 1, 0, 0, g_stream_b, g_ws_b);

    // Phase 1 sync between A and B before Phase 2 updates
    cudaEventRecord(g_ev_b, g_stream_b);
    cudaEventRecord(g_ev_a, stream);
    cudaStreamWaitEvent(stream, g_ev_b, 0);
    cudaStreamWaitEvent(g_stream_b, g_ev_a, 0);

    // Phase 2: 4 independent heavy-ball updates (ZERO transposes!)
    k_nudg_upd_s_rows<<<(n_rows_bn + 7) / 8, 256, 0, stream>>>(s0, us0, r4_h16, d_us_pad_h16, du_s_pad_h16, yr, g_head, b_head, V, c_bias, ds, mo_s, Bn, beta, norm_eps, mom, lr_h);
    k_nudg_upd_h_vec<<<528, 256, 0, stream>>>(r1_pad_h16, bwd_ht_pad_h16, mo_ht_pad, dh_t_pad_h16, dhm_ht_pad, n_ht_vec8, mom, lr_h);

    k_nudg_upd_t<<<(n_rows_bn + 7) / 8, 256, 0, g_stream_b>>>(t0, ut0, r2_pad_h16, d_ut_h16, dt, mo_t, du_t_h16, Bn, norm_eps, mom, lr_h);
    k_nudg_upd_h_vec<<<528, 256, 0, g_stream_b>>>(r3_h16, bwd_hc_h16, mo_hc, dh_c_h16, dhm_hc, n_hc_vec8, mom, lr_h);

    // Join stream B back into main stream
    cudaEventRecord(g_ev_b, g_stream_b);
    cudaStreamWaitEvent(stream, g_ev_b, 0);
}

// ---------------------- Exported C API ----------------------
extern "C" int rec_fp32_master() { return REC_FP32_MASTER; }

extern "C" int rec_init() {
    if (!g_lt) cublasLtCreate(&g_lt);
    if (!g_ws) cudaMalloc(&g_ws, g_ws_size);
    if (!g_ws_b) cudaMalloc(&g_ws_b, g_ws_size);
    if (!g_stream_b) cudaStreamCreateWithFlags(&g_stream_b, cudaStreamNonBlocking);
    if (!g_ev_a) cudaEventCreateWithFlags(&g_ev_a, cudaEventDisableTiming);
    if (!g_ev_b) cudaEventCreateWithFlags(&g_ev_b, cudaEventDisableTiming);
    if (!g_h_count) cudaHostAlloc(&g_h_count, 2 * sizeof(int), cudaHostAllocDefault);
    return 0;
}

extern "C" void rec_free_graph_cache() {
    for (auto& kv : g_nudg_graphs) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    g_nudg_graphs.clear();
}

extern "C" void rec_autotune_gemms(
    int B,
    const float* Wt1, const float* Wt2, const float* Wc1, const float* Wc2,
    const half* Wt1_u_pad, const half* Wt2_u_pad, const half* Wc1_u, const half* Wc2_u,
    float* fA, float* fB, float* fC, float* fD,
    half* bufA, half* bufB, half* bufC, half* bufD,
    cudaStream_t stream
) {
    g_autotune_mode = 1;
    int free_bs[] = {8, 16, 32, 64, 96, 128};
    for (int ba : free_bs) {
        if (ba > B) continue;
        lt_gemm_ex(C_DIM, DT_DIM, P_DIM, fA,  Wt1, nullptr, nullptr, fB, 1.0f, 0.0f, 0, 1, 0, 2, 2,
                   ba, (int64_t)P_DIM * C_DIM, 0, (int64_t)C_DIM * DT_DIM, stream);
        lt_gemm_ex(P_DIM, C_DIM, DT_DIM, Wt2, fB,  nullptr, nullptr, fC, 1.0f, 0.0f, 0, 1, 1, 2, 2,
                   ba, 0, (int64_t)C_DIM * DT_DIM, (int64_t)P_DIM * C_DIM, stream);
        lt_gemm(ba * P_DIM, DC_DIM, C_DIM,  fC, Wc1, nullptr, nullptr, fD, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
        lt_gemm(ba * P_DIM, C_DIM,  DC_DIM, fD, Wc2, nullptr, nullptr, fA, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    }
    constexpr int64_t STRIDE_PAD_PC = (int64_t)P_PAD * C_DIM;
    constexpr int64_t STRIDE_HT_PAD = (int64_t)C_DIM * DT_PAD;
    int nudg_b2[] = {B, 2 * B};
    for (int b2 : nudg_b2) {
        if (b2 <= 0) continue;
        lt_gemm_ex(C_DIM, DT_PAD, P_PAD,  bufA, Wt1_u_pad, nullptr, nullptr, bufB, 1.0f, 0.0f, 0, 1, 0, 0, 0,
                   b2, STRIDE_PAD_PC, 0, STRIDE_HT_PAD, stream);
        lt_gemm_ex(P_PAD, C_DIM, DT_PAD,  Wt1_u_pad, bufB, nullptr, nullptr, bufA, 1.0f, 0.0f, 0, 0, 1, 0, 0,
                   b2, 0, STRIDE_HT_PAD, STRIDE_PAD_PC, stream);
        lt_gemm_ex(P_PAD, C_DIM, DT_PAD,  Wt2_u_pad, bufB, nullptr, nullptr, bufA, 1.0f, 0.0f, 0, 1, 1, 0, 0,
                   b2, 0, STRIDE_HT_PAD, STRIDE_PAD_PC, stream);
        lt_gemm_ex(C_DIM, DT_PAD, P_PAD,  bufA, Wt2_u_pad, nullptr, nullptr, bufB, 1.0f, 0.0f, 0, 1, 1, 0, 0,
                   b2, STRIDE_PAD_PC, 0, STRIDE_HT_PAD, stream);
        lt_gemm(b2 * P_DIM, DC_DIM, C_DIM,  bufC, Wc1_u,     nullptr, nullptr, bufD, 1.0f, 0.0f, 0, 0, 0, 0, 0, stream);
        lt_gemm(b2 * P_DIM, C_DIM,  DC_DIM, bufD, Wc2_u,     nullptr, nullptr, bufC, 1.0f, 0.0f, 0, 0, 0, 0, 0, stream);
        lt_gemm(b2 * P_DIM, DC_DIM, C_DIM,  bufC, Wc2_u,     nullptr, nullptr, bufD, 1.0f, 0.0f, 0, 0, 1, 0, 0, stream);
        lt_gemm(b2 * P_DIM, C_DIM,  DC_DIM, bufD, Wc1_u,     nullptr, nullptr, bufC, 1.0f, 0.0f, 0, 0, 1, 0, 0, stream);
    }
    cudaStreamSynchronize(stream);
    g_autotune_mode = 0;
}

extern "C" void rec_prep_weights_and_embed(
    int B, float norm_eps,
    const float* Ws, const float* bs,
    const float* Wt1, const float* Wt2, const float* Wc1, const float* Wc2,
    const float* Wy,
    const float* pos_oh,     // (81, 27)
    const uint8_t* px,       // (B, 81)
    const float* y_carry,    // (B, 81, 120)
    half* Wt1_u_pad, half* Wt2_u_pad,
    half* Wc1_u,     half* Wc2_u,
    float* pos_emb,    // (81, 120)
    float* ln_y,       // (B, 81, 120)
    float* y_wy,       // (B, 81, 120)
    float* x_inj_f32,  // (B, 81, 120)
    cudaStream_t stream
) {
    k_prep_weights<<<64, 256, 0, stream>>>(Wt1, Wt2, Wc1, Wc2, Wt1_u_pad, Wt2_u_pad, Wc1_u, Wc2_u);

    lt_gemm(P_DIM, C_DIM, F_POS, pos_oh, Ws + 10 * C_DIM, nullptr, nullptr, pos_emb, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_add_bias_c_f32<<<(P_DIM + 7) / 8, 256, 0, stream>>>(pos_emb, bs, P_DIM);

    k_ln_f32_w<<<(B * P_DIM + 7) / 8, 256, 0, stream>>>(y_carry, ln_y, norm_eps, B * P_DIM);
    lt_gemm(B * P_DIM, C_DIM, C_DIM, ln_y, Wy, nullptr, nullptr, y_wy, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);

    k_embed_combine_w<<<(B * P_DIM + 7) / 8, 256, 0, stream>>>(px, Ws, pos_emb, y_wy, x_inj_f32, B);
}

extern "C" void rec_free_phase(
    int B, int T_max, int cold, int n_polish,
    float norm_eps, float act_t, float inv_t, float aa_lam, float aa_beta,
    float skip_tol, int check_every,
    // Exact FP32 weights
    const float* Wt1, const float* bt1,
    const float* Wt2, const float* bt2,
    const float* Wc1, const float* bc1,
    const float* Wc2, const float* bc2,
    // Inputs
    const float* x_inj_f32, const float* s0_bias_f32,
    const float* s_warm, // (B, 81, 120) used when cold == 0
    // Exact FP32 Anderson scratch
    float* F_f32, float* G_f32, float* gram, float* a_board,
    float* r_accum, float* d_gn2, float* d_x2,
    float* x_act, float* u_act, float* f_act, float* f_tmp, float* x_inj_act,
    float* h_t_act, float* t_act, float* h_c_act,
    int* active_idx, int* active_tmp, int* conv_flag, int* keep_src_pos,
    int* done_dst_board, int* done_src_pos, int* d_counts,
    float* s_final,
    // Outputs z_free (B) + FP32 polish scratch
    float* zf0, float* zf1, float* zf2, float* zf3,
    float* tmp_u, float* tmp_uT, float* tmp_tT,
    cudaStream_t stream
) {
    int rowsB = B * P_DIM;
    float skip_tol2 = skip_tol * skip_tol;
    int Ba = B;

    cudaMemsetAsync(d_gn2, 0, B * sizeof(float), stream);
    cudaMemsetAsync(d_x2,  0, B * sizeof(float), stream);
    cudaMemsetAsync(r_accum, 0, B * M_FREE * sizeof(float), stream);

    if (cold) {
        k_init_cold0_f32_w<<<(rowsB + 7) / 8, 256, 0, stream>>>(
            x_inj_f32, s0_bias_f32, F_f32, G_f32, f_act, x_inj_act, active_idx, B, aa_beta);
    } else {
        k_init_warm_prep_f32_w<<<(rowsB + 7) / 8, 256, 0, stream>>>(
            s_warm, x_inj_f32, x_act, u_act, x_inj_act, active_idx, norm_eps, B);
        run_one_sweep_fp32_from_u(B, Wt1, bt1, Wt2, bt2, Wc1, bc1, Wc2,
                                  u_act, h_t_act, t_act, h_c_act, f_act, norm_eps, act_t, inv_t, stream);
        k_init_warm0_store_f32_w<<<(rowsB + 7) / 8, 256, 0, stream>>>(
            f_act, x_act, bc2, x_inj_act, F_f32, G_f32, B, aa_beta);
    }

    auto do_compact = [&](float* buf_to_save, float* opt_src, float* opt_dst) -> bool {
        k_compact_meta<<<1, 1, 0, stream>>>(
            active_idx, conv_flag, active_tmp, keep_src_pos, done_dst_board, done_src_pos, d_counts, Ba);
        cudaMemcpyAsync(g_h_count, d_counts, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        int new_Ba = g_h_count[0];
        int n_done = g_h_count[1];
        if (n_done > 0) {
            k_scatter_done_f32<<<n_done, 256, 0, stream>>>(buf_to_save, s_final, done_dst_board, done_src_pos);
            if (new_Ba > 0) {
                k_compact_boards_f32<<<new_Ba, 256, 0, stream>>>(
                    x_inj_f32, x_inj_act, opt_src, opt_dst, active_tmp, keep_src_pos);
            }
            int* tmp = active_idx; active_idx = active_tmp; active_tmp = tmp;
            Ba = new_Ba;
            return true;
        }
        return false;
    };

    float* cur_f = f_act;
    float* nxt_f = f_tmp;
    for (int k = 1; k < M_FREE && k < T_max && Ba > 0; ++k) {
        int rows = Ba * P_DIM;
        k_ln_f32_w<<<(rows + 7) / 8, 256, 0, stream>>>(cur_f, u_act, norm_eps, rows);
        run_one_sweep_fp32_from_u(Ba, Wt1, bt1, Wt2, bt2, Wc1, bc1, Wc2,
                                  u_act, h_t_act, t_act, h_c_act, nxt_f, norm_eps, act_t, inv_t, stream);
        k_warm_store_f32_w<<<(rows + 7) / 8, 256, 0, stream>>>(
            nxt_f, cur_f, bc2, x_inj_act, F_f32, G_f32, active_idx, d_gn2, d_x2, k, Ba, aa_beta);
        k_finalize_gram_conv_cholesky<<<(Ba + 3) / 4, 128, 0, stream>>>(
            gram, r_accum, d_gn2, d_x2, a_board, active_idx, conv_flag, k, skip_tol2, Ba, (double)aa_lam, 0, 0);

        if (skip_tol > 0.0f && k >= 2 && (k % check_every == 0 || k == M_FREE - 1)) {
            bool shrunk = do_compact(nxt_f, nxt_f, cur_f);
            if (Ba == 0) break;
            if (!shrunk) { float* sw = cur_f; cur_f = nxt_f; nxt_f = sw; }
        } else {
            float* sw = cur_f; cur_f = nxt_f; nxt_f = sw;
        }
    }

    if (Ba > 0 && T_max > M_FREE) {
        k_init_gram_f32<<<Ba, 256, 0, stream>>>(G_f32, gram, active_idx);
        k_finalize_gram_conv_cholesky<<<(Ba + 3) / 4, 128, 0, stream>>>(
            gram, r_accum, d_gn2, d_x2, a_board, active_idx, nullptr, 0, skip_tol2, Ba, (double)aa_lam, 0, 1);

        for (int k = M_FREE; k < T_max; ++k) {
            int rows = Ba * P_DIM;
            k_anderson_mix_ln_f32_w<<<(rows + 7) / 8, 256, 0, stream>>>(
                F_f32, a_board, active_idx, x_act, u_act, norm_eps, Ba);
            run_one_sweep_fp32_from_u(Ba, Wt1, bt1, Wt2, bt2, Wc1, bc1, Wc2,
                                      u_act, h_t_act, t_act, h_c_act, f_act, norm_eps, act_t, inv_t, stream);
            int slot = k % M_FREE;
            k_g_update_gram_dot_f32_w<<<dim3(Ba, 9), 256, 0, stream>>>(
                f_act, x_act, bc2, x_inj_act, F_f32, G_f32, active_idx, r_accum, d_gn2, d_x2, slot, Ba, aa_beta);
            int do_chol = (k < T_max - 1) ? 1 : 0;
            k_finalize_gram_conv_cholesky<<<(Ba + 3) / 4, 128, 0, stream>>>(
                gram, r_accum, d_gn2, d_x2, a_board, active_idx, conv_flag, slot, skip_tol2, Ba, (double)aa_lam, 1, do_chol);

            if (skip_tol > 0.0f && ((k + 1 - M_FREE) % check_every == 0) && k < T_max - 1) {
                do_compact(f_act, nullptr, nullptr);
                if (Ba == 0) break;
            }
        }
        if (Ba > 0) {
            k_scatter_final_f32<<<Ba, 256, 0, stream>>>(f_act, s_final, active_idx);
        }
    } else if (Ba > 0) {
        k_scatter_final_f32<<<Ba, 256, 0, stream>>>(cur_f, s_final, active_idx);
    }

    // Final exact FP32 block sweep(s) to populate full tuple z_free = (zf0, zf1, zf2, zf3)
    const float* s_src = s_final;
    int sweeps = (n_polish > 0) ? n_polish : 1;
    for (int p = 0; p < sweeps; ++p) {
        run_block_sweep_fp32(B, Wt1, bt1, Wt2, bt2, Wc1, bc1, Wc2, bc2,
                             x_inj_f32, s_src, zf0, zf1, zf2, zf3,
                             tmp_u, tmp_uT, tmp_tT, norm_eps, act_t, inv_t, stream);
        s_src = zf3;
    }
}

extern "C" void rec_prune_select(
    int B, int prune_k, int n_keep,
    const float* y_carry, const uint8_t* py,
    const float* g_head, const float* b_head, const float* V, const float* c_bias,
    const int* pos_perm,
    int* solved_buf, int* rows_out,
    cudaStream_t stream
) {
    k_eval_solved<<<B, 256, 0, stream>>>(y_carry, py, g_head, b_head, V, c_bias, solved_buf);
    k_prune_select_rows<<<1, 1, 0, stream>>>(solved_buf, pos_perm, rows_out, B, prune_k, n_keep);
}

extern "C" void rec_nudged_and_grads(
    int B, int Bn, int has_prune, int T_nudg, int use_graph,
    float beta, float lr_h, float mom, float norm_eps, float act_t, float inv_t,
    float var_pen, float var_target, float y_rate,
    // FP32 params
    const float* Ws, const float* bs,
    const float* Wt1, const float* bt1,
    const float* Wt2, const float* bt2,
    const float* Wc1, const float* bc1,
    const float* Wc2, const float* bc2,
    const float* Wy,
    const float* g_head, const float* b_head, const float* V, const float* c_bias,
    // FP16 unscaled weights for nudged delta GEMMs
    const half* Wt1_u_pad, const half* Wt2_u_pad, const half* Wc1_u, const half* Wc2_u,
    const float* pos_oh, // (81, 27)
    // Batch inputs (full B)
    const uint8_t* px, const uint8_t* py, const float* y_carry, const float* x_inj,
    const float* zf0, const float* zf1, const float* zf2, const float* zf3,
    const int* rows, // nullable if !has_prune
    // Full-B pred/var_pen scratch
    float* full_t_pred, float* full_s_pred, float* full_tmp_u, float* full_tmp_uT, float* full_tmp_tT,
    // Base Bn buffers
    uint8_t* pxr, uint8_t* yr, float* ycr, float* xir,
    float* ht0, float* t0, float* hc0, float* s0,
    float* us0, float* ut0,
    float* pre_ht0, float* act_ht0, float* r1_0,
    float* r2_0,
    float* pre_hc0, float* act_hc0, float* r3_0,
    float* r4_0,
    half2* pre_z_ht0_pad, half2* pre_z_hc0,
    // Nudged 2*Bn state + scratch
    float* dh_t, float* dt, float* dh_c, float* ds,
    mom_store_t* mo_ht_pad, mom_store_t* mo_t, mom_store_t* mo_hc, mom_store_t* mo_s,
    float* dhm_ht_pad, float* dhm_hc,
    half* du_s_T_h16, half* dh_t_pad_h16, half* du_t_h16, half* dh_c_h16,
    half* dpre_ht_pad_h16, half* dt_hat_T_pad_h16, half* dpre_hc_h16, half* ds_hat_h16,
    half* r1_pad_h16, half* r1_act_pad_h16, half* r2_h16, half* r2_T_pad_h16,
    half* r3_h16, half* r3_act_h16, half* r4_h16,
    half* bwd_ht_pad_h16, half* bwd_hc_h16, half* d_us_T_pad_h16, half* d_ut_h16,
    // Contrastive FP32 scratch (2*Bn)
    float* ep_us_pm_T, float* ep_dus_pm_T, float* ep_ut_pm, float* ep_dut_pm,
    float* ep_dpre_ht, float* ep_ht_pm, float* ep_e1_s,
    float* ep_dt_hat_T, float* ep_r2_s_T,
    float* ep_dpre_hc, float* ep_hc_pm, float* ep_e3_s,
    float* ep_ds_hat, float* ep_r4_s, float* ep_r4_diff, float* ep_r4_p_sum,
    // Outputs: y_new (B, 81, 120), 15 grads, d_logs [0]=e_free_sum, [1]=loss, [2]=dy
    float* y_new,
    float* g_Ws, float* g_bs, float* g_Wt1, float* g_bt1, float* g_Wt2, float* g_bt2,
    float* g_Wc1, float* g_bc1, float* g_Wc2, float* g_bc2, float* g_Wy,
    float* g_g_head, float* g_b_head, float* g_V, float* g_c,
    float* d_logs,
    cudaStream_t stream
) {
    int B2 = 2 * Bn;
    cudaMemsetAsync(d_logs, 0, 3 * sizeof(float), stream);

    // 1. Compute full-B predictions for e_free AND var_penalty_pred (exact FP32!)
    // r1_full: ht_hat(zf3)
    k_ln_tr_f32<<<B, 256, 0, stream>>>(zf3, nullptr, full_tmp_uT, norm_eps);
    lt_gemm(B * C_DIM, DT_DIM, P_DIM, full_tmp_uT, Wt1, nullptr, nullptr, ep_ht_pm, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_bias_act_f32<<<(B * C_DIM * DT_DIM + 255) / 256, 256, 0, stream>>>(ep_ht_pm, ep_ht_pm, bt1, DT_DIM, B * C_DIM, act_t, inv_t);
    k_sub_norm2_f32<<<128, 256, 0, stream>>>(zf0, ep_ht_pm, nullptr, d_logs + 0, B * C_DIM * DT_DIM);

    // t_pred = t_hat(zf0)
    lt_gemm(B * C_DIM, P_DIM, DT_DIM, zf0, Wt2, nullptr, nullptr, full_tmp_tT, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_tr_f32_add_bias<<<B, 256, 0, stream>>>(full_tmp_tT, bt2, full_t_pred);
    k_sub_norm2_f32<<<128, 256, 0, stream>>>(zf1, full_t_pred, nullptr, d_logs + 0, B * D_STATE);

    // hc_pred = hc_hat(zf1)
    k_ln_f32_w<<<(B * P_DIM + 7) / 8, 256, 0, stream>>>(zf1, full_tmp_u, norm_eps, B * P_DIM);
    lt_gemm(B * P_DIM, DC_DIM, C_DIM, full_tmp_u, Wc1, nullptr, nullptr, ep_hc_pm, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_bias_act_f32<<<(B * P_DIM * DC_DIM + 255) / 256, 256, 0, stream>>>(ep_hc_pm, ep_hc_pm, bc1, DC_DIM, B * P_DIM, act_t, inv_t);
    k_sub_norm2_f32<<<128, 256, 0, stream>>>(zf2, ep_hc_pm, nullptr, d_logs + 0, B * P_DIM * DC_DIM);

    // s_pred = s_hat(zf2, x_inj)
    lt_gemm(B * P_DIM, C_DIM, DC_DIM, zf2, Wc2, nullptr, nullptr, full_s_pred, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_add_bias_xinj_f32<<<(B * P_DIM + 7) / 8, 256, 0, stream>>>(full_s_pred, bc2, x_inj, B * P_DIM);
    k_sub_norm2_f32<<<128, 256, 0, stream>>>(zf3, full_s_pred, nullptr, d_logs + 0, B * D_STATE);

    // 2. Gather (or copy) Bn rows into base buffers (ht0, t0, hc0, s0, xir, pxr, yr, ycr)
    if (has_prune) {
        k_gather_rows_u8<<<Bn, 128, 0, stream>>>(px, pxr, rows, P_DIM);
        k_gather_rows_u8<<<Bn, 128, 0, stream>>>(py, yr,  rows, P_DIM);
        k_gather_rows_f32<<<Bn, 256, 0, stream>>>(y_carry, ycr, rows, D_STATE);
        k_gather_rows_f32<<<Bn, 256, 0, stream>>>(x_inj,   xir, rows, D_STATE);
        k_gather_rows_f32<<<Bn, 256, 0, stream>>>(zf0, ht0, rows, C_DIM * DT_DIM);
        k_gather_rows_f32<<<Bn, 256, 0, stream>>>(zf1, t0,  rows, D_STATE);
        k_gather_rows_f32<<<Bn, 256, 0, stream>>>(zf2, hc0, rows, P_DIM * DC_DIM);
        k_gather_rows_f32<<<Bn, 256, 0, stream>>>(zf3, s0,  rows, D_STATE);
    } else {
        cudaMemcpyAsync(pxr, px,      (size_t)Bn * P_DIM * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(yr,  py,      (size_t)Bn * P_DIM * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(ycr, y_carry, (size_t)Bn * D_STATE * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(xir, x_inj,   (size_t)Bn * D_STATE * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(ht0, zf0,     (size_t)Bn * C_DIM * DT_DIM * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(t0,  zf1,     (size_t)Bn * D_STATE * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(hc0, zf2,     (size_t)Bn * P_DIM * DC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(s0,  zf3,     (size_t)Bn * D_STATE * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }

    // 3. Base pass ONCE in exact FP32 on Bn rows: us0, ut0, pre_ht0, act_ht0, r1_0, r2_0, pre_hc0, act_hc0, r3_0, r4_0
    k_ln_tr_f32<<<Bn, 256, 0, stream>>>(s0, us0, full_tmp_uT, norm_eps);
    lt_gemm(Bn * C_DIM, DT_DIM, P_DIM, full_tmp_uT, Wt1, nullptr, nullptr, pre_ht0, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_bias_act_f32<<<(Bn * C_DIM * DT_DIM + 255) / 256, 256, 0, stream>>>(pre_ht0, act_ht0, bt1, DT_DIM, Bn * C_DIM, act_t, inv_t);
    k_sub_norm2_f32<<<128, 256, 0, stream>>>(ht0, act_ht0, r1_0, nullptr, Bn * C_DIM * DT_DIM);

    lt_gemm(Bn * C_DIM, P_DIM, DT_DIM, ht0, Wt2, nullptr, nullptr, full_tmp_tT, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_tr_f32_add_bias<<<Bn, 256, 0, stream>>>(full_tmp_tT, bt2, full_tmp_u);
    k_sub_norm2_f32<<<128, 256, 0, stream>>>(t0, full_tmp_u, r2_0, nullptr, Bn * D_STATE);

    k_ln_f32_w<<<(Bn * P_DIM + 7) / 8, 256, 0, stream>>>(t0, ut0, norm_eps, Bn * P_DIM);
    lt_gemm(Bn * P_DIM, DC_DIM, C_DIM, ut0, Wc1, nullptr, nullptr, pre_hc0, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_bias_act_f32<<<(Bn * P_DIM * DC_DIM + 255) / 256, 256, 0, stream>>>(pre_hc0, act_hc0, bc1, DC_DIM, Bn * P_DIM, act_t, inv_t);
    k_sub_norm2_f32<<<128, 256, 0, stream>>>(hc0, act_hc0, r3_0, nullptr, Bn * P_DIM * DC_DIM);

    lt_gemm(Bn * P_DIM, C_DIM, DC_DIM, hc0, Wc2, nullptr, nullptr, full_tmp_u, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_add_bias_xinj_f32<<<(Bn * P_DIM + 7) / 8, 256, 0, stream>>>(full_tmp_u, bc2, xir, Bn * P_DIM);
    k_sub_norm2_f32<<<128, 256, 0, stream>>>(s0, full_tmp_u, r4_0, nullptr, Bn * D_STATE);

    // Pack (pre0, r0*S_NUDG) into compact half2 (zero-padded to DT_PAD for ht) ONCE pre-loop
    k_pack_pre_r0_pad<<<256, 256, 0, stream>>>(pre_ht0, r1_0, pre_z_ht0_pad, Bn * C_DIM, DT_DIM, DT_PAD);
    k_pack_pre_r0_pad<<<256, 256, 0, stream>>>(pre_hc0, r3_0, pre_z_hc0,     Bn * P_DIM, DC_DIM, DC_DIM);

    // 4. Zero dz, mo (BF16), and pre-prepared FP16 inputs (including padded rows 81..95!) for step 0
    cudaMemsetAsync(dt,   0, (size_t)B2 * D_STATE * sizeof(float), stream);
    cudaMemsetAsync(ds,   0, (size_t)B2 * D_STATE * sizeof(float), stream);
    cudaMemsetAsync(mo_ht_pad, 0, (size_t)B2 * C_DIM * DT_PAD * sizeof(mom_store_t), stream);
    cudaMemsetAsync(mo_t,  0, (size_t)B2 * D_STATE * sizeof(mom_store_t), stream);
    cudaMemsetAsync(mo_hc, 0, (size_t)B2 * P_DIM * DC_DIM * sizeof(mom_store_t), stream);
    cudaMemsetAsync(mo_s,  0, (size_t)B2 * D_STATE * sizeof(mom_store_t), stream);
    cudaMemsetAsync(du_s_T_h16,   0, (size_t)B2 * P_PAD * C_DIM * sizeof(half), stream);
    cudaMemsetAsync(r2_T_pad_h16, 0, (size_t)B2 * P_PAD * C_DIM * sizeof(half), stream);
    cudaMemsetAsync(dh_t_pad_h16, 0, (size_t)B2 * C_DIM * DT_PAD * sizeof(half), stream);
    cudaMemsetAsync(du_t_h16,     0, (size_t)B2 * D_STATE * sizeof(half), stream);
    cudaMemsetAsync(dh_c_h16,     0, (size_t)B2 * P_DIM * DC_DIM * sizeof(half), stream);
#if REC_FP32_MASTER
    cudaMemsetAsync(dhm_ht_pad, 0, (size_t)B2 * C_DIM * DT_PAD * sizeof(float), stream);
    cudaMemsetAsync(dhm_hc,     0, (size_t)B2 * P_DIM * DC_DIM * sizeof(float), stream);
#endif

    // 5. Run T_nudg delta heavy-ball steps (using cached 50-step 2-stream CUDA Graph when enabled!)
    constexpr int CHUNK = 50;
    int done = 0;
    if (use_graph && T_nudg >= CHUNK) {
        uintptr_t pkey = (uintptr_t)Wt1_u_pad ^ ((uintptr_t)V << 1) ^ ((uintptr_t)dh_t_pad_h16 << 2) ^ ((uintptr_t)s0 << 3);
        NudgGraphKey gkey{Bn, CHUNK, beta, lr_h, mom, norm_eps, act_t, pkey};
        auto it = g_nudg_graphs.find(gkey);
        if (it == g_nudg_graphs.end()) {
            emit_one_nudg_step(Bn, beta, lr_h, mom, norm_eps, act_t, inv_t,
                Wt1_u_pad, Wt2_u_pad, Wc1_u, Wc2_u, g_head, b_head, V, c_bias, yr,
                s0, t0, us0, ut0, pre_z_ht0_pad, pre_z_hc0, r2_0, r4_0,
                dt, ds, mo_ht_pad, mo_t, mo_hc, mo_s, dhm_ht_pad, dhm_hc,
                du_s_T_h16, dh_t_pad_h16, du_t_h16, dh_c_h16,
                dpre_ht_pad_h16, dt_hat_T_pad_h16, dpre_hc_h16, ds_hat_h16,
                r1_pad_h16, r1_act_pad_h16, r2_T_pad_h16, r3_h16, r3_act_h16, r4_h16,
                bwd_ht_pad_h16, bwd_hc_h16, d_us_T_pad_h16, d_ut_h16, stream);
            done = 1;

            cudaGraph_t graph;
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
            for (int s = 0; s < CHUNK; ++s) {
                emit_one_nudg_step(Bn, beta, lr_h, mom, norm_eps, act_t, inv_t,
                    Wt1_u_pad, Wt2_u_pad, Wc1_u, Wc2_u, g_head, b_head, V, c_bias, yr,
                    s0, t0, us0, ut0, pre_z_ht0_pad, pre_z_hc0, r2_0, r4_0,
                    dt, ds, mo_ht_pad, mo_t, mo_hc, mo_s, dhm_ht_pad, dhm_hc,
                    du_s_T_h16, dh_t_pad_h16, du_t_h16, dh_c_h16,
                    dpre_ht_pad_h16, dt_hat_T_pad_h16, dpre_hc_h16, ds_hat_h16,
                    r1_pad_h16, r1_act_pad_h16, r2_T_pad_h16, r3_h16, r3_act_h16, r4_h16,
                    bwd_ht_pad_h16, bwd_hc_h16, d_us_T_pad_h16, d_ut_h16, stream);
            }
            cudaStreamEndCapture(stream, &graph);
            cudaGraphExec_t exec = nullptr;
            cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            it = g_nudg_graphs.emplace(gkey, exec).first;
        }
        cudaGraphExec_t exec = it->second;
        while (done + CHUNK <= T_nudg) {
            cudaGraphLaunch(exec, stream);
            done += CHUNK;
        }
    }
    for (; done < T_nudg; ++done) {
        emit_one_nudg_step(Bn, beta, lr_h, mom, norm_eps, act_t, inv_t,
            Wt1_u_pad, Wt2_u_pad, Wc1_u, Wc2_u, g_head, b_head, V, c_bias, yr,
            s0, t0, us0, ut0, pre_z_ht0_pad, pre_z_hc0, r2_0, r4_0,
            dt, ds, mo_ht_pad, mo_t, mo_hc, mo_s, dhm_ht_pad, dhm_hc,
            du_s_T_h16, dh_t_pad_h16, du_t_h16, dh_c_h16,
            dpre_ht_pad_h16, dt_hat_T_pad_h16, dpre_hc_h16, ds_hat_h16,
            r1_pad_h16, r1_act_pad_h16, r2_T_pad_h16, r3_h16, r3_act_h16, r4_h16,
            bwd_ht_pad_h16, bwd_hc_h16, d_us_T_pad_h16, d_ut_h16, stream);
    }

    // Unpack dh_t_pad_h16 -> dh_t (FP32) and dh_c_h16 -> dh_c (FP32) ONCE for exact FP32 contrast
#if REC_FP32_MASTER
    k_unpack_pad_f32<<<256, 256, 0, stream>>>(dhm_ht_pad, dh_t, B2 * C_DIM, DT_DIM, DT_PAD);
    k_unpack_pad_f32<<<256, 256, 0, stream>>>(dhm_hc,     dh_c, B2 * P_DIM, DC_DIM, DC_DIM);
#else
    k_unpack_pad_h16_to_f32<<<256, 256, 0, stream>>>(dh_t_pad_h16, dh_t, B2 * C_DIM, DT_DIM, DT_PAD);
    k_unpack_pad_h16_to_f32<<<256, 256, 0, stream>>>(dh_c_h16,     dh_c, B2 * P_DIM, DC_DIM, DC_DIM);
#endif

    // 6. Exact FP32 Contrastive EP theta-gradient using delta residuals (fully parallel!)
    float sc = -1.0f / (2.0f * beta * (float)Bn);

    // 6a. Wt1, bt1
    k_ep_ln_tr_delta<<<B2, 256, 0, stream>>>(s0, us0, ds, nullptr, nullptr, ep_us_pm_T, ep_dus_pm_T, Bn, norm_eps);
    lt_gemm(B2 * C_DIM, DT_DIM, P_DIM, ep_dus_pm_T, Wt1, nullptr, nullptr, ep_dpre_ht, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_ep_e_act<<<B2 * C_DIM, DT_DIM, 0, stream>>>(
        ht0, pre_ht0, act_ht0, r1_0, dh_t, ep_dpre_ht, ep_ht_pm, ep_e1_s, Bn, C_DIM, DT_DIM, sc, act_t, inv_t);
    cudaMemsetAsync(g_bt1, 0, DT_DIM * sizeof(float), stream);
    k_col_sum_f32<<<64, DT_DIM, 0, stream>>>(ep_e1_s, g_bt1, B2 * C_DIM, DT_DIM);
    lt_gemm(P_DIM, DT_DIM, B2 * C_DIM, ep_us_pm_T, ep_e1_s, nullptr, nullptr, g_Wt1, 1.0f, 0.0f, 0, 1, 0, 2, 2, stream);

    // 6b. Wt2, bt2
    lt_gemm(B2 * C_DIM, P_DIM, DT_DIM, dh_t, Wt2, nullptr, nullptr, ep_dt_hat_T, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_ep_r2_T<<<B2, 256, 0, stream>>>(r2_0, dt, ep_dt_hat_T, ep_r2_s_T, Bn, sc);
    lt_gemm(DT_DIM, P_DIM, B2 * C_DIM, ep_ht_pm, ep_r2_s_T, nullptr, nullptr, g_Wt2, 1.0f, 0.0f, 0, 1, 0, 2, 2, stream);
    cudaMemsetAsync(g_bt2, 0, P_DIM * sizeof(float), stream);
    k_col_sum_f32<<<64, P_DIM, 0, stream>>>(ep_r2_s_T, g_bt2, B2 * C_DIM, P_DIM);

    // 6c. Wc1, bc1
    k_ep_ln_tr_delta<<<B2, 256, 0, stream>>>(t0, ut0, dt, ep_ut_pm, ep_dut_pm, nullptr, nullptr, Bn, norm_eps);
    lt_gemm(B2 * P_DIM, DC_DIM, C_DIM, ep_dut_pm, Wc1, nullptr, nullptr, ep_dpre_hc, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_ep_e_act<<<B2 * P_DIM, DC_DIM, 0, stream>>>(
        hc0, pre_hc0, act_hc0, r3_0, dh_c, ep_dpre_hc, ep_hc_pm, ep_e3_s, Bn, P_DIM, DC_DIM, sc, act_t, inv_t);
    cudaMemsetAsync(g_bc1, 0, DC_DIM * sizeof(float), stream);
    k_col_sum_f32<<<64, DC_DIM, 0, stream>>>(ep_e3_s, g_bc1, B2 * P_DIM, DC_DIM);
    lt_gemm(C_DIM, DC_DIM, B2 * P_DIM, ep_ut_pm, ep_e3_s, nullptr, nullptr, g_Wc1, 1.0f, 0.0f, 0, 1, 0, 2, 2, stream);

    // 6d. Wc2, bc2, Ws, bs, Wy
    lt_gemm(B2 * P_DIM, C_DIM, DC_DIM, dh_c, Wc2, nullptr, nullptr, ep_ds_hat, 1.0f, 0.0f, 0, 0, 0, 2, 2, stream);
    k_ep_r4_and_diff<<<128, 256, 0, stream>>>(r4_0, ds, ep_ds_hat, ep_r4_s, ep_r4_diff, Bn, sc);
    lt_gemm(DC_DIM, C_DIM, B2 * P_DIM, ep_hc_pm, ep_r4_s, nullptr, nullptr, g_Wc2, 1.0f, 0.0f, 0, 1, 0, 2, 2, stream);
    cudaMemsetAsync(g_Ws,  0, 10 * C_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_bs,  0, C_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_bc2, 0, C_DIM * sizeof(float), stream);
    k_ep_stem_grad<<<P_DIM, C_DIM, 0, stream>>>(ep_r4_diff, pxr, g_Ws, g_bs, g_bc2, ep_r4_p_sum, Bn);
    lt_gemm(F_POS, C_DIM, P_DIM, pos_oh, ep_r4_p_sum, nullptr, nullptr, g_Ws + 10 * C_DIM, 1.0f, 0.0f, 0, 1, 0, 2, 2, stream);
    // Wy: LN(ycr)^T @ r4_diff
    k_ln_f32_w<<<(Bn * P_DIM + 7) / 8, 256, 0, stream>>>(ycr, full_tmp_u, norm_eps, Bn * P_DIM);
    lt_gemm(C_DIM, C_DIM, Bn * P_DIM, full_tmp_u, ep_r4_diff, nullptr, nullptr, g_Wy, 1.0f, 0.0f, 0, 1, 0, 2, 2, stream);

    // 7. Add var_penalty_pred gradient on full batch B (accumulates into g_Wt2, g_Wc2, g_bc2)
    if (var_pen > 0.0f) {
        k_var_pen_derivs<<<B, 256, 0, stream>>>(full_t_pred, full_s_pred, full_tmp_tT, full_tmp_u, B, var_pen, var_target);
        lt_gemm(DT_DIM, P_DIM, B * C_DIM, zf0, full_tmp_tT, g_Wt2, nullptr, g_Wt2, 1.0f, 1.0f, 0, 1, 0, 2, 2, stream);
        lt_gemm(DC_DIM, C_DIM, B * P_DIM, zf2, full_tmp_u,  g_Wc2, nullptr, g_Wc2, 1.0f, 1.0f, 0, 1, 0, 2, 2, stream);
        k_col_sum_f32<<<64, C_DIM, 0, stream>>>(full_tmp_u, g_bc2, B * P_DIM, C_DIM);
    }

    // 8. Exact FP32 Readout CE loss + psi_grad on full batch B
    cudaMemsetAsync(g_g_head, 0, C_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_b_head, 0, C_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_V,      0, C_DIM * N_CLS * sizeof(float), stream);
    cudaMemsetAsync(g_c,      0, N_CLS * sizeof(float), stream);
    k_ce_grad_psi<<<B, 256, 0, stream>>>(zf3, py, g_head, b_head, V, c_bias, g_g_head, g_b_head, g_V, g_c, d_logs + 1, B);

    // 9. Answer update + dy
    k_answer_update_dy<<<B, 256, 0, stream>>>(y_carry, zf3, y_new, d_logs + 2, B, y_rate);
}

extern "C" void rec_adam_proj_ema(
    void** p_ptrs, void** g_ptrs, void** m_ptrs, void** v_ptrs, void** out_ptrs, void** ema_ptrs,
    const float* lr_scales, const int* n_elems, void** proj_v0_ptrs,
    float* d_gnorm_sq, // (2,): [0]=all, [1]=theta
    float clip, float wd, float b1, float b2, float eps,
    float lr, float inv_bc1, float inv_bc2, float cap, float ema_decay, int inplace,
    cudaStream_t stream
) {
    ParamList15 pl{};
    for (int i = 0; i < 15; ++i) {
        pl.p[i] = reinterpret_cast<float*>(p_ptrs[i]);
        pl.g[i] = reinterpret_cast<const float*>(g_ptrs[i]);
        pl.m[i] = reinterpret_cast<float*>(m_ptrs[i]);
        pl.v[i] = reinterpret_cast<float*>(v_ptrs[i]);
        pl.out_p[i] = reinterpret_cast<float*>(out_ptrs[i]);
        pl.ema[i] = ema_ptrs ? reinterpret_cast<float*>(ema_ptrs[i]) : nullptr;
        pl.lr_scale[i] = lr_scales[i];
        pl.n[i] = n_elems[i];
    }
    cudaMemsetAsync(d_gnorm_sq, 0, 2 * sizeof(float), stream);
    k_grad_norm_sq15<<<64, 256, 0, stream>>>(pl, d_gnorm_sq);
    k_adam_blend15<<<64, 256, 0, stream>>>(pl, d_gnorm_sq, clip, wd, b1, b2, eps, lr, inv_bc1, inv_bc2, inplace);

    // Param order: 0:Ws, 1:bs, 2:Wt1, 3:bt1, 4:Wt2, 5:bt2, 6:Wc1, 7:bc1, 8:Wc2, 9:bc2, 10:Wy, 11..14:psi
    MixMats4 mm{};
    int mix_idx[4] = {2, 4, 6, 8};
    int mix_M[4]   = {P_DIM, DT_DIM, C_DIM, DC_DIM};
    int mix_N[4]   = {DT_DIM, P_DIM, DC_DIM, C_DIM};
    for (int i = 0; i < 4; ++i) {
        mm.W[i] = inplace ? pl.p[mix_idx[i]] : pl.out_p[mix_idx[i]];
        mm.v0[i] = reinterpret_cast<const float*>(proj_v0_ptrs[i]);
        mm.M[i] = mix_M[i];
        mm.N[i] = mix_N[i];
    }
    k_project_spectral4<<<4, 256, 0, stream>>>(mm, cap, 8);

    if (ema_ptrs && ema_decay > 0.0f) {
        if (inplace) {
            for (int i = 0; i < 15; ++i) pl.out_p[i] = pl.p[i];
        }
        k_ema_update15<<<64, 256, 0, stream>>>(pl, ema_decay);
    }
}

extern "C" void rec_project_spectral_only(
    float* Wt1, float* Wt2, float* Wc1, float* Wc2,
    const float* v0_Wt1, const float* v0_Wt2, const float* v0_Wc1, const float* v0_Wc2,
    float cap, cudaStream_t stream
) {
    MixMats4 mm{};
    mm.W[0] = Wt1; mm.v0[0] = v0_Wt1; mm.M[0] = P_DIM;  mm.N[0] = DT_DIM;
    mm.W[1] = Wt2; mm.v0[1] = v0_Wt2; mm.M[1] = DT_DIM; mm.N[1] = P_DIM;
    mm.W[2] = Wc1; mm.v0[2] = v0_Wc1; mm.M[2] = C_DIM;  mm.N[2] = DC_DIM;
    mm.W[3] = Wc2; mm.v0[3] = v0_Wc2; mm.M[3] = DC_DIM; mm.N[3] = C_DIM;
    k_project_spectral4<<<4, 256, 0, stream>>>(mm, cap, 8);
}



