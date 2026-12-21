#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

static constexpr int P_DIM = 81;
static constexpr int P_PAD = 96;
static constexpr int C_DIM = 512;
static constexpr int DT_DIM = 162;
static constexpr int DT_PAD = 176;
static constexpr int DC_DIM = 1024;
static constexpr int M_FREE = 13;
static constexpr int D_STATE = P_DIM * C_DIM; // 41472
static constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
static constexpr float GELU_K = 0.044715f;

// ---------------------- cuBLASLt global state & algo cache ----------------------
static cublasLtHandle_t g_lt = nullptr;
static void* g_ws = nullptr;
static size_t g_ws_size = 32 * 1024 * 1024;
static int* g_h_count = nullptr;

struct GemmKey {
    int M, N, K;
    int ep;
    int hasC;
    int transA;
    int transB;
    int in_type;  // 0=fp16, 1=bf16, 2=fp32
    int out_type; // 0=fp16, 1=bf16, 2=fp32
    bool operator==(const GemmKey& o) const {
        return M == o.M && N == o.N && K == o.K && ep == o.ep && hasC == o.hasC &&
               transA == o.transA && transB == o.transB && in_type == o.in_type && out_type == o.out_type;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](int v) { h ^= (uint64_t)(uint32_t)v; h *= 1099511628211ULL; };
        mix(k.M); mix(k.N); mix(k.K); mix(k.ep); mix(k.hasC);
        mix(k.transA); mix(k.transB); mix(k.in_type); mix(k.out_type);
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
    if (t == 0) return CUDA_R_16F;
    if (t == 1) return CUDA_R_16BF;
    return CUDA_R_32F;
}

static int g_autotune_mode = 0;

static void lt_gemm(
    int M, int N, int K,
    const void* A, const void* B, const void* C, const void* bias, void* D,
    float alpha, float beta, int ep_mode, int transA, int transB,
    int in_type, int out_type, cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    GemmKey key{M, N, K, ep_mode, (C != nullptr && beta != 0.0f) ? 1 : 0, transA, transB, in_type, out_type};
    auto it = g_gemm_cache.find(key);
    if (it == g_gemm_cache.end()) {
        CachedGemm cg{};
        cudaDataType_t dt_in = to_cuda_dt(in_type);
        cudaDataType_t dt_out = to_cuda_dt(out_type);
        cublasComputeType_t comp = (in_type == 2) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
        cublasLtMatmulDescCreate(&cg.desc, comp, CUDA_R_32F);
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
        cg.valid ? &cg.algo : nullptr, g_ws, g_ws_size, stream
    );
}

// ---------------------- Warp & vector I/O helpers ----------------------
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float gelu_tanh_f(float u) {
    return 0.5f * u * (1.0f + tanhf(SQRT_2_OVER_PI * (u + GELU_K * u * u * u)));
}

__device__ __forceinline__ float gelu_tanh_grad_f(float u) {
    float u2 = u * u;
    float inner = SQRT_2_OVER_PI * (u + GELU_K * u * u2);
    float t = tanhf(inner);
    float sech2 = 1.0f - t * t;
    return 0.5f * (1.0f + t) + 0.5f * u * sech2 * (SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_K * u2));
}

__device__ __forceinline__ void load16_h16(const half* ptr, int lane, float out[16]) {
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    uint4 v0 = p4[lane];
    uint4 v1 = p4[lane + 32];
    const half2* h0 = reinterpret_cast<const half2*>(&v0);
    const half2* h1 = reinterpret_cast<const half2*>(&v1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f0 = __half22float2(h0[k]);
        float2 f1 = __half22float2(h1[k]);
        out[2 * k]     = f0.x;
        out[2 * k + 1] = f0.y;
        out[8 + 2 * k]     = f1.x;
        out[8 + 2 * k + 1] = f1.y;
    }
}

__device__ __forceinline__ void store16_h16(half* ptr, int lane, const float in[16]) {
    uint4 v0, v1;
    half2* h0 = reinterpret_cast<half2*>(&v0);
    half2* h1 = reinterpret_cast<half2*>(&v1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        h0[k] = __floats2half2_rn(in[2 * k], in[2 * k + 1]);
        h1[k] = __floats2half2_rn(in[8 + 2 * k], in[8 + 2 * k + 1]);
    }
    uint4* p4 = reinterpret_cast<uint4*>(ptr);
    p4[lane]      = v0;
    p4[lane + 32] = v1;
}

__device__ __forceinline__ void load16_f32(const float* ptr, int lane, float out[16]) {
    const float4* p4 = reinterpret_cast<const float4*>(ptr);
    float4 a0 = p4[lane * 2];
    float4 a1 = p4[lane * 2 + 1];
    float4 b0 = p4[(lane + 32) * 2];
    float4 b1 = p4[(lane + 32) * 2 + 1];
    out[0] = a0.x; out[1] = a0.y; out[2] = a0.z; out[3] = a0.w;
    out[4] = a1.x; out[5] = a1.y; out[6] = a1.z; out[7] = a1.w;
    out[8] = b0.x; out[9] = b0.y; out[10] = b0.z; out[11] = b0.w;
    out[12] = b1.x; out[13] = b1.y; out[14] = b1.z; out[15] = b1.w;
}

__device__ __forceinline__ void store16_f32(float* ptr, int lane, const float in[16]) {
    float4* p4 = reinterpret_cast<float4*>(ptr);
    p4[lane * 2]           = make_float4(in[0], in[1], in[2], in[3]);
    p4[lane * 2 + 1]       = make_float4(in[4], in[5], in[6], in[7]);
    p4[(lane + 32) * 2]     = make_float4(in[8], in[9], in[10], in[11]);
    p4[(lane + 32) * 2 + 1] = make_float4(in[12], in[13], in[14], in[15]);
}

__device__ __forceinline__ void load16_bf16(const __nv_bfloat16* ptr, int lane, float out[16]) {
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    uint4 v0 = p4[lane];
    uint4 v1 = p4[lane + 32];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f0 = __bfloat1622float2(h0[k]);
        float2 f1 = __bfloat1622float2(h1[k]);
        out[2 * k]     = f0.x;
        out[2 * k + 1] = f0.y;
        out[8 + 2 * k]     = f1.x;
        out[8 + 2 * k + 1] = f1.y;
    }
}

__device__ __forceinline__ void store16_bf16(__nv_bfloat16* ptr, int lane, const float in[16]) {
    uint4 v0, v1;
    __nv_bfloat162* h0 = reinterpret_cast<__nv_bfloat162*>(&v0);
    __nv_bfloat162* h1 = reinterpret_cast<__nv_bfloat162*>(&v1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        h0[k] = __floats2bfloat162_rn(in[2 * k], in[2 * k + 1]);
        h1[k] = __floats2bfloat162_rn(in[8 + 2 * k], in[8 + 2 * k + 1]);
    }
    uint4* p4 = reinterpret_cast<uint4*>(ptr);
    p4[lane]      = v0;
    p4[lane + 32] = v1;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ int warp_sum_int(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ int pack4_i8(float a, float b, float c, float d, float inv_s) {
    int i0 = max(-127, min(127, __float2int_rn(a * inv_s)));
    int i1 = max(-127, min(127, __float2int_rn(b * inv_s)));
    int i2 = max(-127, min(127, __float2int_rn(c * inv_s)));
    int i3 = max(-127, min(127, __float2int_rn(d * inv_s)));
    return (i0 & 0xff) | ((i1 & 0xff) << 8) | ((i2 & 0xff) << 16) | ((i3 & 0xff) << 24);
}

__device__ __forceinline__ uint4 quantize16_i8(const float in[16], float inv_s) {
    uint4 q;
    q.x = (uint32_t)pack4_i8(in[0],  in[1],  in[2],  in[3],  inv_s);
    q.y = (uint32_t)pack4_i8(in[4],  in[5],  in[6],  in[7],  inv_s);
    q.z = (uint32_t)pack4_i8(in[8],  in[9],  in[10], in[11], inv_s);
    q.w = (uint32_t)pack4_i8(in[12], in[13], in[14], in[15], inv_s);
    return q;
}

__device__ __forceinline__ void store16_i8(int8_t* ptr, int lane, uint4 q) {
    reinterpret_cast<uint4*>(ptr)[lane] = q;
}

__device__ __forceinline__ void acc16_i8(const int8_t* ptr, int lane, float scale, float acc[16]) {
    uint4 q = reinterpret_cast<const uint4*>(ptr)[lane];
    char4 c0 = *reinterpret_cast<const char4*>(&q.x);
    char4 c1 = *reinterpret_cast<const char4*>(&q.y);
    char4 c2 = *reinterpret_cast<const char4*>(&q.z);
    char4 c3 = *reinterpret_cast<const char4*>(&q.w);
    acc[0]  += scale * (float)c0.x; acc[1]  += scale * (float)c0.y;
    acc[2]  += scale * (float)c0.z; acc[3]  += scale * (float)c0.w;
    acc[4]  += scale * (float)c1.x; acc[5]  += scale * (float)c1.y;
    acc[6]  += scale * (float)c1.z; acc[7]  += scale * (float)c1.w;
    acc[8]  += scale * (float)c2.x; acc[9]  += scale * (float)c2.y;
    acc[10] += scale * (float)c2.z; acc[11] += scale * (float)c2.w;
    acc[12] += scale * (float)c3.x; acc[13] += scale * (float)c3.y;
    acc[14] += scale * (float)c3.z; acc[15] += scale * (float)c3.w;
}

// Per-128-channel (8 lanes x 16 elems) group max + SWAR INT4 pack/unpack + __dp4a!
__device__ __forceinline__ float group8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return v;
}

__device__ __forceinline__ uint32_t pack8_i4(
    float a0, float a1, float a2, float a3,
    float a4, float a5, float a6, float a7, float inv_s
) {
    // Biased u in [0, 14] = clamp(round(v*inv_s), -7, 7) + 7.
    // Pack even (0,2,4,6) in low nibbles of bytes 0..3, odd (1,3,5,7) in high nibbles of bytes 0..3!
    uint32_t u0 = (uint32_t)(max(-7, min(7, __float2int_rn(a0 * inv_s))) + 7);
    uint32_t u1 = (uint32_t)(max(-7, min(7, __float2int_rn(a1 * inv_s))) + 7);
    uint32_t u2 = (uint32_t)(max(-7, min(7, __float2int_rn(a2 * inv_s))) + 7);
    uint32_t u3 = (uint32_t)(max(-7, min(7, __float2int_rn(a3 * inv_s))) + 7);
    uint32_t u4 = (uint32_t)(max(-7, min(7, __float2int_rn(a4 * inv_s))) + 7);
    uint32_t u5 = (uint32_t)(max(-7, min(7, __float2int_rn(a5 * inv_s))) + 7);
    uint32_t u6 = (uint32_t)(max(-7, min(7, __float2int_rn(a6 * inv_s))) + 7);
    uint32_t u7 = (uint32_t)(max(-7, min(7, __float2int_rn(a7 * inv_s))) + 7);
    return (u0 | (u1 << 4))
         | ((u2 | (u3 << 4)) << 8)
         | ((u4 | (u5 << 4)) << 16)
         | ((u6 | (u7 << 4)) << 24);
}

__device__ __forceinline__ uint2 quantize16_i4(const float in[16], float inv_s) {
    uint2 q;
    q.x = pack8_i4(in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7], inv_s);
    q.y = pack8_i4(in[8], in[9], in[10], in[11], in[12], in[13], in[14], in[15], inv_s);
    return q;
}

__device__ __forceinline__ void store16_i4(uint8_t* ptr, int lane, uint2 q) {
    reinterpret_cast<uint2*>(ptr)[lane] = q; // 32 * 8 = 256 bytes/warp!
}

__device__ __forceinline__ void unpack8_i4_to_2i8(uint32_t w, int& lo, int& hi) {
    // Zero-borrow SWAR: u in [0..14] -> (u + 0x79) ^ 0x80 == signed int8 in [-7..+7]!
    lo = (int)(((w & 0x0f0f0f0fu) + 0x79797979u) ^ 0x80808080u);
    hi = (int)((((w >> 4) & 0x0f0f0f0fu) + 0x79797979u) ^ 0x80808080u);
}

__device__ __forceinline__ void acc16_i4(const uint8_t* ptr, int lane, float scale, float acc[16]) {
    uint2 q = reinterpret_cast<const uint2*>(ptr)[lane];
    int lo0, hi0, lo1, hi1;
    unpack8_i4_to_2i8(q.x, lo0, hi0);
    unpack8_i4_to_2i8(q.y, lo1, hi1);
    char4 c0 = *reinterpret_cast<const char4*>(&lo0); // 0, 2, 4, 6
    char4 c1 = *reinterpret_cast<const char4*>(&hi0); // 1, 3, 5, 7
    char4 c2 = *reinterpret_cast<const char4*>(&lo1); // 8, 10, 12, 14
    char4 c3 = *reinterpret_cast<const char4*>(&hi1); // 9, 11, 13, 15
    acc[0]  += scale * (float)c0.x; acc[1]  += scale * (float)c1.x;
    acc[2]  += scale * (float)c0.y; acc[3]  += scale * (float)c1.y;
    acc[4]  += scale * (float)c0.z; acc[5]  += scale * (float)c1.z;
    acc[6]  += scale * (float)c0.w; acc[7]  += scale * (float)c1.w;
    acc[8]  += scale * (float)c2.x; acc[9]  += scale * (float)c3.x;
    acc[10] += scale * (float)c2.y; acc[11] += scale * (float)c3.y;
    acc[12] += scale * (float)c2.z; acc[13] += scale * (float)c3.z;
    acc[14] += scale * (float)c2.w; acc[15] += scale * (float)c3.w;
}

// ---------------------- High-occupancy tiled transpose kernels ----------------------
__global__ void k_transpose_pad_fast(const half* __restrict__ in, half* __restrict__ out_T_pad) {
    __shared__ half tile[P_PAD][33];
    int i = blockIdx.x;
    int c_base = blockIdx.y * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    const half* ib = in + (size_t)i * D_STATE + c_base;
    for (int p = ty; p < P_PAD; p += 8) {
        tile[p][tx] = (p < P_DIM) ? ib[p * C_DIM + tx] : __float2half(0.0f);
    }
    __syncthreads();
    half2* ob = reinterpret_cast<half2*>(out_T_pad + ((size_t)i * C_DIM + c_base) * P_PAD);
    int tid = ty * 32 + tx;
    for (int idx = tid; idx < 32 * (P_PAD / 2); idx += 256) {
        int dc = idx / (P_PAD / 2);
        int p2 = (idx % (P_PAD / 2)) * 2;
        ob[idx] = __halves2half2(tile[p2][dc], tile[p2 + 1][dc]);
    }
}

__global__ void k_transpose_unpad_fast(const half* __restrict__ in_T_pad, half* __restrict__ out) {
    __shared__ half tile[32][P_PAD + 1];
    int i = blockIdx.x;
    int c_base = blockIdx.y * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 32 + tx;
    const half2* ib = reinterpret_cast<const half2*>(in_T_pad + ((size_t)i * C_DIM + c_base) * P_PAD);
    for (int idx = tid; idx < 32 * (P_PAD / 2); idx += 256) {
        int dc = idx / (P_PAD / 2);
        int p2 = (idx % (P_PAD / 2)) * 2;
        half2 h = ib[idx];
        tile[dc][p2]     = __low2half(h);
        tile[dc][p2 + 1] = __high2half(h);
    }
    __syncthreads();
    half* ob = out + (size_t)i * D_STATE + c_base;
    for (int p = ty; p < P_DIM; p += 8) {
        ob[p * C_DIM + tx] = tile[tx][p];
    }
}

__global__ void k_transpose_pad_u16_fast(const uint16_t* __restrict__ in, uint16_t* __restrict__ out_T_pad) {
    __shared__ uint16_t tile[P_PAD][33];
    int i = blockIdx.x;
    int c_base = blockIdx.y * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    const uint16_t* ib = in + (size_t)i * D_STATE + c_base;
    for (int p = ty; p < P_PAD; p += 8) {
        tile[p][tx] = (p < P_DIM) ? ib[p * C_DIM + tx] : 0;
    }
    __syncthreads();
    uint32_t* ob = reinterpret_cast<uint32_t*>(out_T_pad + ((size_t)i * C_DIM + c_base) * P_PAD);
    int tid = ty * 32 + tx;
    for (int idx = tid; idx < 32 * (P_PAD / 2); idx += 256) {
        int dc = idx / (P_PAD / 2);
        int p2 = (idx % (P_PAD / 2)) * 2;
        ob[idx] = ((uint32_t)tile[p2][dc]) | (((uint32_t)tile[p2 + 1][dc]) << 16);
    }
}

__global__ void k_transpose_unpad_u16_fast(const uint16_t* __restrict__ in_T_pad, uint16_t* __restrict__ out) {
    __shared__ uint16_t tile[32][P_PAD + 1];
    int i = blockIdx.x;
    int c_base = blockIdx.y * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 32 + tx;
    const uint32_t* ib = reinterpret_cast<const uint32_t*>(in_T_pad + ((size_t)i * C_DIM + c_base) * P_PAD);
    for (int idx = tid; idx < 32 * (P_PAD / 2); idx += 256) {
        int dc = idx / (P_PAD / 2);
        int p2 = (idx % (P_PAD / 2)) * 2;
        uint32_t v = ib[idx];
        tile[dc][p2]     = (uint16_t)(v & 0xffffu);
        tile[dc][p2 + 1] = (uint16_t)(v >> 16);
    }
    __syncthreads();
    uint16_t* ob = out + (size_t)i * D_STATE + c_base;
    for (int p = ty; p < P_DIM; p += 8) {
        ob[p * C_DIM + tx] = tile[tx][p];
    }
}

__global__ void k_transpose_unpad_add_h16_f32_fast(
    const half* __restrict__ in_T_pad,
    const float* __restrict__ add_opt,
    float* __restrict__ out
) {
    __shared__ half tile[32][P_PAD + 1];
    int i = blockIdx.x;
    int c_base = blockIdx.y * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 32 + tx;
    const half2* ib = reinterpret_cast<const half2*>(in_T_pad + ((size_t)i * C_DIM + c_base) * P_PAD);
    for (int idx = tid; idx < 32 * (P_PAD / 2); idx += 256) {
        int dc = idx / (P_PAD / 2);
        int p2 = (idx % (P_PAD / 2)) * 2;
        half2 h = ib[idx];
        tile[dc][p2]     = __low2half(h);
        tile[dc][p2 + 1] = __high2half(h);
    }
    __syncthreads();
    float* ob = out + (size_t)i * D_STATE + c_base;
    const float* ab = add_opt ? (add_opt + (size_t)i * D_STATE + c_base) : nullptr;
    for (int p = ty; p < P_DIM; p += 8) {
        float v = __half2float(tile[tx][p]);
        if (ab) v += ab[p * C_DIM + tx];
        ob[p * C_DIM + tx] = v;
    }
}

// Zero-atomic fast sum over (B, 512) -> sum_p (81,): Grid (P_DIM=81), Block (512) (~15 us!)
__global__ void k_sum_p_f32(
    const float* __restrict__ in,
    const float* __restrict__ scale_b, // (B,) or nullptr
    float* __restrict__ out_p,         // (81,) accumulated via atomicAdd (1 atomic per p!)
    int B
) {
    int p = blockIdx.x;
    int c = threadIdx.x; // 0..511
    int lane = c & 31, wid = c >> 5;
    float acc = 0.0f;
    for (int b = 0; b < B; ++b) {
        float sc = scale_b ? scale_b[b] : 1.0f;
        acc += in[((size_t)b * P_DIM + p) * C_DIM + c] * sc;
    }
    acc = warp_sum(acc);
    __shared__ float s_red[16];
    if (lane == 0) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? s_red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) atomicAdd(out_p + p, v);
    }
}

// Fast atomic-free transpose (B, 81, 512) f32 * scale[b] -> (B, 512, 81) bf16
__global__ void k_scale_transpose_f32_to_bf16_81(
    const float* __restrict__ in,
    const float* __restrict__ scale_b, // (B,) or nullptr
    __nv_bfloat16* __restrict__ out_T  // (B, 512, 81)
) {
    __shared__ float tile[P_DIM][33];
    int b = blockIdx.x;
    int c_base = blockIdx.y * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    float sc = scale_b ? scale_b[b] : 1.0f;
    const float* ib = in + (size_t)b * D_STATE + c_base;
    for (int p = ty; p < P_DIM; p += 8) {
        tile[p][tx] = ib[p * C_DIM + tx] * sc;
    }
    __syncthreads();
    __nv_bfloat16* ob = out_T + ((size_t)b * C_DIM + c_base) * P_DIM;
    int tid = ty * 32 + tx;
    for (int idx = tid; idx < 32 * P_DIM; idx += 256) {
        int dc = idx / P_DIM;
        int p = idx - dc * P_DIM;
        ob[idx] = __float2bfloat16(tile[p][dc]);
    }
}

// ---------------------- Fused 16-pos tile LN + Transpose kernels ----------------------

// Fused LN(in (Ba, 81, 512)) + Transpose+Pad -> out_T_pad (Ba, 512, 96)!
// Grid: (Ba, 6), Block: 256 (8 warps). 32-byte sector-aligned global writes!
__global__ void k_ln_transpose_pad_w(
    const half* __restrict__ in,
    half* __restrict__ out_T_pad,
    float norm_eps
) {
    __shared__ half s_u[16][520];
    int i = blockIdx.x;
    int p0 = blockIdx.y * 16; // 0, 16, 32, 48, 64, 80
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        int r = rep * 8 + wid;
        int p = p0 + r;
        if (p < P_DIM) {
            float v[16];
            load16_h16(in + ((size_t)i * P_DIM + p) * C_DIM, lane, v);
            float sm = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) sm += v[k];
            float mu = warp_sum(sm) * (1.0f / 512.0f);
            float sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) { v[k] -= mu; sq += v[k] * v[k]; }
            float inv_std = rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + norm_eps);
            #pragma unroll
            for (int k = 0; k < 16; ++k) v[k] *= inv_std;
            store16_h16(s_u[r], lane, v);
        }
    }
    __syncthreads();

    int half_tile = tid & 1; // 0 -> p0..p0+7, 1 -> p0+8..p0+15
    int r_base = half_tile * 8;
    int p_base = p0 + r_base;
    for (int c = (tid >> 1); c < C_DIM; c += 128) {
        half vals[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            vals[k] = (p_base + k < P_DIM) ? s_u[r_base + k][c] : __float2half(0.0f);
        }
        *reinterpret_cast<uint4*>(out_T_pad + ((size_t)i * C_DIM + c) * P_PAD + p_base) = *reinterpret_cast<const uint4*>(vals);
    }
}

// Fused Transpose+Unpad(in_T_pad (Ba, 512, 96)) + LN -> out (Ba, 81, 512)!
// Grid: (Ba, 6), Block: 256 (8 warps). Eliminates f_tmp HBM traffic + 150 launches/step!
__global__ void k_transpose_unpad_ln_w(
    const half* __restrict__ in_T_pad,
    half* __restrict__ out,
    float norm_eps
) {
    __shared__ half s_t[16][520];
    int i = blockIdx.x;
    int p0 = blockIdx.y * 16;
    int tid = threadIdx.x;
    int half_tile = tid & 1;
    int r_base = half_tile * 8;
    int p_base = p0 + r_base;

    if (p_base < P_DIM) {
        for (int c = (tid >> 1); c < C_DIM; c += 128) {
            uint4 q = *reinterpret_cast<const uint4*>(in_T_pad + ((size_t)i * C_DIM + c) * P_PAD + p_base);
            const half* vals = reinterpret_cast<const half*>(&q);
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_t[r_base + k][c] = vals[k];
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        int r = rep * 8 + wid;
        int p = p0 + r;
        if (p < P_DIM) {
            float v[16];
            load16_h16(s_t[r], lane, v);
            float sm = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) sm += v[k];
            float mu = warp_sum(sm) * (1.0f / 512.0f);
            float sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) { v[k] -= mu; sq += v[k] * v[k]; }
            float inv_std = rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + norm_eps);
            #pragma unroll
            for (int k = 0; k < 16; ++k) v[k] *= inv_std;
            store16_h16(out + ((size_t)i * P_DIM + p) * C_DIM, lane, v);
        }
    }
}

// ---------------------- Free-phase INT8 __dp4a G + 2-Epoch Anchor Delta-INT8 F kernels ----------------------
// Storage: G_i8 = 512B/slot, dF_i8 = 512B/slot, FG_scale = (B*81, 2*M_FREE) floats (1 scale/row, hits L1!).

__global__ void k_init_iter0_w(
    const half* __restrict__ x_inj,
    const half* __restrict__ s0_bias,
    half* __restrict__ F_ref,     // (2, B, 81, 512) FP16 anchors
    int8_t* __restrict__ dF_i8,   // (B, 81, 13, 512) INT8 deltas
    int8_t* __restrict__ G_i8,    // (B, 81, 13, 512) INT8 residuals
    float* __restrict__ FG_scale, // (B*81, 2*M_FREE): [0..m-1]=G_sc, [m..2m-1]=dF_sc
    half* __restrict__ f_act,
    half* __restrict__ x_inj_act,
    int* __restrict__ active_idx,
    int B
) {
    int wid_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (wid_global >= B * P_DIM) return;

    int b = wid_global / P_DIM;
    int p = wid_global - b * P_DIM;
    if (p == 0 && lane == 0) active_idx[b] = b;

    float xv[16], bv[16], fv[16];
    load16_h16(x_inj + (size_t)wid_global * C_DIM, lane, xv);
    load16_h16(s0_bias, lane, bv);
    store16_h16(x_inj_act + (size_t)wid_global * C_DIM, lane, xv);

    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        fv[k] = xv[k] + bv[k];
        amax = fmaxf(amax, fabsf(fv[k]));
    }
    store16_h16(f_act + (size_t)wid_global * C_DIM, lane, fv);
    store16_h16(F_ref + (size_t)wid_global * C_DIM, lane, fv);

    float sc = fmaxf(warp_max(amax), 1e-30f) * (1.0f / 127.0f);
    size_t hist_off = ((size_t)wid_global * M_FREE + 0) * C_DIM;
    store16_i8(G_i8 + hist_off, lane, quantize16_i8(fv, 1.0f / sc));
    if (lane == 0) {
        FG_scale[(size_t)wid_global * (2 * M_FREE) + 0] = sc;
        FG_scale[(size_t)wid_global * (2 * M_FREE) + M_FREE + 0] = 0.0f;
    }
}

__global__ void k_ln_h16_w(const half* __restrict__ in, half* __restrict__ out, float norm_eps, int n_rows) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n_rows) return;

    float v[16];
    load16_h16(in + (size_t)row * C_DIM, lane, v);
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) s += v[k];
    float mu = warp_sum(s) * (1.0f / 512.0f);
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { v[k] -= mu; sq += v[k] * v[k]; }
    float inv_std = rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + norm_eps);
    #pragma unroll
    for (int k = 0; k < 16; ++k) v[k] *= inv_std;
    store16_h16(out + (size_t)row * C_DIM, lane, v);
}

// 2-Epoch FP16-Anchor + Delta-INT8 Anderson Mix + LN!
__global__ void k_anderson_mix_ln_delta_w(
    const half* __restrict__ F_ref,     // (2, B, 81, 512)
    const int8_t* __restrict__ dF_i8,   // (B, 81, 13, 512)
    const float* __restrict__ FG_scale, // (B*81, 2*M_FREE)
    const float* __restrict__ a_board,  // (B, M_FREE)
    const int* __restrict__ active_idx,
    half* __restrict__ x_act,
    half* __restrict__ u_act,
    float norm_eps,
    int B,
    int Ba,
    int new_par,
    int n_new
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= Ba * P_DIM) return;

    int i = row / P_DIM;
    int p = row - i * P_DIM;
    int b = active_idx[i];

    float a[M_FREE];
    const float* a_ptr = a_board + b * M_FREE;
    float w_new = 0.0f, w_old = 0.0f;
    #pragma unroll
    for (int j = 0; j < M_FREE; ++j) {
        a[j] = a_ptr[j];
        if (j < n_new) w_new += a[j];
        else           w_old += a[j];
    }

    size_t bp = (size_t)b * P_DIM + p;
    size_t ref_stride = (size_t)B * D_STATE;
    float acc[16];
    load16_h16(F_ref + (size_t)new_par * ref_stride + bp * C_DIM, lane, acc);
    #pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] *= w_new;

    if (n_new < M_FREE) {
        float rold[16];
        load16_h16(F_ref + (size_t)(1 - new_par) * ref_stride + bp * C_DIM, lane, rold);
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc[k] += w_old * rold[k];
    }

    const int8_t* dF_base = dF_i8 + (bp * M_FREE) * C_DIM;
    const float* dF_sc = FG_scale + bp * (2 * M_FREE) + M_FREE;
    #pragma unroll
    for (int j = 1; j < M_FREE; ++j) {
        float aj_sc = a[j] * dF_sc[j];
        acc16_i8(dF_base + (size_t)j * C_DIM, lane, aj_sc, acc);
    }

    store16_h16(x_act + (size_t)row * C_DIM, lane, acc);

    float sm = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) sm += acc[k];
    float mu = warp_sum(sm) * (1.0f / 512.0f);
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { acc[k] -= mu; sq += acc[k] * acc[k]; }
    float inv_std = rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + norm_eps);
    #pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] *= inv_std;

    store16_h16(u_act + (size_t)row * C_DIM, lane, acc);
}

__global__ void k_warm_store_w(
    const half* __restrict__ f_next,
    const half* __restrict__ f_prev,
    const half* __restrict__ F_ref0,
    int8_t* __restrict__ dF_i8,
    int8_t* __restrict__ G_i8,
    float* __restrict__ FG_scale,
    const int* __restrict__ active_idx,
    float* __restrict__ d_gn2,
    float* __restrict__ d_x2,
    int slot,
    int Ba
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= Ba * P_DIM) return;

    int i = row / P_DIM;
    int p = row - i * P_DIM;
    int b = active_idx[i];
    size_t bp = (size_t)b * P_DIM + p;

    float fv[16], xv[16], rf[16], gn[16], df[16];
    load16_h16(f_next + (size_t)row * C_DIM, lane, fv);
    load16_h16(f_prev + (size_t)row * C_DIM, lane, xv);
    load16_h16(F_ref0 + bp * C_DIM, lane, rf);

    float gn2 = 0.0f, x2 = 0.0f, gmax_l = 0.0f, dfmax_l = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        gn[k] = fv[k] - xv[k];
        df[k] = fv[k] - rf[k];
        gn2 += gn[k] * gn[k];
        x2  += xv[k] * xv[k];
        gmax_l  = fmaxf(gmax_l, fabsf(gn[k]));
        dfmax_l = fmaxf(dfmax_l, fabsf(df[k]));
    }
    float row_gn2 = warp_sum(gn2);
    float row_x2  = warp_sum(x2);
    float g_sc  = fmaxf(warp_max(gmax_l), 1e-30f) * (1.0f / 127.0f);
    float df_sc = fmaxf(warp_max(dfmax_l), 1e-30f) * (1.0f / 127.0f);

    size_t hist_off = (bp * M_FREE + slot) * C_DIM;
    store16_i8(dF_i8 + hist_off, lane, quantize16_i8(df, 1.0f / df_sc));
    store16_i8(G_i8 + hist_off, lane, quantize16_i8(gn, 1.0f / g_sc));

    if (lane == 0) {
        FG_scale[bp * (2 * M_FREE) + slot] = g_sc;
        FG_scale[bp * (2 * M_FREE) + M_FREE + slot] = df_sc;
        atomicAdd(d_gn2 + i, row_gn2);
        atomicAdd(d_x2  + i, row_x2);
    }
}

// Atomic-free fast init_gram using INT8 __dp4a!
__global__ void k_init_gram_fast(
    const int8_t* __restrict__ G_i8,
    const float* __restrict__ FG_scale,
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
        const int8_t* G_base = G_i8 + bp * M_FREE * C_DIM;
        const float* S_base = FG_scale + bp * (2 * M_FREE);
        uint4 g[M_FREE];
        float sc[M_FREE];
        #pragma unroll
        for (int j = 0; j < M_FREE; ++j) {
            g[j] = reinterpret_cast<const uint4*>(G_base + (size_t)j * C_DIM)[lane];
            sc[j] = S_base[j];
        }
        int idx = 0;
        #pragma unroll
        for (int j1 = 0; j1 < M_FREE; ++j1) {
            #pragma unroll
            for (int j2 = j1; j2 < M_FREE; ++j2) {
                int idot = 0;
                idot = __dp4a((int)g[j1].x, (int)g[j2].x, idot);
                idot = __dp4a((int)g[j1].y, (int)g[j2].y, idot);
                idot = __dp4a((int)g[j1].z, (int)g[j2].z, idot);
                idot = __dp4a((int)g[j1].w, (int)g[j2].w, idot);
                acc[idx++] += (float)idot * (sc[j1] * sc[j2]);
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

// Low-atomic block-reduced INT8 __dp4a Gram update + 2-Epoch Anchor Delta-INT8 F store!
// Grid: (Ba, 3), Block: 256 (8 warps, each block handles 27 p-rows -> 27x fewer atomics + peak HBM streaming!)
__global__ void k_g_update_gram_dot_w(
    const half* __restrict__ f_act,
    const half* __restrict__ x_act,
    half* __restrict__ F_ref_cur,
    int8_t* __restrict__ dF_i8,
    int8_t* __restrict__ G_i8,
    float* __restrict__ FG_scale,
    const int* __restrict__ active_idx,
    float* __restrict__ r_accum,
    float* __restrict__ d_gn2,
    float* __restrict__ d_x2,
    int slot,
    int Ba
) {
    int i = blockIdx.x;
    int chunk = blockIdx.y; // 0, 1, 2 -> 27 rows each (3 * 27 = 81 = P_DIM!)
    int b = active_idx[i];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float acc_r[M_FREE];
    #pragma unroll
    for (int j = 0; j < M_FREE; ++j) acc_r[j] = 0.0f;
    float acc_gn2 = 0.0f, acc_x2 = 0.0f;

    int p_start = chunk * 27;
    int p_end = p_start + 27;
    for (int p = p_start + wid; p < p_end; p += 8) {
        size_t row = (size_t)i * P_DIM + p;
        size_t bp = (size_t)b * P_DIM + p;

        float fv[16], xv[16], gn[16];
        load16_h16(f_act + row * C_DIM, lane, fv);
        load16_h16(x_act + row * C_DIM, lane, xv);

        float gn2 = 0.0f, x2 = 0.0f, gmax_l = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            gn[k] = fv[k] - xv[k];
            gn2 += gn[k] * gn[k];
            x2  += xv[k] * xv[k];
            gmax_l = fmaxf(gmax_l, fabsf(gn[k]));
        }
        float row_gn2 = warp_sum(gn2);
        float row_x2  = warp_sum(x2);
        float g_sc = fmaxf(warp_max(gmax_l), 1e-30f) * (1.0f / 127.0f);
        uint4 gq = quantize16_i8(gn, 1.0f / g_sc);

        int8_t* dF_base = dF_i8 + bp * M_FREE * C_DIM;
        int8_t* G_base  = G_i8  + bp * M_FREE * C_DIM;
        float* S_base   = FG_scale + bp * (2 * M_FREE);

        if (slot == 0) {
            store16_h16(F_ref_cur + bp * C_DIM, lane, fv);
            if (lane == 0) S_base[M_FREE + 0] = 0.0f;
        } else {
            float rf[16], df[16];
            load16_h16(F_ref_cur + bp * C_DIM, lane, rf);
            float dfmax_l = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                df[k] = fv[k] - rf[k];
                dfmax_l = fmaxf(dfmax_l, fabsf(df[k]));
            }
            float df_sc = fmaxf(warp_max(dfmax_l), 1e-30f) * (1.0f / 127.0f);
            store16_i8(dF_base + (size_t)slot * C_DIM, lane, quantize16_i8(df, 1.0f / df_sc));
            if (lane == 0) S_base[M_FREE + slot] = df_sc;
        }
        store16_i8(G_base + (size_t)slot * C_DIM, lane, gq);
        if (lane == 0) S_base[slot] = g_sc;

        #pragma unroll
        for (int j = 0; j < M_FREE; ++j) {
            if (j == slot) {
                if (lane == 0) acc_r[slot] += row_gn2;
            } else {
                uint4 gj = reinterpret_cast<const uint4*>(G_base + (size_t)j * C_DIM)[lane];
                float sj = S_base[j];
                int idot = 0;
                idot = __dp4a((int)gj.x, (int)gq.x, idot);
                idot = __dp4a((int)gj.y, (int)gq.y, idot);
                idot = __dp4a((int)gj.z, (int)gq.z, idot);
                idot = __dp4a((int)gj.w, (int)gq.w, idot);
                int wdot = warp_sum_int(idot);
                if (lane == 0) acc_r[j] += (float)wdot * (sj * g_sc);
            }
        }
        if (lane == 0) {
            acc_gn2 += row_gn2;
            acc_x2  += row_x2;
        }
    }

    __shared__ float s_red[8][M_FREE + 2];
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < M_FREE; ++j) s_red[wid][j] = acc_r[j];
        s_red[wid][M_FREE]     = acc_gn2;
        s_red[wid][M_FREE + 1] = acc_x2;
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

// FUSED gram finalize + conv check + Cholesky mixing weights (indexed by board b!) + zeroing accumulators!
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

__global__ void k_scatter_done(
    const half* __restrict__ src_buf,
    float* __restrict__ s_final,
    const int* __restrict__ done_dst_board,
    const int* __restrict__ done_src_pos
) {
    int j = blockIdx.x;
    int dst_b = done_dst_board[j];
    int src_i = done_src_pos[j];
    const half2* s = reinterpret_cast<const half2*>(src_buf + (size_t)src_i * D_STATE);
    float2* d = reinterpret_cast<float2*>(s_final + (size_t)dst_b * D_STATE);
    for (int idx = threadIdx.x; idx < D_STATE / 2; idx += blockDim.x) d[idx] = __half22float2(s[idx]);
}

__global__ void k_compact_boards_half(
    const half* __restrict__ x_inj_full,
    half* __restrict__ x_inj_act,
    const half* __restrict__ src_opt,
    half* __restrict__ dst_opt,
    const int* __restrict__ active_new,
    const int* __restrict__ keep_src_pos
) {
    int i = blockIdx.x;
    int b = active_new[i];
    const uint4* xi_src = reinterpret_cast<const uint4*>(x_inj_full + (size_t)b * D_STATE);
    uint4* xi_dst = reinterpret_cast<uint4*>(x_inj_act + (size_t)i * D_STATE);
    const int n8 = D_STATE / 8;
    for (int idx = threadIdx.x; idx < n8; idx += blockDim.x) xi_dst[idx] = xi_src[idx];
    if (src_opt && dst_opt) {
        int old_i = keep_src_pos[i];
        const uint4* s8 = reinterpret_cast<const uint4*>(src_opt + (size_t)old_i * D_STATE);
        uint4* d8 = reinterpret_cast<uint4*>(dst_opt + (size_t)i * D_STATE);
        for (int idx = threadIdx.x; idx < n8; idx += blockDim.x) d8[idx] = s8[idx];
    }
}

__global__ void k_scatter_final(
    const half* __restrict__ src_buf,
    float* __restrict__ s_final,
    const int* __restrict__ active_idx
) {
    int i = blockIdx.x;
    int b = active_idx[i];
    const half2* s = reinterpret_cast<const half2*>(src_buf + (size_t)i * D_STATE);
    float2* d = reinterpret_cast<float2*>(s_final + (size_t)b * D_STATE);
    for (int idx = threadIdx.x; idx < D_STATE / 2; idx += blockDim.x) d[idx] = __half22float2(s[idx]);
}

// ---------------------- Fast Nudged, Grad, Mask, VarPen, CE, Opt, Proj kernels ----------------------

__global__ void k_ln_fwd_stats_w(
    const float* __restrict__ x,
    half* __restrict__ y16,
    float* __restrict__ y32,
    float* __restrict__ inv_std_out,
    float eps,
    int n_rows
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    float v[16];
    load16_f32(x + (size_t)row * C_DIM, lane, v);
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) s += v[k];
    float mu = warp_sum(s) * (1.0f / 512.0f);
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { v[k] -= mu; sq += v[k] * v[k]; }
    float inv_s = rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + eps);
    #pragma unroll
    for (int k = 0; k < 16; ++k) v[k] *= inv_s;
    if (y16) store16_h16(y16 + (size_t)row * C_DIM, lane, v);
    if (y32) store16_f32(y32 + (size_t)row * C_DIM, lane, v);
    if (lane == 0 && inv_std_out) inv_std_out[row] = inv_s;
}

__global__ void k_ln_bwd_w(
    const float* __restrict__ v_f32,
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ y_ln,
    const float* __restrict__ inv_std,
    const float* __restrict__ gC_opt,
    float beta_val,
    int Bn_half,
    float* __restrict__ out32,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_rows
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    float v[16], y[16];
    if (v_f32) load16_f32(v_f32 + (size_t)row * C_DIM, lane, v);
    else       load16_bf16(v_bf16 + (size_t)row * C_DIM, lane, v);
    load16_f32(y_ln + (size_t)row * C_DIM, lane, y);
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { s1 += v[k]; s2 += v[k] * y[k]; }
    float m1 = warp_sum(s1) * (1.0f / 512.0f);
    float m2 = warp_sum(s2) * (1.0f / 512.0f);
    float is = inv_std[row];
    #pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = is * (v[k] - m1 - y[k] * m2);
    if (gC_opt) {
        float gc[16];
        load16_f32(gC_opt + (size_t)row * C_DIM, lane, gc);
        float bv = ((row / P_DIM) < Bn_half) ? beta_val : -beta_val;
        #pragma unroll
        for (int k = 0; k < 16; ++k) v[k] -= bv * gc[k];
    }
    if (out32) store16_f32(out32 + (size_t)row * C_DIM, lane, v);
    if (out_bf16) store16_bf16(out_bf16 + (size_t)row * C_DIM, lane, v);
}

// SMEM-cached V (18 KB) + g_head + b_head in 1-warp-per-row k_cost_grad_s_w! (~40 us!)
__global__ void k_cost_grad_s_smem(
    const float* __restrict__ s,
    const uint8_t* __restrict__ y,
    const float* __restrict__ g_head,
    const float* __restrict__ b_head,
    const float* __restrict__ V,
    const float* __restrict__ c_bias,
    float* __restrict__ gC_out,
    int n_rows
) {
    __shared__ float s_V[C_DIM * 9];
    __shared__ float s_gh[C_DIM];
    __shared__ float s_bh[C_DIM];
    __shared__ float s_cb[9];

    // Cooperative coalesced load of V (4608 floats), g_head (512), b_head (512), c_bias (9)
    for (int idx = threadIdx.x; idx < C_DIM * 9; idx += blockDim.x) s_V[idx] = V[idx];
    for (int idx = threadIdx.x; idx < C_DIM; idx += blockDim.x) {
        s_gh[idx] = g_head[idx];
        s_bh[idx] = b_head[idx];
    }
    if (threadIdx.x < 9) s_cb[threadIdx.x] = c_bias[threadIdx.x];
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n_rows) return;

    float sv[16], gh[16], bh[16];
    load16_f32(s + (size_t)row * C_DIM, lane, sv);
    load16_f32(s_gh, lane, gh);
    load16_f32(s_bh, lane, bh);

    float sm = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) sm += sv[k];
    float mu = warp_sum(sm) * (1.0f / 512.0f);
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { sv[k] -= mu; sq += sv[k] * sv[k]; }
    float inv_s = rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + 1e-5f);
    float y_ln[16], h[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        y_ln[k] = sv[k] * inv_s;
        h[k] = y_ln[k] * gh[k] + bh[k];
    }

    float logits[9];
    #pragma unroll
    for (int cls = 0; cls < 9; ++cls) logits[cls] = 0.0f;
    int c0 = lane * 8, c1 = 256 + lane * 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float* vr0 = s_V + (c0 + k) * 9;
        const float* vr1 = s_V + (c1 + k) * 9;
        float hk0 = h[k], hk1 = h[8 + k];
        #pragma unroll
        for (int cls = 0; cls < 9; ++cls) logits[cls] += hk0 * vr0[cls] + hk1 * vr1[cls];
    }
    #pragma unroll
    for (int cls = 0; cls < 9; ++cls) logits[cls] = warp_sum(logits[cls]) + s_cb[cls];

    float mx = logits[0];
    #pragma unroll
    for (int cls = 1; cls < 9; ++cls) mx = fmaxf(mx, logits[cls]);
    float sum_e = 0.0f;
    #pragma unroll
    for (int cls = 0; cls < 9; ++cls) { logits[cls] = expf(logits[cls] - mx); sum_e += logits[cls]; }
    float inv_se = 1.0f / sum_e;
    int target = (int)y[row];
    float dl[9];
    #pragma unroll
    for (int cls = 0; cls < 9; ++cls) {
        dl[cls] = (logits[cls] * inv_se - (cls == target ? 1.0f : 0.0f)) * (1.0f / (float)P_DIM);
    }

    float dy[16];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float* vr0 = s_V + (c0 + k) * 9;
        const float* vr1 = s_V + (c1 + k) * 9;
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int cls = 0; cls < 9; ++cls) { d0 += dl[cls] * vr0[cls]; d1 += dl[cls] * vr1[cls]; }
        dy[k]     = d0 * gh[k];
        dy[8 + k] = d1 * gh[8 + k];
    }
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { s1 += dy[k]; s2 += dy[k] * y_ln[k]; }
    float m1 = warp_sum(s1) * (1.0f / 512.0f);
    float m2 = warp_sum(s2) * (1.0f / 512.0f);
    #pragma unroll
    for (int k = 0; k < 16; ++k) dy[k] = inv_s * (dy[k] - m1 - y_ln[k] * m2);

    store16_f32(gC_out + (size_t)row * C_DIM, lane, dy);
}

// Vectorized 4-elem/thread helpers
__global__ void k_f32_to_bf16_v4(const float4* __restrict__ in, uint2* __restrict__ out, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 v = in[idx];
        __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        out[idx] = u;
    }
}

__global__ void k_bf16_to_f32_v4(const uint2* __restrict__ in, float4* __restrict__ out, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        uint2 u = in[idx];
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        out[idx] = make_float4(a.x, a.y, b.x, b.y);
    }
}

__global__ void k_h16_to_f32_v4(const uint2* __restrict__ in, float4* __restrict__ out, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        uint2 u = in[idx];
        float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        out[idx] = make_float4(a.x, a.y, b.x, b.y);
    }
}

__global__ void k_scale_add2_v4(
    const uint2* __restrict__ in16,
    const float4* __restrict__ add1,
    const float4* __restrict__ add2,
    float4* __restrict__ out32,
    float scale,
    int n4
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        uint2 u = in16[idx];
        float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        float4 r = make_float4(a.x * scale, a.y * scale, b.x * scale, b.y * scale);
        if (add1) { float4 d = add1[idx]; r.x += d.x; r.y += d.y; r.z += d.z; r.w += d.w; }
        if (add2) { float4 d = add2[idx]; r.x += d.x; r.y += d.y; r.z += d.z; r.w += d.w; }
        out32[idx] = r;
    }
}

__global__ void k_gelu_scale_add_hc_v4(
    const uint2* __restrict__ pre_hc,
    const float4* __restrict__ e2_opt,
    float4* __restrict__ z2_f32,
    uint2* __restrict__ z2_h16,
    float inv_temp,
    int n4
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        uint2 u = pre_hc[idx];
        float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        float4 r = make_float4(
            gelu_tanh_f(a.x) * inv_temp, gelu_tanh_f(a.y) * inv_temp,
            gelu_tanh_f(b.x) * inv_temp, gelu_tanh_f(b.y) * inv_temp
        );
        if (e2_opt) { float4 e = e2_opt[idx]; r.x += e.x; r.y += e.y; r.z += e.z; r.w += e.w; }
        z2_f32[idx] = r;
        if (z2_h16) {
            half2 h0 = __floats2half2_rn(r.x, r.y);
            half2 h1 = __floats2half2_rn(r.z, r.w);
            uint2 o;
            o.x = *reinterpret_cast<uint32_t*>(&h0);
            o.y = *reinterpret_cast<uint32_t*>(&h1);
            z2_h16[idx] = o;
        }
    }
}

__global__ void k_mul_gelu_grad_bf16_v4(
    const float4* __restrict__ incoming,
    const uint2* __restrict__ pre_h16,
    uint2* __restrict__ out_bf16,
    int n4
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 inc = incoming[idx];
        uint2 u = pre_h16[idx];
        float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        __nv_bfloat162 o0 = __floats2bfloat162_rn(inc.x * gelu_tanh_grad_f(a.x), inc.y * gelu_tanh_grad_f(a.y));
        __nv_bfloat162 o1 = __floats2bfloat162_rn(inc.z * gelu_tanh_grad_f(b.x), inc.w * gelu_tanh_grad_f(b.y));
        uint2 o;
        o.x = *reinterpret_cast<uint32_t*>(&o0);
        o.y = *reinterpret_cast<uint32_t*>(&o1);
        out_bf16[idx] = o;
    }
}

// Vectorized 2-elem/thread unpad/pad for DT_DIM=162 / DT_PAD=176 (both even!)
__global__ void k_unpad_ht_add_v2(
    const half2* __restrict__ ht_pad,
    const float2* __restrict__ e0_opt,
    float2* __restrict__ z0_f32,
    half2* __restrict__ z0_pad16,
    float scale,
    int n_rows
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total2 = n_rows * (DT_PAD / 2);
    if (idx >= total2) return;
    int row = idx / (DT_PAD / 2);
    int col2 = idx - row * (DT_PAD / 2);
    if (col2 < (DT_DIM / 2)) {
        float2 v = __half22float2(ht_pad[idx]);
        v.x *= scale; v.y *= scale;
        if (e0_opt) {
            float2 e = e0_opt[(size_t)row * (DT_DIM / 2) + col2];
            v.x += e.x; v.y += e.y;
        }
        z0_f32[(size_t)row * (DT_DIM / 2) + col2] = v;
        if (z0_pad16) z0_pad16[idx] = __floats2half2_rn(v.x, v.y);
    } else if (z0_pad16) {
        z0_pad16[idx] = __floats2half2_rn(0.0f, 0.0f);
    }
}

__global__ void k_ht_bwd_pad_bf16_v2(
    const float2* __restrict__ en0,
    const half2* __restrict__ pre_ht_pad,
    __nv_bfloat162* __restrict__ out_pad_bf16,
    int n_rows
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total2 = n_rows * (DT_PAD / 2);
    if (idx >= total2) return;
    int row = idx / (DT_PAD / 2);
    int col2 = idx - row * (DT_PAD / 2);
    if (col2 < (DT_DIM / 2)) {
        float2 e = en0[(size_t)row * (DT_DIM / 2) + col2];
        float2 p = __half22float2(pre_ht_pad[idx]);
        out_pad_bf16[idx] = __floats2bfloat162_rn(e.x * gelu_tanh_grad_f(p.x), e.y * gelu_tanh_grad_f(p.y));
    } else {
        out_pad_bf16[idx] = __floats2bfloat162_rn(0.0f, 0.0f);
    }
}

__global__ void k_unpad_dt_bf16_to_f32_v2(
    const __nv_bfloat162* __restrict__ in_pad,
    float2* __restrict__ out,
    int n_rows
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total2 = n_rows * (DT_DIM / 2);
    if (idx >= total2) return;
    int row = idx / (DT_DIM / 2);
    int col2 = idx - row * (DT_DIM / 2);
    out[idx] = __bfloat1622float2(in_pad[(size_t)row * (DT_PAD / 2) + col2]);
}

// ---------------------- Nudged Phase Anderson (m=2) C++ Kernels (BF16 History + Exact w-Compaction) ----------------------

// Compute v0_sq, gC0_sq, and convergence mask d2/v2 simultaneously!
__global__ void k_mask_and_v0_accum(
    const float* __restrict__ z0_f, const float* __restrict__ z0_1,
    const float* __restrict__ z1_f, const float* __restrict__ z1_1,
    const float* __restrict__ z2_f, const float* __restrict__ z2_1,
    const float* __restrict__ z3_f, const float* __restrict__ z3_1,
    const float* __restrict__ gC0_s,
    float* __restrict__ d_d2,
    float* __restrict__ d_v2,
    float* __restrict__ d_gC0_sq,
    float* __restrict__ d_efree_ht_sq,
    int B
) {
    int b = blockIdx.x;
    int chunk = blockIdx.y;
    int tid = threadIdx.x;
    int n_chunks = 16;

    auto sum_pair = [&](const float* a, const float* c, size_t elems, float& d2, float& v2, float* diff_only) {
        size_t base = (size_t)b * elems;
        size_t stride = (size_t)n_chunks * blockDim.x;
        for (size_t i = (size_t)chunk * blockDim.x + tid; i < elems; i += stride) {
            float va = a[base + i];
            float vc = c[base + i];
            float diff = vc - va;
            d2 += diff * diff;
            v2 += va * va;
            if (diff_only) *diff_only += diff * diff;
        }
    };

    float ld2 = 0.0f, lv2 = 0.0f, lgc = 0.0f, lef = 0.0f;
    sum_pair(z0_f, z0_1, (size_t)C_DIM * DT_DIM, ld2, lv2, &lef);
    sum_pair(z1_f, z1_1, (size_t)P_DIM * C_DIM,  ld2, lv2, nullptr);
    sum_pair(z2_f, z2_1, (size_t)P_DIM * DC_DIM, ld2, lv2, nullptr);
    sum_pair(z3_f, z3_1, (size_t)P_DIM * C_DIM,  ld2, lv2, nullptr);

    size_t sbase = (size_t)b * D_STATE;
    for (size_t i = (size_t)chunk * blockDim.x + tid; i < (size_t)D_STATE; i += (size_t)n_chunks * blockDim.x) {
        float g = gC0_s[sbase + i];
        lgc += g * g;
    }

    ld2 = warp_sum(ld2);
    lv2 = warp_sum(lv2);
    lgc = warp_sum(lgc);
    lef = warp_sum(lef);
    if ((tid & 31) == 0) {
        atomicAdd(d_d2 + b, ld2);
        atomicAdd(d_v2 + b, lv2);
        atomicAdd(d_gC0_sq + b, lgc);
        if (d_efree_ht_sq) atomicAdd(d_efree_ht_sq, lef);
    }
}

// Compute w_mask[0..B-1], compact w_idx[0..Bn-1], compact sc2[0..2*Bn-1], compact c2b[0..2*Bn-1], d_Bn[0]=Bn!
__global__ void k_finalize_mask_and_sc(
    const float* __restrict__ d_d2,
    const float* __restrict__ d_v2,
    const float* __restrict__ d_gC0_sq,
    float* __restrict__ w_out,      // (B,)
    int* __restrict__ w_idx_out,    // (B,)
    int* __restrict__ d_Bn_out,     // (1,)
    float* __restrict__ sc2_out,    // (2*Bn,)
    float* __restrict__ c2b_out,    // (2*Bn,)
    float* __restrict__ Bw_out,     // (1,)
    float conv_tol,
    float beta,
    int B,
    const float* __restrict__ w_force   // (B,) or nullptr: debug override of the gate
) {
    if (threadIdx.x != 0) return;
    int Bn = 0;
    float abs_beta = fabsf(beta);
    for (int b = 0; b < B; ++b) {
        float r = sqrtf(d_d2[b]) / (sqrtf(d_v2[b]) + 1e-20f);
        float wi = w_force ? w_force[b] : ((r < conv_tol) ? 1.0f : 0.0f);
        w_out[b] = wi;
        if (wi > 0.5f) {
            w_idx_out[Bn] = b;
            sc2_out[Bn] = sqrtf(d_v2[b]) / (abs_beta * sqrtf(d_gC0_sq[b]) + 1e-30f);
            Bn++;
        }
    }
    d_Bn_out[0] = Bn;
    float Bw = fmaxf((float)Bn, 1.0f);
    Bw_out[0] = Bw;
    float cp = -0.5f / (beta * Bw);
    for (int i = 0; i < Bn; ++i) {
        sc2_out[i + Bn] = sc2_out[i];
        c2b_out[i]      = cp;
        c2b_out[i + Bn] = -cp;
    }
}

// Compact gC1_s + y2 for ONLY the Bn boards with w_mask == 1!
__global__ void k_cost_grad_s_smem_idx(
    const float* __restrict__ s,
    const uint8_t* __restrict__ y,
    const int* __restrict__ w_idx,
    const float* __restrict__ g_head,
    const float* __restrict__ b_head,
    const float* __restrict__ V,
    const float* __restrict__ c_bias,
    float* __restrict__ gC_out,
    uint8_t* __restrict__ y2_out, // (2*Bn, 81)
    int Bn
) {
    __shared__ float s_V[C_DIM * 9];
    __shared__ float s_gh[C_DIM];
    __shared__ float s_bh[C_DIM];
    __shared__ float s_cb[9];

    for (int idx = threadIdx.x; idx < C_DIM * 9; idx += blockDim.x) s_V[idx] = V[idx];
    for (int idx = threadIdx.x; idx < C_DIM; idx += blockDim.x) {
        s_gh[idx] = g_head[idx];
        s_bh[idx] = b_head[idx];
    }
    if (threadIdx.x < 9) s_cb[threadIdx.x] = c_bias[threadIdx.x];
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= Bn * P_DIM) return;

    int i = row / P_DIM;
    int p = row - i * P_DIM;
    int b = w_idx[i];
    size_t src_row = (size_t)b * P_DIM + p;
    uint8_t target_u8 = y[src_row];
    if (lane == 0) {
        y2_out[row] = target_u8;
        y2_out[row + Bn * P_DIM] = target_u8;
    }

    float sv[16], gh[16], bh[16];
    load16_f32(s + src_row * C_DIM, lane, sv);
    load16_f32(s_gh, lane, gh);
    load16_f32(s_bh, lane, bh);

    float sm = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) sm += sv[k];
    float mu = warp_sum(sm) * (1.0f / 512.0f);
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { sv[k] -= mu; sq += sv[k] * sv[k]; }
    float inv_s = rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + 1e-5f);
    float y_ln[16], h[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        y_ln[k] = sv[k] * inv_s;
        h[k] = y_ln[k] * gh[k] + bh[k];
    }

    float logits[9];
    #pragma unroll
    for (int cls = 0; cls < 9; ++cls) logits[cls] = 0.0f;
    int c0 = lane * 8, c1 = 256 + lane * 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float* vr0 = s_V + (c0 + k) * 9;
        const float* vr1 = s_V + (c1 + k) * 9;
        float hk0 = h[k], hk1 = h[8 + k];
        #pragma unroll
        for (int cls = 0; cls < 9; ++cls) logits[cls] += hk0 * vr0[cls] + hk1 * vr1[cls];
    }
    #pragma unroll
    for (int cls = 0; cls < 9; ++cls) logits[cls] = warp_sum(logits[cls]) + s_cb[cls];

    float mx = logits[0];
    #pragma unroll
    for (int cls = 1; cls < 9; ++cls) mx = fmaxf(mx, logits[cls]);
    float sum_e = 0.0f;
    #pragma unroll
    for (int cls = 0; cls < 9; ++cls) { logits[cls] = expf(logits[cls] - mx); sum_e += logits[cls]; }
    float inv_se = 1.0f / sum_e;
    int target = (int)target_u8;
    float dl[9];
    #pragma unroll
    for (int cls = 0; cls < 9; ++cls) {
        dl[cls] = (logits[cls] * inv_se - (cls == target ? 1.0f : 0.0f)) * (1.0f / (float)P_DIM);
    }

    float dy[16];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float* vr0 = s_V + (c0 + k) * 9;
        const float* vr1 = s_V + (c1 + k) * 9;
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int cls = 0; cls < 9; ++cls) { d0 += dl[cls] * vr0[cls]; d1 += dl[cls] * vr1[cls]; }
        dy[k]     = d0 * gh[k];
        dy[8 + k] = d1 * gh[8 + k];
    }
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { s1 += dy[k]; s2 += dy[k] * y_ln[k]; }
    float m1 = warp_sum(s1) * (1.0f / 512.0f);
    float m2 = warp_sum(s2) * (1.0f / 512.0f);
    #pragma unroll
    for (int k = 0; k < 16; ++k) dy[k] = inv_s * (dy[k] - m1 - y_ln[k] * m2);

    store16_f32(gC_out + (size_t)row * C_DIM, lane, dy);
}

// Init nudged phase k=0 on compact Bn boards (2*Bn rows) with BF16 Fh/Gh history!
__global__ void k_nudge_init_k0(
    const float* __restrict__ x_inj,
    const float* __restrict__ s0_free,
    const float* __restrict__ s1_free,
    const float* __restrict__ gC1_s_compact, // (Bn, 81, 512)
    const int* __restrict__ w_idx,
    const float* __restrict__ sc2,
    float beta,
    float* __restrict__ x_inj2,
    float* __restrict__ s_arg,
    float* __restrict__ e3_k0,
    __nv_bfloat16* __restrict__ Fh_s0,  // (2*Bn, Ds) BF16
    __nv_bfloat16* __restrict__ Fh_e0,  // (2*Bn, Ds) BF16
    __nv_bfloat16* __restrict__ Gh_s0,  // (2*Bn, Ds) BF16
    __nv_bfloat16* __restrict__ Gh_e0,  // (2*Bn, Ds) BF16
    int Bn
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int B2 = 2 * Bn;
    if (row >= B2 * P_DIM) return;
    int b2 = row / P_DIM;
    int p = row - b2 * P_DIM;
    int i = (b2 < Bn) ? b2 : (b2 - Bn);
    int b = w_idx[i];
    float bsign = (b2 < Bn) ? -beta : beta;
    float sc = sc2[b2];

    size_t src_off = (size_t)(b * P_DIM + p) * C_DIM;
    size_t gc_off  = (size_t)(i * P_DIM + p) * C_DIM;
    size_t dst_off = (size_t)row * C_DIM;

    float xi[16], s0[16], s1[16], gc[16];
    load16_f32(x_inj + src_off, lane, xi);
    load16_f32(s0_free + src_off, lane, s0);
    load16_f32(s1_free + src_off, lane, s1);
    load16_f32(gC1_s_compact + gc_off, lane, gc);

    store16_f32(x_inj2 + dst_off, lane, xi);
    store16_f32(s_arg  + dst_off, lane, s1);
    store16_bf16(Fh_s0 + dst_off, lane, s1);

    float e3[16], es[16], gs[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        e3[k] = bsign * gc[k];
        es[k] = e3[k] * sc;
        gs[k] = s1[k] - s0[k];
    }
    store16_f32(e3_k0 + dst_off, lane, e3);
    store16_bf16(Fh_e0 + dst_off, lane, es);
    store16_bf16(Gh_s0 + dst_off, lane, gs);
    store16_bf16(Gh_e0 + dst_off, lane, es);
}

// Compute w0, w1 from FP64 g00, g01, g11 and mix BF16 Fh -> FP32 xb_s, xb_es, xb_e3 in ONE pass!
__global__ void k_nudge_aa_mix(
    const double* __restrict__ g00,
    const double* __restrict__ g01,
    const double* __restrict__ g11,
    const float* __restrict__ sc2,
    const __nv_bfloat16* __restrict__ Fh_s0, const __nv_bfloat16* __restrict__ Fh_s1,
    const __nv_bfloat16* __restrict__ Fh_e0, const __nv_bfloat16* __restrict__ Fh_e1,
    float* __restrict__ xb_s,
    float* __restrict__ xb_es,
    float* __restrict__ xb_e3,
    double lam,
    int B2
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B2 * P_DIM) return;
    int b2 = row / P_DIM;

    double d00 = g00[b2], d01 = g01[b2], d11 = g11[b2];
    double reg = lam * (0.5 * (d00 + d11) + 1e-12);
    double z0 = (d11 + reg) - d01;
    double z1 = (d00 + reg) - d01;
    float w0 = (float)(z0 / (z0 + z1));
    float w1 = 1.0f - w0;
    float inv_sc = 1.0f / sc2[b2];

    size_t off = (size_t)row * C_DIM;
    float fs0[16], fs1[16], fe0[16], fe1[16];
    load16_bf16(Fh_s0 + off, lane, fs0);
    load16_bf16(Fh_s1 + off, lane, fs1);
    load16_bf16(Fh_e0 + off, lane, fe0);
    load16_bf16(Fh_e1 + off, lane, fe1);

    float xs[16], xes[16], xe3[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        xs[k]  = w0 * fs0[k] + w1 * fs1[k];
        xes[k] = w0 * fe0[k] + w1 * fe1[k];
        xe3[k] = xes[k] * inv_sc;
    }
    store16_f32(xb_s  + off, lane, xs);
    store16_f32(xb_es + off, lane, xes);
    store16_f32(xb_e3 + off, lane, xe3);
}

// Update BF16 Fh[slot], Gh[slot] and accumulate FP64 g00/g01/g11 in ONE pass!
__global__ void k_nudge_aa_update(
    const float* __restrict__ s_cur,
    const float* __restrict__ e3_cur,
    const float* __restrict__ xb_s,
    const float* __restrict__ xb_es,
    const float* __restrict__ sc2,
    __nv_bfloat16* __restrict__ Fh_s0, __nv_bfloat16* __restrict__ Fh_s1,
    __nv_bfloat16* __restrict__ Fh_e0, __nv_bfloat16* __restrict__ Fh_e1,
    __nv_bfloat16* __restrict__ Gh_s0, __nv_bfloat16* __restrict__ Gh_s1,
    __nv_bfloat16* __restrict__ Gh_e0, __nv_bfloat16* __restrict__ Gh_e1,
    double* __restrict__ g00, double* __restrict__ g01, double* __restrict__ g11,
    int mode,
    int B2
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B2 * P_DIM) return;
    int b2 = row / P_DIM;
    float sc = sc2[b2];
    size_t off = (size_t)row * C_DIM;

    float s[16], e3[16], xs[16], xes[16];
    load16_f32(s_cur  + off, lane, s);
    load16_f32(e3_cur + off, lane, e3);
    if (mode == 0) {
        load16_bf16(Fh_s0 + off, lane, xs);
        load16_bf16(Fh_e0 + off, lane, xes);
    } else {
        load16_f32(xb_s   + off, lane, xs);
        load16_f32(xb_es  + off, lane, xes);
    }

    float es[16], gs[16], ge[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        es[k] = e3[k] * sc;
        gs[k] = s[k] - xs[k];
        ge[k] = es[k] - xes[k];
    }

    if (mode == 0 || mode == 2) {
        store16_bf16(Fh_s1 + off, lane, s);
        store16_bf16(Fh_e1 + off, lane, es);
        store16_bf16(Gh_s1 + off, lane, gs);
        store16_bf16(Gh_e1 + off, lane, ge);

        float os[16], oe[16];
        load16_bf16(Gh_s0 + off, lane, os);
        load16_bf16(Gh_e0 + off, lane, oe);
        double d11 = 0.0, d01 = 0.0, d00 = 0.0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            d11 += (double)gs[k] * gs[k] + (double)ge[k] * ge[k];
            d01 += (double)os[k] * gs[k] + (double)oe[k] * ge[k];
            if (mode == 0) d00 += (double)os[k] * os[k] + (double)oe[k] * oe[k];
        }
        d11 = warp_sum_d(d11);
        d01 = warp_sum_d(d01);
        if (mode == 0) d00 = warp_sum_d(d00);
        if (lane == 0) {
            atomicAdd(g11 + b2, d11);
            atomicAdd(g01 + b2, d01);
            if (mode == 0) atomicAdd(g00 + b2, d00);
        }
    } else {
        store16_bf16(Fh_s0 + off, lane, s);
        store16_bf16(Fh_e0 + off, lane, es);
        store16_bf16(Gh_s0 + off, lane, gs);
        store16_bf16(Gh_e0 + off, lane, ge);

        float os[16], oe[16];
        load16_bf16(Gh_s1 + off, lane, os);
        load16_bf16(Gh_e1 + off, lane, oe);
        double d00 = 0.0, d01 = 0.0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            d00 += (double)gs[k] * gs[k] + (double)ge[k] * ge[k];
            d01 += (double)gs[k] * os[k] + (double)ge[k] * oe[k];
        }
        d00 = warp_sum_d(d00);
        d01 = warp_sum_d(d01);
        if (lane == 0) {
            atomicAdd(g00 + b2, d00);
            atomicAdd(g01 + b2, d01);
        }
    }
}

// ---------------------- Coupled Theta Grad + VarPen + CE Grad Kernels ----------------------

// Fused ew3 -> ew3_bf16 (2*Bn, 81, 512) + g_bc2 + g_bs + g_Ws_dig (10, 512) + ew3_p_sum (81, 512)
__global__ void k_grad_ew3_stem(
    const float* __restrict__ e3_2b,
    const float* __restrict__ c2b,
    const uint8_t* __restrict__ px,
    const int* __restrict__ w_idx,
    __nv_bfloat16* __restrict__ ew3_bf,
    float* __restrict__ g_bc2,
    float* __restrict__ g_bs,
    float* __restrict__ g_Ws_dig,
    float* __restrict__ ew3_p_sum,
    int Bn
) {
    int p = blockIdx.x;
    int c = threadIdx.x; // 0..511
    float acc_p = 0.0f;
    float acc_dig[10];
    #pragma unroll
    for (int d = 0; d < 10; ++d) acc_dig[d] = 0.0f;

    for (int i = 0; i < Bn; ++i) {
        size_t off_p = ((size_t)i * P_DIM + p) * C_DIM + c;
        size_t off_m = ((size_t)(i + Bn) * P_DIM + p) * C_DIM + c;
        float ep = e3_2b[off_p] * c2b[i];
        float em = e3_2b[off_m] * c2b[i + Bn];
        ew3_bf[off_p] = __float2bfloat16(ep);
        ew3_bf[off_m] = __float2bfloat16(em);
        float sp = ep + em;
        acc_p += sp;
        int b = w_idx[i];
        int dig = (int)px[b * P_DIM + p];
        acc_dig[dig] += sp;
    }
    ew3_p_sum[p * C_DIM + c] = acc_p;
    atomicAdd(g_bc2 + c, acc_p);
    atomicAdd(g_bs  + c, acc_p);
    #pragma unroll
    for (int d = 0; d < 10; ++d) {
        if (acc_dig[d] != 0.0f) atomicAdd(g_Ws_dig + d * C_DIM + c, acc_dig[d]);
    }
}

// Grid-stride register-accumulating d_pre_hc: Grid (256), Block (256) -> only 256 atomics instead of 41,472!
__global__ void k_grad_dpre_hc(
    const float* __restrict__ e2_2b,
    const float* __restrict__ c2b,
    const half* __restrict__ pre_hc,
    __nv_bfloat16* __restrict__ out_bf,
    float* __restrict__ g_bc1,
    int B2
) {
    int tid = threadIdx.x; // 0..255 -> cols tid*4..+3
    int total_rows = B2 * P_DIM;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int row = blockIdx.x; row < total_rows; row += gridDim.x) {
        int b2 = row / P_DIM;
        float c = c2b[b2];
        size_t off4 = (size_t)row * (DC_DIM / 4) + tid;
        float4 e = reinterpret_cast<const float4*>(e2_2b)[off4];
        uint2 p = reinterpret_cast<const uint2*>(pre_hc)[off4];
        float2 pa = __half22float2(*reinterpret_cast<const half2*>(&p.x));
        float2 pb = __half22float2(*reinterpret_cast<const half2*>(&p.y));
        float v0 = e.x * c * gelu_tanh_grad_f(pa.x);
        float v1 = e.y * c * gelu_tanh_grad_f(pa.y);
        float v2 = e.z * c * gelu_tanh_grad_f(pb.x);
        float v3 = e.w * c * gelu_tanh_grad_f(pb.y);
        __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o0); o.y = *reinterpret_cast<uint32_t*>(&o1);
        reinterpret_cast<uint2*>(out_bf)[off4] = o;
        s0 += v0; s1 += v1; s2 += v2; s3 += v3;
    }
    int col = tid * 4;
    atomicAdd(g_bc1 + col,     s0);
    atomicAdd(g_bc1 + col + 1, s1);
    atomicAdd(g_bc1 + col + 2, s2);
    atomicAdd(g_bc1 + col + 3, s3);
}

// Grid-stride register-accumulating d_pre_ht: Grid (256), Block (96) -> only 256 atomics instead of 262,144!
__global__ void k_grad_dpre_ht(
    const float* __restrict__ e0_2b,
    const float* __restrict__ c2b,
    const half* __restrict__ pre_ht_pad,
    __nv_bfloat16* __restrict__ out_bf,
    float* __restrict__ g_bt1,
    int n_rows // B2 * 512
) {
    int col2 = threadIdx.x; // 0..80 (81 pairs = 162 cols)
    if (col2 >= DT_DIM / 2) return;
    float s0 = 0.0f, s1 = 0.0f;
    for (int row = blockIdx.x; row < n_rows; row += gridDim.x) {
        int b2 = row / C_DIM;
        float c = c2b[b2];
        size_t idx = (size_t)row * (DT_DIM / 2) + col2;
        float2 e = reinterpret_cast<const float2*>(e0_2b)[idx];
        float2 p = __half22float2(reinterpret_cast<const half2*>(pre_ht_pad)[(size_t)row * (DT_PAD / 2) + col2]);
        float v0 = e.x * c * gelu_tanh_grad_f(p.x);
        float v1 = e.y * c * gelu_tanh_grad_f(p.y);
        reinterpret_cast<__nv_bfloat162*>(out_bf)[idx] = __floats2bfloat162_rn(v0, v1);
        s0 += v0; s1 += v1;
    }
    atomicAdd(g_bt1 + col2 * 2,     s0);
    atomicAdd(g_bt1 + col2 * 2 + 1, s1);
}

// Grid-stride atomic-free variance penalty derivatives: Grid (128), Block (256 = 8 warps)! (~60 us instead of 1.85 ms!)
__global__ void k_var_penalty_derivs_w(
    const float* __restrict__ tp,
    const float* __restrict__ sp,
    float* __restrict__ d_tp_f32,
    __nv_bfloat16* __restrict__ d_sp_bf16,
    float* __restrict__ g_bc2,
    float var_target,
    float coeff_v,
    int n_rows
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int num_warps = (gridDim.x * blockDim.x) >> 5;
    int lane = threadIdx.x & 31;

    float acc_bc2[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) acc_bc2[k] = 0.0f;
    bool any_s = false;

    for (int row = warp_global; row < n_rows; row += num_warps) {
        // 1. tp
        float v[16];
        load16_f32(tp + (size_t)row * C_DIM, lane, v);
        float sm = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sm += v[k];
        float mu = warp_sum(sm) * (1.0f / 512.0f);
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) { v[k] -= mu; sq += v[k] * v[k]; }
        float vt = warp_sum(sq) * (1.0f / 512.0f);
        float mult_t = (var_target > vt) ? (coeff_v * (var_target - vt)) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) v[k] *= mult_t;
        store16_f32(d_tp_f32 + (size_t)row * C_DIM, lane, v);

        // 2. sp
        load16_f32(sp + (size_t)row * C_DIM, lane, v);
        sm = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sm += v[k];
        mu = warp_sum(sm) * (1.0f / 512.0f);
        sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) { v[k] -= mu; sq += v[k] * v[k]; }
        float vs = warp_sum(sq) * (1.0f / 512.0f);
        float mult_s = (var_target > vs) ? (coeff_v * (var_target - vs)) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) v[k] *= mult_s;
        store16_bf16(d_sp_bf16 + (size_t)row * C_DIM, lane, v);
        if (mult_s != 0.0f) {
            any_s = true;
            #pragma unroll
            for (int k = 0; k < 16; ++k) acc_bc2[k] += v[k];
        }
    }

    if (any_s) {
        int c0 = lane * 8, c1 = 256 + lane * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            atomicAdd(g_bc2 + c0 + k, acc_bc2[k]);
            atomicAdd(g_bc2 + c1 + k, acc_bc2[8 + k]);
        }
    }
}

// Grid-stride atomic-free CE grad wrt psi: Grid (128), Block (256 = 8 warps)!
// Outputs h_out (n_rows, 512) f32 and dlogits_out (n_rows, 9) f32 for a 15-us cuBLASLt g_V = h^T @ dlogits!
__global__ void k_ce_grad_psi_fast(
    const float* __restrict__ s_free,
    const uint8_t* __restrict__ py,
    const float* __restrict__ g_head,
    const float* __restrict__ b_head,
    const float* __restrict__ V,
    const float* __restrict__ c_bias,
    float* __restrict__ h_out,        // (n_rows, 512) f32
    float* __restrict__ dlogits_out,  // (n_rows, 9) f32
    float* __restrict__ g_g_head,
    float* __restrict__ g_b_head,
    float* __restrict__ g_c,
    float* __restrict__ d_loss_opt,
    int n_rows
) {
    __shared__ float s_V[C_DIM * 9];
    __shared__ float s_gh[C_DIM];
    __shared__ float s_bh[C_DIM];
    __shared__ float s_cb[9];

    for (int idx = threadIdx.x; idx < C_DIM * 9; idx += blockDim.x) s_V[idx] = V[idx];
    for (int idx = threadIdx.x; idx < C_DIM; idx += blockDim.x) {
        s_gh[idx] = g_head[idx];
        s_bh[idx] = b_head[idx];
    }
    if (threadIdx.x < 9) s_cb[threadIdx.x] = c_bias[threadIdx.x];
    __syncthreads();

    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int num_warps = (gridDim.x * blockDim.x) >> 5;
    int lane = threadIdx.x & 31;

    float gh[16], bh[16];
    load16_f32(s_gh, lane, gh);
    load16_f32(s_bh, lane, bh);

    float acc_gh[16], acc_bh[16], acc_c[9];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { acc_gh[k] = 0.0f; acc_bh[k] = 0.0f; }
    #pragma unroll
    for (int cls = 0; cls < 9; ++cls) acc_c[cls] = 0.0f;
    float acc_loss = 0.0f;
    float inv_N = 1.0f / (float)n_rows;
    int c0 = lane * 8, c1 = 256 + lane * 8;

    for (int row = warp_global; row < n_rows; row += num_warps) {
        float sv[16];
        load16_f32(s_free + (size_t)row * C_DIM, lane, sv);
        float sm = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sm += sv[k];
        float mu = warp_sum(sm) * (1.0f / 512.0f);
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) { sv[k] -= mu; sq += sv[k] * sv[k]; }
        float inv_s = rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + 1e-5f);
        float y_ln[16], h[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            y_ln[k] = sv[k] * inv_s;
            h[k] = y_ln[k] * gh[k] + bh[k];
        }
        store16_f32(h_out + (size_t)row * C_DIM, lane, h);

        float logits[9];
        #pragma unroll
        for (int cls = 0; cls < 9; ++cls) logits[cls] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float* vr0 = s_V + (c0 + k) * 9;
            const float* vr1 = s_V + (c1 + k) * 9;
            float hk0 = h[k], hk1 = h[8 + k];
            #pragma unroll
            for (int cls = 0; cls < 9; ++cls) logits[cls] += hk0 * vr0[cls] + hk1 * vr1[cls];
        }
        #pragma unroll
        for (int cls = 0; cls < 9; ++cls) logits[cls] = warp_sum(logits[cls]) + s_cb[cls];

        float mx = logits[0];
        #pragma unroll
        for (int cls = 1; cls < 9; ++cls) mx = fmaxf(mx, logits[cls]);
        float sum_e = 0.0f;
        float ex[9];
        #pragma unroll
        for (int cls = 0; cls < 9; ++cls) { ex[cls] = expf(logits[cls] - mx); sum_e += ex[cls]; }
        float inv_se = 1.0f / sum_e;
        int target = (int)py[row];

        if (d_loss_opt && lane == 0) acc_loss += -(logits[target] - mx - logf(sum_e)) * inv_N;

        float dl[9];
        #pragma unroll
        for (int cls = 0; cls < 9; ++cls) {
            dl[cls] = (ex[cls] * inv_se - (cls == target ? 1.0f : 0.0f)) * inv_N;
            acc_c[cls] += dl[cls];
        }
        if (lane < 9) dlogits_out[(size_t)row * 9 + lane] = dl[lane];

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float* vr0 = s_V + (c0 + k) * 9;
            const float* vr1 = s_V + (c1 + k) * 9;
            float dh0 = 0.0f, dh1 = 0.0f;
            #pragma unroll
            for (int cls = 0; cls < 9; ++cls) {
                dh0 += dl[cls] * vr0[cls];
                dh1 += dl[cls] * vr1[cls];
            }
            acc_gh[k]     += dh0 * y_ln[k];
            acc_gh[8 + k] += dh1 * y_ln[8 + k];
            acc_bh[k]     += dh0;
            acc_bh[8 + k] += dh1;
        }
    }

    if (lane < 9) atomicAdd(g_c + lane, acc_c[lane]);
    if (d_loss_opt && lane == 0) atomicAdd(d_loss_opt, acc_loss);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        atomicAdd(g_g_head + c0 + k, acc_gh[k]);
        atomicAdd(g_g_head + c1 + k, acc_gh[8 + k]);
        atomicAdd(g_b_head + c0 + k, acc_bh[k]);
        atomicAdd(g_b_head + c1 + k, acc_bh[8 + k]);
    }
}

// ---------------------- Fused FP32 Optimizer + LR-Blend + Project Spectral ----------------------

struct ParamList14 {
    float* p[14];
    float* g[14];
    float* m[14];
    float* v[14];
    float* out_p[14];
    float lr_scale[14];
    int n[14];
};

__global__ void k_grad_norm_sq14(ParamList14 pl, float* __restrict__ d_gnorm_sq) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float s = 0.0f;
    for (int t = 0; t < 14; ++t) {
        const float* gp = pl.g[t];
        int nt = pl.n[t];
        for (int i = tid; i < nt; i += stride) {
            float gv = gp[i];
            s += gv * gv;
        }
    }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) atomicAdd(d_gnorm_sq, s);
}

__global__ void k_adam_blend14(
    ParamList14 pl,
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

    for (int t = 0; t < 14; ++t) {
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

// 4-block fused spectral projection (1 block per matrix: Wt1, Wt2, Wc1, Wc2), 8 power iterations in SMEM!
struct MixMats4 {
    float* W[4];
    const float* v0[4];
    int M[4];
    int N[4];
};

// Coalesced row-wise spectral projection: 4 blocks x 512 threads (100% coalesced reads of W!) (~60 us!)
__global__ void k_project_spectral4(MixMats4 mm, float cap, int n_iter) {
    int id = blockIdx.x; // 0..3
    float* W = mm.W[id];
    const float* v0 = mm.v0[id];
    int M = mm.M[id];
    int N = mm.N[id];
    int tid = threadIdx.x; // 0..511
    int lane = tid & 31, wid = tid >> 5;

    __shared__ float s_u[1024];
    __shared__ float s_v[1024];
    __shared__ float s_red[16];

    auto bsum = [&](float val) -> float {
        val = warp_sum(val);
        if (lane == 0) s_red[wid] = val;
        __syncthreads();
        if (wid == 0) {
            float x = (lane < 16) ? s_red[lane] : 0.0f;
            x = warp_sum(x);
            if (lane == 0) s_red[0] = x;
        }
        __syncthreads();
        float r = s_red[0];
        __syncthreads();
        return r;
    };

    for (int c = tid; c < N; c += 512) s_v[c] = v0[c];
    __syncthreads();

    for (int it = 0; it < n_iter; ++it) {
        // u = W @ v: 16 warps process rows r = wid, wid+16, ... with 32 threads coalesced along N!
        float usq = 0.0f;
        for (int r = wid; r < M; r += 16) {
            const float* wr = W + (size_t)r * N;
            float acc = 0.0f;
            for (int c = lane; c < N; c += 32) acc += wr[c] * s_v[c];
            acc = warp_sum(acc);
            if (lane == 0) { s_u[r] = acc; usq += acc * acc; }
        }
        float inv_un = 1.0f / (sqrtf(bsum(usq)) + 1e-12f);
        for (int r = tid; r < M; r += 512) s_u[r] *= inv_un;
        __syncthreads();

        // v = W^T @ u: ALL 512 threads read W ROW-BY-ROW COALESCED!
        float v0_reg = 0.0f, v1_reg = 0.0f;
        bool has0 = (tid < N), has1 = (tid + 512 < N);
        for (int r = 0; r < M; ++r) {
            float ur = s_u[r];
            const float* wr = W + (size_t)r * N;
            if (has0) v0_reg += ur * wr[tid];
            if (has1) v1_reg += ur * wr[tid + 512];
        }
        float vsq = (has0 ? v0_reg * v0_reg : 0.0f) + (has1 ? v1_reg * v1_reg : 0.0f);
        float inv_vn = 1.0f / (sqrtf(bsum(vsq)) + 1e-12f);
        if (has0) s_v[tid]       = v0_reg * inv_vn;
        if (has1) s_v[tid + 512] = v1_reg * inv_vn;
        __syncthreads();
    }

    // s = ||W @ v||
    float ssq = 0.0f;
    for (int r = wid; r < M; r += 16) {
        const float* wr = W + (size_t)r * N;
        float acc = 0.0f;
        for (int c = lane; c < N; c += 32) acc += wr[c] * s_v[c];
        acc = warp_sum(acc);
        if (lane == 0) ssq += acc * acc;
    }
    float sig = sqrtf(bsum(ssq));
    float scale = fminf(1.0f, cap / (sig + 1e-8f));
    if (scale < 1.0f) {
        int tot = M * N;
        for (int i = tid; i < tot; i += 512) W[i] *= scale;
    }
}

// Multi-block L2-resident spectral projection for big matrices Wc1 (512x1024), Wc2 (1024x512)! (~90 us instead of 1.27 ms!)
static float* g_sp_buf = nullptr; // [0..2047]=u[2][1024], [2048..4095]=v[2][1024], [4096..36863]=v_part[2][16][1024], [36864..36895]=unorm_part[2][16]

__global__ void k_sp_init_big(const float* __restrict__ v0_0, const float* __restrict__ v0_1, float* __restrict__ v_buf) {
    int id = blockIdx.x; // 0 -> Wc1 (N=1024), 1 -> Wc2 (N=512)
    int N = (id == 0) ? DC_DIM : C_DIM;
    const float* src = (id == 0) ? v0_0 : v0_1;
    float* dst = v_buf + id * 1024;
    for (int c = threadIdx.x; c < N; c += blockDim.x) dst[c] = src[c];
}

// Grid: 32 blocks (0..15 for Wc1 512x1024, 16..31 for Wc2 1024x512), Block: 256 (8 warps)
__global__ void k_sp_mv_u(
    const float* __restrict__ W0, const float* __restrict__ W1,
    const float* __restrict__ v_buf,
    float* __restrict__ u_buf,
    float* __restrict__ unorm_part
) {
    int id = blockIdx.x >> 4;
    int blk = blockIdx.x & 15;
    int M = (id == 0) ? C_DIM : DC_DIM;
    int N = (id == 0) ? DC_DIM : C_DIM;
    const float* W = (id == 0) ? W0 : W1;
    const float* v = v_buf + id * 1024;
    float* u = u_buf + id * 1024;

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int rows_per_blk = M >> 4; // 32 for Wc1, 64 for Wc2
    int r0 = blk * rows_per_blk;
    float usq = 0.0f;
    for (int r = r0 + wid; r < r0 + rows_per_blk; r += 8) {
        const float* wr = W + (size_t)r * N;
        float acc = 0.0f;
        for (int c = lane; c < N; c += 32) acc += wr[c] * v[c];
        acc = warp_sum(acc);
        if (lane == 0) { u[r] = acc; usq += acc * acc; }
    }
    __shared__ float s_red[8];
    if (lane == 0) s_red[wid] = usq;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? s_red[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) unorm_part[id * 16 + blk] = x;
    }
}

// Grid: 32 blocks, Block: 512 -> 100% coalesced row-by-row W^T @ u into v_part (ZERO atomics!)
__global__ void k_sp_mv_v(
    const float* __restrict__ W0, const float* __restrict__ W1,
    const float* __restrict__ u_buf,
    const float* __restrict__ unorm_part,
    float* __restrict__ v_part
) {
    int id = blockIdx.x >> 4;
    int blk = blockIdx.x & 15;
    int M = (id == 0) ? C_DIM : DC_DIM;
    int N = (id == 0) ? DC_DIM : C_DIM;
    const float* W = (id == 0) ? W0 : W1;
    const float* u = u_buf + id * 1024;
    int tid = threadIdx.x; // 0..511

    __shared__ float s_inv_un;
    if (tid < 32) {
        float x = (tid < 16) ? unorm_part[id * 16 + tid] : 0.0f;
        x = warp_sum(x);
        if (tid == 0) s_inv_un = 1.0f / (sqrtf(x) + 1e-12f);
    }
    __syncthreads();
    float inv_un = s_inv_un;

    int rows_per_blk = M >> 4;
    int r0 = blk * rows_per_blk;
    float v0 = 0.0f, v1 = 0.0f;
    bool has1 = (tid + 512 < N);
    for (int r = r0; r < r0 + rows_per_blk; ++r) {
        float ur = u[r] * inv_un;
        const float* wr = W + (size_t)r * N;
        v0 += ur * wr[tid];
        if (has1) v1 += ur * wr[tid + 512];
    }
    float* vp = v_part + (id * 16 + blk) * 1024;
    vp[tid] = v0;
    if (has1) vp[tid + 512] = v1;
}

// Grid: 2 blocks, Block: 512 -> reduces 16 partials & normalizes v!
__global__ void k_sp_red_v(const float* __restrict__ v_part, float* __restrict__ v_buf) {
    int id = blockIdx.x;
    int N = (id == 0) ? DC_DIM : C_DIM;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    bool has1 = (tid + 512 < N);

    float s0 = 0.0f, s1 = 0.0f;
    for (int blk = 0; blk < 16; ++blk) {
        const float* vp = v_part + (id * 16 + blk) * 1024;
        s0 += vp[tid];
        if (has1) s1 += vp[tid + 512];
    }
    float vsq = warp_sum(s0 * s0 + (has1 ? s1 * s1 : 0.0f));
    __shared__ float s_red[16];
    if (lane == 0) s_red[wid] = vsq;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 16) ? s_red[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) s_red[0] = 1.0f / (sqrtf(x) + 1e-12f);
    }
    __syncthreads();
    float inv_vn = s_red[0];
    float* v = v_buf + id * 1024;
    v[tid] = s0 * inv_vn;
    if (has1) v[tid + 512] = s1 * inv_vn;
}

// Grid: 32 blocks, Block: 256 -> scales W0, W1 in parallel if sig > cap!
__global__ void k_sp_scale_big(
    float* __restrict__ W0, float* __restrict__ W1,
    const float* __restrict__ unorm_part, float cap
) {
    int id = blockIdx.x >> 4;
    int blk = blockIdx.x & 15;
    int tot = C_DIM * DC_DIM; // 524,288 for both!
    float* W = (id == 0) ? W0 : W1;
    int tid = threadIdx.x;

    __shared__ float s_scale;
    if (tid < 32) {
        float x = (tid < 16) ? unorm_part[id * 16 + tid] : 0.0f;
        x = warp_sum(x);
        if (tid == 0) s_scale = fminf(1.0f, cap / (sqrtf(x) + 1e-8f));
    }
    __syncthreads();
    float sc = s_scale;
    if (sc < 1.0f) {
        int chunk = tot >> 4;
        int start = blk * chunk;
        for (int i = tid; i < chunk; i += blockDim.x) W[start + i] *= sc;
    }
}

static inline void run_project_spectral_fast(const MixMats4& mm, float cap, int n_iter, cudaStream_t stream) {
    if (!g_sp_buf) cudaMalloc(&g_sp_buf, 40960 * sizeof(float));
    // Small matrices Wt1 (81x162), Wt2 (162x81): 2 blocks (~15 us)
    k_project_spectral4<<<2, 512, 0, stream>>>(mm, cap, n_iter);
    // Big matrices Wc1 (512x1024), Wc2 (1024x512): 32 blocks L2-resident (~85 us)
    float* u_buf = g_sp_buf;
    float* v_buf = g_sp_buf + 2048;
    float* v_part = g_sp_buf + 4096;
    float* unorm_part = g_sp_buf + 36864;
    k_sp_init_big<<<2, 512, 0, stream>>>(mm.v0[2], mm.v0[3], v_buf);
    for (int it = 0; it < n_iter; ++it) {
        k_sp_mv_u<<<32, 256, 0, stream>>>(mm.W[2], mm.W[3], v_buf, u_buf, unorm_part);
        k_sp_mv_v<<<32, 512, 0, stream>>>(mm.W[2], mm.W[3], u_buf, unorm_part, v_part);
        k_sp_red_v<<<2, 512, 0, stream>>>(v_part, v_buf);
    }
    k_sp_mv_u<<<32, 256, 0, stream>>>(mm.W[2], mm.W[3], v_buf, u_buf, unorm_part);
    k_sp_scale_big<<<32, 256, 0, stream>>>(mm.W[2], mm.W[3], unorm_part, cap);
}

// ---------------------- Rho probe kernels ----------------------
__global__ void k_mul_inplace_h2(half2* __restrict__ a, const half2* __restrict__ b, int n2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) a[idx] = __hmul2(a[idx], b[idx]);
}

__global__ void k_gelu_grad_to_h16(const half* __restrict__ pre, half* __restrict__ deriv, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) deriv[idx] = __float2half(gelu_tanh_grad_f(__half2float(pre[idx])));
}

__global__ void k_ln_bwd_h16_w(
    const float* __restrict__ v_f32,
    const half* __restrict__ v_h16,
    const float* __restrict__ y_ln,
    const float* __restrict__ inv_std,
    half* __restrict__ out_h16,
    float scale,
    int n_rows
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    float v[16], y[16];
    if (v_f32) load16_f32(v_f32 + (size_t)row * C_DIM, lane, v);
    else       load16_h16(v_h16 + (size_t)row * C_DIM, lane, v);
    load16_f32(y_ln + (size_t)row * C_DIM, lane, y);
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { s1 += v[k]; s2 += v[k] * y[k]; }
    float m1 = warp_sum(s1) * (1.0f / 512.0f);
    float m2 = warp_sum(s2) * (1.0f / 512.0f);
    float is = inv_std[row] * scale;
    #pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = is * (v[k] - m1 - y[k] * m2);
    store16_h16(out_h16 + (size_t)row * C_DIM, lane, v);
}

__global__ void k_rho_norm_accum_h16_w(
    const half* __restrict__ Jv, const float* __restrict__ v,
    float* __restrict__ d_jsq, float* __restrict__ d_vsq, int B
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * P_DIM) return;
    int b = row / P_DIM;
    float jv[16], vv[16];
    load16_h16(Jv + (size_t)row * C_DIM, lane, jv);
    load16_f32(v + (size_t)row * C_DIM, lane, vv);
    float jsq = 0.0f, vsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) { jsq += jv[k] * jv[k]; vsq += vv[k] * vv[k]; }
    jsq = warp_sum(jsq); vsq = warp_sum(vsq);
    if (lane == 0) { atomicAdd(d_jsq + b, jsq); atomicAdd(d_vsq + b, vsq); }
}

__global__ void k_rho_norm_apply_h16_w(
    const half* __restrict__ Jv, float* __restrict__ v,
    float* __restrict__ d_jsq, float* __restrict__ d_vsq,
    float* __restrict__ lam_out, float inv_j_scale, int B
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= B * P_DIM) return;
    int b = row / P_DIM, p = row - b * P_DIM;
    float jn = sqrtf(d_jsq[b]), vn = sqrtf(d_vsq[b]);
    if (p == 0 && lane == 0) lam_out[b] = (jn * inv_j_scale) / (vn + 1e-20f);
    float inv_jn = 1.0f / (jn + 1e-20f);
    float jv[16];
    load16_h16(Jv + (size_t)row * C_DIM, lane, jv);
    #pragma unroll
    for (int k = 0; k < 16; ++k) jv[k] *= inv_jn;
    store16_f32(v + (size_t)row * C_DIM, lane, jv);
}

// ---------------------- Exported C API ----------------------

extern "C" int cep_init() {
    if (!g_lt) {
        cublasLtCreate(&g_lt);
        cudaMalloc(&g_ws, g_ws_size);
        cudaMallocHost(&g_h_count, 2 * sizeof(int));
    }
    return 0;
}

static inline void run_one_sweep_fp16_from_u(
    int Ba, int B_max,
    const half* Wt1_pad, const half* bt1_pad,
    const half* Wt2_pad, const half* bt2_pad,
    const half* Wc1_s,   const half* bc1_s,
    const half* Wc2_s,   const half* bc2,
    const half* u_act,
    half* u_T_pad, half* h_t_pad, half* t_T_pad, half* t_norm, half* h_c_s,
    const half* x_inj_act, half* f_out,
    float norm_eps, cudaStream_t stream
) {
    int Ba_g = ((Ba + 7) & ~7);
    if (Ba_g > B_max) Ba_g = B_max;
    dim3 g_tr(Ba, 16), b_tr(32, 8);
    k_transpose_pad_fast<<<g_tr, b_tr, 0, stream>>>(u_act, u_T_pad);
    lt_gemm(Ba_g * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
    lt_gemm(Ba_g * C_DIM, P_PAD, DT_PAD, h_t_pad, Wt2_pad, nullptr, bt2_pad, t_T_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
    k_transpose_unpad_ln_w<<<dim3(Ba, 6), 256, 0, stream>>>(t_T_pad, t_norm, norm_eps);
    int rows_g = Ba_g * P_DIM;
    lt_gemm(rows_g, DC_DIM, C_DIM, t_norm, Wc1_s, nullptr, bc1_s, h_c_s, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
    lt_gemm(rows_g, C_DIM, DC_DIM, h_c_s, Wc2_s, x_inj_act, bc2, f_out, 1.0f, 1.0f, 1, 0, 0, 0, 0, stream);
}

static inline void run_one_sweep_fp16_from_uT(
    int Ba,
    const half* Wt1_pad, const half* bt1_pad,
    const half* Wt2_pad, const half* bt2_pad,
    const half* Wc1_s,   const half* bc1_s,
    const half* Wc2_s,   const half* bc2,
    half* u_T_pad, half* h_t_pad, half* t_T_pad, half* t_norm, half* h_c_s,
    const half* x_inj_act, half* f_out,
    float norm_eps, cudaStream_t stream
) {
    lt_gemm(Ba * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
    lt_gemm(Ba * C_DIM, P_PAD, DT_PAD, h_t_pad, Wt2_pad, nullptr, bt2_pad, t_T_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
    k_transpose_unpad_ln_w<<<dim3(Ba, 6), 256, 0, stream>>>(t_T_pad, t_norm, norm_eps);
    int rows = Ba * P_DIM;
    lt_gemm(rows, DC_DIM, C_DIM, t_norm, Wc1_s, nullptr, bc1_s, h_c_s, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
    lt_gemm(rows, C_DIM, DC_DIM, h_c_s, Wc2_s, x_inj_act, bc2, f_out, 1.0f, 1.0f, 1, 0, 0, 0, 0, stream);
}

// Autotune all bucketed free-phase (Ba_g=8..B) and nudged-phase (B2_g=32..2B) GEMM shapes during warmup!
extern "C" void cep_autotune_gemms(
    int B,
    const half* Wt1_pad, const half* bt1_pad,
    const half* Wt2_pad, const half* bt2_pad,
    const half* Wt2_unsc_pad,
    const half* Wc1_s,   const half* bc1_s,
    const half* Wc2_s,   const half* bc2,
    const half* Wc2_unsc,
    const __nv_bfloat16* Wt1_bf_pad, const __nv_bfloat16* Wt2_bf_pad,
    const __nv_bfloat16* Wc1_bf,     const __nv_bfloat16* Wc2_bf,
    half* u_T_pad, half* h_t_pad, half* t_T_pad, half* t_norm, half* h_c_pad, half* s_h16,
    half* x_inj_act, half* f_act, float* en2_out,
    cudaStream_t stream
) {
    g_autotune_mode = 1;
    // 1. Free-phase bucketed sizes Ba_g = 8, 16, ..., B
    for (int Ba_g = 8; Ba_g <= B; Ba_g += 8) {
        int rows_g = Ba_g * P_DIM;
        lt_gemm(Ba_g * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
        lt_gemm(Ba_g * C_DIM, P_PAD, DT_PAD, h_t_pad, Wt2_pad, nullptr, bt2_pad, t_T_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
        lt_gemm(rows_g, DC_DIM, C_DIM, t_norm, Wc1_s, nullptr, bc1_s, h_c_pad, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
        lt_gemm(rows_g, C_DIM, DC_DIM, h_c_pad, Wc2_s, x_inj_act, bc2, f_act, 1.0f, 1.0f, 1, 0, 0, 0, 0, stream);
    }
    // 2. Nudged-phase bucketed sizes B2_g = 32, 64, ..., 2*B
    __nv_bfloat16* bf_s = reinterpret_cast<__nv_bfloat16*>(s_h16);
    __nv_bfloat16* bf_ht = reinterpret_cast<__nv_bfloat16*>(h_t_pad);
    __nv_bfloat16* bf_uT = reinterpret_cast<__nv_bfloat16*>(u_T_pad);
    __nv_bfloat16* bf_tT = reinterpret_cast<__nv_bfloat16*>(t_T_pad);
    int B2_max = 2 * B;
    for (int B2_g = 32; B2_g <= B2_max; B2_g += 32) {
        int rows_g = B2_g * P_DIM;
        lt_gemm(B2_g * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
        lt_gemm(B2_g * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
        lt_gemm(B2_g * C_DIM, P_PAD, DT_PAD, h_t_pad, Wt2_unsc_pad, nullptr, bt2_pad, t_T_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
        lt_gemm(rows_g, DC_DIM, C_DIM, t_norm, Wc1_s, nullptr, bc1_s, h_c_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
        lt_gemm(rows_g, C_DIM, DC_DIM, h_t_pad, Wc2_unsc, nullptr, bc2, s_h16, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
        lt_gemm(rows_g, DC_DIM, C_DIM, bf_s, Wc2_bf, nullptr, nullptr, en2_out, 1.0f, 0.0f, 0, 0, 1, 1, 2, stream);
        lt_gemm(rows_g, C_DIM, DC_DIM, bf_ht, Wc1_bf, nullptr, nullptr, bf_s, 1.0f, 0.0f, 0, 0, 1, 1, 1, stream);
        lt_gemm(B2_g * C_DIM, DT_PAD, P_PAD, bf_uT, Wt2_bf_pad, nullptr, nullptr, bf_ht, 1.0f, 0.0f, 0, 0, 1, 1, 1, stream);
        lt_gemm(B2_g * C_DIM, P_PAD, DT_PAD, bf_ht, Wt1_bf_pad, nullptr, nullptr, bf_tT, 1.0f, 0.0f, 0, 0, 1, 1, 1, stream);
    }
    // 3. Rho-probe JVP FP16 GEMMs at B
    lt_gemm(B * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, nullptr, h_t_pad, 1.0f, 0.0f, 0, 0, 0, 0, 0, stream);
    lt_gemm(B * C_DIM, P_PAD, DT_PAD, h_t_pad, Wt2_pad, nullptr, nullptr, t_T_pad, 1.0f, 0.0f, 0, 0, 0, 0, 0, stream);
    lt_gemm(B * P_DIM, DC_DIM, C_DIM, t_norm, Wc1_s, nullptr, nullptr, h_c_pad, 1.0f, 0.0f, 0, 0, 0, 0, 0, stream);
    lt_gemm(B * P_DIM, C_DIM, DC_DIM, h_c_pad, Wc2_s, nullptr, nullptr, s_h16, 1.0f, 0.0f, 0, 0, 0, 0, 0, stream);
    g_autotune_mode = 0;
    cudaStreamSynchronize(stream);
}

static void run_block_sweep_full_cpp(
    int B, float norm_eps, float inv_temp,
    const half* Wt1_pad, const half* bt1_pad,
    const half* Wt2_unsc_pad, const half* bt2_pad,
    const half* Wc1_s, const half* bc1_s,
    const half* Wc2_unsc, const half* bc2,
    const float* s_in, const float* x_inj,
    float* z0_out, float* z1_out, float* z2_out, float* z3_out,
    half* s_h16, half* u_T_pad, half* h_t_pad, half* t_T_pad, half* t_norm, half* h_c_pad,
    cudaStream_t stream
) {
    int rows = B * P_DIM;
    int n_ht2 = B * C_DIM * (DT_PAD / 2);
    int n_hc4 = (rows * DC_DIM) / 4;
    int n_s4 = (B * D_STATE) / 4;
    dim3 g_tr(B, 16), b_tr(32, 8);

    k_ln_fwd_stats_w<<<(rows + 7) / 8, 256, 0, stream>>>(s_in, s_h16, nullptr, nullptr, norm_eps, rows);
    k_transpose_pad_fast<<<g_tr, b_tr, 0, stream>>>(s_h16, u_T_pad);
    lt_gemm(B * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
    k_unpad_ht_add_v2<<<(n_ht2 + 255) / 256, 256, 0, stream>>>(
        (const half2*)h_t_pad, nullptr, (float2*)z0_out, (half2*)h_t_pad, inv_temp, B * C_DIM);
    lt_gemm(B * C_DIM, P_PAD, DT_PAD, h_t_pad, Wt2_unsc_pad, nullptr, bt2_pad, t_T_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
    k_transpose_unpad_add_h16_f32_fast<<<g_tr, b_tr, 0, stream>>>(t_T_pad, nullptr, z1_out);

    k_ln_fwd_stats_w<<<(rows + 7) / 8, 256, 0, stream>>>(z1_out, t_norm, nullptr, nullptr, norm_eps, rows);
    lt_gemm(rows, DC_DIM, C_DIM, t_norm, Wc1_s, nullptr, bc1_s, h_c_pad, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
    k_scale_add2_v4<<<(n_hc4 + 255) / 256, 256, 0, stream>>>(
        (const uint2*)h_c_pad, nullptr, nullptr, (float4*)z2_out, inv_temp, n_hc4);
    // Cast z2_out -> h_t_pad? Actually h_c_pad * inv_temp: wait Wc2_s already has *inv_temp!
    // Use h_c_pad directly with Wc2_s = Wc2 * inv_temp!! (Saves a cast kernel too!)
    // Wait: caller passes Wc2_unsc, let's scale by alpha=inv_temp in lt_gemm!!
    lt_gemm(rows, C_DIM, DC_DIM, h_c_pad, Wc2_unsc, nullptr, bc2, s_h16, inv_temp, 0.0f, 1, 0, 0, 0, 0, stream);
    k_scale_add2_v4<<<(n_s4 + 255) / 256, 256, 0, stream>>>(
        (const uint2*)s_h16, (const float4*)x_inj, nullptr, (float4*)z3_out, 1.0f, n_s4);
}

static void run_gs_coupled_step(
    int Bn, int B_max, float norm_eps, float inv_temp, float beta,
    const half* Wt1_pad, const half* bt1_pad,
    const half* Wt2_unsc_pad, const half* bt2_pad,
    const half* Wc1_s, const half* bc1_s,
    const half* Wc2_unsc, const half* bc2,
    const __nv_bfloat16* Wt1_bf_pad, const __nv_bfloat16* Wt2_bf_pad,
    const __nv_bfloat16* Wc1_bf,     const __nv_bfloat16* Wc2_bf,
    const float* g_head, const float* b_head, const float* V, const float* c_bias,
    const float* x_inj2, const uint8_t* y2,
    const float* s_in, const float* e0_in, const float* e1_in, const float* e2_in, const float* e3_in,
    float* z0_out, float* z1_out, float* z2_out, float* z3_out,
    float* en0_out, float* en1_out, float* en2_out, float* en3_out,
    half* u_T_pad, half* h_t_pad, half* t_T_pad, half* t_norm, half* h_c_pad, half* s_h16,
    float* ln_y, float* ln_inv_std, float* gC_s,
    cudaStream_t stream
) {
    int B2 = 2 * Bn;
    int B2_g = ((B2 + 31) & ~31);
    if (B2_g > 2 * B_max) B2_g = 2 * B_max;
    int rows = B2 * P_DIM;
    int rows_g = B2_g * P_DIM;
    int n_s4 = (B2 * D_STATE) / 4;
    int n_hc4 = (rows * DC_DIM) / 4;
    int n_ht_pad2 = B2 * C_DIM * (DT_PAD / 2);
    int n_ht_dim2 = B2 * C_DIM * (DT_DIM / 2);
    dim3 g_tr(B2, 16), b_tr(32, 8);

    // 1. z0
    k_ln_fwd_stats_w<<<(rows + 7) / 8, 256, 0, stream>>>(s_in, s_h16, ln_y, ln_inv_std, norm_eps, rows);
    k_transpose_pad_fast<<<g_tr, b_tr, 0, stream>>>(s_h16, u_T_pad);
    lt_gemm(B2_g * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
    k_unpad_ht_add_v2<<<(n_ht_pad2 + 255) / 256, 256, 0, stream>>>(
        (const half2*)h_t_pad, (const float2*)e0_in, (float2*)z0_out, (half2*)h_t_pad, inv_temp, B2 * C_DIM);

    // 2. z1
    lt_gemm(B2_g * C_DIM, P_PAD, DT_PAD, h_t_pad, Wt2_unsc_pad, nullptr, bt2_pad, t_T_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
    k_transpose_unpad_add_h16_f32_fast<<<g_tr, b_tr, 0, stream>>>(t_T_pad, e1_in, z1_out);

    // 3. z2
    k_ln_fwd_stats_w<<<(rows + 7) / 8, 256, 0, stream>>>(z1_out, t_norm, ln_y, ln_inv_std, norm_eps, rows);
    lt_gemm(rows_g, DC_DIM, C_DIM, t_norm, Wc1_s, nullptr, bc1_s, h_c_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
    k_gelu_scale_add_hc_v4<<<(n_hc4 + 255) / 256, 256, 0, stream>>>(
        (const uint2*)h_c_pad, (const float4*)e2_in, (float4*)z2_out, (uint2*)h_t_pad, inv_temp, n_hc4);

    // 4. z3
    lt_gemm(rows_g, C_DIM, DC_DIM, h_t_pad, Wc2_unsc, nullptr, bc2, s_h16, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
    k_scale_add2_v4<<<(n_s4 + 255) / 256, 256, 0, stream>>>(
        (const uint2*)s_h16, (const float4*)x_inj2, (const float4*)e3_in, (float4*)z3_out, 1.0f, n_s4);

    // 5. gC_s (SMEM-cached V!)
    k_cost_grad_s_smem<<<(rows + 7) / 8, 256, 0, stream>>>(z3_out, y2, g_head, b_head, V, c_bias, gC_s, rows);

    // Backward VJPs in BF16
    __nv_bfloat16* bf_s = reinterpret_cast<__nv_bfloat16*>(s_h16);
    __nv_bfloat16* bf_ht = reinterpret_cast<__nv_bfloat16*>(h_t_pad);
    __nv_bfloat16* bf_uT = reinterpret_cast<__nv_bfloat16*>(u_T_pad);
    __nv_bfloat16* bf_tT = reinterpret_cast<__nv_bfloat16*>(t_T_pad);

    // 6. j=2: en2 = e3 @ Wc2^T
    k_f32_to_bf16_v4<<<(n_s4 + 255) / 256, 256, 0, stream>>>((const float4*)e3_in, (uint2*)bf_s, n_s4);
    lt_gemm(rows_g, DC_DIM, C_DIM, bf_s, Wc2_bf, nullptr, nullptr, en2_out, 1.0f, 0.0f, 0, 0, 1, 1, 2, stream);

    // 7. j=1: en1 = LN_bwd((en2 * gelu'(pre_hc)) @ Wc1^T)
    k_mul_gelu_grad_bf16_v4<<<(n_hc4 + 255) / 256, 256, 0, stream>>>((const float4*)en2_out, (const uint2*)h_c_pad, (uint2*)bf_ht, n_hc4);
    lt_gemm(rows_g, C_DIM, DC_DIM, bf_ht, Wc1_bf, nullptr, nullptr, bf_s, 1.0f, 0.0f, 0, 0, 1, 1, 1, stream);
    k_ln_bwd_w<<<(rows + 7) / 8, 256, 0, stream>>>(nullptr, bf_s, ln_y, ln_inv_std, nullptr, 0.0f, Bn, en1_out, bf_s, rows);

    // 8. j=0: en0 = en1^T @ Wt2^T
    k_transpose_pad_u16_fast<<<g_tr, b_tr, 0, stream>>>((const uint16_t*)bf_s, (uint16_t*)bf_uT);
    lt_gemm(B2_g * C_DIM, DT_PAD, P_PAD, bf_uT, Wt2_bf_pad, nullptr, nullptr, bf_ht, 1.0f, 0.0f, 0, 0, 1, 1, 1, stream);
    k_unpad_dt_bf16_to_f32_v2<<<(n_ht_dim2 + 255) / 256, 256, 0, stream>>>((const __nv_bfloat162*)bf_ht, (float2*)en0_out, B2 * C_DIM);

    // 9. j=3: en3 = LN_bwd(((en0 * gelu'(pre_ht(z3))) @ Wt1^T)^T) - beta * gC_s
    k_ln_fwd_stats_w<<<(rows + 7) / 8, 256, 0, stream>>>(z3_out, s_h16, ln_y, ln_inv_std, norm_eps, rows);
    k_transpose_pad_fast<<<g_tr, b_tr, 0, stream>>>(s_h16, u_T_pad);
    lt_gemm(B2_g * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
    k_ht_bwd_pad_bf16_v2<<<(n_ht_pad2 + 255) / 256, 256, 0, stream>>>(
        (const float2*)en0_out, (const half2*)h_t_pad, (__nv_bfloat162*)bf_ht, B2 * C_DIM);
    lt_gemm(B2_g * C_DIM, P_PAD, DT_PAD, bf_ht, Wt1_bf_pad, nullptr, nullptr, bf_tT, 1.0f, 0.0f, 0, 0, 1, 1, 1, stream);
    k_transpose_unpad_u16_fast<<<g_tr, b_tr, 0, stream>>>((const uint16_t*)bf_tT, (uint16_t*)bf_s);
    k_ln_bwd_w<<<(rows + 7) / 8, 256, 0, stream>>>(nullptr, bf_s, ln_y, ln_inv_std, gC_s, beta, Bn, en3_out, nullptr, rows);
}

// Complete free phase + full z_free + z1_free + mask + exact w-compacted nudged phase 2*Bn + ALL grads in ONE C++ call!
extern "C" void cep_full_forward_and_grads(
    int B, int T_free, int nudge_T, float norm_eps, float inv_temp, float aa_lam,
    float beta, float conv_tol, float var_pen, float var_target,
    float skip_tol, int check_every, int need_full_logs,
    // Prepared weights
    const half* Wt1_pad, const half* bt1_pad,
    const half* Wt2_pad, const half* bt2_pad,
    const half* Wt2_unsc_pad,
    const half* Wc1_s,   const half* bc1_s,
    const half* Wc2_s,   const half* bc2,
    const half* Wc2_unsc,
    const __nv_bfloat16* Wt1_bf_pad, const __nv_bfloat16* Wt2_bf_pad,
    const __nv_bfloat16* Wc1_bf,     const __nv_bfloat16* Wc2_bf,
    const float* pos_oh,             // (81, 27)
    // Readout psi
    const float* g_head, const float* b_head, const float* V, const float* c_bias,
    // Batch inputs
    const uint8_t* px, const uint8_t* py,
    const float* x_inj_f32, const half* x_inj_h16, const half* s0_bias_h16,
    // Free phase scratch: F_buf holds F_ref (2, B, 81, 512) FP16 followed by dF_i8 (B, 81, 13, 512) int8!
    void* F_buf, int8_t* G_i8, float* FG_scale, float* gram, float* a_board,
    float* r_accum, float* d_gn2, float* d_x2,
    half* x_act, half* u_act, half* f_act, half* f_tmp, half* x_inj_act,
    half* u_T_pad, half* h_t_pad, half* t_T_pad, half* t_norm, half* h_c_pad, half* s_h16,
    int* active_idx, int* active_tmp, int* conv_flag, int* keep_src_pos,
    int* done_dst_board, int* done_src_pos, int* d_counts,
    float* s_final,
    // z_free (B) & z1_free (B)
    float* zf0, float* zf1, float* zf2, float* zf3,
    float* z10, float* z11, float* z12, float* z13,
    // Nudged 2B scratch (BF16 Fh/Gh!)
    float* x_inj2, uint8_t* y2,
    float* z2b0, float* z2b1, float* z2b2, float* z2b3,
    float* ea0, float* ea1, float* ea2, float* ea3,
    float* eb0, float* eb1, float* eb2, float* eb3,
    __nv_bfloat16* Fh_s0, __nv_bfloat16* Fh_s1, __nv_bfloat16* Fh_e0, __nv_bfloat16* Fh_e1,
    __nv_bfloat16* Gh_s0, __nv_bfloat16* Gh_s1, __nv_bfloat16* Gh_e0, __nv_bfloat16* Gh_e1,
    float* xb_s, float* xb_es, float* sc2, float* w_mask, float* Bw_buf, float* c2b,
    double* ng00, double* ng01, double* ng11,
    float* ln_y, float* ln_inv, float* gC_s,
    float* ew3_p_sum, // (81, 512)
    // Output gradients (zeroed inside)
    float* g_Ws, float* g_bs, float* g_Wt1, float* g_bt1, float* g_Wt2, float* g_bt2,
    float* g_Wc1, float* g_bc1, float* g_Wc2, float* g_bc2,
    float* g_g_head, float* g_b_head, float* g_V, float* g_c,
    // Output scalars: [0]=efree_ht_sq, [1]=loss
    float* d_logs,
    // Debug only (nullptr in training): s_override (B, 81, 512) replaces the free phase's
    // final iterate, w_override (B,) replaces the convergence gate
    const float* s_override, const float* w_override,
    cudaStream_t stream
) {
    int rowsB = B * P_DIM;
    float skip_tol2 = skip_tol * skip_tol;
    int Ba = B;

    half* F_ref = reinterpret_cast<half*>(F_buf);
    int8_t* dF_i8 = reinterpret_cast<int8_t*>(F_ref + (size_t)2 * B * D_STATE);

    // =================== 1. FREE PHASE ANDERSON (m=13, T=150, 2-Epoch Anchor Delta-INT8 F + Block-Reduced INT8 G) ===================
    cudaMemsetAsync(d_gn2, 0, B * sizeof(float), stream);
    cudaMemsetAsync(d_x2,  0, B * sizeof(float), stream);
    cudaMemsetAsync(r_accum, 0, B * M_FREE * sizeof(float), stream);

    if (s_override) {
        cudaMemcpyAsync(s_final, s_override, (size_t)B * D_STATE * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        Ba = 0;
    } else
    k_init_iter0_w<<<(rowsB + 7) / 8, 256, 0, stream>>>(
        x_inj_h16, s0_bias_h16, F_ref, dF_i8, G_i8, FG_scale, f_act, x_inj_act, active_idx, B);

    auto do_compact = [&](half* buf_to_save, half* opt_src, half* opt_dst) -> bool {
        k_compact_meta<<<1, 1, 0, stream>>>(
            active_idx, conv_flag, active_tmp, keep_src_pos, done_dst_board, done_src_pos, d_counts, Ba);
        cudaMemcpyAsync(g_h_count, d_counts, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        int new_Ba = g_h_count[0];
        int n_done = g_h_count[1];
        if (n_done > 0) {
            k_scatter_done<<<n_done, 512, 0, stream>>>(buf_to_save, s_final, done_dst_board, done_src_pos);
            if (new_Ba > 0) {
                k_compact_boards_half<<<new_Ba, 512, 0, stream>>>(
                    x_inj_h16, x_inj_act, opt_src, opt_dst, active_tmp, keep_src_pos);
            }
            int* tmp = active_idx; active_idx = active_tmp; active_tmp = tmp;
            Ba = new_Ba;
            return true;
        }
        return false;
    };

    half* cur_f = f_act;
    half* nxt_f = f_tmp;
    for (int k = 1; k < M_FREE && Ba > 0; ++k) {
        int rows = Ba * P_DIM;
        k_ln_h16_w<<<(rows + 7) / 8, 256, 0, stream>>>(cur_f, u_act, norm_eps, rows);
        run_one_sweep_fp16_from_u(Ba, B, Wt1_pad, bt1_pad, Wt2_pad, bt2_pad, Wc1_s, bc1_s, Wc2_s, bc2,
                                  u_act, u_T_pad, h_t_pad, t_T_pad, t_norm, h_c_pad, x_inj_act, nxt_f, norm_eps, stream);
        k_warm_store_w<<<(rows + 7) / 8, 256, 0, stream>>>(
            nxt_f, cur_f, F_ref, dF_i8, G_i8, FG_scale, active_idx, d_gn2, d_x2, k, Ba);
        k_finalize_gram_conv_cholesky<<<(Ba + 3) / 4, 128, 0, stream>>>(
            gram, r_accum, d_gn2, d_x2, a_board, active_idx, conv_flag, k, skip_tol2, Ba, (double)aa_lam, 0, 0);

        if (skip_tol > 0.0f && k >= 2 && (k % check_every == 0 || k == M_FREE - 1)) {
            bool shrunk = do_compact(nxt_f, nxt_f, cur_f);
            if (Ba == 0) break;
            if (!shrunk) { half* sw = cur_f; cur_f = nxt_f; nxt_f = sw; }
        } else {
            half* sw = cur_f; cur_f = nxt_f; nxt_f = sw;
        }
    }

    if (Ba > 0) {
        k_init_gram_fast<<<Ba, 256, 0, stream>>>(G_i8, FG_scale, gram, active_idx);
        k_finalize_gram_conv_cholesky<<<(Ba + 3) / 4, 128, 0, stream>>>(
            gram, r_accum, d_gn2, d_x2, a_board, active_idx, nullptr, 0, skip_tol2, Ba, (double)aa_lam, 0, 1);

        for (int k = M_FREE; k < T_free; ++k) {
            int rows = Ba * P_DIM;
            int last_k = k - 1;
            int new_par = (last_k / M_FREE) & 1;
            int n_new = (last_k % M_FREE) + 1;
            k_anderson_mix_ln_delta_w<<<(rows + 7) / 8, 256, 0, stream>>>(
                F_ref, dF_i8, FG_scale, a_board, active_idx, x_act, u_act, norm_eps, B, Ba, new_par, n_new);
            run_one_sweep_fp16_from_u(Ba, B, Wt1_pad, bt1_pad, Wt2_pad, bt2_pad, Wc1_s, bc1_s, Wc2_s, bc2,
                                      u_act, u_T_pad, h_t_pad, t_T_pad, t_norm, h_c_pad, x_inj_act, f_act, norm_eps, stream);
            int slot = k % M_FREE;
            int cur_par = (k / M_FREE) & 1;
            k_g_update_gram_dot_w<<<dim3(Ba, 3), 256, 0, stream>>>(
                f_act, x_act, F_ref + (size_t)cur_par * B * D_STATE, dF_i8, G_i8, FG_scale, active_idx, r_accum, d_gn2, d_x2, slot, Ba);
            int do_chol = (k < T_free - 1) ? 1 : 0;
            k_finalize_gram_conv_cholesky<<<(Ba + 3) / 4, 128, 0, stream>>>(
                gram, r_accum, d_gn2, d_x2, a_board, active_idx, conv_flag, slot, skip_tol2, Ba, (double)aa_lam, 1, do_chol);

            if (skip_tol > 0.0f && ((k + 1 - M_FREE) % check_every == 0) && k < T_free - 1) {
                do_compact(x_act, nullptr, nullptr);
                if (Ba == 0) break;
            }
        }
        if (Ba > 0) {
            k_scatter_final<<<Ba, 512, 0, stream>>>(x_act, s_final, active_idx);
        }
    }

    // =================== 2. z_free, z1_free, MASK & EXACT w-COMPACTION ===================
    run_block_sweep_full_cpp(B, norm_eps, inv_temp, Wt1_pad, bt1_pad, Wt2_unsc_pad, bt2_pad,
                             Wc1_s, bc1_s, Wc2_unsc, bc2, s_final, x_inj_f32,
                             zf0, zf1, zf2, zf3, s_h16, u_T_pad, h_t_pad, t_T_pad, t_norm, h_c_pad, stream);
    run_block_sweep_full_cpp(B, norm_eps, inv_temp, Wt1_pad, bt1_pad, Wt2_unsc_pad, bt2_pad,
                             Wc1_s, bc1_s, Wc2_unsc, bc2, zf3, x_inj_f32,
                             z10, z11, z12, z13, s_h16, u_T_pad, h_t_pad, t_T_pad, t_norm, h_c_pad, stream);

    k_cost_grad_s_smem<<<(rowsB + 7) / 8, 256, 0, stream>>>(zf3, py, g_head, b_head, V, c_bias, gC_s, rowsB);

    cudaMemsetAsync(d_gn2, 0, B * sizeof(float), stream);
    cudaMemsetAsync(d_x2,  0, B * sizeof(float), stream);
    cudaMemsetAsync(r_accum, 0, B * sizeof(float), stream);
    cudaMemsetAsync(d_logs, 0, 2 * sizeof(float), stream);

    dim3 gm_grid(B, 16);
    k_mask_and_v0_accum<<<gm_grid, 256, 0, stream>>>(
        zf0, z10, zf1, z11, zf2, z12, zf3, z13, gC_s,
        d_gn2, d_x2, r_accum, need_full_logs ? d_logs : nullptr, B);

    // Reuse active_idx for compact w_idx[0..Bn-1], d_counts[0] for Bn!
    int* w_idx = active_idx;
    k_finalize_mask_and_sc<<<1, 1, 0, stream>>>(
        d_gn2, d_x2, r_accum, w_mask, w_idx, d_counts, sc2, c2b, Bw_buf, conv_tol, beta, B, w_override);
    cudaMemcpyAsync(g_h_count, d_counts, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    int Bn = g_h_count[0];

    // Zero bias & stem accumulators
    cudaMemsetAsync(g_Ws, 0, 10 * C_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_bs, 0, C_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_bt1, 0, DT_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_bt2, 0, P_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_bc1, 0, DC_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_bc2, 0, C_DIM * sizeof(float), stream);
    cudaMemsetAsync(ew3_p_sum, 0, P_DIM * C_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_g_head, 0, C_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_b_head, 0, C_DIM * sizeof(float), stream);
    cudaMemsetAsync(g_V, 0, C_DIM * 9 * sizeof(float), stream);
    cudaMemsetAsync(g_c, 0, 9 * sizeof(float), stream);

    __nv_bfloat16* bf_s   = reinterpret_cast<__nv_bfloat16*>(s_h16);
    __nv_bfloat16* bf_hc  = reinterpret_cast<__nv_bfloat16*>(h_c_pad);
    __nv_bfloat16* bf_ht  = reinterpret_cast<__nv_bfloat16*>(h_t_pad);
    __nv_bfloat16* bf_uT  = reinterpret_cast<__nv_bfloat16*>(u_T_pad);
    __nv_bfloat16* bf_tn  = reinterpret_cast<__nv_bfloat16*>(t_norm);
    dim3 b_tr(32, 8);

    if (Bn > 0) {
        // =================== 3. EXACT w-COMPACTED NUDGED PHASE 2*Bn (m=2, T=5, BF16 Fh/Gh) ===================
        int B2 = 2 * Bn;
        int rowsBn = Bn * P_DIM;
        int rows2Bn = B2 * P_DIM;

        k_cost_grad_s_smem_idx<<<(rowsBn + 7) / 8, 256, 0, stream>>>(
            z13, py, w_idx, g_head, b_head, V, c_bias, gC_s, y2, Bn);

        k_nudge_init_k0<<<(rows2Bn + 7) / 8, 256, 0, stream>>>(
            x_inj_f32, zf3, z13, gC_s, w_idx, sc2, beta,
            x_inj2, xb_s, ea3, Fh_s0, Fh_e0, Gh_s0, Gh_e0, Bn);
        cudaMemsetAsync(ea0, 0, (size_t)B2 * C_DIM * DT_DIM * sizeof(float), stream);
        cudaMemsetAsync(ea1, 0, (size_t)B2 * D_STATE * sizeof(float), stream);
        cudaMemsetAsync(ea2, 0, (size_t)B2 * P_DIM * DC_DIM * sizeof(float), stream);

        float* ei0 = ea0; float* ei1 = ea1; float* ei2 = ea2; float* ei3 = ea3;
        float* eo0 = eb0; float* eo1 = eb1; float* eo2 = eb2; float* eo3 = eb3;

        // k = 1 (warm)
        run_gs_coupled_step(
            Bn, B, norm_eps, inv_temp, beta, Wt1_pad, bt1_pad, Wt2_unsc_pad, bt2_pad,
            Wc1_s, bc1_s, Wc2_unsc, bc2, Wt1_bf_pad, Wt2_bf_pad, Wc1_bf, Wc2_bf,
            g_head, b_head, V, c_bias, x_inj2, y2,
            xb_s, ei0, ei1, ei2, ei3,
            z2b0, z2b1, z2b2, z2b3, eo0, eo1, eo2, eo3,
            u_T_pad, h_t_pad, t_T_pad, t_norm, h_c_pad, s_h16, ln_y, ln_inv, gC_s, stream);
        { float* t; t=ei0;ei0=eo0;eo0=t; t=ei1;ei1=eo1;eo1=t; t=ei2;ei2=eo2;eo2=t; t=ei3;ei3=eo3;eo3=t; }

        cudaMemsetAsync(ng00, 0, B2 * sizeof(double), stream);
        cudaMemsetAsync(ng01, 0, B2 * sizeof(double), stream);
        cudaMemsetAsync(ng11, 0, B2 * sizeof(double), stream);
        k_nudge_aa_update<<<(rows2Bn + 7) / 8, 256, 0, stream>>>(
            z2b3, ei3, nullptr, nullptr, sc2,
            Fh_s0, Fh_s1, Fh_e0, Fh_e1, Gh_s0, Gh_s1, Gh_e0, Gh_e1,
            ng00, ng01, ng11, 0, B2);

        int n_end = (nudge_T > 3) ? nudge_T : 3;
        for (int k = 2; k < n_end; ++k) {
            k_nudge_aa_mix<<<(rows2Bn + 7) / 8, 256, 0, stream>>>(
                ng00, ng01, ng11, sc2, Fh_s0, Fh_s1, Fh_e0, Fh_e1, xb_s, xb_es, ei3, (double)aa_lam, B2);
            run_gs_coupled_step(
                Bn, B, norm_eps, inv_temp, beta, Wt1_pad, bt1_pad, Wt2_unsc_pad, bt2_pad,
                Wc1_s, bc1_s, Wc2_unsc, bc2, Wt1_bf_pad, Wt2_bf_pad, Wc1_bf, Wc2_bf,
                g_head, b_head, V, c_bias, x_inj2, y2,
                xb_s, ei0, ei1, ei2, ei3,
                z2b0, z2b1, z2b2, z2b3, eo0, eo1, eo2, eo3,
                u_T_pad, h_t_pad, t_T_pad, t_norm, h_c_pad, s_h16, ln_y, ln_inv, gC_s, stream);
            { float* t; t=ei0;ei0=eo0;eo0=t; t=ei1;ei1=eo1;eo1=t; t=ei2;ei2=eo2;eo2=t; t=ei3;ei3=eo3;eo3=t; }

            if (k < n_end - 1) {
                int slot = k % 2;
                cudaMemsetAsync(ng01, 0, B2 * sizeof(double), stream);
                if (slot == 0) cudaMemsetAsync(ng00, 0, B2 * sizeof(double), stream);
                else           cudaMemsetAsync(ng11, 0, B2 * sizeof(double), stream);
                k_nudge_aa_update<<<(rows2Bn + 7) / 8, 256, 0, stream>>>(
                    z2b3, ei3, xb_s, xb_es, sc2,
                    Fh_s0, Fh_s1, Fh_e0, Fh_e1, Gh_s0, Gh_s1, Gh_e0, Gh_e1,
                    ng00, ng01, ng11, (slot == 0) ? 1 : 2, B2);
            }
        }

        // =================== 4a-4d. EXACT w-COMPACTED COUPLED THETA GRAD (2*Bn boards) ===================
        // 4a. Wc2, bc2, Ws, bs
        k_grad_ew3_stem<<<P_DIM, C_DIM, 0, stream>>>(
            ei3, c2b, px, w_idx, bf_s, g_bc2, g_bs, g_Ws, ew3_p_sum, Bn);
        lt_gemm(27, C_DIM, P_DIM, pos_oh, ew3_p_sum, nullptr, nullptr, g_Ws + 10 * C_DIM, 1.0f, 0.0f, 0, 1, 0, 2, 2, stream);
        int n_hc2b_4 = (rows2Bn * DC_DIM) / 4;
        k_f32_to_bf16_v4<<<(n_hc2b_4 + 255) / 256, 256, 0, stream>>>((const float4*)z2b2, (uint2*)bf_hc, n_hc2b_4);
        lt_gemm(DC_DIM, C_DIM, rows2Bn, bf_hc, bf_s, nullptr, nullptr, g_Wc2, 1.0f, 0.0f, 0, 1, 0, 1, 2, stream);

        // 4b. Wc1, bc1
        int B2_g = ((B2 + 31) & ~31);
        if (B2_g > 2 * B) B2_g = 2 * B;
        k_ln_fwd_stats_w<<<(rows2Bn + 7) / 8, 256, 0, stream>>>(z2b1, t_norm, ln_y, nullptr, norm_eps, rows2Bn);
        lt_gemm(B2_g * P_DIM, DC_DIM, C_DIM, t_norm, Wc1_s, nullptr, bc1_s, h_c_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
        k_grad_dpre_hc<<<256, 256, 0, stream>>>(ei2, c2b, h_c_pad, bf_ht, g_bc1, B2);
        int n_s2b_4 = (B2 * D_STATE) / 4;
        k_f32_to_bf16_v4<<<(n_s2b_4 + 255) / 256, 256, 0, stream>>>((const float4*)ln_y, (uint2*)bf_tn, n_s2b_4);
        lt_gemm(C_DIM, DC_DIM, rows2Bn, bf_tn, bf_ht, nullptr, nullptr, g_Wc1, 1.0f, 0.0f, 0, 1, 0, 1, 2, stream);

        // 4c. Wt2, bt2
        dim3 g_tr2b(B2, 16);
        k_scale_transpose_f32_to_bf16_81<<<g_tr2b, b_tr, 0, stream>>>(ei1, c2b, bf_uT);
        k_sum_p_f32<<<P_DIM, C_DIM, 0, stream>>>(ei1, c2b, g_bt2, B2);
        int n_ht2b_4 = (B2 * C_DIM * DT_DIM) / 4;
        k_f32_to_bf16_v4<<<(n_ht2b_4 + 255) / 256, 256, 0, stream>>>((const float4*)z2b0, (uint2*)bf_ht, n_ht2b_4);
        lt_gemm(DT_DIM, P_DIM, B2 * C_DIM, bf_ht, bf_uT, nullptr, nullptr, g_Wt2, 1.0f, 0.0f, 0, 1, 0, 1, 2, stream);

        // 4d. Wt1, bt1
        k_ln_fwd_stats_w<<<(rows2Bn + 7) / 8, 256, 0, stream>>>(z2b3, s_h16, ln_y, nullptr, norm_eps, rows2Bn);
        k_transpose_pad_fast<<<g_tr2b, b_tr, 0, stream>>>(s_h16, u_T_pad);
        lt_gemm(B2_g * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
        k_grad_dpre_ht<<<512, 96, 0, stream>>>(ei0, c2b, h_t_pad, bf_hc, g_bt1, B2 * C_DIM);
        k_scale_transpose_f32_to_bf16_81<<<g_tr2b, b_tr, 0, stream>>>(ln_y, nullptr, bf_uT);
        lt_gemm(P_DIM, DT_DIM, B2 * C_DIM, bf_uT, bf_hc, nullptr, nullptr, g_Wt1, 1.0f, 0.0f, 0, 1, 0, 1, 2, stream);
    } else {
        cudaMemsetAsync(g_Ws + 10 * C_DIM, 0, 27 * C_DIM * sizeof(float), stream);
        cudaMemsetAsync(g_Wt1, 0, P_DIM * DT_DIM * sizeof(float), stream);
        cudaMemsetAsync(g_Wt2, 0, DT_DIM * P_DIM * sizeof(float), stream);
        cudaMemsetAsync(g_Wc1, 0, C_DIM * DC_DIM * sizeof(float), stream);
        cudaMemsetAsync(g_Wc2, 0, DC_DIM * C_DIM * sizeof(float), stream);
    }

    // 4e. Exact variance penalty gradient (NEVER weakened! All B boards!)
    float coeff_v = -2.0f * var_pen / (float)(B * P_DIM * C_DIM);
    k_var_penalty_derivs_w<<<128, 256, 0, stream>>>(
        zf1, zf3, ln_y, bf_s, g_bc2, var_target, coeff_v, rowsB);
    dim3 g_trB(B, 16);
    k_scale_transpose_f32_to_bf16_81<<<g_trB, b_tr, 0, stream>>>(ln_y, nullptr, bf_uT);
    k_sum_p_f32<<<P_DIM, C_DIM, 0, stream>>>(ln_y, nullptr, g_bt2, B);
    int n_htB_4 = (B * C_DIM * DT_DIM) / 4;
    k_f32_to_bf16_v4<<<(n_htB_4 + 255) / 256, 256, 0, stream>>>((const float4*)zf0, (uint2*)bf_ht, n_htB_4);
    lt_gemm(DT_DIM, P_DIM, B * C_DIM, bf_ht, bf_uT, g_Wt2, nullptr, g_Wt2, 1.0f, 1.0f, 0, 1, 0, 1, 2, stream);
    int n_hcB_4 = (rowsB * DC_DIM) / 4;
    k_f32_to_bf16_v4<<<(n_hcB_4 + 255) / 256, 256, 0, stream>>>((const float4*)zf2, (uint2*)bf_hc, n_hcB_4);
    lt_gemm(DC_DIM, C_DIM, rowsB, bf_hc, bf_s, g_Wc2, nullptr, g_Wc2, 1.0f, 1.0f, 0, 1, 0, 1, 2, stream);

    // 4f. Exact readout CE gradient wrt psi (All B boards!)
    k_ce_grad_psi_fast<<<128, 256, 0, stream>>>(
        zf3, py, g_head, b_head, V, c_bias,
        ln_y, gC_s, g_g_head, g_b_head, g_c, need_full_logs ? (d_logs + 1) : nullptr, rowsB);
    lt_gemm(C_DIM, 9, rowsB, ln_y, gC_s, nullptr, nullptr, g_V, 1.0f, 0.0f, 0, 1, 0, 2, 2, stream);
}

extern "C" void cep_adam_blend_proj(
    float** p_arr, float** g_arr, float** m_arr, float** v_arr, float** out_arr,
    const float* lr_scales, const int* n_arr,
    const float** proj_v0_arr,
    float* d_gnorm_sq,
    float clip, float wd, float b1, float b2, float eps,
    float lr, float inv_bc1, float inv_bc2, float cap_eff, int inplace,
    cudaStream_t stream
) {
    ParamList14 pl;
    for (int i = 0; i < 14; ++i) {
        pl.p[i] = p_arr[i]; pl.g[i] = g_arr[i]; pl.m[i] = m_arr[i]; pl.v[i] = v_arr[i];
        pl.out_p[i] = out_arr[i]; pl.lr_scale[i] = lr_scales[i]; pl.n[i] = n_arr[i];
    }
    cudaMemsetAsync(d_gnorm_sq, 0, sizeof(float), stream);
    k_grad_norm_sq14<<<256, 256, 0, stream>>>(pl, d_gnorm_sq);
    k_adam_blend14<<<256, 256, 0, stream>>>(pl, d_gnorm_sq, clip, wd, b1, b2, eps, lr, inv_bc1, inv_bc2, inplace);

    // Mix mats indices in ParamList14: 2=Wt1(81,162), 4=Wt2(162,81), 6=Wc1(512,1024), 8=Wc2(1024,512)
    MixMats4 mm;
    int idx4[4] = {2, 4, 6, 8};
    int M4[4] = {P_DIM, DT_DIM, C_DIM, DC_DIM};
    int N4[4] = {DT_DIM, P_DIM, DC_DIM, C_DIM};
    for (int j = 0; j < 4; ++j) {
        mm.W[j] = inplace ? pl.p[idx4[j]] : pl.out_p[idx4[j]];
        mm.v0[j] = proj_v0_arr[j];
        mm.M[j] = M4[j]; mm.N[j] = N4[j];
    }
    run_project_spectral_fast(mm, cap_eff, 8, stream);
}

extern "C" void cep_project_spectral_only(
    float* Wt1, float* Wt2, float* Wc1, float* Wc2,
    const float* v0_t1, const float* v0_t2, const float* v0_c1, const float* v0_c2,
    float cap_eff, cudaStream_t stream
) {
    MixMats4 mm;
    mm.W[0] = Wt1; mm.W[1] = Wt2; mm.W[2] = Wc1; mm.W[3] = Wc2;
    mm.v0[0] = v0_t1; mm.v0[1] = v0_t2; mm.v0[2] = v0_c1; mm.v0[3] = v0_c2;
    mm.M[0] = P_DIM; mm.N[0] = DT_DIM;
    mm.M[1] = DT_DIM; mm.N[1] = P_DIM;
    mm.M[2] = C_DIM; mm.N[2] = DC_DIM;
    mm.M[3] = DC_DIM; mm.N[3] = C_DIM;
    run_project_spectral_fast(mm, cap_eff, 8, stream);
}

extern "C" void cep_rho_probe(
    int B, int rho_T, int rho_iters, float norm_eps, float inv_temp,
    const half* Wt1_pad, const half* bt1_pad,
    const half* Wt2_pad, const half* bt2_pad,
    const half* Wc1_s,   const half* bc1_s,
    const half* Wc2_s,   const half* bc2,
    const half* Wt1_unsc_pad, const half* Wt2_unsc_pad,
    const half* Wc1_unsc,     const half* Wc2_unsc,
    const half* x_inj,
    float* v_buf,
    half* s_a, half* s_b, half* u_act,
    half* u_T_pad, half* h_t_pad, half* t_T_pad, half* t_norm, half* h_c_s,
    half* ht_deriv_pad, half* hc_deriv,
    float* s_ln, float* s_inv_std, float* t_ln, float* t_inv_std,
    float* s_f32_tmp, float* t_f32_tmp,
    float* d_jsq, float* d_vsq, float* lam_out,
    cudaStream_t stream
) {
    int rows = B * P_DIM;
    half* cur = s_a;
    half* nxt = s_b;
    for (int k = 1; k < rho_T; ++k) {
        k_ln_h16_w<<<(rows + 7) / 8, 256, 0, stream>>>(cur, u_act, norm_eps, rows);
        k_transpose_pad_fast<<<dim3(B, 16), dim3(32, 8), 0, stream>>>(u_act, u_T_pad);
        run_one_sweep_fp16_from_uT(B, Wt1_pad, bt1_pad, Wt2_pad, bt2_pad, Wc1_s, bc1_s, Wc2_s, bc2,
                                   u_T_pad, h_t_pad, t_T_pad, t_norm, h_c_s, x_inj, nxt, norm_eps, stream);
        half* sw = cur; cur = nxt; nxt = sw;
    }

    int n_tot4 = (B * D_STATE) / 4;
    k_h16_to_f32_v4<<<(n_tot4 + 255) / 256, 256, 0, stream>>>((const uint2*)cur, (float4*)s_f32_tmp, n_tot4);
    k_ln_fwd_stats_w<<<(rows + 7) / 8, 256, 0, stream>>>(s_f32_tmp, u_act, s_ln, s_inv_std, norm_eps, rows);
    dim3 g_tr(B, 16), b_tr(32, 8);
    k_transpose_pad_fast<<<g_tr, b_tr, 0, stream>>>(u_act, u_T_pad);

    lt_gemm(B * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
    int n_ht = B * C_DIM * DT_PAD;
    k_gelu_grad_to_h16<<<(n_ht + 255) / 256, 256, 0, stream>>>(h_t_pad, ht_deriv_pad, n_ht);
    lt_gemm(B * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_pad, nullptr, bt1_pad, h_t_pad, 1.0f, 0.0f, 2, 0, 0, 0, 0, stream);
    lt_gemm(B * C_DIM, P_PAD, DT_PAD, h_t_pad, Wt2_pad, nullptr, bt2_pad, t_T_pad, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
    k_transpose_unpad_add_h16_f32_fast<<<g_tr, b_tr, 0, stream>>>(t_T_pad, nullptr, t_f32_tmp);
    k_ln_fwd_stats_w<<<(rows + 7) / 8, 256, 0, stream>>>(t_f32_tmp, t_norm, t_ln, t_inv_std, norm_eps, rows);

    lt_gemm(rows, DC_DIM, C_DIM, t_norm, Wc1_s, nullptr, bc1_s, h_c_s, 1.0f, 0.0f, 1, 0, 0, 0, 0, stream);
    int n_hc = rows * DC_DIM;
    k_gelu_grad_to_h16<<<(n_hc + 255) / 256, 256, 0, stream>>>(h_c_s, hc_deriv, n_hc);

    const float j_scale = 64.0f, inv_j_scale = 1.0f / 64.0f;
    for (int it = 0; it < rho_iters; ++it) {
        k_ln_bwd_h16_w<<<(rows + 7) / 8, 256, 0, stream>>>(v_buf, nullptr, s_ln, s_inv_std, u_act, j_scale, rows);
        k_transpose_pad_fast<<<g_tr, b_tr, 0, stream>>>(u_act, u_T_pad);
        lt_gemm(B * C_DIM, DT_PAD, P_PAD, u_T_pad, Wt1_unsc_pad, nullptr, nullptr, h_t_pad, 1.0f, 0.0f, 0, 0, 0, 0, 0, stream);
        k_mul_inplace_h2<<<(n_ht / 2 + 255) / 256, 256, 0, stream>>>((half2*)h_t_pad, (const half2*)ht_deriv_pad, n_ht / 2);
        lt_gemm(B * C_DIM, P_PAD, DT_PAD, h_t_pad, Wt2_unsc_pad, nullptr, nullptr, t_T_pad, 1.0f, 0.0f, 0, 0, 0, 0, 0, stream);
        k_transpose_unpad_fast<<<g_tr, b_tr, 0, stream>>>(t_T_pad, t_norm);
        k_ln_bwd_h16_w<<<(rows + 7) / 8, 256, 0, stream>>>(nullptr, t_norm, t_ln, t_inv_std, t_norm, 1.0f, rows);
        lt_gemm(rows, DC_DIM, C_DIM, t_norm, Wc1_unsc, nullptr, nullptr, h_c_s, 1.0f, 0.0f, 0, 0, 0, 0, 0, stream);
        k_mul_inplace_h2<<<(n_hc / 2 + 255) / 256, 256, 0, stream>>>((half2*)h_c_s, (const half2*)hc_deriv, n_hc / 2);
        lt_gemm(rows, C_DIM, DC_DIM, h_c_s, Wc2_unsc, nullptr, nullptr, cur, 1.0f, 0.0f, 0, 0, 0, 0, 0, stream);
        cudaMemsetAsync(d_jsq, 0, B * sizeof(float), stream);
        cudaMemsetAsync(d_vsq, 0, B * sizeof(float), stream);
        k_rho_norm_accum_h16_w<<<(rows + 7) / 8, 256, 0, stream>>>(cur, v_buf, d_jsq, d_vsq, B);
        k_rho_norm_apply_h16_w<<<(rows + 7) / 8, 256, 0, stream>>>(cur, v_buf, d_jsq, d_vsq, lam_out, inv_j_scale, B);
    }
}
