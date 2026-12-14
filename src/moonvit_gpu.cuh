#pragma once
// Native CUDA MoonViT-SO-400M + mlp1 Multimodal Projector (FP16 Turing Tensor Cores)
// Zero-O(N^2) Q/K-Tiled cuBLAS Tensor Core Online-Softmax FlashAttention:
//   - Constant ~16 MB attention scratch for ANY resolution (handles 25,600+ patches on 8 GB RTX 2070!)
//   - 100% 8-aligned Turing HMMA Tensor Cores (CUBLAS_COMPUTE_32F accumulation)
//   - Exact PyTorch bicubic (a = -0.75) 64x64 positional embedding interpolation
//   - Exact MoonViT 2D RoPE (x_cis at even pairs, y_cis at odd pairs, dim=72, theta=10000)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <vector>
#include <stdexcept>

#ifndef CUDA_CHECK
#define CUDA_CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)
#endif

#ifndef CUBLAS_CHECK
#define CUBLAS_CHECK(x) do { \
    cublasStatus_t s = (x); \
    if (s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status %d\n", __FILE__, __LINE__, (int)s); \
        exit(1); \
    } \
} while (0)
#endif

namespace moonvit {

constexpr int PATCH_SIZE = 14;
constexpr int PATCH_DIM  = 3 * 14 * 14; // 588 (pad to 592 for 8-aligned HMMA!)
constexpr int PATCH_DIM_PAD = 592;
constexpr int HIDDEN     = 1152;        // 16 * 72 (8-aligned!)
constexpr int HEADS      = 16;
constexpr int HEAD_DIM   = 72;          // 8-aligned!
constexpr int MLP_DIM    = 4304;        // 8-aligned!
constexpr int NUM_LAYERS = 27;
constexpr int POS_H      = 64;
constexpr int POS_W      = 64;
constexpr int MERGED_DIM = 4608;        // 4 * 1152
constexpr int LLM_HIDDEN = 2048;

// =========================================================================
// CUDA Kernels for MoonViT
// =========================================================================

// Add bias [D] to [N, D] FP16 in-place
__global__ void add_bias_fp16_kernel(__half* __restrict__ x,
                                     const __half* __restrict__ bias,
                                     int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * D;
    if (idx < total) {
        int d = idx % D;
        x[idx] = __float2half(__half2float(x[idx]) + __half2float(bias[d]));
    }
}

// PyTorch F.interpolate(..., mode='bicubic', align_corners=False) uses Keys cubic with a = -0.75
__device__ __forceinline__ float pytorch_cubic_w(float x) {
    x = fabsf(x);
    constexpr float a = -0.75f;
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f)  return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

// Interpolate [POS_H, POS_W, HIDDEN] -> [gh, gw, HIDDEN] and add to x [gh*gw, HIDDEN]
__global__ void add_bicubic_pos_emb_kernel(__half* __restrict__ x,
                                           const __half* __restrict__ pos_emb,
                                           int gh, int gw) {
    int p = blockIdx.x; // 0 .. gh*gw - 1
    int gy = p / gw;
    int gx = p % gw;

    // Exact match to PyTorch area/bicubic index mapping
    float fy = (gy + 0.5f) * (float(POS_H) / float(gh)) - 0.5f;
    float fx = (gx + 0.5f) * (float(POS_W) / float(gw)) - 0.5f;
    int iy = (int)floorf(fy);
    int ix = (int)floorf(fx);
    float ty = fy - iy;
    float tx = fx - ix;

    float wy[4], wx[4];
    float sum_y = 0.0f, sum_x = 0.0f;
    int ys[4], xs[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int oy = iy - 1 + i;
        int ox = ix - 1 + i;
        ys[i] = min(max(oy, 0), POS_H - 1);
        xs[i] = min(max(ox, 0), POS_W - 1);
        wy[i] = pytorch_cubic_w(ty - float(i - 1));
        wx[i] = pytorch_cubic_w(tx - float(i - 1));
        sum_y += wy[i];
        sum_x += wx[i];
    }
    float inv_sy = 1.0f / sum_y;
    float inv_sx = 1.0f / sum_x;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { wy[i] *= inv_sy; wx[i] *= inv_sx; }

    for (int d = threadIdx.x; d < HIDDEN; d += blockDim.x) {
        float val = 0.0f;
        if (gh == POS_H && gw == POS_W) {
            val = __half2float(pos_emb[(gy * POS_W + gx) * HIDDEN + d]);
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float row_v = 0.0f;
                int base_r = ys[r] * POS_W;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    row_v += wx[c] * __half2float(pos_emb[(base_r + xs[c]) * HIDDEN + d]);
                }
                val += wy[r] * row_v;
            }
        }
        int out_idx = p * HIDDEN + d;
        x[out_idx] = __float2half(__half2float(x[out_idx]) + val);
    }
}

// LayerNorm: [N, D] FP16 -> FP16 using FP32 gamma, beta, eps=1e-5
__global__ void layernorm_fp16_kernel(const __half* __restrict__ x,
                                      __half* __restrict__ y,
                                      const float* __restrict__ gamma,
                                      const float* __restrict__ beta,
                                      int N, int D, float eps) {
    int row = blockIdx.x;
    if (row >= N) return;
    const __half* xr = x + size_t(row) * D;
    __half* yr = y + size_t(row) * D;

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __half2float(xr[i]);
        sum += v;
        sum2 += v * v;
    }

    __shared__ float s_sum[32], s_sum2[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum  += __shfl_down_sync(0xffffffff, sum, off);
        sum2 += __shfl_down_sync(0xffffffff, sum2, off);
    }
    if (lane == 0) { s_sum[warp] = sum; s_sum2[warp] = sum2; }
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        sum  = (lane < nwarps) ? s_sum[lane]  : 0.0f;
        sum2 = (lane < nwarps) ? s_sum2[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum  += __shfl_down_sync(0xffffffff, sum, off);
            sum2 += __shfl_down_sync(0xffffffff, sum2, off);
        }
        if (lane == 0) {
            float mean = sum / float(D);
            float var = fmaxf(sum2 / float(D) - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sum2[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sum2[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (__half2float(xr[i]) - mean) * inv_std * gamma[i] + beta[i];
        yr[i] = __float2half(v);
    }
}

// Split QKV [N, 3, H=16, D=72] + bias -> Q, K, V [H=16, N_pad, D=72] with exact MoonViT 2D RoPE on Q, K!
// Note: modeling_vit.py:358-360 puts x_cis at even pairs (2*i) and y_cis at odd pairs (2*i + 1)!
__global__ void split_qkv_rope2d_kernel(const __half* __restrict__ qkv_in,
                                        const __half* __restrict__ bias,
                                        __half* __restrict__ Q_out,
                                        __half* __restrict__ K_out,
                                        __half* __restrict__ V_out,
                                        int N, int N_pad, int gw) {
    int p = blockIdx.x;
    int h = blockIdx.y; // 0..15
    int pair = threadIdx.x; // 0..35 (HEAD_DIM / 2)
    if (p >= N_pad) return;

    int out_base = (h * N_pad + p) * HEAD_DIM + pair * 2;
    if (p >= N) {
        // Zero-pad tail rows for 8-aligned HMMA Tensor Core safety
        Q_out[out_base] = __float2half(0.0f); Q_out[out_base + 1] = __float2half(0.0f);
        K_out[out_base] = __float2half(0.0f); K_out[out_base + 1] = __float2half(0.0f);
        V_out[out_base] = __float2half(0.0f); V_out[out_base + 1] = __float2half(0.0f);
        return;
    }

    int gy = p / gw;
    int gx = p % gw;
    int freq_idx = pair >> 1; // 0..17
    float dim_val = float(freq_idx * 4);
    float freq = 1.0f / powf(10000.0f, dim_val / float(HEAD_DIM));
    float angle = ((pair & 1) == 0 ? float(gx) : float(gy)) * freq;
    float cs, sn;
    __sincosf(angle, &sn, &cs);

    // Input layout: [N, 3, H, D] -> offset for q/k/v
    int base_p = p * (3 * HIDDEN);
    int q_off = base_p + 0 * HIDDEN + h * HEAD_DIM + pair * 2;
    int k_off = base_p + 1 * HIDDEN + h * HEAD_DIM + pair * 2;
    int v_off = base_p + 2 * HIDDEN + h * HEAD_DIM + pair * 2;

    int bq_off = 0 * HIDDEN + h * HEAD_DIM + pair * 2;
    int bk_off = 1 * HIDDEN + h * HEAD_DIM + pair * 2;
    int bv_off = 2 * HIDDEN + h * HEAD_DIM + pair * 2;

    float q0 = __half2float(qkv_in[q_off])     + __half2float(bias[bq_off]);
    float q1 = __half2float(qkv_in[q_off + 1]) + __half2float(bias[bq_off + 1]);
    float k0 = __half2float(qkv_in[k_off])     + __half2float(bias[bk_off]);
    float k1 = __half2float(qkv_in[k_off + 1]) + __half2float(bias[bk_off + 1]);
    float v0 = __half2float(qkv_in[v_off])     + __half2float(bias[bv_off]);
    float v1 = __half2float(qkv_in[v_off + 1]) + __half2float(bias[bv_off + 1]);

    Q_out[out_base]     = __float2half(q0 * cs - q1 * sn);
    Q_out[out_base + 1] = __float2half(q0 * sn + q1 * cs);
    K_out[out_base]     = __float2half(k0 * cs - k1 * sn);
    K_out[out_base + 1] = __float2half(k0 * sn + k1 * cs);
    V_out[out_base]     = __float2half(v0);
    V_out[out_base + 1] = __float2half(v1);
}

// Online Softmax update for Q/K-Tiled cuBLAS Tensor Core FlashAttention!
// Scores S: [H, BQ, BK] FP32 (row-major within each head: S[h, qr, kc])
// Updates running max m[H, BQ], sum l[H, BQ], writes P_tile [H, BQ, BK] FP16,
// and rescales existing O_acc [H, BQ, D] FP32 by exp(m_old - m_new) (or zeros if first tile)!
__global__ void online_softmax_rescale_kernel(
    const float* __restrict__ S,   // [H, BQ, BK]
    __half* __restrict__ P,        // [H, BQ, BK]
    float* __restrict__ m_buf,     // [H, BQ]
    float* __restrict__ l_buf,     // [H, BQ]
    float* __restrict__ O_acc,     // [H, BQ, D]
    int BQ, int BK, int valid_q, int valid_k, float scale, bool first_tile)
{
    int qr = blockIdx.x;
    int h  = blockIdx.y;
    if (qr >= BQ) return;

    const float* s_row = S + (size_t(h) * BQ + qr) * BK;
    __half* p_row      = P + (size_t(h) * BQ + qr) * BK;

    // 1. Row max over valid_k
    float rmax = -1e30f;
    if (qr < valid_q) {
        for (int k = threadIdx.x; k < valid_k; k += blockDim.x) {
            rmax = fmaxf(rmax, s_row[k] * scale);
        }
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_down_sync(0xffffffff, rmax, off));
    if (lane == 0) smem[warp] = rmax;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        rmax = (lane < nw) ? smem[lane] : -1e30f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_down_sync(0xffffffff, rmax, off));
        if (lane == 0) smem[0] = rmax;
    }
    __syncthreads();
    float tile_max = smem[0];

    float m_old = first_tile ? -1e30f : m_buf[h * BQ + qr];
    float m_new = fmaxf(m_old, tile_max);
    float alpha = first_tile ? 0.0f : expf(m_old - m_new);

    // 2. Compute exp(s * scale - m_new) and tile sum
    float rsum = 0.0f;
    for (int k = threadIdx.x; k < BK; k += blockDim.x) {
        float pv = (qr < valid_q && k < valid_k) ? expf(s_row[k] * scale - m_new) : 0.0f;
        p_row[k] = __float2half(pv);
        rsum += pv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rsum += __shfl_down_sync(0xffffffff, rsum, off);
    if (lane == 0) smem[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        rsum = (lane < nw) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rsum += __shfl_down_sync(0xffffffff, rsum, off);
        if (lane == 0) smem[0] = rsum;
    }
    __syncthreads();
    float tile_sum = smem[0];

    if (threadIdx.x == 0) {
        float l_old = first_tile ? 0.0f : l_buf[h * BQ + qr];
        m_buf[h * BQ + qr] = m_new;
        l_buf[h * BQ + qr] = l_old * alpha + tile_sum;
    }

    // 3. Rescale O_acc [h, qr, 0..D-1] by alpha (or zero if first_tile)
    float* o_row = O_acc + (size_t(h) * BQ + qr) * HEAD_DIM;
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        o_row[d] = first_tile ? 0.0f : (o_row[d] * alpha);
    }
}

// Finalize attention tile: O_acc [H, BQ, D] / l[H, BQ] -> attn_out [N, H*D] FP16
__global__ void finalize_attn_tile_kernel(const float* __restrict__ O_acc,
                                          const float* __restrict__ l_buf,
                                          __half* __restrict__ out,
                                          int q_start, int valid_q, int BQ) {
    int qr = blockIdx.x;
    if (qr >= valid_q) return;
    int idx = threadIdx.x; // 0 .. HIDDEN-1 (use 256 threads looping)
    for (int c = idx; c < HIDDEN; c += blockDim.x) {
        int h = c / HEAD_DIM;
        int d = c % HEAD_DIM;
        float inv_l = 1.0f / fmaxf(l_buf[h * BQ + qr], 1e-12f);
        float val = O_acc[(size_t(h) * BQ + qr) * HEAD_DIM + d] * inv_l;
        out[size_t(q_start + qr) * HIDDEN + c] = __float2half(val);
    }
}

// Residual add + optional bias: y[i] = x[i] + a[i] + bias[i % D]
__global__ void add_residual_bias_fp16_kernel(__half* __restrict__ dst,
                                              const __half* __restrict__ src,
                                              const __half* __restrict__ bias,
                                              int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * D;
    if (idx < total) {
        int d = idx % D;
        float v = __half2float(dst[idx]) + __half2float(src[idx]) + __half2float(bias[d]);
        dst[idx] = __float2half(v);
    }
}

// Bias + GELU(approximate='tanh') in-place for MoonViT MLP fc0
__global__ void bias_gelu_tanh_fp16_kernel(__half* __restrict__ x,
                                           const __half* __restrict__ bias,
                                           int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * D;
    if (idx < total) {
        int d = idx % D;
        float v = __half2float(x[idx]) + __half2float(bias[d]);
        // Exact PyTorch GELU(approximate='tanh'): 0.5*v*(1 + tanh(sqrt(2/pi)*(v + 0.044715*v^3)))
        constexpr float C0 = 0.7978845608028654f; // sqrt(2/pi)
        float t = tanhf(C0 * (v + 0.044715f * v * v * v));
        x[idx] = __float2half(0.5f * v * (1.0f + t));
    }
}

// Bias + exact GELU (erf) in-place for mlp1
__global__ void bias_gelu_erf_fp16_kernel(__half* __restrict__ x,
                                          const __half* __restrict__ bias,
                                          int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * D;
    if (idx < total) {
        int d = idx % D;
        float v = __half2float(x[idx]) + __half2float(bias[d]);
        float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        x[idx] = __float2half(g);
    }
}

// 2x2 Patch Merger: [gh, gw, 1152] -> [(gh/2)*(gw/2), 4608]
// Matches: x.view(gh, gw, D).view(gh/2, 2, gw/2, 2, D).permute(0, 2, 1, 3, 4).reshape(-1, 4*D)
__global__ void patch_merge_2x2_kernel(const __half* __restrict__ in,
                                       __half* __restrict__ out,
                                       int gh, int gw) {
    (void)gh;
    int mw = gw / 2;
    int m = blockIdx.x; // 0 .. mh*mw - 1
    int my = m / mw;
    int mx = m % mw;
    __half* dst = out + size_t(m) * MERGED_DIM;

    for (int c = threadIdx.x; c < MERGED_DIM; c += blockDim.x) {
        int sub = c / HIDDEN; // 0..3 -> (dy = sub/2, dx = sub%2)
        int d   = c % HIDDEN;
        int dy = sub >> 1;
        int dx = sub & 1;
        int sy = my * 2 + dy;
        int sx = mx * 2 + dx;
        dst[c] = in[size_t(sy * gw + sx) * HIDDEN + d];
    }
}

// =========================================================================
// MoonViT + mlp1 Engine
// =========================================================================
struct MoonVitLayerWeights {
    float*  norm0_w = nullptr; // [1152]
    float*  norm0_b = nullptr; // [1152]
    __half* wqkv_w  = nullptr; // [3456, 1152]
    __half* wqkv_b  = nullptr; // [3456]
    __half* wo_w    = nullptr; // [1152, 1152]
    __half* wo_b    = nullptr; // [1152]
    float*  norm1_w = nullptr; // [1152]
    float*  norm1_b = nullptr; // [1152]
    __half* fc0_w   = nullptr; // [4304, 1152]
    __half* fc0_b   = nullptr; // [4304]
    __half* fc1_w   = nullptr; // [1152, 4304]
    __half* fc1_b   = nullptr; // [1152]
};

class MoonVitEngine {
public:
    cublasHandle_t cublas = nullptr;

    // Weights on GPU
    __half* patch_proj_w = nullptr; // [1152, 592] (padded 588 -> 592 for 8-aligned HMMA!)
    __half* patch_proj_b = nullptr; // [1152]
    __half* pos_emb_w    = nullptr; // [64*64, 1152]
    MoonVitLayerWeights layers[NUM_LAYERS];
    float*  final_ln_w   = nullptr; // [1152]
    float*  final_ln_b   = nullptr; // [1152]

    // mlp1 weights
    float*  mlp1_ln_w    = nullptr; // [4608]
    float*  mlp1_ln_b    = nullptr; // [4608]
    __half* mlp1_fc0_w   = nullptr; // [2048, 4608]
    __half* mlp1_fc0_b   = nullptr; // [2048]
    __half* mlp1_fc1_w   = nullptr; // [2048, 2048]
    __half* mlp1_fc1_b   = nullptr; // [2048]

    // Fixed-size FlashAttention tile buffers (constant ~16 MB for ANY N!)
    static constexpr int BQ = 256;
    static constexpr int BK = 1024;
    float*  d_S_tile = nullptr; // [H, BQ, BK] = 16 MB
    __half* d_P_tile = nullptr; // [H, BQ, BK] = 8 MB
    float*  d_O_tile = nullptr; // [H, BQ, D]  = 1.18 MB
    float*  d_m_tile = nullptr; // [H, BQ]
    float*  d_l_tile = nullptr; // [H, BQ]

    // Dynamic workspace resized on demand for max_patches
    int cap_patches = 0;
    __half* d_patches  = nullptr; // [N_pad, 592]
    __half* d_x        = nullptr; // [N_pad, 1152]
    __half* d_norm     = nullptr; // [N_pad, 1152]
    __half* d_qkv      = nullptr; // [N_pad, 3456]
    __half* d_Q        = nullptr; // [H, N_pad, 72]
    __half* d_K        = nullptr; // [H, N_pad, 72]
    __half* d_V        = nullptr; // [H, N_pad, 72]
    __half* d_attn     = nullptr; // [N_pad, 1152]
    __half* d_mlp      = nullptr; // [N_pad, 4304]
    __half* d_merged   = nullptr; // [(N/4), 4608]
    __half* d_merged_n = nullptr; // [(N/4), 4608]
    __half* d_mlp1_h   = nullptr; // [(N/4), 2048]
    __half* d_vis_out  = nullptr; // [(N/4), 2048]  <-- cached visual features!

    int cached_img_tokens = 0;

    void init(cublasHandle_t handle) {
        cublas = handle;
        CUDA_CHECK(cudaMalloc(&d_S_tile, size_t(HEADS) * BQ * BK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_P_tile, size_t(HEADS) * BQ * BK * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_O_tile, size_t(HEADS) * BQ * HEAD_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_m_tile, size_t(HEADS) * BQ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_l_tile, size_t(HEADS) * BQ * sizeof(float)));
    }

    void ensure_workspace(int N_patches) {
        int N_pad = ((N_patches + 7) / 8) * 8;
        if (N_pad <= cap_patches) return;
        free_workspace();
        cap_patches = N_pad;
        int n_tok = ((N_pad / 4) + 7) / 8 * 8;
        CUDA_CHECK(cudaMalloc(&d_patches,  size_t(N_pad) * PATCH_DIM_PAD * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_x,        size_t(N_pad) * HIDDEN * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_norm,     size_t(N_pad) * HIDDEN * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_qkv,      size_t(N_pad) * 3 * HIDDEN * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Q,        size_t(HEADS) * N_pad * HEAD_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_K,        size_t(HEADS) * N_pad * HEAD_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_V,        size_t(HEADS) * N_pad * HEAD_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_attn,     size_t(N_pad) * HIDDEN * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_mlp,      size_t(N_pad) * MLP_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_merged,   size_t(n_tok) * MERGED_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_merged_n, size_t(n_tok) * MERGED_DIM * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_mlp1_h,   size_t(n_tok) * LLM_HIDDEN * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_vis_out,  size_t(n_tok) * LLM_HIDDEN * sizeof(__half)));
    }

    void free_workspace() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_patches); cf(d_x); cf(d_norm); cf(d_qkv);
        cf(d_Q); cf(d_K); cf(d_V); cf(d_attn); cf(d_mlp);
        cf(d_merged); cf(d_merged_n); cf(d_mlp1_h); cf(d_vis_out);
        cap_patches = 0;
    }

    // Helper: Row-major C[M, N] = A[M, K] @ B[N, K]^T (all FP16, FP32 accumulate via Turing Tensor Cores)
    void gemm_nt_fp16(const __half* A, const __half* B, __half* C, int M, int N, int K) {
        float alpha = 1.0f, beta = 0.0f;
        // Column-major view: C^T[N, M] = B^T[N, K] @ A^T[K, M] -> op(B)=T [K,N]->[N,K], op(A)=N [K,M]
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            B, CUDA_R_16F, K,
            A, CUDA_R_16F, K,
            &beta,
            C, CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Run full MoonViT + 2x2 merge + mlp1 -> result left in d_vis_out [num_img_tokens, 2048] FP16
    void encode(const float* h_patches, int gh, int gw, cudaStream_t stream = 0) {
        int N = gh * gw;
        int N_pad = ((N + 7) / 8) * 8;
        int n_tok = (gh / 2) * (gw / 2);
        int n_tok_pad = ((n_tok + 7) / 8) * 8;
        ensure_workspace(N);
        CUBLAS_CHECK(cublasSetStream(cublas, stream));

        // Pack host patches [N, 588] -> padded FP16 [N_pad, 592]
        std::vector<__half> h_pad(size_t(N_pad) * PATCH_DIM_PAD, __float2half(0.0f));
        for (int i = 0; i < N; ++i) {
            const float* src = h_patches + size_t(i) * PATCH_DIM;
            __half* dst = h_pad.data() + size_t(i) * PATCH_DIM_PAD;
            for (int j = 0; j < PATCH_DIM; ++j) dst[j] = __float2half(src[j]);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_patches, h_pad.data(),
                                   h_pad.size() * sizeof(__half), cudaMemcpyHostToDevice, stream));

        // 1. Patch Embed GEMM: [N_pad, 592] @ [1152, 592]^T + bias
        gemm_nt_fp16(d_patches, patch_proj_w, d_x, N_pad, HIDDEN, PATCH_DIM_PAD);
        {
            int tot = N * HIDDEN;
            add_bias_fp16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_x, patch_proj_b, N, HIDDEN);
        }

        // 2. Bicubic 64x64 Positional Embedding
        add_bicubic_pos_emb_kernel<<<N, 256, 0, stream>>>(d_x, pos_emb_w, gh, gw);

        // 3. 27 MoonViT Encoder Layers
        const float attn_scale = 1.0f / sqrtf(float(HEAD_DIM));
        const float one = 1.0f, zero = 0.0f;

        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers[l];

            // norm0
            layernorm_fp16_kernel<<<N, 256, 0, stream>>>(d_x, d_norm, lw.norm0_w, lw.norm0_b, N, HIDDEN, 1e-5f);

            // wqkv: [N_pad, 1152] @ [3456, 1152]^T
            gemm_nt_fp16(d_norm, lw.wqkv_w, d_qkv, N_pad, 3 * HIDDEN, HIDDEN);

            // Split QKV + bias + 2D RoPE -> d_Q, d_K, d_V [H, N_pad, 72]
            dim3 grid_qkv(N_pad, HEADS);
            split_qkv_rope2d_kernel<<<grid_qkv, HEAD_DIM / 2, 0, stream>>>(
                d_qkv, lw.wqkv_b, d_Q, d_K, d_V, N, N_pad, gw);

            // Q/K-Tiled cuBLAS Tensor Core Online-Softmax FlashAttention (ZERO O(N^2) VRAM!)
            for (int q0 = 0; q0 < N; q0 += BQ) {
                int valid_q = min(BQ, N - q0);
                int q_m = ((valid_q + 7) / 8) * 8; // 8-aligned!

                for (int k0 = 0; k0 < N; k0 += BK) {
                    int valid_k = min(BK, N - k0);
                    int k_n = ((valid_k + 7) / 8) * 8; // 8-aligned!
                    bool first_tile = (k0 == 0);

                    // S_tile[h, q_m, BK] (row-major, ld=BK) = Q[h, q0..q0+q_m, D] @ K[h, k0..k0+k_n, D]^T
                    // In col-major: S^T[BK, q_m] = K^T[D, k_n]^T @ Q^T[D, q_m]
                    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        k_n, q_m, HEAD_DIM,
                        &one,
                        d_K + size_t(k0) * HEAD_DIM, CUDA_R_16F, HEAD_DIM, long(N_pad) * HEAD_DIM,
                        d_Q + size_t(q0) * HEAD_DIM, CUDA_R_16F, HEAD_DIM, long(N_pad) * HEAD_DIM,
                        &zero,
                        d_S_tile, CUDA_R_32F, BK, long(BQ) * BK,
                        HEADS, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                    // Online softmax + rescale O_tile
                    dim3 grid_sm(BQ, HEADS);
                    online_softmax_rescale_kernel<<<grid_sm, 256, 0, stream>>>(
                        d_S_tile, d_P_tile, d_m_tile, d_l_tile, d_O_tile,
                        BQ, BK, valid_q, valid_k, attn_scale, first_tile);

                    // O_tile[h, q_m, D] += P_tile[h, q_m, k_n] @ V[h, k0..k0+k_n, D]
                    // Col-major: O^T[D, q_m] += V^T[D, k_n] @ P^T[k_n, q_m]
                    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        HEAD_DIM, q_m, k_n,
                        &one,
                        d_V + size_t(k0) * HEAD_DIM, CUDA_R_16F, HEAD_DIM, long(N_pad) * HEAD_DIM,
                        d_P_tile, CUDA_R_16F, BK, long(BQ) * BK,
                        &one,
                        d_O_tile, CUDA_R_32F, HEAD_DIM, long(BQ) * HEAD_DIM,
                        HEADS, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }

                // Finalize O_tile / l -> d_attn[q0..q0+valid_q, 1152]
                finalize_attn_tile_kernel<<<valid_q, 256, 0, stream>>>(
                    d_O_tile, d_l_tile, d_attn, q0, valid_q, BQ);
            }

            // wo: [N_pad, 1152] @ [1152, 1152]^T + residual + bias
            gemm_nt_fp16(d_attn, lw.wo_w, d_norm, N_pad, HIDDEN, HIDDEN);
            {
                int tot = N * HIDDEN;
                add_residual_bias_fp16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_x, d_norm, lw.wo_b, N, HIDDEN);
            }

            // norm1
            layernorm_fp16_kernel<<<N, 256, 0, stream>>>(d_x, d_norm, lw.norm1_w, lw.norm1_b, N, HIDDEN, 1e-5f);

            // MLP fc0 + bias + GELU_tanh
            gemm_nt_fp16(d_norm, lw.fc0_w, d_mlp, N_pad, MLP_DIM, HIDDEN);
            {
                int tot = N * MLP_DIM;
                bias_gelu_tanh_fp16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_mlp, lw.fc0_b, N, MLP_DIM);
            }

            // MLP fc1 + residual + bias
            gemm_nt_fp16(d_mlp, lw.fc1_w, d_norm, N_pad, HIDDEN, MLP_DIM);
            {
                int tot = N * HIDDEN;
                add_residual_bias_fp16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_x, d_norm, lw.fc1_b, N, HIDDEN);
            }
        }

        // 4. Final LayerNorm
        layernorm_fp16_kernel<<<N, 256, 0, stream>>>(d_x, d_norm, final_ln_w, final_ln_b, N, HIDDEN, 1e-5f);

        // 5. 2x2 Patch Merger -> d_merged [n_tok, 4608]
        patch_merge_2x2_kernel<<<n_tok, 256, 0, stream>>>(d_norm, d_merged, gh, gw);

        // 6. mlp1 Projector: LayerNorm(4608) -> Linear(4608, 2048) -> GELU(erf) -> Linear(2048, 2048)
        layernorm_fp16_kernel<<<n_tok, 256, 0, stream>>>(d_merged, d_merged_n, mlp1_ln_w, mlp1_ln_b, n_tok, MERGED_DIM, 1e-5f);
        gemm_nt_fp16(d_merged_n, mlp1_fc0_w, d_mlp1_h, n_tok_pad, LLM_HIDDEN, MERGED_DIM);
        {
            int tot = n_tok * LLM_HIDDEN;
            bias_gelu_erf_fp16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_mlp1_h, mlp1_fc0_b, n_tok, LLM_HIDDEN);
        }
        gemm_nt_fp16(d_mlp1_h, mlp1_fc1_w, d_vis_out, n_tok_pad, LLM_HIDDEN, LLM_HIDDEN);
        {
            int tot = n_tok * LLM_HIDDEN;
            add_bias_fp16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_vis_out, mlp1_fc1_b, n_tok, LLM_HIDDEN);
        }
        cached_img_tokens = n_tok;
    }
};

} // namespace moonvit
