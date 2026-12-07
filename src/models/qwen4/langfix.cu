#include "models/qwen4/langfix.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "core/cuda/check.h"

#include <cmath>
#include <cstdint>

namespace seppia::models::qwen4::langfix {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

__global__ void probe_kernel(const __nv_bfloat16* __restrict__ h, const float* __restrict__ d,
                             const float* __restrict__ bias, int k, int hidden, float t0, float t1,
                             float rho, float* __restrict__ probs, float* __restrict__ gate,
                             std::uint32_t* __restrict__ mask) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const __nv_bfloat16* hr = h + static_cast<std::size_t>(row) * hidden;

    extern __shared__ float z[];  // k floats
    for (int lang = warp; lang < k; lang += warps) {
        float acc = 0.0f;
        for (int i = lane; i < hidden; i += 32) {
            acc += __bfloat162float(hr[i]) * __ldg(d + static_cast<std::size_t>(lang) * hidden + i);
        }
        acc = warp_sum(acc);
        if (lane == 0) z[lang] = acc + __ldg(bias + lang);
    }
    __syncthreads();
    if (threadIdx.x != 0) return;

    float mx = z[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, z[i]);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) sum += expf(z[i] - mx);
    const float inv_sum = 1.0f / sum;
    float pm = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float p = expf(z[i] - mx) * inv_sum;
        probs[static_cast<std::size_t>(row) * k + i] = p;
        pm = fmaxf(pm, p);
    }
    const float g = fminf(fmaxf((pm - t0) / (t1 - t0), 0.0f), 1.0f);
    gate[row] = g;
    const float threshold = fminf(pm, rho);
    std::uint32_t bits = 0;
    for (int i = 0; i < k; ++i) {
        if (probs[static_cast<std::size_t>(row) * k + i] >= threshold) bits |= 1u << i;
    }
    mask[row] = bits;
}

__global__ void coeff_kernel(const float* __restrict__ unique_rows,
                             const std::uint8_t* __restrict__ claimed, int classes, int k,
                             const float* __restrict__ probs, const float* __restrict__ gate,
                             const std::uint32_t* __restrict__ mask, float beta,
                             float* __restrict__ class_corr, int rows) {
    const int row = blockIdx.x;
    const float g = gate[row];
    const float g1 = 1.0f - g;
    const std::uint32_t bits = mask[row];
    for (int c = threadIdx.x; c < classes; c += blockDim.x) {
        const float* u = unique_rows + static_cast<std::size_t>(c) * k;
        float dot = 0.0f;
        for (int i = 0; i < k; ++i) dot += __ldg(u + i) * probs[static_cast<std::size_t>(row) * k + i];
        float mildest = 0.0f;
        if (claimed[c] != 0) {
            float best = -INFINITY;
            for (int i = 0; i < k; ++i) {
                if ((bits >> i) & 1u) best = fmaxf(best, __ldg(u + i));
            }
            mildest = best;
        }
        class_corr[static_cast<std::size_t>(row) * classes + c] = beta * (g * dot + g1 * mildest);
    }
}

__global__ void apply_kernel(float* __restrict__ logits, int rows, int vocab,
                             const std::uint8_t* __restrict__ inv,
                             const float* __restrict__ class_corr, int classes) {
    const std::size_t total = static_cast<std::size_t>(rows) * vocab;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(idx / static_cast<std::size_t>(vocab));
        const int v = static_cast<int>(idx % static_cast<std::size_t>(vocab));
        logits[idx] += class_corr[static_cast<std::size_t>(row) * classes + inv[v]];
    }
}

}  // namespace

void probe(const void* hidden_bf16, int rows, int hidden, const float* d, const float* bias, int k,
           float t0, float t1, float rho, float* probs, float* gate, std::uint32_t* mask,
           Stream stream) {
    probe_kernel<<<rows, 256, static_cast<std::size_t>(k) * sizeof(float), stream>>>(
        static_cast<const __nv_bfloat16*>(hidden_bf16), d, bias, k, hidden, t0, t1, rho, probs,
        gate, mask);
    CUDA_CHECK(cudaGetLastError());
}

void coeff(const float* unique_rows, const std::uint8_t* claimed, int classes, int k,
           const float* probs, const float* gate, const std::uint32_t* mask, float beta,
           float* class_corr, int rows, Stream stream) {
    coeff_kernel<<<rows, 32, 0, stream>>>(unique_rows, claimed, classes, k, probs, gate, mask, beta,
                                          class_corr, rows);
    CUDA_CHECK(cudaGetLastError());
}

void apply(float* logits, int rows, int vocab, const std::uint8_t* inv,
           const float* class_corr, int classes, Stream stream) {
    const std::size_t total = static_cast<std::size_t>(rows) * vocab;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    apply_kernel<<<blocks, threads, 0, stream>>>(logits, rows, vocab, inv, class_corr, classes);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::langfix