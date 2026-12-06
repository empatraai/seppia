#include "kernels/qwen4/loop.h"

#include "core/host/check.h"

#include <cuda_runtime.h>

namespace seppia::kernels::qwen4::loop {
namespace {

constexpr int k_threads = 256;
constexpr float k_eps = 1e-6f;

__device__ float bf16_to_float(const __nv_bfloat16 v) { return __bfloat162float(v); }

__device__ void stream_rms(const __nv_bfloat16* x, int hc, int hidden, float* out) {
    for (int s = 0; s < hc; ++s) {
        double sum = 0.0;
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            const float v = bf16_to_float(x[s * hidden + d]);
            sum += static_cast<double>(v) * v;
        }
        __shared__ float reduce[k_threads];
        reduce[threadIdx.x] = static_cast<float>(sum);
        __syncthreads();
        for (int step = blockDim.x / 2; step > 0; step >>= 1) {
            if (threadIdx.x < step) reduce[threadIdx.x] += reduce[threadIdx.x + step];
            __syncthreads();
        }
        if (threadIdx.x == 0) out[s] = sqrtf(reduce[0] / static_cast<float>(hidden) + k_eps);
        __syncthreads();
    }
}

__device__ float normed(const __nv_bfloat16* x, const float* w, float inv_rms, int idx) {
    return bf16_to_float(x[idx]) * inv_rms * (1.0f + w[idx]);
}

__global__ void entry_kernel(Entry args) {
    const int row = blockIdx.x;
    const int stream = args.hc * args.hidden;
    const int in_dim = 2 * stream;
    extern __shared__ char smem[];
    auto* mid = reinterpret_cast<float*>(smem);
    auto* rms_a = mid + args.rank;
    auto* rms_s = rms_a + args.hc;

    const __nv_bfloat16* anchor = args.anchor + static_cast<std::size_t>(row) * stream;
    const __nv_bfloat16* prev = args.prev + static_cast<std::size_t>(row) * stream;
    __nv_bfloat16* out = args.out + static_cast<std::size_t>(row) * stream;
    float* scratch = args.scratch + static_cast<std::size_t>(row) * stream;
    const float* gs = args.gs;
    const float* gm = args.gm;

    stream_rms(anchor, args.hc, args.hidden, rms_a);
    stream_rms(prev, args.hc, args.hidden, rms_s);

    if (threadIdx.x < args.rank) {
        const int r = threadIdx.x;
        double acc = 0.0;
        for (int d = 0; d < in_dim; ++d) {
            float cat;
            const int local = d < stream ? d : d - stream;
            const int s = local / args.hidden;
            if (d < stream) {
                cat = normed(prev, args.norm_s, 1.0f / rms_s[s], local);
            } else {
                cat = normed(anchor, args.norm_a, 1.0f / rms_a[s], local);
            }
            acc += static_cast<double>(cat) * bf16_to_float(args.a[static_cast<std::size_t>(d) * args.rank + r]);
        }
        mid[r] = static_cast<float>(acc);
    }
    __syncthreads();

    for (int o = threadIdx.x; o < stream; o += blockDim.x) {
        double acc = 0.0;
        for (int r = 0; r < args.rank; ++r) {
            acc += static_cast<double>(mid[r]) *
                   bf16_to_float(args.b[static_cast<std::size_t>(r) * stream + o]);
        }
        scratch[o] = static_cast<float>(acc);
    }
    __syncthreads();

    __shared__ float rms_d[4];
    for (int s = 0; s < args.hc; ++s) {
        double sum = 0.0;
        for (int d = threadIdx.x; d < args.hidden; d += blockDim.x) {
            const float v = scratch[s * args.hidden + d];
            sum += static_cast<double>(v) * v;
        }
        __shared__ float reduce[k_threads];
        reduce[threadIdx.x] = static_cast<float>(sum);
        __syncthreads();
        for (int step = blockDim.x / 2; step > 0; step >>= 1) {
            if (threadIdx.x < step) reduce[threadIdx.x] += reduce[threadIdx.x + step];
            __syncthreads();
        }
        if (threadIdx.x == 0) rms_d[s] = sqrtf(reduce[0] / static_cast<float>(args.hidden) + k_eps);
        __syncthreads();
    }

    for (int idx = threadIdx.x; idx < stream; idx += blockDim.x) {
        const int s = idx / args.hidden;
        const float af = bf16_to_float(anchor[idx]);
        const float s_hat = normed(prev, args.norm_s, 1.0f / rms_s[s], idx) * (rms_a[s] / rms_s[s]);
        const float ratio = args.delta_rms_match ? rms_a[s] / rms_d[s] : 1.0f;
        const float g = tanhf(gs[idx]);
        const float m = tanhf(gm[idx]);
        out[idx] = __float2bfloat16(af + g * (s_hat - af) + m * scratch[idx] * ratio);
    }
}

__global__ void mixer_kernel(Mixer args) {
    const int row = blockIdx.x;
    const int stream = args.hc * args.hidden;
    extern __shared__ char smem[];
    auto* mid = reinterpret_cast<float*>(smem);
    auto* rms_x = mid + args.rank;

    const __nv_bfloat16* src = args.src + static_cast<std::size_t>(row) * stream;
    __nv_bfloat16* out = args.out + static_cast<std::size_t>(row) * stream;
    float* scratch = args.scratch + static_cast<std::size_t>(row) * stream;

    stream_rms(out, args.hc, args.hidden, rms_x);

    if (threadIdx.x < args.rank) {
        const int r = threadIdx.x;
        double acc = 0.0;
        for (int d = 0; d < stream; ++d) {
            const int s = d / args.hidden;
            const float u = normed(src, args.norm, 1.0f / rms_x[s], d);
            acc += static_cast<double>(u) * bf16_to_float(args.a[static_cast<std::size_t>(d) * args.rank + r]);
        }
        mid[r] = static_cast<float>(acc);
    }
    __syncthreads();

    for (int o = threadIdx.x; o < stream; o += blockDim.x) {
        double acc = 0.0;
        for (int r = 0; r < args.rank; ++r) {
            acc += static_cast<double>(mid[r]) *
                   bf16_to_float(args.b[static_cast<std::size_t>(r) * stream + o]);
        }
        scratch[o] = static_cast<float>(acc);
    }
    __syncthreads();

    __shared__ float rms_d[4];
    for (int s = 0; s < args.hc; ++s) {
        double sum = 0.0;
        for (int d = threadIdx.x; d < args.hidden; d += blockDim.x) {
            const float v = scratch[s * args.hidden + d];
            sum += static_cast<double>(v) * v;
        }
        __shared__ float reduce[k_threads];
        reduce[threadIdx.x] = static_cast<float>(sum);
        __syncthreads();
        for (int step = blockDim.x / 2; step > 0; step >>= 1) {
            if (threadIdx.x < step) reduce[threadIdx.x] += reduce[threadIdx.x + step];
            __syncthreads();
        }
        if (threadIdx.x == 0) rms_d[s] = sqrtf(reduce[0] / static_cast<float>(args.hidden) + k_eps);
        __syncthreads();
    }

    for (int idx = threadIdx.x; idx < stream; idx += blockDim.x) {
        const int s = idx / args.hidden;
        const float x = bf16_to_float(out[idx]);
        const float ratio = args.delta_rms_match ? rms_x[s] / rms_d[s] : 1.0f;
        out[idx] = __float2bfloat16((1.0f + tanhf(args.dkappa[idx])) * x +
                                    tanhf(args.gamma[idx]) * scratch[idx] * ratio);
    }
}

}  // namespace

void apply_entry(const Entry& args, cudaStream_t stream) {
    SEPPIA_CHECK(args.anchor && args.prev && args.out && args.a && args.b && args.scratch,
                 "loop::apply_entry: null argument");
    const std::size_t smem = (static_cast<std::size_t>(args.rank) + 2 * args.hc) * sizeof(float);
    entry_kernel<<<args.rows, k_threads, smem, stream>>>(args);
    SEPPIA_CHECK(cudaGetLastError() == cudaSuccess, "loop::apply_entry: launch failed");
}

void apply_mixer(const Mixer& args, cudaStream_t stream) {
    SEPPIA_CHECK(args.src && args.out && args.a && args.b && args.scratch,
                 "loop::apply_mixer: null argument");
    const std::size_t smem = (static_cast<std::size_t>(args.rank) + args.hc) * sizeof(float);
    mixer_kernel<<<args.rows, k_threads, smem, stream>>>(args);
    SEPPIA_CHECK(cudaGetLastError() == cudaSuccess, "loop::apply_mixer: launch failed");
}

}  // namespace seppia::kernels::qwen4::loop
