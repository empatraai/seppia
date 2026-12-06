#include "kernels/qwen4/loop.h"

#include "core/host/check.h"

#include <cuda_runtime.h>

namespace seppia::kernels::qwen4::loop {
namespace {

constexpr int k_threads = 256;
constexpr float k_eps = 1e-6f;

__device__ __forceinline__ float to_f32(const __nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float normed(const __nv_bfloat16* x, const float* w, float inv_rms,
                                        int idx) {
    return to_f32(x[idx]) * inv_rms * (1.0f + w[idx]);
}

template <class T>
__device__ __forceinline__ float load_as_f32(const T v);

template <>
__device__ __forceinline__ float load_as_f32<__nv_bfloat16>(const __nv_bfloat16 v) {
    return to_f32(v);
}

template <>
__device__ __forceinline__ float load_as_f32<float>(const float v) {
    return v;
}

template <class T>
__global__ void rms_kernel(const T* x, float* rms, int hc, int hidden, int offset) {
    const int row = blockIdx.x;
    const int s = blockIdx.y;
    const T* src = x + (static_cast<std::size_t>(row) * hc + s) * hidden;
    __shared__ float reduce[k_threads];
    double sum = 0.0;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = load_as_f32<T>(src[d]);
        sum += static_cast<double>(v) * v;
    }
    reduce[threadIdx.x] = static_cast<float>(sum);
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) reduce[threadIdx.x] += reduce[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        rms[static_cast<std::size_t>(row) * 4 * hc + offset + s] =
            sqrtf(reduce[0] / static_cast<float>(hidden) + k_eps);
    }
}

template <class T>
__global__ void norm_rms_kernel(const T* x, const float* w, float* rms, int hc, int hidden,
                                int offset) {
    const int row = blockIdx.x;
    const int s = blockIdx.y;
    const T* src = x + (static_cast<std::size_t>(row) * hc + s) * hidden;
    const float* weight = w + s * hidden;
    __shared__ float reduce[k_threads];
    double sum = 0.0;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float v = load_as_f32<T>(src[d]) * (1.0f + weight[d]);
        sum += static_cast<double>(v) * v;
    }
    reduce[threadIdx.x] = static_cast<float>(sum);
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) reduce[threadIdx.x] += reduce[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        rms[static_cast<std::size_t>(row) * 4 * hc + offset + s] =
            sqrtf(reduce[0] / static_cast<float>(hidden) + k_eps);
    }
}

__global__ void mid_kernel(const __nv_bfloat16* prev, const __nv_bfloat16* anchor,
                           const float* norm_s, const float* norm_a, const float* norm_m,
                           const float* rms, const __nv_bfloat16* a, float* mid, int hc,
                           int hidden, int rank, bool entry) {
    const int row = blockIdx.x;
    const int r = blockIdx.y;
    const int stream = hc * hidden;
    const int in_dim = entry ? 2 * stream : stream;
    const float* rr = rms + static_cast<std::size_t>(row) * 4 * hc;
    __shared__ float reduce[k_threads];
    double acc = 0.0;
    for (int d = threadIdx.x; d < in_dim; d += blockDim.x) {
        float cat;
        if (!entry) {
            cat = normed(prev + static_cast<std::size_t>(row) * stream, norm_m,
                         1.0f / rr[hc + d / hidden], d);
        } else {
            const int local = d < stream ? d : d - stream;
            const int s = local / hidden;
            const __nv_bfloat16* base =
                (d < stream ? prev : anchor) + static_cast<std::size_t>(row) * stream;
            const float* w = d < stream ? norm_s : norm_a;
            const float inv = d < stream ? 1.0f / rr[hc + s] : 1.0f / rr[s];
            cat = normed(base, w, inv, local);
        }
        acc += static_cast<double>(cat) * to_f32(a[static_cast<std::size_t>(d) * rank + r]);
    }
    reduce[threadIdx.x] = static_cast<float>(acc);
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) reduce[threadIdx.x] += reduce[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) mid[static_cast<std::size_t>(row) * rank + r] = reduce[0];
}

__global__ void up_kernel(const float* mid, const __nv_bfloat16* b, float* delta, int rank,
                          int stream) {
    const int row = blockIdx.x;
    const int o = blockIdx.y * blockDim.x + threadIdx.x;
    if (o >= stream) return;
    const float* m = mid + static_cast<std::size_t>(row) * rank;
    double acc = 0.0;
    for (int r = 0; r < rank; ++r) {
        acc += static_cast<double>(m[r]) * to_f32(b[static_cast<std::size_t>(r) * stream + o]);
    }
    delta[static_cast<std::size_t>(row) * stream + o] = static_cast<float>(acc);
}

__global__ void combine_kernel(const __nv_bfloat16* anchor, const __nv_bfloat16* prev,
                               const float* norm_s_w, const float* rms, const float* delta,
                               const float* g1, const float* g2, __nv_bfloat16* out, int hc,
                               int hidden, bool entry, bool match) {
    const int row = blockIdx.x;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int stream = hc * hidden;
    if (idx >= stream) return;
    const int s = idx / hidden;
    const float* rr = rms + static_cast<std::size_t>(row) * 4 * hc;
    const std::size_t off = static_cast<std::size_t>(row) * stream;
    const float ratio = match ? rr[s] / rr[2 * hc + s] : 1.0f;
    const float d = delta[off + idx];
    float value;
    if (entry) {
        const float af = to_f32(anchor[off + idx]);
        const float s_hat = normed(prev + off, norm_s_w, 1.0f / rr[hc + s], idx) *
                            (rr[s] * rr[hc + s] / rr[3 * hc + s]);
        value = af + g1[idx] * (s_hat - af) + tanhf(g2[idx]) * d * ratio;
    } else {
        const float x = to_f32(out[off + idx]);
        value = g1[idx] * x + tanhf(g2[idx]) * d * ratio;
    }
    out[off + idx] = __float2bfloat16(value);
}

constexpr int tiles(int n) { return (n + k_threads - 1) / k_threads; }

}  // namespace

void apply_entry(const Entry& args, cudaStream_t stream) {
    SEPPIA_CHECK(args.anchor && args.prev && args.out && args.a && args.b && args.scratch &&
                     args.mid && args.rms && args.rows > 0,
                 "loop::apply_entry: null argument");
    const int hc = args.hc;
    const int stream_dim = hc * args.hidden;
    rms_kernel<__nv_bfloat16><<<dim3(args.rows, hc), k_threads, 0, stream>>>(
        args.anchor, args.rms, hc, args.hidden, 0);
    rms_kernel<__nv_bfloat16><<<dim3(args.rows, hc), k_threads, 0, stream>>>(
        args.prev, args.rms, hc, args.hidden, hc);
    norm_rms_kernel<__nv_bfloat16><<<dim3(args.rows, hc), k_threads, 0, stream>>>(
        args.prev, args.norm_s, args.rms, hc, args.hidden, 3 * hc);
    mid_kernel<<<dim3(args.rows, args.rank), k_threads, 0, stream>>>(
        args.prev, args.anchor, args.norm_s, args.norm_a, nullptr, args.rms, args.a, args.mid, hc,
        args.hidden, args.rank, true);
    up_kernel<<<dim3(args.rows, tiles(stream_dim)), k_threads, 0, stream>>>(
        args.mid, args.b, args.scratch, args.rank, stream_dim);
    rms_kernel<float><<<dim3(args.rows, hc), k_threads, 0, stream>>>(
        args.scratch, args.rms, hc, args.hidden, 2 * hc);
    combine_kernel<<<dim3(args.rows, tiles(stream_dim)), k_threads, 0, stream>>>(
        args.anchor, args.prev, args.norm_s, args.rms, args.scratch, args.gs, args.gm, args.out,
        hc, args.hidden, true, args.delta_rms_match);
    SEPPIA_CHECK(cudaGetLastError() == cudaSuccess, "loop::apply_entry: launch failed");
}

void apply_mixer(const Mixer& args, cudaStream_t stream) {
    SEPPIA_CHECK(args.src && args.out && args.a && args.b && args.scratch && args.mid && args.rms,
                 "loop::apply_mixer: null argument");
    const int hc = args.hc;
    const int stream_dim = hc * args.hidden;
    rms_kernel<__nv_bfloat16><<<dim3(args.rows, hc), k_threads, 0, stream>>>(
        args.out, args.rms, hc, args.hidden, 0);
    rms_kernel<__nv_bfloat16><<<dim3(args.rows, hc), k_threads, 0, stream>>>(
        args.src, args.rms, hc, args.hidden, hc);
    mid_kernel<<<dim3(args.rows, args.rank), k_threads, 0, stream>>>(
        args.src, args.src, args.norm, args.norm, args.norm, args.rms, args.a, args.mid, hc,
        args.hidden, args.rank, false);
    up_kernel<<<dim3(args.rows, tiles(stream_dim)), k_threads, 0, stream>>>(
        args.mid, args.b, args.scratch, args.rank, stream_dim);
    rms_kernel<float><<<dim3(args.rows, hc), k_threads, 0, stream>>>(
        args.scratch, args.rms, hc, args.hidden, 2 * hc);
    combine_kernel<<<dim3(args.rows, tiles(stream_dim)), k_threads, 0, stream>>>(
        nullptr, nullptr, nullptr, args.rms, args.scratch, args.dkappa, args.gamma, args.out, hc,
        args.hidden, false, args.delta_rms_match);
    SEPPIA_CHECK(cudaGetLastError() == cudaSuccess, "loop::apply_mixer: launch failed");
}

}  // namespace seppia::kernels::qwen4::loop
