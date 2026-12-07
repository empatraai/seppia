#include "models/qwen4/script_lock.h"

#include "core/cuda/check.h"

#include <cstdint>

namespace seppia::models::qwen4::script {
namespace {

__global__ void apply_kernel(float* __restrict__ logits, int vocab,
                             const std::int32_t* __restrict__ prev,
                             const std::uint8_t* __restrict__ first,
                             const std::uint8_t* __restrict__ last,
                             const std::uint8_t* __restrict__ mixed, float bias) {
    const int row = blockIdx.x;
    const std::int32_t token = prev[row];
    if (token < 0 || token >= vocab) return;
    const std::uint8_t prev_script = last[token];
    if (prev_script == 0) return;
    float* row_logits = logits + static_cast<std::size_t>(row) * vocab;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) {
        if (mixed[v] != 0) {
            row_logits[v] -= bias;
            continue;
        }
        const std::uint8_t token_script = first[v];
        if (token_script != 0 && token_script != prev_script) row_logits[v] -= bias;
    }
}

}  // namespace

void apply(float* logits, int rows, int vocab, const std::int32_t* prev_tokens,
           const std::uint8_t* first, const std::uint8_t* last, const std::uint8_t* mixed,
           float bias, Stream stream) {
    if (logits == nullptr || prev_tokens == nullptr || first == nullptr || last == nullptr ||
        mixed == nullptr || rows <= 0 || vocab <= 0 || bias <= 0.0f)
        return;
    apply_kernel<<<rows, 256, 0, stream>>>(logits, vocab, prev_tokens, first, last, mixed, bias);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::script