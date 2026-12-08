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

__global__ void word_lock_kernel(float* __restrict__ logits, int vocab,
                                 const std::int32_t* __restrict__ prev,
                                 const std::uint8_t* __restrict__ first_letter,
                                 const std::uint8_t* __restrict__ first_space,
                                 const std::uint8_t* __restrict__ first_sep,
                                 const std::uint8_t* __restrict__ only_sep,
                                 const std::uint8_t* __restrict__ first_upper,
                                 const std::uint8_t* __restrict__ last_break,
                                 const float* __restrict__ pens) {
    const float latin_pen = pens[0];
    const float cyrillic_pen = pens[1];
    const float sep_pen = pens[2];
    if (latin_pen <= 0.0f && cyrillic_pen <= 0.0f && sep_pen <= 0.0f) return;
    const int row = blockIdx.x;
    const std::int32_t token = prev[row];
    if (token < 0 || token >= vocab) return;
    const bool break_before = last_break[token] != 0;
    float* row_logits = logits + static_cast<std::size_t>(row) * vocab;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) {
        if (only_sep[v] != 0) {
            if (sep_pen > 0.0f) row_logits[v] -= sep_pen;
            continue;
        }
        if (!break_before && first_space[v] == 0 && first_sep[v] == 0) continue;
        const std::uint8_t token_script = first_letter[v];
        if (token_script == 1) {
            if (first_upper[v] == 0 && latin_pen > 0.0f) row_logits[v] -= latin_pen;
        } else if (token_script == 2 && cyrillic_pen > 0.0f) {
            row_logits[v] -= cyrillic_pen;
        }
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

void word_lock(float* logits, int rows, int vocab, const std::int32_t* prev_tokens,
               const std::uint8_t* first_letter, const std::uint8_t* first_space,
               const std::uint8_t* first_sep, const std::uint8_t* only_sep,
               const std::uint8_t* first_upper, const std::uint8_t* last_break,
               const float* pens, Stream stream) {
    if (logits == nullptr || prev_tokens == nullptr || first_letter == nullptr ||
        first_space == nullptr || first_sep == nullptr || only_sep == nullptr ||
        first_upper == nullptr || last_break == nullptr || pens == nullptr || rows <= 0 ||
        vocab <= 0)
        return;
    word_lock_kernel<<<rows, 256, 0, stream>>>(logits, vocab, prev_tokens, first_letter,
                                               first_space, first_sep, only_sep, first_upper,
                                               last_break, pens);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::script