#pragma once

#include "core/cuda/memory.h"
#include "seppia/types.h"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace seppia::models::qwen4 {

namespace langfix {

void probe(const void* hidden_bf16, int rows, int hidden, const float* d, const float* bias, int k,
           float t0, float t1, float rho, float* probs, float* gate, std::uint32_t* mask,
           Stream stream);

void coeff(const float* unique_rows, const std::uint8_t* claimed, int classes, int k,
           const float* probs, const float* gate, const std::uint32_t* mask, float beta,
           float* class_corr, int rows, Stream stream);

void apply(float* logits, int rows, int vocab, const std::uint8_t* inv,
           const float* class_corr, int classes, Stream stream);

}  // namespace langfix

class Langfix {
  public:
    static std::unique_ptr<Langfix> load(const std::filesystem::path& path, Stream stream);

    Langfix(const Langfix&) = delete;
    Langfix& operator=(const Langfix&) = delete;

    int classes() const noexcept { return classes_; }
    int languages() const noexcept { return k_; }
    int hidden() const noexcept { return hidden_; }
    int vocab() const noexcept { return vocab_; }

    void apply(const void* hidden_bf16, int rows, float* logits, Stream stream) const;

  private:
    Langfix() = default;

    int k_ = 0;
    int hidden_ = 0;
    int vocab_ = 0;
    int classes_ = 0;
    float beta_ = 0.0f;
    float t0_ = 0.0f;
    float t1_ = 1.0f;
    float rho_ = 0.0f;
    cuda::DeviceBuffer d_;
    cuda::DeviceBuffer bias_;
    cuda::DeviceBuffer unique_rows_;
    cuda::DeviceBuffer claimed_;
    cuda::DeviceBuffer inv_;
    mutable cuda::DeviceBuffer probs_;
    mutable cuda::DeviceBuffer gate_;
    mutable cuda::DeviceBuffer mask_;
    mutable cuda::DeviceBuffer class_corr_;
};

}  // namespace seppia::models::qwen4