#pragma once

#include "seppia/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace seppia::models::qwen4::script {

constexpr std::uint8_t kOther = 0;
constexpr std::uint8_t kLatin = 1;
constexpr std::uint8_t kCyrillic = 2;

void build_tables(const std::vector<std::string>& tokens, std::vector<std::uint8_t>& first,
                  std::vector<std::uint8_t>& last, std::vector<std::uint8_t>& mixed);

void apply(float* logits, int rows, int vocab, const std::int32_t* prev_tokens,
           const std::uint8_t* first, const std::uint8_t* last, const std::uint8_t* mixed,
           float bias, Stream stream);

}  // namespace seppia::models::qwen4::script