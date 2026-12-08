#pragma once

#include "seppia/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace seppia::models::qwen4::script {

constexpr std::uint8_t kOther = 0;
constexpr std::uint8_t kLatin = 1;
constexpr std::uint8_t kCyrillic = 2;

struct Tables {
    std::vector<std::uint8_t> first;
    std::vector<std::uint8_t> last;
    std::vector<std::uint8_t> mixed;
    std::vector<std::uint8_t> first_space;
    std::vector<std::uint8_t> first_letter;
    std::vector<std::uint8_t> first_upper;
    std::vector<std::uint8_t> first_sep;
    std::vector<std::uint8_t> only_sep;
    std::vector<std::uint8_t> last_break;
};

void build_tables(const std::vector<std::string>& tokens, Tables& out);

std::string decode_token_text(std::string_view token);

void apply(float* logits, int rows, int vocab, const std::int32_t* prev_tokens,
           const std::uint8_t* first, const std::uint8_t* last, const std::uint8_t* mixed,
           float bias, Stream stream);

void word_lock(float* logits, int rows, int vocab, const std::int32_t* prev_tokens,
               const std::uint8_t* first_letter, const std::uint8_t* first_space,
               const std::uint8_t* first_sep, const std::uint8_t* only_sep,
               const std::uint8_t* first_upper, const std::uint8_t* last_break,
               const float* pens, Stream stream);

}  // namespace seppia::models::qwen4::script