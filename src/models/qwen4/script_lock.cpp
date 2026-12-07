#include "models/qwen4/script_lock.h"

#include <array>
#include <cstddef>
#include <string_view>

namespace seppia::models::qwen4::script {
namespace {

const std::array<std::uint8_t, 512>& codepoint_to_byte_table() noexcept {
    static const std::array<std::uint8_t, 512> table = [] {
        std::array<std::uint8_t, 512> t{};
        t.fill(0xFF);
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const bool printable =
                (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            const int cp = printable ? b : 256 + extra++;
            t[static_cast<std::size_t>(cp)] = static_cast<std::uint8_t>(b);
        }
        return t;
    }();
    return table;
}

std::uint8_t byte_from_codepoint(std::uint32_t cp) noexcept {
    if (cp >= 512) return 0;
    const std::uint8_t b = codepoint_to_byte_table()[cp];
    return b == 0xFF ? 0 : b;
}

std::uint32_t read_codepoint(std::string_view text, std::size_t& pos) noexcept {
    const auto b0 = static_cast<std::uint8_t>(text[pos]);
    if (b0 < 0x80) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < text.size()) {
        const auto b1 = static_cast<std::uint8_t>(text[pos + 1]);
        pos += 2;
        return ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
    }
    ++pos;
    return 0;
}

std::uint32_t read_last_codepoint(std::string_view text, std::size_t& pos) noexcept {
    if (pos == 0) return 0;
    std::size_t start = pos - 1;
    while (start > 0 && (static_cast<std::uint8_t>(text[start]) & 0xC0u) == 0x80u) --start;
    pos = start;
    std::size_t cursor = start;
    return read_codepoint(text, cursor);
}

std::uint8_t first_class(std::string_view text) noexcept {
    if (text.empty()) return kOther;
    std::size_t pos = 0;
    const std::uint8_t b = byte_from_codepoint(read_codepoint(text, pos));
    if ((b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z')) return kLatin;
    if (b == 0xD0 || b == 0xD1) return kCyrillic;
    return kOther;
}

void token_scripts(std::string_view text, bool& has_cyrillic, bool& has_latin) noexcept {
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::uint8_t b = byte_from_codepoint(read_codepoint(text, pos));
        has_cyrillic = has_cyrillic || b == 0xD0 || b == 0xD1;
        has_latin = has_latin || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z');
    }
}

std::uint8_t last_class(std::string_view text) noexcept {
    if (text.empty()) return kOther;
    std::size_t pos = text.size();
    const std::uint8_t last = byte_from_codepoint(read_last_codepoint(text, pos));
    if ((last >= 'A' && last <= 'Z') || (last >= 'a' && last <= 'z')) return kLatin;
    if (last == 0xD0 || last == 0xD1) return kCyrillic;
    if (last >= 0x80 && last <= 0xBF) {
        const std::uint8_t prev = byte_from_codepoint(read_last_codepoint(text, pos));
        if (prev == 0xD0 || prev == 0xD1) return kCyrillic;
    }
    return kOther;
}

}  // namespace

void build_tables(const std::vector<std::string>& tokens, std::vector<std::uint8_t>& first,
                  std::vector<std::uint8_t>& last, std::vector<std::uint8_t>& mixed) {
    first.assign(tokens.size(), kOther);
    last.assign(tokens.size(), kOther);
    mixed.assign(tokens.size(), 0);
    for (std::size_t id = 0; id < tokens.size(); ++id) {
        first[id] = first_class(tokens[id]);
        last[id] = last_class(tokens[id]);
        bool has_cyrillic = false;
        bool has_latin = false;
        token_scripts(tokens[id], has_cyrillic, has_latin);
        mixed[id] = has_cyrillic && has_latin ? 1 : 0;
    }
}

}  // namespace seppia::models::qwen4::script