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

bool first_is_space(std::string_view text) noexcept {
    if (text.empty()) return false;
    std::size_t pos = 0;
    return byte_from_codepoint(read_codepoint(text, pos)) == ' ';
}

bool first_is_sep(std::string_view text) noexcept {
    if (text.empty()) return false;
    std::size_t pos = 0;
    return byte_from_codepoint(read_codepoint(text, pos)) == '_';
}

bool only_separators(std::string_view text) noexcept {
    if (text.empty()) return false;
    std::size_t pos = 0;
    bool any = false;
    while (pos < text.size()) {
        const std::uint8_t b = byte_from_codepoint(read_codepoint(text, pos));
        if (b != '_' && b != ' ') return false;
        any = any || b == '_';
    }
    return any;
}

bool last_is_break(std::string_view text) noexcept {
    if (text.empty()) return true;
    std::size_t pos = text.size();
    const std::uint8_t b0 = byte_from_codepoint(read_last_codepoint(text, pos));
    if (b0 == ' ' || b0 == '\n' || b0 == '\t' || b0 == '\r' || b0 == '_' || b0 == '-' ||
        b0 == ':' || b0 == ';')
        return true;
    if (pos > 0) {
        const std::uint8_t b1 = byte_from_codepoint(read_last_codepoint(text, pos));
        if (pos > 0) {
            const std::uint8_t b2 = byte_from_codepoint(read_last_codepoint(text, pos));
            if (b2 == 0xE2 && b1 == 0x80 && (b0 == 0x94 || b0 == 0x93)) return true;
        }
    }
    return false;
}

std::uint8_t first_letter_class(std::string_view text) noexcept {
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::uint8_t b = byte_from_codepoint(read_codepoint(text, pos));
        if (b == ' ' || b == '_') continue;
        if (b >= 'A' && b <= 'Z') return kLatin;
        if (b >= 'a' && b <= 'z') return kLatin;
        if (b == 0xD0 || b == 0xD1) return kCyrillic;
        if ((b >= '0' && b <= '9') || b == '`' || b == '$' || b == '@' || b == '<') return kOther;
    }
    return kOther;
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

std::uint8_t first_upper_flag(std::string_view text) noexcept {
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::uint8_t b = byte_from_codepoint(read_codepoint(text, pos));
        if (b == ' ' || b == '_') continue;
        if (b >= 'A' && b <= 'Z') return 1;
        if ((b >= 'a' && b <= 'z') || b == 0xD0 || b == 0xD1) return 0;
        if ((b >= '0' && b <= '9') || b == '`' || b == '$' || b == '@') return 0;
    }
    return 0;
}

}  // namespace

std::string decode_token_text(std::string_view token) {
    std::string out;
    std::size_t pos = 0;
    while (pos < token.size()) {
        out.push_back(static_cast<char>(byte_from_codepoint(read_codepoint(token, pos))));
    }
    return out;
}

void build_tables(const std::vector<std::string>& tokens, Tables& out) {
    out.first.assign(tokens.size(), kOther);
    out.last.assign(tokens.size(), kOther);
    out.mixed.assign(tokens.size(), 0);
    out.first_space.assign(tokens.size(), 0);
    out.first_letter.assign(tokens.size(), kOther);
    out.first_upper.assign(tokens.size(), 0);
    out.first_sep.assign(tokens.size(), 0);
    out.only_sep.assign(tokens.size(), 0);
    out.last_break.assign(tokens.size(), 0);
    for (std::size_t id = 0; id < tokens.size(); ++id) {
        out.first[id] = first_class(tokens[id]);
        out.last[id] = last_class(tokens[id]);
        out.first_space[id] = first_is_space(tokens[id]) ? 1 : 0;
        out.first_letter[id] = first_letter_class(tokens[id]);
        out.first_upper[id] = first_upper_flag(tokens[id]);
        out.first_sep[id] = first_is_sep(tokens[id]) ? 1 : 0;
        out.only_sep[id] = only_separators(tokens[id]) ? 1 : 0;
        out.last_break[id] = last_is_break(tokens[id]) ? 1 : 0;
        bool has_cyrillic = false;
        bool has_latin = false;
        token_scripts(tokens[id], has_cyrillic, has_latin);
        out.mixed[id] = has_cyrillic && has_latin ? 1 : 0;
    }
}

}  // namespace seppia::models::qwen4::script