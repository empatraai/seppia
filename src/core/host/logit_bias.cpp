#include "core/host/logit_bias.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::host {
namespace {

[[noreturn]] void fail(std::string message) {
    throw std::runtime_error("logit bias: " + std::move(message));
}

bool is_separator(char c) noexcept {
    return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

float normalize(float value) {
    if (std::isnan(value)) fail("NaN value");
    if (std::isinf(value) && value > 0.0f) fail("positive infinity is not a valid bias");
    if (value <= k_logit_bias_ban) return -std::numeric_limits<float>::infinity();
    return value;
}

int count_banned(const std::vector<float>& bias) noexcept {
    int banned = 0;
    for (float v : bias) {
        if (std::isinf(v) && v < 0.0f) ++banned;
    }
    return banned;
}

}  // namespace

std::vector<float> parse_logit_bias_text(std::string_view text, int vocab) {
    if (vocab <= 0) fail("vocabulary must be positive");
    std::vector<float> out(static_cast<std::size_t>(vocab), 0.0f);
    std::vector<uint8_t> seen(static_cast<std::size_t>(vocab), 0);

    std::size_t pos = 0;
    while (pos < text.size()) {
        while (pos < text.size() && is_separator(text[pos])) ++pos;
        if (pos >= text.size()) break;
        const std::size_t begin = pos;
        while (pos < text.size() && !is_separator(text[pos])) ++pos;
        const std::string entry(text.substr(begin, pos - begin));
        const std::size_t colon = entry.find(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= entry.size()) {
            fail("entry '" + entry + "' is not id:value");
        }

        const std::string id_text = entry.substr(0, colon);
        char* id_end = nullptr;
        const long id = std::strtol(id_text.c_str(), &id_end, 10);
        if (id_end == id_text.c_str() || *id_end != '\0' || id < 0 || id >= vocab) {
            fail("token id '" + id_text + "' is outside the vocabulary");
        }

        const std::string value_text = entry.substr(colon + 1);
        char* value_end = nullptr;
        const float value = std::strtof(value_text.c_str(), &value_end);
        if (value_end == value_text.c_str() || *value_end != '\0') {
            fail("entry '" + entry + "' has an invalid value");
        }

        if (seen[static_cast<std::size_t>(id)] != 0) fail("duplicate token id " + id_text);
        seen[static_cast<std::size_t>(id)] = 1;
        out[static_cast<std::size_t>(id)] = normalize(value);
    }

    if (count_banned(out) == vocab) fail("bans the entire vocabulary");
    return out;
}

std::vector<float> load_logit_bias_file(const std::filesystem::path& path, int vocab) {
    if (path.empty()) fail("empty path");
    if (vocab <= 0) fail("vocabulary must be positive");

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) fail("cannot open " + path.string());
    const std::streamoff size = in.tellg();
    if (size < 0) fail("cannot size " + path.string());
    in.seekg(0, std::ios::beg);

    const std::size_t binary_bytes = static_cast<std::size_t>(vocab) * sizeof(float);
    if (static_cast<std::size_t>(size) == binary_bytes) {
        std::vector<float> out(static_cast<std::size_t>(vocab), 0.0f);
        if (!in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(binary_bytes))) {
            fail("cannot read " + path.string());
        }
        for (float& v : out) v = normalize(v);
        if (count_banned(out) == vocab) fail("bans the entire vocabulary");
        return out;
    }

    std::string text(static_cast<std::size_t>(size), '\0');
    if (size > 0 && !in.read(text.data(), static_cast<std::streamsize>(size))) {
        fail("cannot read " + path.string());
    }
    return parse_logit_bias_text(text, vocab);
}

}  // namespace seppia::host