#pragma once

#include <cstddef>
#include <filesystem>
#include <string_view>
#include <vector>

namespace seppia::host {

inline constexpr float k_logit_bias_ban = -100.0f;

std::vector<float> parse_logit_bias_text(std::string_view text, int vocab);
std::vector<float> load_logit_bias_file(const std::filesystem::path& path, int vocab);

}