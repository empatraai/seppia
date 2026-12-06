#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::qwen4 {

struct LoopVisit {
    int layer = 0;
    int pass = 0;
    bool entry = false;
    int mixer = -1;
    bool capture_anchor = false;
    bool capture_exit = false;
    bool first_visit = false;
};

struct LoopMixer {
    int layer = 0;
    std::vector<float> norm;
    std::vector<uint16_t> mix_a;
    std::vector<uint16_t> mix_b;
    std::vector<float> gamma;
    std::vector<float> dkappa;
};

struct LoopAdapter {
    int passes = 3;
    int core_start = 12;
    int core_end = 28;
    int hc_count = 4;
    int hidden = 2048;
    int rank = 128;
    bool delta_rms_match = false;
    std::vector<int> mixer_layers;
    std::vector<float> entry_norm_a;
    std::vector<float> entry_norm_s;
    std::vector<uint16_t> entry_a;
    std::vector<uint16_t> entry_b;
    std::vector<float> entry_gm;
    std::vector<float> entry_gs;
    std::vector<LoopMixer> mixers;

    int stream_dim() const noexcept { return hc_count * hidden; }
    int entry_in_dim() const noexcept { return 2 * stream_dim(); }
    const LoopMixer* mixer_for(int layer) const noexcept;
};

std::optional<LoopAdapter> load_loop(const std::filesystem::path& dir);
std::vector<LoopVisit> loop_visits(const LoopAdapter& adapter, int num_layers);

void apply_entry_host(const LoopAdapter& adapter, int pass, std::span<const float> anchor,
                      std::span<const float> s_prev, std::span<float> h);
void apply_mixer_host(const LoopAdapter& adapter, int layer, int pass,
                      std::span<const float> m_src, std::span<float> h);

}  // namespace seppia::models::qwen4
