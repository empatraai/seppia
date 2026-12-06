#include "models/qwen4/loop.h"

#include "core/host/check.h"
#include "core/host/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>

namespace seppia::models::qwen4 {
namespace {

std::vector<float> read_f32(const safetensors::File& file, const std::string& name) {
    return file.read_f32(name);
}

std::vector<uint16_t> read_bf16(const safetensors::File& file, const std::string& name) {
    const safetensors::TensorInfo& info = file.require(name);
    std::vector<uint16_t> out(info.numel());
    file.read_bytes(name, out.data(), out.size() * sizeof(uint16_t));
    return out;
}

}  // namespace

const LoopMixer* LoopAdapter::mixer_for(int layer) const noexcept {
    for (const LoopMixer& mixer : mixers) {
        if (mixer.layer == layer) return &mixer;
    }
    return nullptr;
}

std::optional<LoopAdapter> load_loop(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return std::nullopt;

    fs::path meta_path;
    fs::path weights_path;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.size() > 5 && name.ends_with(".json") && meta_path.empty()) meta_path = entry.path();
        if (name.size() > 12 && name.ends_with(".safetensors")) weights_path = entry.path();
    }
    if (meta_path.empty() || weights_path.empty()) return std::nullopt;

    std::ifstream meta_in(meta_path);
    if (!meta_in) return std::nullopt;
    const nlohmann::json meta = nlohmann::json::parse(meta_in);
    const auto get_int = [&meta](const char* key, int fallback) {
        const auto it = meta.find(key);
        return it != meta.end() && it->is_number_integer() ? it->get<int>() : fallback;
    };

    LoopAdapter adapter;
    adapter.passes = std::max(1, get_int("num_passes", 3));
    adapter.core_start = get_int("core_start", 0);
    adapter.core_end = get_int("core_end", 0);
    adapter.hc_count = get_int("hc_count", 4);
    adapter.hidden = get_int("hidden_size", 2048);
    adapter.rank = get_int("entry_rank", get_int("mixer_rank", 128));
    adapter.delta_rms_match = meta.value("delta_rms_match", false);
    if (meta.contains("mixer_layers") && meta["mixer_layers"].is_array()) {
        for (const auto& layer : meta["mixer_layers"]) adapter.mixer_layers.push_back(layer.get<int>());
    }
    if (adapter.core_start >= adapter.core_end || adapter.hc_count <= 0 || adapter.hidden <= 0 ||
        adapter.rank <= 0) {
        return std::nullopt;
    }

    const safetensors::File file(weights_path);
    const int stream = adapter.stream_dim();
    adapter.entry_norm_a = read_f32(file, "workspace_entry.norm_a.weight");
    adapter.entry_norm_s = read_f32(file, "workspace_entry.norm_s.weight");
    adapter.entry_a = read_bf16(file, "workspace_entry.entry_a_t");
    adapter.entry_b = read_bf16(file, "workspace_entry.entry_b_t");
    adapter.entry_gm.resize(static_cast<std::size_t>(adapter.passes) * stream);
    adapter.entry_gs.resize(static_cast<std::size_t>(adapter.passes) * stream);
    for (int pass = 1; pass < adapter.passes; ++pass) {
        const std::string prefix = "pass." + std::to_string(pass) + ".workspace_entry.";
        std::vector<float> gm = read_f32(file, prefix + "gm");
        std::vector<float> gs = read_f32(file, prefix + "gs_tanh");
        std::copy(gm.begin(), gm.end(),
                  adapter.entry_gm.begin() + static_cast<std::ptrdiff_t>(pass) * stream);
        std::copy(gs.begin(), gs.end(),
                  adapter.entry_gs.begin() + static_cast<std::ptrdiff_t>(pass) * stream);
    }

    for (const int layer : adapter.mixer_layers) {
        LoopMixer mixer;
        mixer.layer = layer;
        mixer.norm = read_f32(file, "mixer." + std::to_string(layer) + ".norm.weight");
        mixer.mix_a = read_bf16(file, "mixer." + std::to_string(layer) + ".mix_a_t");
        mixer.mix_b = read_bf16(file, "mixer." + std::to_string(layer) + ".mix_b_t");
        mixer.gamma.resize(static_cast<std::size_t>(adapter.passes) * stream);
        mixer.dkappa.resize(static_cast<std::size_t>(adapter.passes) * stream);
        for (int pass = 1; pass < adapter.passes; ++pass) {
            const std::string prefix =
                "pass." + std::to_string(pass) + ".mixer." + std::to_string(layer) + ".";
            std::vector<float> gamma = read_f32(file, prefix + "gamma");
            std::vector<float> dkappa = read_f32(file, prefix + "one_plus_dkappa");
            std::copy(gamma.begin(), gamma.end(),
                      mixer.gamma.begin() + static_cast<std::ptrdiff_t>(pass) * stream);
            std::copy(dkappa.begin(), dkappa.end(),
                      mixer.dkappa.begin() + static_cast<std::ptrdiff_t>(pass) * stream);
        }
        adapter.mixers.push_back(std::move(mixer));
    }

    const std::size_t expect_a = static_cast<std::size_t>(adapter.rank) *
                                 static_cast<std::size_t>(adapter.entry_in_dim());
    const std::size_t expect_b =
        static_cast<std::size_t>(adapter.rank) * static_cast<std::size_t>(stream);
    if (adapter.entry_a.size() != expect_a || adapter.entry_b.size() != expect_b) {
        return std::nullopt;
    }
    if (adapter.entry_norm_a.size() != static_cast<std::size_t>(stream) ||
        adapter.entry_norm_s.size() != static_cast<std::size_t>(stream)) {
        return std::nullopt;
    }
    return adapter;
}

std::vector<LoopVisit> loop_visits(const LoopAdapter& adapter, int num_layers) {
    std::vector<LoopVisit> visits;
    if (adapter.core_end > num_layers) return visits;

    LoopVisit visit;
    for (int layer = 0; layer < adapter.core_start; ++layer) {
        visit.layer = layer;
        visit.pass = 0;
        visit.entry = false;
        visit.mixer = -1;
        visit.capture_anchor = false;
        visit.capture_exit = false;
        visits.push_back(visit);
    }

    for (int pass = 0; pass < adapter.passes; ++pass) {
        for (int layer = adapter.core_start; layer < adapter.core_end; ++layer) {
            visit.layer = layer;
            visit.pass = pass;
            visit.entry = pass > 0 && layer == adapter.core_start;
            visit.mixer = pass > 0 && adapter.mixer_for(layer) != nullptr ? layer : -1;
            visit.capture_anchor = pass == 0 && layer == adapter.core_start;
            visit.capture_exit = layer == adapter.core_end - 1;
            visits.push_back(visit);
        }
    }

    for (int layer = adapter.core_end; layer < num_layers; ++layer) {
        visit.layer = layer;
        visit.pass = adapter.passes - 1;
        visit.entry = false;
        visit.mixer = -1;
        visit.capture_anchor = false;
        visit.capture_exit = false;
        visits.push_back(visit);
    }
    return visits;
}

}  // namespace seppia::models::qwen4
