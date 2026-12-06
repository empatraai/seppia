#include "models/qwen4/loop.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
};

void write_safetensors(const fs::path& path, const std::vector<TensorSpec>& specs,
                       const std::map<std::string, float>& fill = {}) {
    nlohmann::json header;
    std::size_t offset = 0;
    std::vector<std::byte> payload;
    for (const TensorSpec& spec : specs) {
        std::size_t elements = 1;
        for (int64_t dim : spec.shape) elements *= static_cast<std::size_t>(dim);
        const std::size_t width = spec.dtype == "F32" ? 4 : 2;
        const std::size_t bytes = elements * width;
        header[spec.name] = {{"dtype", spec.dtype},
                             {"shape", spec.shape},
                             {"data_offsets", {offset, offset + bytes}}};
        payload.resize(offset + bytes);
        std::memset(payload.data() + offset, 0, bytes);
        const auto it = fill.find(spec.name);
        if (spec.dtype == "F32" && it != fill.end()) {
            float* dst = reinterpret_cast<float*>(payload.data() + offset);
            for (std::size_t i = 0; i < elements; ++i) dst[i] = it->second;
        }
        offset += bytes;
    }
    const std::string json = header.dump();
    std::ofstream out(path, std::ios::binary);
    const uint64_t header_bytes = json.size();
    out.write(reinterpret_cast<const char*>(&header_bytes), 8);
    out.write(json.data(), static_cast<std::streamsize>(json.size()));
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
}

fs::path make_adapter(std::map<std::string, float> fill = {}) {
    fill.try_emplace("pass.1.mixer.3.one_plus_dkappa", 1.0f);
    const fs::path dir = fs::temp_directory_path() / "seppia_loop_adapter_test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::ofstream(dir / "meta.json")
        << R"({"num_passes":2,"core_start":2,"core_end":4,"hc_count":2,"hidden_size":4,)"
           R"("entry_rank":2,"mixer_rank":2,"delta_rms_match":true,"mixer_layers":[3]})";
    write_safetensors(dir / "adapter.safetensors",
                      {
                          {"workspace_entry.norm_a.weight", "F32", {2, 4}},
                          {"workspace_entry.norm_s.weight", "F32", {2, 4}},
                          {"workspace_entry.entry_a_t", "BF16", {16, 2}},
                          {"workspace_entry.entry_b_t", "BF16", {8, 2}},
                          {"pass.1.workspace_entry.gm", "F32", {2, 4}},
                          {"pass.1.workspace_entry.gs_tanh", "F32", {2, 4}},
                          {"mixer.3.norm.weight", "F32", {2, 4}},
                          {"mixer.3.mix_a_t", "BF16", {8, 2}},
                          {"mixer.3.mix_b_t", "BF16", {2, 8}},
                          {"pass.1.mixer.3.gamma", "F32", {2, 4}},
                          {"pass.1.mixer.3.one_plus_dkappa", "F32", {2, 4}},
                      },
                      fill);
    return dir;
}

void test_load_adapter() {
    const fs::path dir = make_adapter();
    const auto adapter = seppia::models::qwen4::load_loop(dir);
    SEPPIA_TEST_CHECK(adapter.has_value());
    SEPPIA_TEST_EQ(adapter->passes, 2);
    SEPPIA_TEST_EQ(adapter->core_start, 2);
    SEPPIA_TEST_EQ(adapter->core_end, 4);
    SEPPIA_TEST_EQ(adapter->stream_dim(), 8);
    SEPPIA_TEST_EQ(adapter->entry_in_dim(), 16);
    SEPPIA_TEST_EQ(adapter->entry_a.size(), std::size_t{32});
    SEPPIA_TEST_EQ(adapter->entry_b.size(), std::size_t{16});
    SEPPIA_TEST_EQ(adapter->mixers.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(adapter->mixer_for(3) != nullptr);
    SEPPIA_TEST_CHECK(adapter->mixer_for(2) == nullptr);
    fs::remove_all(dir);
}

void test_visit_plan() {
    const fs::path dir = make_adapter();
    const auto adapter = seppia::models::qwen4::load_loop(dir);
    SEPPIA_TEST_CHECK(adapter.has_value());
    const auto visits = seppia::models::qwen4::loop_visits(*adapter, 6);
    SEPPIA_TEST_EQ(visits.size(), std::size_t{8});

    SEPPIA_TEST_EQ(visits[0].layer, 0);
    SEPPIA_TEST_EQ(visits[0].pass, 0);
    SEPPIA_TEST_EQ(visits[2].layer, 2);
    SEPPIA_TEST_CHECK(visits[2].capture_anchor);
    SEPPIA_TEST_CHECK(visits[2].first_visit);
    SEPPIA_TEST_CHECK(!visits[2].entry);
    SEPPIA_TEST_EQ(visits[3].layer, 3);
    SEPPIA_TEST_CHECK(visits[3].capture_exit);

    SEPPIA_TEST_EQ(visits[4].layer, 2);
    SEPPIA_TEST_EQ(visits[4].pass, 1);
    SEPPIA_TEST_CHECK(visits[4].entry);
    SEPPIA_TEST_CHECK(!visits[4].first_visit);
    SEPPIA_TEST_CHECK(!visits[4].capture_anchor);
    SEPPIA_TEST_EQ(visits[5].layer, 3);
    SEPPIA_TEST_EQ(visits[5].pass, 1);
    SEPPIA_TEST_EQ(visits[5].mixer, 3);
    SEPPIA_TEST_CHECK(visits[5].capture_exit);

    SEPPIA_TEST_EQ(visits[6].layer, 4);
    SEPPIA_TEST_EQ(visits[6].pass, 1);
    SEPPIA_TEST_CHECK(visits[6].first_visit);
    SEPPIA_TEST_EQ(visits[7].layer, 5);
    fs::remove_all(dir);
}


void test_zero_gates_are_identity() {
    const fs::path dir = make_adapter();
    auto adapter = seppia::models::qwen4::load_loop(dir);
    SEPPIA_TEST_CHECK(adapter.has_value());
    const int stream = adapter->stream_dim();

    std::vector<float> anchor(static_cast<std::size_t>(stream));
    std::vector<float> s_prev(static_cast<std::size_t>(stream));
    for (int i = 0; i < stream; ++i) {
        anchor[static_cast<std::size_t>(i)] = 0.5f + 0.01f * static_cast<float>(i);
        s_prev[static_cast<std::size_t>(i)] = -0.25f + 0.02f * static_cast<float>(i);
    }

    std::vector<float> h = anchor;
    seppia::models::qwen4::apply_entry_host(*adapter, 1, anchor, s_prev, h);
    for (int i = 0; i < stream; ++i) SEPPIA_TEST_CHECK(std::abs(h[static_cast<std::size_t>(i)] -
                                                               anchor[static_cast<std::size_t>(i)]) < 1e-5f);

    std::vector<float> mixed = anchor;
    seppia::models::qwen4::apply_mixer_host(*adapter, 3, 1, s_prev, mixed);
    for (int i = 0; i < stream; ++i) SEPPIA_TEST_CHECK(std::abs(mixed[static_cast<std::size_t>(i)] -
                                                                anchor[static_cast<std::size_t>(i)]) < 1e-5f);
    fs::remove_all(dir);
}

void test_folded_gate_semantics() {
    const fs::path dir = make_adapter({{"pass.1.workspace_entry.gs_tanh", 0.5f},
                                       {"pass.1.mixer.3.gamma", 0.5f},
                                       {"pass.1.mixer.3.one_plus_dkappa", 1.25f}});
    auto adapter = seppia::models::qwen4::load_loop(dir);
    SEPPIA_TEST_CHECK(adapter.has_value());
    const int stream = adapter->stream_dim();
    const int hidden = adapter->hidden;

    std::vector<float> anchor(static_cast<std::size_t>(stream));
    std::vector<float> s_prev(static_cast<std::size_t>(stream));
    for (int i = 0; i < stream; ++i) {
        anchor[static_cast<std::size_t>(i)] = 0.5f + 0.01f * static_cast<float>(i);
        s_prev[static_cast<std::size_t>(i)] = -0.25f + 0.02f * static_cast<float>(i);
    }

    const auto stream_rms = [](const std::vector<float>& x, int s) {
        double sum = 0.0;
        for (int d = 0; d < 4; ++d) {
            const float v = x[static_cast<std::size_t>(s * 4 + d)];
            sum += static_cast<double>(v) * v;
        }
        return std::sqrt(static_cast<float>(sum / 4.0f) + 1e-6f);
    };

    std::vector<float> h = anchor;
    seppia::models::qwen4::apply_entry_host(*adapter, 1, anchor, s_prev, h);
    for (int s = 0; s < 2; ++s) {
        const float rms_s = stream_rms(s_prev, s);
        const float rms_a = stream_rms(anchor, s);
        std::vector<float> ns(4);
        for (int d = 0; d < 4; ++d) ns[static_cast<std::size_t>(d)] = s_prev[static_cast<std::size_t>(s * 4 + d)] / rms_s;
        const float rms_ns = stream_rms(ns, 0);
        for (int d = 0; d < 4; ++d) {
            const auto idx = static_cast<std::size_t>(s * 4 + d);
            const float s_hat = ns[static_cast<std::size_t>(d)] * (rms_a / rms_ns);
            SEPPIA_TEST_CHECK(std::abs(h[idx] - (anchor[idx] + 0.5f * (s_hat - anchor[idx]))) < 1e-5f);
        }
    }
    (void)hidden;

    std::vector<float> mixed = anchor;
    seppia::models::qwen4::apply_mixer_host(*adapter, 3, 1, s_prev, mixed);
    for (int i = 0; i < stream; ++i) {
        SEPPIA_TEST_CHECK(std::abs(mixed[static_cast<std::size_t>(i)] -
                                   1.25f * anchor[static_cast<std::size_t>(i)]) < 1e-5f);
    }
    fs::remove_all(dir);
}

}  // namespace

int main() {
    return seppia::test::run("models_loop", [] {
        test_load_adapter();
        test_visit_plan();
        test_zero_gates_are_identity();
        test_folded_gate_semantics();
    });
}
