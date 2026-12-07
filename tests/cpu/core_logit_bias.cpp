#include "core/host/logit_bias.h"
#include "test_support.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <vector>

namespace {

using namespace seppia;

void test_text_parse() {
    const std::vector<float> bias = host::parse_logit_bias_text("0:-100, 5:-2.5\n9:3", 12);
    SEPPIA_TEST_EQ(bias.size(), std::size_t{12});
    SEPPIA_TEST_CHECK(std::isinf(bias[0]) && bias[0] < 0.0f);
    SEPPIA_TEST_NEAR(bias[5], -2.5f, 1e-6f);
    SEPPIA_TEST_NEAR(bias[9], 3.0f, 1e-6f);
    SEPPIA_TEST_NEAR(bias[1], 0.0f, 1e-6f);
}

void test_text_rejects() {
    SEPPIA_TEST_THROWS(host::parse_logit_bias_text("0", 4), std::runtime_error);
    SEPPIA_TEST_THROWS(host::parse_logit_bias_text("4:1", 4), std::runtime_error);
    SEPPIA_TEST_THROWS(host::parse_logit_bias_text("0:1,0:2", 4), std::runtime_error);
    SEPPIA_TEST_THROWS(host::parse_logit_bias_text("0:nan", 4), std::runtime_error);
    SEPPIA_TEST_THROWS(host::parse_logit_bias_text("0:1e999", 4), std::runtime_error);
}

void test_all_banned_rejected() {
    SEPPIA_TEST_THROWS(host::parse_logit_bias_text("0:-100,1:-100,2:-100,3:-100", 4),
                       std::runtime_error);
}

void test_binary_roundtrip() {
    test::TempDir dir("logit_bias");
    constexpr int vocab = 8;
    std::vector<float> table(vocab, 0.0f);
    table[2] = -100.0f;
    table[6] = -1.25f;
    const std::filesystem::path path = dir.child("guard.f32");
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(table.data()),
                  static_cast<std::streamsize>(table.size() * sizeof(float)));
    }
    const std::vector<float> loaded = host::load_logit_bias_file(path, vocab);
    SEPPIA_TEST_EQ(loaded.size(), std::size_t{vocab});
    SEPPIA_TEST_CHECK(std::isinf(loaded[2]) && loaded[2] < 0.0f);
    SEPPIA_TEST_NEAR(loaded[6], -1.25f, 1e-6f);
}

void test_binary_size_mismatch_is_text() {
    test::TempDir dir("logit_bias");
    const std::filesystem::path path = dir.child("guard.bin");
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "1:-100,3:-0.5";
    }
    const std::vector<float> loaded = host::load_logit_bias_file(path, 4);
    SEPPIA_TEST_CHECK(std::isinf(loaded[1]) && loaded[1] < 0.0f);
    SEPPIA_TEST_NEAR(loaded[3], -0.5f, 1e-6f);
}

void test_missing_file_rejected() {
    SEPPIA_TEST_THROWS(host::load_logit_bias_file("/nonexistent/logit-bias.f32", 4),
                       std::runtime_error);
}

}  // namespace

int main() {
    test_text_parse();
    test_text_rejects();
    test_all_banned_rejected();
    test_binary_roundtrip();
    test_binary_size_mismatch_is_text();
    test_missing_file_rejected();
    return 0;
}