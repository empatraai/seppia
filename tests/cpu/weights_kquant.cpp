#include "models/common/nvfp4_reorder.h"
#include "test_support.h"
#include "weights/kquant_host.h"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using namespace seppia;

std::vector<float> random_row(int cols, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> row(static_cast<std::size_t>(cols));
    for (float& v : row) v = dist(rng);
    return row;
}

std::vector<float> roundtrip(weights::DenseFormat fmt, const std::vector<float>& row, int cols) {
    const std::size_t row_bytes = weights::kquant_row_bytes(fmt, cols);
    std::vector<std::uint8_t> packed(row_bytes * 1);
    weights::quantize_kquant_rows(fmt, row.data(), 1, cols, packed.data());
    std::vector<float> out(static_cast<std::size_t>(cols));
    model::dequant_row_f32(weights::Storage::q6_k, packed.data(), cols, out.data());
    return out;
}

void test_row_bytes() {
    SEPPIA_TEST_EQ(weights::kquant_row_bytes(weights::DenseFormat::q6_k, 2048), std::size_t{1680});
    SEPPIA_TEST_EQ(weights::kquant_row_bytes(weights::DenseFormat::q6_k, 256), std::size_t{210});
    SEPPIA_TEST_EQ(weights::kquant_row_bytes(weights::DenseFormat::q6_k, 100), std::size_t{0});
}

void test_q6_k_accuracy() {
    constexpr int cols = 512;
    const std::vector<float> row = random_row(cols, 20261208u);
    const std::vector<float> out = roundtrip(weights::DenseFormat::q6_k, row, cols);
    SEPPIA_TEST_EQ(out.size(), row.size());

    double sum_sq = 0.0;
    float max_err = 0.0f;
    float max_abs = 0.0f;
    for (std::size_t i = 0; i < row.size(); ++i) {
        const float err = std::abs(out[i] - row[i]);
        max_err = std::max(max_err, err);
        max_abs = std::max(max_abs, std::abs(row[i]));
        sum_sq += static_cast<double>(err) * err;
    }
    const double rmse = std::sqrt(sum_sq / static_cast<double>(row.size()));
    SEPPIA_TEST_CHECK(max_err <= max_abs / 20.0f);
    SEPPIA_TEST_CHECK(rmse <= static_cast<double>(max_abs) / 100.0);
}

void test_q6_k_degenerate_rows() {
    constexpr int cols = 256;
    std::vector<float> zeros(cols, 0.0f);
    const std::vector<float> out_zero = roundtrip(weights::DenseFormat::q6_k, zeros, cols);
    for (float v : out_zero) SEPPIA_TEST_NEAR(v, 0.0f, 1e-6f);

    std::vector<float> constant(cols, 0.75f);
    const std::vector<float> out_const = roundtrip(weights::DenseFormat::q6_k, constant, cols);
    for (float v : out_const) SEPPIA_TEST_NEAR(v, 0.75f, 0.75f / 30.0f);
}

void test_q6_k_outlier() {
    constexpr int cols = 256;
    std::vector<float> row(cols, 0.01f);
    row[37] = 9.5f;
    const std::vector<float> out = roundtrip(weights::DenseFormat::q6_k, row, cols);
    SEPPIA_TEST_NEAR(out[37], 9.5f, 9.5f / 30.0f);
    SEPPIA_TEST_NEAR(out[0], 0.01f, 0.01f);
}

void test_q6_k_multi_row() {
    constexpr int rows = 3;
    constexpr int cols = 256;
    std::vector<float> rows_data(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        const std::vector<float> row = random_row(cols, 100u + static_cast<uint32_t>(r), 0.5f);
        std::copy(row.begin(), row.end(), rows_data.begin() + static_cast<std::ptrdiff_t>(r) * cols);
    }
    const std::size_t row_bytes = weights::kquant_row_bytes(weights::DenseFormat::q6_k, cols);
    std::vector<std::uint8_t> packed(static_cast<std::size_t>(rows) * row_bytes);
    weights::quantize_kquant_rows(weights::DenseFormat::q6_k, rows_data.data(), rows, cols,
                                  packed.data());
    for (int r = 0; r < rows; ++r) {
        std::vector<float> out(static_cast<std::size_t>(cols));
        model::dequant_row_f32(weights::Storage::q6_k,
                               packed.data() + static_cast<std::ptrdiff_t>(r) * row_bytes, cols,
                               out.data());
        const float* src = rows_data.data() + static_cast<std::ptrdiff_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            SEPPIA_TEST_CHECK(std::abs(out[static_cast<std::size_t>(c)] - src[c]) <= 0.1f);
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("weights_kquant", [] {
        test_row_bytes();
        test_q6_k_accuracy();
        test_q6_k_degenerate_rows();
        test_q6_k_outlier();
        test_q6_k_multi_row();
    });
}