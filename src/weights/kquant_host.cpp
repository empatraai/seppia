#include "weights/kquant_host.h"

#include "core/host/convert.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace seppia::weights {
namespace {

constexpr int k_qk_k = 256;
constexpr int k_q6_k_block_bytes = 210;

float sub_block_max(const float* x, int n) noexcept {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) m = std::max(m, std::abs(x[i]));
    return m;
}

void quantize_q6_k_block(const float* xb, std::uint8_t* out) noexcept {
    float sub_max[16];
    float row_max = 0.0f;
    for (int j = 0; j < 16; ++j) {
        sub_max[j] = sub_block_max(xb + 16 * j, 16);
        row_max = std::max(row_max, sub_max[j]);
    }

    const float d = row_max > 0.0f ? row_max / (32.0f * 127.0f) : 0.0f;
    const float inv_d = d > 0.0f ? 1.0f / d : 0.0f;
    std::int8_t scales[16];
    for (int j = 0; j < 16; ++j) {
        const int scale = static_cast<int>(std::lround(sub_max[j] * inv_d));
        scales[j] = static_cast<std::int8_t>(std::clamp(scale, row_max > 0.0f ? 1 : 0, 127));
    }

    std::memset(out, 0, k_q6_k_block_bytes);
    for (int i = 0; i < k_qk_k; ++i) {
        const float step = d * static_cast<float>(scales[i >> 4]);
        const int q = step > 0.0f
                          ? std::clamp(static_cast<int>(std::lround(xb[i] / step)) + 32, 0, 63)
                          : 32;
        const int half = i >> 7;
        const int within = i & 127;
        const int quad = within >> 5;
        const int lane = within & 31;
        const int ql_off = half * 64 + ((quad & 1) ? 32 : 0) + lane;
        const auto low4 = static_cast<std::uint8_t>(q & 0x0F);
        out[ql_off] |= quad < 2 ? low4 : static_cast<std::uint8_t>(low4 << 4);
        const int qh_off = 128 + half * 32 + lane;
        out[qh_off] |= static_cast<std::uint8_t>((q >> 4) << (2 * quad));
    }
    for (int j = 0; j < 16; ++j) out[192 + j] = static_cast<std::uint8_t>(scales[j]);
    const std::uint16_t d_bits = f32_to_f16(d);
    std::memcpy(out + 208, &d_bits, sizeof(d_bits));
}

}  // namespace

bool is_kquant(DenseFormat format) noexcept { return format == DenseFormat::q6_k; }

std::size_t kquant_row_bytes(DenseFormat format, int cols) noexcept {
    if (cols <= 0 || (cols % k_qk_k) != 0) return 0;
    switch (format) {
        case DenseFormat::q6_k:
            return static_cast<std::size_t>(cols / k_qk_k) * k_q6_k_block_bytes;
        default:
            return 0;
    }
}

void quantize_kquant_rows(DenseFormat format, const float* src, int rows, int cols,
                          std::uint8_t* dst) {
    const std::size_t row_bytes = kquant_row_bytes(format, cols);
    if (row_bytes == 0 || src == nullptr || dst == nullptr) return;

    auto quantize_rows = [&](int begin, int end) {
        for (int r = begin; r < end; ++r) {
            const float* row = src + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
            std::uint8_t* out = dst + static_cast<std::size_t>(r) * row_bytes;
            for (int b = 0; b < cols / k_qk_k; ++b) {
                quantize_q6_k_block(row + b * k_qk_k,
                                    out + static_cast<std::size_t>(b) * k_q6_k_block_bytes);
            }
        }
    };

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const int chunks = static_cast<int>(std::min<unsigned>(hw, static_cast<unsigned>(rows)));
    if (chunks <= 1) {
        quantize_rows(0, rows);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(chunks));
    const int per = (rows + chunks - 1) / chunks;
    for (int c = 0; c < chunks; ++c) {
        const int begin = c * per;
        const int end = std::min(rows, begin + per);
        if (begin >= end) break;
        workers.emplace_back(quantize_rows, begin, end);
    }
    for (std::thread& t : workers) t.join();
}

}