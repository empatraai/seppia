#include "l0_common.h"

#include "kernels/qwen4/loop.h"
#include "models/qwen4/loop.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace kloop = seppia::kernels::qwen4::loop;
namespace mloop = seppia::models::qwen4;

namespace {

constexpr int kHidden = 64;
constexpr int kHc = 4;
constexpr int kRank = 8;
constexpr int kRows = 3;
constexpr int kPasses = 2;
constexpr int kStream = kHidden * kHc;
constexpr int kInDim = 2 * kStream;

std::vector<uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<uint16_t> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        const __nv_bfloat16 v = __float2bfloat16(values[i]);
        std::memcpy(&out[i], &v, sizeof(uint16_t));
    }
    return out;
}

std::vector<float> bf16_floats(const std::vector<uint16_t>& bits) {
    std::vector<float> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        uint32_t wide = static_cast<uint32_t>(bits[i]) << 16;
        std::memcpy(&out[i], &wide, sizeof(float));
    }
    return out;
}

std::vector<__nv_bfloat16> bf16_dev(const std::vector<uint16_t>& bits) {
    std::vector<__nv_bfloat16> out(bits.size());
    std::memcpy(out.data(), bits.data(), bits.size() * sizeof(uint16_t));
    return out;
}

mloop::LoopAdapter make_adapter(LockGen& gen, bool folded_gates) {
    mloop::LoopAdapter adapter;
    adapter.passes = kPasses;
    adapter.core_start = 0;
    adapter.core_end = kPasses;
    adapter.hc_count = kHc;
    adapter.hidden = kHidden;
    adapter.rank = kRank;
    adapter.delta_rms_match = true;
    adapter.mixer_layers = {1};

    adapter.entry_norm_a = gen.vec(kStream, 0.05f);
    adapter.entry_norm_s = gen.vec(kStream, 0.05f);
    adapter.entry_a = bf16_bits(gen.vec_bf16(kInDim * kRank, 0.05f));
    adapter.entry_b = bf16_bits(gen.vec_bf16(kRank * kStream, 0.1f));
    adapter.entry_gm = gen.vec(kPasses * kStream, 0.01f);
    adapter.entry_gs = gen.vec(kPasses * kStream, folded_gates ? 0.2f : 0.1f);

    mloop::LoopMixer mixer;
    mixer.layer = 1;
    mixer.norm = gen.vec(kStream, 0.05f);
    mixer.mix_a = bf16_bits(gen.vec_bf16(kStream * kRank, 0.05f));
    mixer.mix_b = bf16_bits(gen.vec_bf16(kRank * kStream, 0.1f));
    mixer.gamma = gen.vec(kPasses * kStream, 0.02f);
    mixer.dkappa = gen.vec(kPasses * kStream, 0.01f, 1.0f);
    adapter.mixers.push_back(std::move(mixer));
    return adapter;
}

void check_close(const std::vector<float>& got, const std::vector<float>& want, float tol,
                 const char* what) {
    SEPPIA_TEST_EQ(got.size(), want.size());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) {
        max_err = std::max(max_err, std::fabs(got[i] - want[i]));
    }
    if (max_err > tol) {
        std::printf("%s: max abs error %.5f exceeds %.5f\n", what, max_err, tol);
        for (std::size_t i = 0; i < got.size() && i < 8; ++i) {
            std::printf("  [%zu] got %.6f want %.6f\n", i, got[i], want[i]);
        }
        std::size_t worst = 0;
        for (std::size_t i = 1; i < got.size(); ++i) {
            if (std::fabs(got[i] - want[i]) > std::fabs(got[worst] - want[worst])) worst = i;
        }
        std::printf("  worst [%zu] got %.6f want %.6f\n", worst, got[worst], want[worst]);
        SEPPIA_TEST_CHECK(max_err <= tol);
    }
}

void test_entry_parity() {
    LockGen gen(0x51EED);
    mloop::LoopAdapter adapter = make_adapter(gen, true);
    const std::vector<float> anchor_f = gen.vec_bf16(kRows * kStream, 0.5f, 1.0f);
    const std::vector<float> prev_f = gen.vec_bf16(kRows * kStream, 0.5f, 0.5f);

    std::vector<float> host_h = anchor_f;
    for (int row = 0; row < kRows; ++row) {
        const auto off = static_cast<std::size_t>(row) * kStream;
        std::span<const float> anchor_row(anchor_f.data() + off, kStream);
        std::span<const float> prev_row(prev_f.data() + off, kStream);
        std::span<float> h_row(host_h.data() + off, kStream);
        mloop::apply_entry_host(adapter, 1, anchor_row, prev_row, h_row);
    }

    GpuContext gpu;
    DeviceArray<__nv_bfloat16> anchor(bf16_dev(bf16_bits(anchor_f)));
    DeviceArray<__nv_bfloat16> prev(bf16_dev(bf16_bits(prev_f)));
    DeviceArray<__nv_bfloat16> out(kRows * kStream);
    const auto a = bf16_dev(adapter.entry_a);
    const auto b = bf16_dev(adapter.entry_b);
    DeviceArray<__nv_bfloat16> dev_a(a);
    DeviceArray<__nv_bfloat16> dev_b(b);
    DeviceArray<float> norm_a(adapter.entry_norm_a);
    DeviceArray<float> norm_s(adapter.entry_norm_s);
    DeviceArray<float> gs(adapter.entry_gs);
    DeviceArray<float> gm(adapter.entry_gm);
    DeviceArray<float> scratch(kRows * kStream);
    DeviceArray<float> mid(kRows * kRank);
    DeviceArray<float> rms(kRows * 4 * kHc);

    kloop::Entry args{};
    args.anchor = anchor.get();
    args.prev = prev.get();
    args.out = out.get();
    args.norm_a = norm_a.get();
    args.norm_s = norm_s.get();
    args.a = dev_a.get();
    args.b = dev_b.get();
    args.gs = gs.get() + kStream;
    args.gm = gm.get() + kStream;
    args.scratch = scratch.get();
    args.mid = mid.get();
    args.rms = rms.get();
    args.rows = kRows;
    args.hc = kHc;
    args.hidden = kHidden;
    args.rank = kRank;
    args.delta_rms_match = true;
    kloop::apply_entry(args, gpu.stream.get());
    gpu.sync();

    const std::vector<float> gpu_h = bf16_floats([&] {
        std::vector<uint16_t> bits(kRows * kStream);
        std::memcpy(bits.data(), out.download().data(), bits.size() * sizeof(uint16_t));
        return bits;
    }());
    std::printf("anchor:");
    for (int i = 0; i < 8; ++i) std::printf(" %.5f", anchor_f[static_cast<std::size_t>(i)]);
    std::printf("\nhost  :");
    for (int i = 0; i < 8; ++i) std::printf(" %.5f", host_h[static_cast<std::size_t>(i)]);
    std::printf("\ngpu   :");
    for (int i = 0; i < 8; ++i) std::printf(" %.5f", gpu_h[static_cast<std::size_t>(i)]);
    std::printf("\nprev  :");
    for (int i = 0; i < 8; ++i) std::printf(" %.5f", prev_f[static_cast<std::size_t>(i)]);
    const std::vector<float> rr = rms.download();
    std::printf("\nrms_a :");
    for (int s2 = 0; s2 < kHc; ++s2) std::printf(" %.5f", rr[static_cast<std::size_t>(s2)]);
    std::printf(" rms_s:");
    for (int s2 = 0; s2 < kHc; ++s2) std::printf(" %.5f", rr[static_cast<std::size_t>(kHc + s2)]);
    std::printf(" rms_d:");
    for (int s2 = 0; s2 < kHc; ++s2) std::printf(" %.5f", rr[static_cast<std::size_t>(2 * kHc + s2)]);
    std::printf(" rms_ns:");
    for (int s2 = 0; s2 < kHc; ++s2) std::printf(" %.5f", rr[static_cast<std::size_t>(3 * kHc + s2)]);
    std::printf("\ngs    :");
    for (int i = 0; i < 4; ++i) std::printf(" %.5f", adapter.entry_gs[static_cast<std::size_t>(kStream + i)]);
    std::printf(" gm:");
    for (int i = 0; i < 4; ++i) std::printf(" %.5f", adapter.entry_gm[static_cast<std::size_t>(kStream + i)]);
    std::printf("\n");
    check_close(gpu_h, host_h, 0.05f, "entry");
}

void test_mixer_parity() {
    LockGen gen(0x51EEF);
    mloop::LoopAdapter adapter = make_adapter(gen, true);
    const std::vector<float> m_prev_f = gen.vec_bf16(kRows * kStream, 0.5f, 0.5f);
    const std::vector<float> x_f = gen.vec_bf16(kRows * kStream, 0.5f, 1.0f);

    std::vector<float> host_h = x_f;
    for (int row = 0; row < kRows; ++row) {
        const auto off = static_cast<std::size_t>(row) * kStream;
        std::span<const float> prev_row(m_prev_f.data() + off, kStream);
        std::span<float> h_row(host_h.data() + off, kStream);
        mloop::apply_mixer_host(adapter, 1, 1, prev_row, h_row);
    }

    const mloop::LoopMixer& mixer = adapter.mixers.front();
    GpuContext gpu;
    DeviceArray<__nv_bfloat16> src(bf16_dev(bf16_bits(m_prev_f)));
    DeviceArray<__nv_bfloat16> out(bf16_dev(bf16_bits(x_f)));
    const auto a = bf16_dev(mixer.mix_a);
    const auto b = bf16_dev(mixer.mix_b);
    DeviceArray<__nv_bfloat16> dev_a(a);
    DeviceArray<__nv_bfloat16> dev_b(b);
    DeviceArray<float> norm(mixer.norm);
    DeviceArray<float> gamma(mixer.gamma);
    DeviceArray<float> dkappa(mixer.dkappa);
    DeviceArray<float> scratch(kRows * kStream);
    DeviceArray<float> mid(kRows * kRank);
    DeviceArray<float> rms(kRows * 4 * kHc);

    kloop::Mixer args{};
    args.src = src.get();
    args.out = out.get();
    args.norm = norm.get();
    args.a = dev_a.get();
    args.b = dev_b.get();
    args.gamma = gamma.get() + kStream;
    args.dkappa = dkappa.get() + kStream;
    args.scratch = scratch.get();
    args.mid = mid.get();
    args.rms = rms.get();
    args.rows = kRows;
    args.hc = kHc;
    args.hidden = kHidden;
    args.rank = kRank;
    args.delta_rms_match = true;
    kloop::apply_mixer(args, gpu.stream.get());
    gpu.sync();

    const std::vector<float> gpu_h = bf16_floats([&] {
        std::vector<uint16_t> bits(kRows * kStream);
        std::memcpy(bits.data(), out.download().data(), bits.size() * sizeof(uint16_t));
        return bits;
    }());
    check_close(gpu_h, host_h, 0.05f, "mixer");
}

void test_zero_gates_identity() {
    LockGen gen(0x51EF0);
    mloop::LoopAdapter adapter = make_adapter(gen, true);
    std::fill(adapter.entry_gs.begin(), adapter.entry_gs.end(), 0.0f);
    std::fill(adapter.entry_gm.begin(), adapter.entry_gm.end(), 0.0f);
    std::fill(adapter.mixers.front().gamma.begin(), adapter.mixers.front().gamma.end(), 0.0f);
    std::fill(adapter.mixers.front().dkappa.begin(), adapter.mixers.front().dkappa.end(), 1.0f);

    const std::vector<float> anchor_f = gen.vec_bf16(kRows * kStream, 0.5f, 1.0f);
    const std::vector<float> prev_f = gen.vec_bf16(kRows * kStream, 0.5f, 0.5f);

    GpuContext gpu;
    DeviceArray<__nv_bfloat16> anchor(bf16_dev(bf16_bits(anchor_f)));
    DeviceArray<__nv_bfloat16> prev(bf16_dev(bf16_bits(prev_f)));
    DeviceArray<__nv_bfloat16> out(bf16_dev(bf16_bits(anchor_f)));
    const auto a = bf16_dev(adapter.entry_a);
    const auto b = bf16_dev(adapter.entry_b);
    DeviceArray<__nv_bfloat16> dev_a(a);
    DeviceArray<__nv_bfloat16> dev_b(b);
    DeviceArray<float> norm_a(adapter.entry_norm_a);
    DeviceArray<float> norm_s(adapter.entry_norm_s);
    DeviceArray<float> gs(adapter.entry_gs);
    DeviceArray<float> gm(adapter.entry_gm);
    DeviceArray<float> scratch(kRows * kStream);
    DeviceArray<float> mid(kRows * kRank);
    DeviceArray<float> rms(kRows * 4 * kHc);

    kloop::Entry args{};
    args.anchor = anchor.get();
    args.prev = prev.get();
    args.out = out.get();
    args.norm_a = norm_a.get();
    args.norm_s = norm_s.get();
    args.a = dev_a.get();
    args.b = dev_b.get();
    args.gs = gs.get() + kStream;
    args.gm = gm.get() + kStream;
    args.scratch = scratch.get();
    args.mid = mid.get();
    args.rms = rms.get();
    args.rows = kRows;
    args.hc = kHc;
    args.hidden = kHidden;
    args.rank = kRank;
    args.delta_rms_match = true;
    kloop::apply_entry(args, gpu.stream.get());
    gpu.sync();
    check_close(bf16_floats([&] {
                    std::vector<uint16_t> bits(kRows * kStream);
                    std::memcpy(bits.data(), out.download().data(), bits.size() * sizeof(uint16_t));
                    return bits;
                }()),
                anchor_f, 0.01f, "entry identity");
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_qwen4_loop", [] {
        test_entry_parity();
        test_mixer_parity();
        test_zero_gates_identity();
    });
}