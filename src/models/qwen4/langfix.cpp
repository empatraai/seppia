#include "models/qwen4/langfix.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/os.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_header_bytes = 4 + 4 * sizeof(std::uint32_t) + 4 * sizeof(float);
constexpr int k_max_rows = 64;

void read_bytes(std::ifstream& in, void* dst, std::size_t bytes, const char* what) {
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    SEPPIA_CHECK(in.gcount() == static_cast<std::streamsize>(bytes),
                 std::string("langfix: truncated file at ") + what);
}

}  // namespace

std::unique_ptr<Langfix> Langfix::load(const std::filesystem::path& path, Stream stream) {
    std::ifstream in(path, std::ios::binary);
    SEPPIA_CHECK(in.good(), "langfix: cannot open " + path.string());
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    in.seekg(0, std::ios::beg);
    SEPPIA_CHECK(size >= static_cast<std::streamoff>(k_header_bytes), "langfix: file too small");

    char magic[4] = {};
    read_bytes(in, magic, sizeof(magic), "magic");
    SEPPIA_CHECK(std::memcmp(magic, "LFIX", 4) == 0, "langfix: bad magic in " + path.string());

    std::uint32_t header[4] = {};
    read_bytes(in, header, sizeof(header), "header");
    const int k = static_cast<int>(header[0]);
    const int hidden = static_cast<int>(header[1]);
    const int vocab = static_cast<int>(header[2]);
    const int classes = static_cast<int>(header[3]);
    float params[4] = {};
    read_bytes(in, params, sizeof(params), "params");

    SEPPIA_CHECK(k > 0 && k <= 64, "langfix: bad language count");
    SEPPIA_CHECK(hidden > 0 && hidden <= 16384, "langfix: bad hidden size");
    SEPPIA_CHECK(vocab > 0 && vocab <= 1'000'000, "langfix: bad vocab size");
    SEPPIA_CHECK(classes > 0 && classes <= 255, "langfix: bad class count");
    SEPPIA_CHECK(params[3] > 0.0f, "langfix: bad gate parameters");

    const auto env_float = [](const char* name, float& value) {
        if (const std::optional<float> parsed = env::floating(name); parsed.has_value()) {
            value = *parsed;
            std::fprintf(stderr, "langfix: %s -> %.3f\n", name, static_cast<double>(value));
        }
    };
    env_float("SEPPIA_LANGFIX_BETA", params[0]);
    env_float("SEPPIA_LANGFIX_T0", params[1]);
    env_float("SEPPIA_LANGFIX_T1", params[2]);
    env_float("SEPPIA_LANGFIX_RHO", params[3]);

    const std::size_t d_elems = static_cast<std::size_t>(k) * hidden;
    const std::size_t u_elems = static_cast<std::size_t>(classes) * k;
    const std::size_t expect = k_header_bytes + (d_elems + static_cast<std::size_t>(k) + u_elems) *
                                                   sizeof(float) +
                               static_cast<std::size_t>(classes) +
                               static_cast<std::size_t>(vocab) * sizeof(std::int32_t);
    SEPPIA_CHECK(static_cast<std::size_t>(size) == expect, "langfix: unexpected file size");

    std::vector<float> d(d_elems);
    std::vector<float> bias(static_cast<std::size_t>(k));
    std::vector<float> unique_rows(u_elems);
    std::vector<std::uint8_t> claimed(static_cast<std::size_t>(classes));
    std::vector<std::int32_t> inv32(static_cast<std::size_t>(vocab));
    read_bytes(in, d.data(), d_elems * sizeof(float), "D");
    read_bytes(in, bias.data(), bias.size() * sizeof(float), "b");
    read_bytes(in, unique_rows.data(), u_elems * sizeof(float), "U");
    read_bytes(in, claimed.data(), claimed.size(), "claimed");
    read_bytes(in, inv32.data(), inv32.size() * sizeof(std::int32_t), "inv");

    std::vector<std::uint8_t> inv(static_cast<std::size_t>(vocab));
    for (int v = 0; v < vocab; ++v) {
        const std::int32_t c = inv32[static_cast<std::size_t>(v)];
        SEPPIA_CHECK(c >= 0 && c < classes, "langfix: class index out of range");
        inv[static_cast<std::size_t>(v)] = static_cast<std::uint8_t>(c);
    }

    auto out = std::unique_ptr<Langfix>(new Langfix());
    out->k_ = k;
    out->hidden_ = hidden;
    out->vocab_ = vocab;
    out->classes_ = classes;
    out->beta_ = params[0];
    out->t0_ = params[1];
    out->t1_ = params[2];
    out->rho_ = params[3];

    out->d_ = cuda::DeviceBuffer(d_elems * sizeof(float));
    out->bias_ = cuda::DeviceBuffer(bias.size() * sizeof(float));
    out->unique_rows_ = cuda::DeviceBuffer(u_elems * sizeof(float));
    out->claimed_ = cuda::DeviceBuffer(claimed.size());
    out->inv_ = cuda::DeviceBuffer(inv.size());
    out->probs_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_max_rows) * k * sizeof(float));
    out->gate_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_max_rows) * sizeof(float));
    out->mask_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_max_rows) * sizeof(std::uint32_t));
    out->class_corr_ =
        cuda::DeviceBuffer(static_cast<std::size_t>(k_max_rows) * classes * sizeof(float));

    out->d_.copy_from_host_async(d.data(), d_elems * sizeof(float), stream);
    out->bias_.copy_from_host_async(bias.data(), bias.size() * sizeof(float), stream);
    out->unique_rows_.copy_from_host_async(unique_rows.data(), u_elems * sizeof(float), stream);
    out->claimed_.copy_from_host_async(claimed.data(), claimed.size(), stream);
    out->inv_.copy_from_host_async(inv.data(), inv.size(), stream);
    cuda::sync_setup(stream);
    return out;
}

void Langfix::apply(const void* hidden_bf16, int rows, float* logits, Stream stream) const {
    if (rows <= 0 || hidden_bf16 == nullptr || logits == nullptr) return;
    if (rows > k_max_rows) return;
    langfix::probe(hidden_bf16, rows, hidden_, static_cast<const float*>(d_.data()),
                   static_cast<const float*>(bias_.data()), k_, t0_, t1_, rho_,
                   static_cast<float*>(probs_.data()), static_cast<float*>(gate_.data()),
                   static_cast<std::uint32_t*>(mask_.data()), stream);
    langfix::coeff(static_cast<const float*>(unique_rows_.data()),
                   static_cast<const std::uint8_t*>(claimed_.data()), classes_, k_,
                   static_cast<const float*>(probs_.data()),
                   static_cast<const float*>(gate_.data()),
                   static_cast<const std::uint32_t*>(mask_.data()), beta_,
                   static_cast<float*>(class_corr_.data()), rows, stream);
    langfix::apply(logits, rows, vocab_, static_cast<const std::uint8_t*>(inv_.data()),
                   static_cast<const float*>(class_corr_.data()), classes_, stream);
    if (env::flag("SEPPIA_LANGFIX_DEBUG").value_or(false)) {
        std::vector<float> p(static_cast<std::size_t>(rows) * k_);
        std::vector<float> g(static_cast<std::size_t>(rows));
        probs_.copy_to_host_async(p.data(), p.size() * sizeof(float), stream);
        gate_.copy_to_host_async(g.data(), g.size() * sizeof(float), stream);
        cuda::sync_setup(stream);
        static const char* const k_names[] = {"ar","bn","cs","de","el","en","es","fa","fi","fr","he","hi","hr","hu","id","it","ja","ko","nl","pl","pt","ro","ru","sk","th","tr","uk","vi","zh_hans","zh_hant"};
        for (int row = 0; row < rows; ++row) {
            int best[3] = {0,1,2};
            for (int i = 3; i < k_; ++i) {
                for (int j = 0; j < 3; ++j) {
                    if (p[row*k_+i] > p[row*k_+best[j]]) { for (int m = 2; m > j; --m) best[m] = best[m-1]; best[j] = i; break; }
                }
            }
            std::fprintf(stderr, "langfix: row %d g=%.2f top=%s:%.2f %s:%.2f %s:%.2f\n", row, g[row],
                         k_names[best[0]], p[row*k_+best[0]], k_names[best[1]], p[row*k_+best[1]], k_names[best[2]], p[row*k_+best[2]]);
        }
    }
}

}  // namespace seppia::models::qwen4