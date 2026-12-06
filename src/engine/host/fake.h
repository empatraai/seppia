#pragma once

#include "seppia/engine.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace seppia {

struct FakeConfig {
    std::string model_id = "inkling-2-mini-fake";
    int max_ctx_tokens = 65536;
    bool has_vision = true;
    double token_delay_s = 0.0;
    int chunk_tokens = 1;
    int slots = 1;
    std::vector<int32_t> default_tokens = {101, 102, 103, 104};
    std::function<std::vector<int32_t>(const Prompt&)> responder;
    std::function<void()> on_start;
    LiveStats initial_stats{};
};

class FakeEngine final : public Engine {
  public:
    struct Call {
        std::vector<int32_t> prompt_ids;
        int max_new_tokens = 0;
        Sampling sampling{};
        int image_count = 0;
        int image_tokens = 0;
        int yielded_tokens = 0;
        int slot = -1;
        FinishReason finish = FinishReason::stop;
        bool cancelled = false;
        bool done = false;
    };

    explicit FakeEngine(FakeConfig config = {});

    std::string_view model_id() const noexcept override { return config_.model_id; }
    int max_ctx_tokens() const noexcept override { return config_.max_ctx_tokens; }
    bool has_vision() const noexcept override { return config_.has_vision; }
    LiveStats live_stats() const override;

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens,
        CancelToken cancel = {}) override;

    int slot_capacity() const noexcept override { return std::max(1, config_.slots); }
    void slot_begin(int slot, const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                    std::span<const int32_t> stop_ids, CancelToken cancel) override;
    SlotTick slot_step(int slot) override;
    void slot_release(int slot) noexcept override;

    std::vector<Call> calls() const;

  private:
    struct SlotState {
        std::vector<int32_t> prompt;
        std::vector<int32_t> last_seq;
        std::vector<int32_t> output;
        std::vector<int32_t> emitted;
        std::unordered_set<int32_t> stops;
        std::size_t pos = 0;
        std::size_t call_idx = 0;
        int cap = 0;
        int requested = 0;
        int reused = 0;
        int yielded = 0;
        int prompt_tokens = 0;
        ReuseMode reuse = ReuseMode::none;
        FinishReason finish = FinishReason::stop;
        std::chrono::steady_clock::time_point t0{};
        std::chrono::steady_clock::time_point t_prefill_end{};
        GenerateStats last_stats{};
        CancelToken cancel{};
        double ttft_s = 0.0;
        bool active = false;
        bool cancelled = false;
        bool done = false;
    };

    static bool sleep_cancellable(double delay_s, CancelToken cancel);
    static int image_tile_tokens(const PromptImage& img) noexcept;
    SlotState& slot_state(int slot);

    FakeConfig config_;
    mutable std::mutex mu_;
    LiveStats stats_;
    std::vector<int32_t> last_seq_;
    std::vector<Call> calls_;
    std::vector<SlotState> slot_states_;
};

}  // namespace seppia
