#include "engine/host/scheduler.h"

#include "core/host/log.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <utility>

namespace seppia {
namespace {

std::string random_hex32() {
    thread_local std::mt19937_64 rng{
        std::random_device{}() ^ (static_cast<uint64_t>(std::random_device{}()) << 32)};
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return std::string(buf, 32);
}

void log_request(const Job& job, const GenerateStats& st) {
    char fields[256];
    std::snprintf(fields, sizeof(fields),
                  "id=%s reuse=%.*s reused=%d prefilled=%d generated=%d prefill_s=%.3f decode_s=%.3f",
                  job.id.c_str(), static_cast<int>(name_of(st.reuse).size()), name_of(st.reuse).data(),
                  st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.generated_tokens,
                  st.prefill_s, st.decode_s);
    log::emit("request", fields);
}

}  // namespace

Job::Job(std::vector<int32_t>&& prompt_ids_in, int max_new_tokens_in, Sampling sampling_in,
         std::vector<PromptImage>&& images_in, int priority_in, uint64_t affinity_in,
         int answer_anchor_in)
    : id("chatcmpl-" + random_hex32()),
      prompt_ids(std::move(prompt_ids_in)),
      images(std::move(images_in)),
      max_new_tokens(max_new_tokens_in),
      sampling(sampling_in),
      priority(priority_in),
      affinity(affinity_in),
      answer_anchor(answer_anchor_in),
      submitted_at(Clock::now()) {}

std::optional<Clock::time_point> Job::started_at() const {
    std::lock_guard lock(mu_);
    return started_at_;
}

std::optional<GenerateStats> Job::stats() const {
    std::lock_guard lock(mu_);
    return stats_;
}

JobBatch Job::take(Clock::duration timeout) {
    std::unique_lock lock(mu_);
    cv_.wait_for(lock, timeout, [&] { return !tokens_.empty() || failure_.has_value() || end_; });
    JobBatch batch;
    batch.tokens.assign(tokens_.begin(), tokens_.end());
    tokens_.clear();
    batch.failure = std::exchange(failure_, std::nullopt);
    batch.end = std::exchange(end_, false);
    return batch;
}

void Job::mark_started() {
    std::lock_guard lock(mu_);
    started_at_ = Clock::now();
}

void Job::push(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) return;
    {
        std::lock_guard lock(mu_);
        tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    }
    cv_.notify_all();
}

void Job::record_stats(const GenerateStats& stats) {
    std::lock_guard lock(mu_);
    stats_ = stats;
}

void Job::fail(std::string message) {
    {
        std::lock_guard lock(mu_);
        failure_ = std::move(message);
    }
    cv_.notify_all();
}

void Job::finish() {
    {
        std::lock_guard lock(mu_);
        end_ = true;
    }
    cv_.notify_all();
}

Scheduler::Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue)
    : engine_(engine),
      stop_list_(std::move(stop_ids)),
      stop_set_(stop_list_.begin(), stop_list_.end()),
      max_queue_(std::max(0, max_queue)),
      capacity_(std::max(1, engine.slot_capacity())),
      slots_(static_cast<std::size_t>(std::max(1, engine.slot_capacity()))),
      worker_([this] { worker_loop(); }) {}

Scheduler::~Scheduler() { close(); }

int Scheduler::busy_slots() const {
    int busy = 0;
    for (const Slot& slot : slots_) {
        if (slot.job) ++busy;
    }
    return busy;
}

std::shared_ptr<Job> Scheduler::take_next() {
    const Clock::time_point now = Clock::now();
    std::size_t best = 0;
    int best_rank = std::numeric_limits<int>::min();
    for (std::size_t i = 0; i < waiting_.size(); ++i) {
        const auto& job = waiting_[i];
        const double waited_s = std::chrono::duration<double>(now - job->submitted_at).count();
        const int aging = std::min(3, static_cast<int>(waited_s / 10.0));
        const int rank = job->priority * 4 + aging;
        if (rank > best_rank) {
            best_rank = rank;
            best = i;
        }
    }
    std::shared_ptr<Job> job = std::move(waiting_[best]);
    waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(best));
    return job;
}

bool Scheduler::submit(std::shared_ptr<Job> job) {
    if (!job) return false;
    {
        std::lock_guard lock(mu_);
        const int busy = capacity_ > 1 ? busy_slots() : (active_ != nullptr ? 1 : 0);
        const int in_flight = static_cast<int>(waiting_.size()) + busy;
        // Keep the tail of the queue for interactive work: subagent and batch jobs
        // cannot occupy the last slots, so a swarm flood still leaves room for a
        // foreground request instead of answering 503.
        const int reserve = std::min(4, max_queue_ / 2);
        const int limit = capacity_ + max_queue_ - (job->priority <= 1 ? reserve : 0);
        if (closed_ || in_flight >= limit) return false;
        waiting_.push_back(std::move(job));
    }
    cv_.notify_all();
    return true;
}

void Scheduler::withdraw(const std::shared_ptr<Job>& job) {
    if (!job) return;
    job->cancel();
    bool removed = false;
    {
        std::lock_guard lock(mu_);
        auto it = std::find(waiting_.begin(), waiting_.end(), job);
        if (it != waiting_.end()) {
            waiting_.erase(it);
            removed = true;
        }
    }
    if (removed) job->finish();
}

Scheduler::Slot* Scheduler::free_slot_for(uint64_t affinity) {
    Slot* fresh = nullptr;
    Slot* any = nullptr;
    for (Slot& slot : slots_) {
        if (slot.job) continue;
        if (affinity != 0 && slot.affinity == affinity) return &slot;
        if (slot.affinity == 0 && fresh == nullptr) fresh = &slot;
        if (any == nullptr) any = &slot;
    }
    return fresh != nullptr ? fresh : any;
}

SchedulerStats Scheduler::stats() const {
    std::lock_guard lock(mu_);
    const int busy = capacity_ > 1 ? busy_slots() : (active_ != nullptr ? 1 : 0);
    int low = 0;
    for (const auto& job : waiting_) {
        if (job->priority <= 1) ++low;
    }
    return SchedulerStats{
        static_cast<int>(waiting_.size()),
        low,
        busy > 0,
        max_queue_,
        busy,
        capacity_,
    };
}

void Scheduler::fail_waiting(const char* reason) {
    for (auto& job : waiting_) {
        job->cancel();
        job->fail(reason);
        job->finish();
    }
    waiting_.clear();
}

void Scheduler::release_slot(Slot& slot, const char* reason) {
    if (slot.job) {
        if (reason != nullptr) slot.job->fail(reason);
        slot.job->finish();
        slot.job.reset();
    }
    slot.emitted = 0;
    slot.started = false;
}

void Scheduler::close() {
    {
        std::lock_guard lock(mu_);
        closed_ = true;
        fail_waiting("server shutting down");
        if (capacity_ > 1) {
            for (Slot& slot : slots_) {
                if (slot.job) slot.job->cancel();
            }
        } else if (active_) {
            active_->cancel();
        }
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Scheduler::worker_loop() {
    if (capacity_ > 1) {
        worker_loop_slots();
        return;
    }
    worker_loop_serial();
}

void Scheduler::worker_loop_serial() {
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return !waiting_.empty() || closed_; });
            if (closed_) return;
            job = take_next();
            active_ = job;
        }
        run_job(*job);
        job->finish();
        {
            std::lock_guard lock(mu_);
            active_.reset();
        }
    }
}

void Scheduler::worker_loop_slots() {
    std::size_t cursor = 0;
    for (;;) {
        bool did_work = false;
        {
            std::unique_lock lock(mu_);
            if (closed_) {
                for (Slot& slot : slots_) {
                    if (slot.job) {
                        slot.job->cancel();
                        release_slot(slot, "server shutting down");
                    }
                }
                return;
            }
            while (!waiting_.empty() && free_slot_for(0) != nullptr) {
                std::shared_ptr<Job> job = take_next();
                Slot* slot = free_slot_for(job->affinity);
                if (slot == nullptr) slot = free_slot_for(0);
                slot->job = std::move(job);
                slot->affinity = slot->job->affinity;
                slot->emitted = 0;
                slot->started = false;
            }
            did_work = busy_slots() > 0;
        }

        for (int step = 0; step < capacity_; ++step) {
            const int index = static_cast<int>((cursor + static_cast<std::size_t>(step)) %
                                               static_cast<std::size_t>(capacity_));
            if (step_slot(index)) did_work = true;
        }
        cursor = (cursor + 1) % static_cast<std::size_t>(capacity_);

        if (!did_work) {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return closed_ || !waiting_.empty(); });
        }
    }
}

bool Scheduler::step_slot(int index) {
    std::shared_ptr<Job> job;
    int emitted = 0;
    bool started = false;
    {
        std::lock_guard lock(mu_);
        const Slot& slot = slots_[static_cast<std::size_t>(index)];
        job = slot.job;
        emitted = slot.emitted;
        started = slot.started;
    }
    if (!job) return false;

    if (job->is_cancelled()) {
        engine_.slot_release(index);
        std::lock_guard lock(mu_);
        release_slot(slots_[static_cast<std::size_t>(index)],
                     closed_ ? "server shutting down" : nullptr);
        return true;
    }

    try {
        if (!started) {
            engine_.slot_begin(index, Prompt{job->prompt_ids, job->images, job->answer_anchor},
                               job->max_new_tokens,
                               job->sampling, stop_list_, job->cancel_token());
            std::lock_guard lock(mu_);
            slots_[static_cast<std::size_t>(index)].started = true;
        }
        const SlotTick tick = engine_.slot_step(index);

        std::vector<int32_t> emit;
        emit.reserve(tick.tokens.size());
        bool finish = tick.done;
        for (int32_t tok : tick.tokens) {
            if (emitted + static_cast<int>(emit.size()) >= job->max_new_tokens) {
                finish = true;
                break;
            }
            emit.push_back(tok);
            if (stop_set_.contains(tok)) {
                finish = true;
                break;
            }
        }
        const int produced = static_cast<int>(emit.size());
        job->push(emit);
        {
            std::lock_guard lock(mu_);
            slots_[static_cast<std::size_t>(index)].emitted += produced;
        }
        if (!finish) return true;

        job->record_stats(tick.stats);
        log_request(*job, tick.stats);
        engine_.slot_release(index);
        std::lock_guard lock(mu_);
        release_slot(slots_[static_cast<std::size_t>(index)], nullptr);
        return true;
    } catch (const std::exception& e) {
        const std::string message = std::string("generation failed: ") + e.what();
        log::error(message);
        engine_.slot_release(index);
        std::lock_guard lock(mu_);
        release_slot(slots_[static_cast<std::size_t>(index)], message.c_str());
        return true;
    } catch (...) {
        log::error("generation failed: unknown exception");
        engine_.slot_release(index);
        std::lock_guard lock(mu_);
        release_slot(slots_[static_cast<std::size_t>(index)], "generation failed: unknown exception");
        return true;
    }
}

void Scheduler::run_job(Job& job) {
    if (job.is_cancelled()) return;
    job.mark_started();

    int emitted = 0;
    std::vector<int32_t> batch;
    const auto on_tokens = [&](std::span<const int32_t> tokens) -> bool {
        batch.clear();
        bool keep_going = true;
        for (int32_t tok : tokens) {
            if (job.is_cancelled()) {
                keep_going = false;
                break;
            }
            batch.push_back(tok);
            ++emitted;
            if (stop_set_.contains(tok) || emitted >= job.max_new_tokens || job.is_cancelled()) {
                keep_going = false;
                break;
            }
        }
        job.push(batch);
        return keep_going;
    };

    try {
        const Prompt prompt{job.prompt_ids, job.images, job.answer_anchor};
        const GenerateStats st = engine_.generate(
            prompt, job.max_new_tokens, job.sampling, stop_list_, on_tokens, job.cancel_token());
        job.record_stats(st);
        log_request(job, st);
    } catch (const std::exception& e) {
        log::error(std::string("generation failed: ") + e.what());
        job.fail(std::string("generation failed: ") + e.what());
    } catch (...) {
        log::error("generation failed: unknown exception");
        job.fail("generation failed: unknown exception");
    }
}

}  // namespace seppia
