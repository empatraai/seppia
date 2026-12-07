#include "engine/host/fake.h"
#include "engine/host/scheduler.h"
#include "test_support.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

std::vector<int32_t> drain_job(Job& job, std::optional<std::string>* out_failure = nullptr) {
    std::vector<int32_t> tokens;
    for (;;) {
        JobBatch b = job.take(std::chrono::milliseconds(200));
        tokens.insert(tokens.end(), b.tokens.begin(), b.tokens.end());
        if (b.failure.has_value() && out_failure != nullptr) *out_failure = std::move(b.failure);
        if (b.end) break;
    }
    return tokens;
}

void test_zero_copy_prompt_move() {
    std::vector<int32_t> prompt(65536, 42);
    const int32_t* original_ptr = prompt.data();
    auto job = std::make_shared<Job>(std::move(prompt), 16, Sampling{});
    SEPPIA_TEST_EQ(job->prompt_ids.data(), original_ptr);
    SEPPIA_TEST_EQ(job->prompt_ids.size(), std::size_t{65536});
}

void test_fifo_and_bounded_queue() {
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool started_first = false;
    bool release_first = false;

    std::mutex order_mu;
    std::vector<int32_t> order;

    FakeConfig cfg;
    cfg.responder = [&](const Prompt& p) {
        const int32_t tag = p.ids.empty() ? -1 : p.ids[0];
        if (tag == 1) {
            std::unique_lock lk(gate_mu);
            started_first = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release_first; });
        }
        {
            std::lock_guard lk(order_mu);
            order.push_back(tag);
        }
        return std::vector<int32_t>{tag * 10, 999};
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 8, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));

    {
        std::unique_lock lk(gate_mu);
        gate_cv.wait(lk, [&] { return started_first; });
    }

    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 8, Sampling{});
    auto j3 = std::make_shared<Job>(std::vector<int32_t>{3}, 8, Sampling{});
    auto j4 = std::make_shared<Job>(std::vector<int32_t>{4}, 8, Sampling{});

    SEPPIA_TEST_CHECK(sched.submit(j2));
    SEPPIA_TEST_CHECK(sched.submit(j3));
    SEPPIA_TEST_CHECK(!sched.submit(j4));

    const SchedulerStats st = sched.stats();
    SEPPIA_TEST_CHECK(st.running);
    SEPPIA_TEST_EQ(st.waiting, 2);
    SEPPIA_TEST_EQ(st.max_queue, 2);

    {
        std::lock_guard lk(gate_mu);
        release_first = true;
    }
    gate_cv.notify_all();

    const auto out1 = drain_job(*j1);
    const auto out2 = drain_job(*j2);
    const auto out3 = drain_job(*j3);

    SEPPIA_TEST_EQ(out1.size(), std::size_t{2});
    SEPPIA_TEST_EQ(out1[0], 10);
    SEPPIA_TEST_EQ(out2[0], 20);
    SEPPIA_TEST_EQ(out3[0], 30);

    SEPPIA_TEST_EQ(order.size(), std::size_t{3});
    SEPPIA_TEST_EQ(order[0], 1);
    SEPPIA_TEST_EQ(order[1], 2);
    SEPPIA_TEST_EQ(order[2], 3);
}

void test_mid_run_cancel_token() {
    FakeConfig cfg;
    cfg.token_delay_s = 0.015;
    cfg.default_tokens.assign(50, 77);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 1);

    auto job = std::make_shared<Job>(std::vector<int32_t>{1, 2, 3}, 50, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(job));

    int received = 0;
    for (;;) {
        JobBatch b = job->take(std::chrono::milliseconds(100));
        received += static_cast<int>(b.tokens.size());
        if (received >= 2) sched.withdraw(job);
        if (b.end) break;
    }

    SEPPIA_TEST_CHECK(received >= 2);
    SEPPIA_TEST_CHECK(received < 50);

    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(calls[0].cancelled);
    SEPPIA_TEST_CHECK(calls[0].finish == FinishReason::cancelled);
}

void test_close_fails_waiting_jobs() {
    std::mutex mu;
    std::condition_variable cv;
    bool running = false;

    FakeConfig cfg;
    cfg.token_delay_s = 0.02;
    cfg.default_tokens.assign(100, 5);
    cfg.on_start = [&] {
        std::lock_guard lk(mu);
        running = true;
        cv.notify_all();
    };
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 100, Sampling{});
    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 100, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));
    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return running; });
    }
    SEPPIA_TEST_CHECK(sched.submit(j2));
    sched.close();

    std::optional<std::string> err;
    (void)drain_job(*j2, &err);
    SEPPIA_TEST_CHECK(err.has_value());
    SEPPIA_TEST_CHECK(err->find("shutting down") != std::string::npos);
}


void test_slots_interleave() {
    FakeConfig cfg;
    cfg.slots = 2;
    cfg.token_delay_s = 0.02;
    cfg.default_tokens.assign(6, 5);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 2);
    SEPPIA_TEST_EQ(sched.stats().capacity, 2);

    auto j1 = std::make_shared<Job>(std::vector<int32_t>{1}, 16, Sampling{});
    auto j2 = std::make_shared<Job>(std::vector<int32_t>{2}, 16, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(j1));
    SEPPIA_TEST_CHECK(sched.submit(j2));

    int t1 = 0;
    int t2 = 0;
    bool ended1 = false;
    bool second_started_before_first_end = false;
    for (int i = 0; i < 2000 && !(ended1 && t2 >= 6); ++i) {
        const JobBatch b1 = j1->take(std::chrono::milliseconds(1));
        t1 += static_cast<int>(b1.tokens.size());
        if (b1.end) ended1 = true;
        const JobBatch b2 = j2->take(std::chrono::milliseconds(1));
        if (!b2.tokens.empty() && t2 == 0 && !ended1) second_started_before_first_end = true;
        t2 += static_cast<int>(b2.tokens.size());
    }
    SEPPIA_TEST_CHECK(second_started_before_first_end);
    SEPPIA_TEST_EQ(t1, 6);
    SEPPIA_TEST_EQ(t2, 6);
    SEPPIA_TEST_EQ(sched.stats().active, 0);
}

void test_slots_bounded_queue() {
    FakeConfig cfg;
    cfg.slots = 2;
    cfg.token_delay_s = 0.02;
    cfg.default_tokens.assign(40, 7);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 1);

    auto a = std::make_shared<Job>(std::vector<int32_t>{1}, 40, Sampling{});
    auto b = std::make_shared<Job>(std::vector<int32_t>{2}, 40, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(a));
    SEPPIA_TEST_CHECK(sched.submit(b));

    for (int i = 0; i < 200 && sched.stats().active < 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    SEPPIA_TEST_EQ(sched.stats().active, 2);

    auto c = std::make_shared<Job>(std::vector<int32_t>{3}, 40, Sampling{});
    auto d = std::make_shared<Job>(std::vector<int32_t>{4}, 40, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(c));
    SEPPIA_TEST_CHECK(!sched.submit(d));

    sched.withdraw(a);
    sched.withdraw(b);
    sched.withdraw(c);
    (void)drain_job(*a);
    (void)drain_job(*b);
    (void)drain_job(*c);
}

void test_slots_cancel_one_keeps_other() {
    FakeConfig cfg;
    cfg.slots = 2;
    cfg.token_delay_s = 0.005;
    cfg.default_tokens.assign(20, 9);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 1);

    auto doomed = std::make_shared<Job>(std::vector<int32_t>{1}, 20, Sampling{});
    auto keeper = std::make_shared<Job>(std::vector<int32_t>{2}, 20, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(doomed));
    SEPPIA_TEST_CHECK(sched.submit(keeper));

    for (int i = 0; i < 200; ++i) {
        const JobBatch b = doomed->take(std::chrono::milliseconds(1));
        if (!b.tokens.empty()) break;
    }
    sched.withdraw(doomed);

    const auto doomed_tokens = drain_job(*doomed);
    const auto keeper_tokens = drain_job(*keeper);
    SEPPIA_TEST_CHECK(doomed_tokens.size() < std::size_t{20});
    SEPPIA_TEST_EQ(keeper_tokens.size(), std::size_t{20});
}

void test_slots_close_fails_running() {
    FakeConfig cfg;
    cfg.slots = 2;
    cfg.token_delay_s = 0.01;
    cfg.default_tokens.assign(100, 3);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 1);

    auto a = std::make_shared<Job>(std::vector<int32_t>{1}, 100, Sampling{});
    auto b = std::make_shared<Job>(std::vector<int32_t>{2}, 100, Sampling{});
    SEPPIA_TEST_CHECK(sched.submit(a));
    SEPPIA_TEST_CHECK(sched.submit(b));
    for (int i = 0; i < 200 && sched.stats().active < 2; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    sched.close();

    std::optional<std::string> err_a;
    std::optional<std::string> err_b;
    (void)drain_job(*a, &err_a);
    (void)drain_job(*b, &err_b);
    SEPPIA_TEST_CHECK(err_a.has_value() && err_a->find("shutting down") != std::string::npos);
    SEPPIA_TEST_CHECK(err_b.has_value() && err_b->find("shutting down") != std::string::npos);
}


void test_priority_order() {
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool started = false;
    bool release = false;
    std::mutex order_mu;
    std::vector<int32_t> order;

    FakeConfig cfg;
    cfg.responder = [&](const Prompt& p) {
        const int32_t tag = p.ids.empty() ? -1 : p.ids[0];
        if (tag == 1) {
            std::unique_lock lk(gate_mu);
            started = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release; });
        }
        {
            std::lock_guard lk(order_mu);
            order.push_back(tag);
        }
        return std::vector<int32_t>{tag * 10, 999};
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 8);

    auto blocking = std::make_shared<Job>(std::vector<int32_t>{1}, 8, Sampling{}, std::vector<PromptImage>{}, 0);
    SEPPIA_TEST_CHECK(sched.submit(blocking));
    {
        std::unique_lock lk(gate_mu);
        gate_cv.wait(lk, [&] { return started; });
    }

    auto low = std::make_shared<Job>(std::vector<int32_t>{2}, 8, Sampling{}, std::vector<PromptImage>{}, 0);
    auto high = std::make_shared<Job>(std::vector<int32_t>{3}, 8, Sampling{}, std::vector<PromptImage>{}, 3);
    SEPPIA_TEST_CHECK(sched.submit(low));
    SEPPIA_TEST_CHECK(sched.submit(high));

    {
        std::lock_guard lk(gate_mu);
        release = true;
    }
    gate_cv.notify_all();

    (void)drain_job(*blocking);
    (void)drain_job(*low);
    (void)drain_job(*high);

    SEPPIA_TEST_EQ(order.size(), std::size_t{3});
    SEPPIA_TEST_EQ(order[0], 1);
    SEPPIA_TEST_EQ(order[1], 3);
    SEPPIA_TEST_EQ(order[2], 2);
}


void test_priority_reserve() {
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool started = false;
    bool release = false;

    FakeConfig cfg;
    cfg.responder = [&](const Prompt& p) {
        const int32_t tag = p.ids.empty() ? -1 : p.ids[0];
        if (tag == 1) {
            std::unique_lock lk(gate_mu);
            started = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&] { return release; });
        }
        return std::vector<int32_t>{tag * 10, 999};
    };

    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {999}, 4);

    auto blocker = std::make_shared<Job>(std::vector<int32_t>{1}, 8, Sampling{},
                                         std::vector<PromptImage>{}, 2);
    SEPPIA_TEST_CHECK(sched.submit(blocker));
    {
        std::unique_lock lk(gate_mu);
        gate_cv.wait(lk, [&] { return started; });
    }

    auto low1 = std::make_shared<Job>(std::vector<int32_t>{2}, 8, Sampling{},
                                      std::vector<PromptImage>{}, 1);
    auto low2 = std::make_shared<Job>(std::vector<int32_t>{3}, 8, Sampling{},
                                      std::vector<PromptImage>{}, 1);
    auto low3 = std::make_shared<Job>(std::vector<int32_t>{4}, 8, Sampling{},
                                      std::vector<PromptImage>{}, 1);
    SEPPIA_TEST_CHECK(sched.submit(low1));
    SEPPIA_TEST_CHECK(sched.submit(low2));
    SEPPIA_TEST_CHECK(!sched.submit(low3));

    auto high = std::make_shared<Job>(std::vector<int32_t>{5}, 8, Sampling{},
                                      std::vector<PromptImage>{}, 3);
    SEPPIA_TEST_CHECK(sched.submit(high));

    const SchedulerStats st = sched.stats();
    SEPPIA_TEST_EQ(st.waiting, 3);
    SEPPIA_TEST_EQ(st.waiting_low_priority, 2);

    {
        std::lock_guard lk(gate_mu);
        release = true;
    }
    gate_cv.notify_all();

    (void)drain_job(*blocker);
    (void)drain_job(*low1);
    (void)drain_job(*low2);
    (void)drain_job(*high);
}


void test_affinity_keeps_conversation_on_slot() {
    FakeConfig cfg;
    cfg.slots = 4;
    cfg.default_tokens.assign(2, 5);
    FakeEngine engine(std::move(cfg));
    Scheduler sched(engine, {}, 4);

    auto run = [&](std::vector<int32_t> ids, uint64_t affinity) {
        auto job = std::make_shared<Job>(std::move(ids), 2, Sampling{}, std::vector<PromptImage>{},
                                         0, affinity);
        SEPPIA_TEST_CHECK(sched.submit(job));
        (void)drain_job(*job);
        return job;
    };

    run({10, 11, 12}, 0xA);
    run({20, 21, 22}, 0xB);
    run({30, 31, 32}, 0xC);
    run({40, 41, 42}, 0xD);

    auto follow_up = run({30, 31, 32, 5, 5, 7}, 0xC);
    const auto calls = engine.calls();
    SEPPIA_TEST_EQ(calls.back().slot, 2);
    SEPPIA_TEST_CHECK(follow_up->stats().has_value());
    SEPPIA_TEST_EQ(follow_up->stats()->reused_tokens, 5);
}

}  // namespace

int main() {
    return seppia::test::run("engine_scheduler", [] {
        test_zero_copy_prompt_move();
        test_fifo_and_bounded_queue();
        test_mid_run_cancel_token();
        test_close_fails_waiting_jobs();
        test_slots_interleave();
        test_slots_bounded_queue();
        test_slots_cancel_one_keeps_other();
        test_slots_close_fails_running();
        test_priority_order();
        test_priority_reserve();
        test_affinity_keeps_conversation_on_slot();
    });
}
