# Serving Concurrency: Hosted Multi-User Deployments

Measured on `RTX 4090 (sm_89)`, Qwen4-35B-A3B `UD-IQ4_XS`, `kv=seal2`, DFlash2 drafter,
`--ctx 1048576`, `SEPPIA_INDEXER_BUDGET=1024`, driver 621.47 / CUDA 13.5, 2026-12-06.

## 1. Baseline: what a request costs today

| Scenario | Result |
|---|---|
| 1 request, 400 generated tokens | `288 tok/s`, 1.40 s wall |
| 4 requests in parallel | `289 tok/s` aggregate, 2.27 s wall |
| TTFT per client (4 parallel) | 0.04 / 0.23 / 0.50 / 1.98 s |
| 60k-token prompt + trivial request 0.7 s later | trivial TTFT `6.95 s` |

Four concurrent clients receive exactly the single-client throughput and each additional
request only adds queue latency. There is no concurrency in the engine, by construction:

- `src/engine/host/scheduler.cpp` keeps one `active_` job and runs it to completion.
- `src/engine/cuda/live.cpp` owns one `Session`, one drafter and one KV state.
- `include/seppia/engine.h` `Engine::generate()` is blocking for the whole request.
- `src/kernels/attn/attn.h` `Decode` carries a single `k_cache`/`v_cache` and a base `pos`;
  `src/kernels/attn/decode_seal.cuh` derives the block count from that one `p0`, so all `m`
  rows must share a prefix and consecutive positions (the speculative-verify shape).

The row dimension itself is already there: `k_max_decode_m = 8` (`src/kernels/attn/attn.h:14`),
instantiated for `M = 1..8` in the sealed decode path.

## 2. Memory: concurrency is free in KV, not in weights

Measured `kv.bytes = 3 229 614 080` for `1 048 576` tokens → **3.08 KiB/token** (`seal2`),
weights ≈ 22 GiB, total VRAM 23.5 GiB of 24 GiB.

KV is a fixed budget shared by slots, so the choice is depth versus width, not size:

| Slots | Context per slot | KV total |
|---|---|---|
| 1 | 1M | 3.0 GB |
| 2 | 512k | 3.0 GB |
| 4 | 256k | 3.0 GB |
| 8 | 128k | 3.0 GB |

Recommended for hosted API traffic: **4 slots × 256k** — same VRAM as today, four users in
flight, and 256k per user is far above realistic agent/chat working sets.

## 3. Slot engine contract

`include/seppia/engine.h` gained a step interface so the scheduler can interleave sequences:

```cpp
virtual int slot_capacity() const noexcept { return 1; }
virtual void slot_begin(int slot, const Prompt&, int max_new_tokens, const Sampling&,
                        std::span<const int32_t> stop_ids, CancelToken);
virtual SlotTick slot_step(int slot);
virtual void slot_release(int slot) noexcept;
```

`SlotTick` returns the tokens produced by one step (one token, or a whole accepted
speculative round) plus `done` and the final `GenerateStats`. Prefill chunks are steps too,
which is what removes head-of-line blocking: a 60k prompt no longer freezes other slots for
seven seconds.

`Scheduler` (`src/engine/host/scheduler.cpp`):

- `slot_capacity() == 1` → the original serial loop, unchanged.
- otherwise a round-robin loop: admit from the wait queue into free slots, then one step per
  busy slot per pass, so every active request advances every pass.
- admission bound is `capacity + max_queue` in flight; otherwise `submit()` returns false and
  the HTTP layer answers `503 server busy`.
- cancellation is observed at the next step; `close()` fails running and waiting jobs with
  `server shutting down`.
- `SchedulerStats` now reports `active` and `capacity`, exposed as `queue.active` /
  `queue.capacity` in `/health` and `/v1/stats`.

`FakeEngine` implements the same contract (`FakeConfig::slots`) so the scheduling policy is
covered by `tests/cpu/engine_scheduler.cpp` without a GPU: interleaving, bounded admission,
single-slot cancellation while another slot keeps running, and shutdown.

## 4. Next stage: batched decode (continuous batching)

Serialized slots fix latency fairness but not throughput. Aggregate decode throughput is
bounded by the active weight bytes read per step (~1.7 GB for 3B active parameters at 4-bit,
`docs/ceilings.md` read roofline 959.6 GB/s), which is **independent of the number of rows**.
At the current 288 tok/s the GPU streams ~490 GB/s, so one step already pays for eight rows:

- batch 8 at a 4–7 ms step → **1100–2000 tok/s aggregate**, `3–5x` today's ceiling.

Requirements, in order of risk:

1. Per-row RoPE positions. `set_inputs()` (`src/models/qwen4/qwen4_spec.cpp`) writes one base
   position (`host_pos_pinned[0..1]`); decode kernels read `pos_dev + 1`. Needs `m` positions.
2. Per-row KV window. Every decode variant (`decode_seal`, `decode_lb`, `decode_m1`,
   `decode_tc`) loops over blocks from a shared `p0` and stages them once for all rows. For
   independent sequences each row needs its own `[lo, hi)` block range; rows no longer share
   staged tiles, so the loop moves inside the row dimension.
3. Batched sampling and stop handling, one graph per `(slot-set, m)`.
4. Optionally paged KV (block tables) so slots stop reserving `max_ctx` and prefixes can be
   shared between users (RadixAttention-style).

Stages 1–3 keep the current contiguous per-slot arena; stage 4 changes KV addressing but is
what makes 8+ slots cheap at long context.

## 5. Agent swarms and subagents

A swarm differs from chat traffic: many short requests, a shared system prompt and tool
schema, and every tool round-trip resends the whole conversation. Four mechanisms target it.

**Priorities.** Ranks are `3` interactive, `2` normal (the default for every request),
`1` subagent / `background: true`, `0` batch. Sources, strongest first: `metadata.priority`
in the body, the `x-seppia-priority: 0..3` header, then OpenAI's `service_tier`
(`priority` → 3, `default`/`auto` → 2, `flex` → 1). Admission picks the highest rank first,
with `+1` rank per 10 s of waiting capped at `+3`, so background work ages into service
instead of starving.

**Conversation affinity.** `x-seppia-session: <id>` (any string), `user`, or OpenAI's
`prompt_cache_key` in the body; `/v1/responses` additionally chains `previous_response_id`
through the stored response, so a whole tool loop keeps one affinity even when every turn
carries a fresh response id. The hash binds the request to the slot that last served that
conversation, so a follow-up lands on its own KV state and reports `reuse=extend` instead of
re-prefilling the history. Without affinity a swarm re-prefills the full prompt on every tool
turn — with 8 subagents at 20k tokens that is the dominant cost. Slots keep their affinity
until another conversation needs the slot; fresh slots are preferred over evicting an idle
conversation.

**Queue reserve.** Admission is `slots + max_queue` in flight, but subagent and batch ranks
(`<= 1`) cannot occupy the last `min(4, max_queue / 2)` places. A swarm flood therefore
answers `503` with `Retry-After: 1` for its own excess while an interactive request
still gets in. `/v1/stats` reports `queue.waiting_low_priority` next to `queue.waiting`.

**Queue sizing.** `--max-queue` should be at least the expected swarm width; beyond that the
API answers `503` with `Retry-After: 1`. Pair with `--min-park-tokens` low enough that the
shared system prompt is parked, and keep `max_output_tokens` small for subagents — a swarm's
output budget is its latency.

Per-agent cost model on a 1M/24 GB box: prefix reuse makes turn N cost
`new_tokens + 1` prefill tokens instead of `history_len`; slot affinity keeps that prefix
resident instead of restoring it from the host parking store.
