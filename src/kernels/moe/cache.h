#pragma once

#include "kernels/moe/moe.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::cache {

inline constexpr int k_max_experts = 1024;
inline constexpr int k_max_planes = 6;

struct Plane {
    const std::byte* src = nullptr;
    std::byte* dst = nullptr;
    std::size_t stride_bytes = 0;
};

struct Stats {
    unsigned long long hits = 0;
    unsigned long long misses = 0;
};

struct Table {
    int32_t* expert_slot = nullptr;
    int32_t* slot_expert = nullptr;
    uint32_t* slot_stamp = nullptr;
    uint32_t* expert_epoch = nullptr;
    int32_t* job_slot = nullptr;
    int32_t* job_expert = nullptr;
    uint32_t* ctl = nullptr;
    Stats* stats = nullptr;
    int experts = 0;
    int slots = 0;
    // First plane index that belongs to the down projection group. The up group and the down
    // group can be transferred independently, which lets the down planes stream over PCIe
    // while the up projection runs.
    int plane_w13_end = 0;
    Plane planes[k_max_planes]{};
    int plane_count = 0;

    bool active() const noexcept { return slots > 0; }
};

static_assert(std::is_trivially_copyable_v<Table>);

std::size_t bytes(int experts, int slots) noexcept;
Table bind(void* base, int experts, int slots);
void seed(const Table& t, Stream stream);
void remap(const Table& t, const int32_t* idx, int n, int32_t* out, Stream stream);
void admit(const Table& t, const RouteWork& work, int pass, TileDesc* tiles, int32_t* tiles_n,
           Stream stream);
void fill(const Table& t, int sms, Stream stream);

// Copy-engine fill. fetch_jobs mirrors the admit job list to pinned host memory once; the two
// fill_copy calls then only enqueue, so the caller can put the down planes on a second stream
// and overlap them with the up projection. Both use the copy engine instead of SM loads.
void fetch_jobs(const Table& t, Stream stream);
void fill_copy(const Table& t, int plane_lo, int plane_hi, int expert_lo, int expert_hi,
               Stream stream);
void first_tile_ge(const TileDesc* tiles, const int32_t* tiles_n, int expert, int32_t* out,
                   Stream stream);

}  // namespace seppia::kernels::moe::cache
