#pragma once

#include "core/host/os.h"
#include "seppia/types.h"

#include <cuda_bf16.h>

namespace seppia::kernels::qwen4::loop {

struct Entry {
    const __nv_bfloat16* anchor = nullptr;
    const __nv_bfloat16* prev = nullptr;
    __nv_bfloat16* out = nullptr;
    const float* norm_a = nullptr;
    const float* norm_s = nullptr;
    const __nv_bfloat16* a = nullptr;
    const __nv_bfloat16* b = nullptr;
    const float* gs = nullptr;
    const float* gm = nullptr;
    float* scratch = nullptr;
    float* mid = nullptr;
    float* rms = nullptr;
    int rows = 0;
    int hc = 4;
    int hidden = 2048;
    int rank = 128;
    bool delta_rms_match = true;
};

struct Mixer {
    const __nv_bfloat16* src = nullptr;
    __nv_bfloat16* out = nullptr;
    const float* norm = nullptr;
    const __nv_bfloat16* a = nullptr;
    const __nv_bfloat16* b = nullptr;
    const float* gamma = nullptr;
    const float* dkappa = nullptr;
    float* scratch = nullptr;
    float* mid = nullptr;
    float* rms = nullptr;
    int rows = 0;
    int hc = 4;
    int hidden = 2048;
    int rank = 128;
    bool delta_rms_match = true;
};

void apply_entry(const Entry& args, cudaStream_t stream);
void apply_mixer(const Mixer& args, cudaStream_t stream);

}  // namespace seppia::kernels::qwen4::loop
