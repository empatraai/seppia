#pragma once

#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>

namespace seppia::weights {

bool is_kquant(DenseFormat format) noexcept;

std::size_t kquant_row_bytes(DenseFormat format, int cols) noexcept;

void quantize_kquant_rows(DenseFormat format, const float* src, int rows, int cols,
                          std::uint8_t* dst);

}