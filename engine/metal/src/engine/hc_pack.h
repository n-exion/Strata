// Qwen4 HC: transpose the bytes of one SIMD group's Q8_0 blocks in place.
// The down and inject kernels consume 32 consecutive blocks. The up kernel
// consumes eight rows with four lanes per row, then their other four blocks.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace strata_metal {
inline void hc_pack_q8(uint8_t* weights, size_t elements, bool up) {
    const int blocks = up ? 64 : 32;
    if (elements % (32 * blocks)) throw std::invalid_argument("HC Q8_0: incomplete block group");
    uint8_t tmp[64 * 34];
    for (size_t i = 0; i < elements / 32; i += blocks) {
        auto* group = weights + i * 34;
        std::memcpy(tmp, group, 34 * blocks);
        for (int b = 0; b < blocks; ++b) {
            const int slot = up ? (b / 8) * 4 + b % 4 + ((b & 4) ? 32 : 0) : b;
            const auto* src = tmp + 34 * b;
            std::memcpy(group + 2 * slot, src, 2);
            auto* dst = group + 2 * blocks + (slot / 32) * 1024 + (slot % 32) * 8;
            for (int j = 0; j < 4; ++j) std::memcpy(dst + j * 256, src + 2 + j * 8, 8);
        }
    }
}
}  // namespace strata_metal
