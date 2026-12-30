#pragma once
#include <cstddef>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace pxvc {

struct SpursQuantFormat {
    uint32_t ggmlType;
    uint8_t  qtype;
    uint16_t blockElems;
    uint16_t blockBytes;
    uint32_t matmulCmd;
    uint32_t swigluCmd;
    uint8_t  fused5Qtype;
    const char* name;

    constexpr size_t raw_row_bytes(uint32_t cols) const {
        return (size_t(cols) / size_t(blockElems)) * size_t(blockBytes);
    }
    constexpr uint32_t row_stride(uint32_t cols) const {
        if (qtype <= 1u) {
            uint32_t nb = cols >> 5;
            uint32_t sb = (nb * 4u + 15u) & ~15u;
            return (sb + (cols >> 1) + 127u) & ~127u;
        }
        return (uint32_t(raw_row_bytes(cols)) + 127u) & ~127u;
    }
    constexpr uint32_t geom_word() const {
        return uint32_t(qtype) | (uint32_t(blockElems) << 8) | (uint32_t(blockBytes) << 20);
    }
};

inline constexpr SpursQuantFormat kSpursQuantFormats[] = {
    {  2u, 0u,  32u,  18u,  1u,  8u, 0u, "Q4_0"   },
    { 20u, 1u,  32u,  18u, 20u, 21u, 1u, "IQ4_NL" },
    { 12u, 2u, 256u, 144u, 20u, 21u, 2u, "Q4_K"   },
    { 14u, 3u, 256u, 210u, 20u, 21u, 3u, "Q6_K"   },
    { 23u, 4u, 256u, 136u, 20u, 21u, 4u, "IQ4_XS" },
    { 13u, 5u, 256u, 176u, 20u, 21u, 5u, "Q5_K"   },
    {  8u, 6u,  32u,  34u, 20u, 21u, 6u, "Q8_0"   },
};

inline constexpr const SpursQuantFormat* find_spurs_quant(uint32_t ggmlType, uint32_t cols) {
    for (const auto& f : kSpursQuantFormats) {
        if (f.ggmlType == ggmlType) {
            return ((cols & (uint32_t(f.blockElems) - 1u)) == 0u) ? &f : nullptr;
        }
    }
    return nullptr;
}

inline constexpr const SpursQuantFormat* find_spurs_quant_by_qtype(uint8_t qtype) {
    for (const auto& f : kSpursQuantFormats) if (f.qtype == qtype) return &f;
    return &kSpursQuantFormats[0];
}

template <typename Fp16Fn>
inline bool repack_quant_row(const SpursQuantFormat& fmt, const uint8_t* srcRow, uint8_t* dstRow, uint32_t cols, Fp16Fn fp16_fn) {
    if (!srcRow || !dstRow || (cols & (uint32_t(fmt.blockElems) - 1u)) != 0u) return false;
    uint32_t stride = fmt.row_stride(cols);
    std::memset(dstRow, 0, stride);
    if (fmt.qtype <= 1u) {
        uint32_t nb = cols >> 5;
        uint32_t sb = (nb * 4u + 15u) & ~15u;
        uint8_t* qDst = dstRow + sb;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = srcRow + b * 18u;
            float sc = fp16_fn(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            uint32_t bits = 0; std::memcpy(&bits, &sc, 4);
            dstRow[b * 4 + 0] = uint8_t(bits >> 24);
            dstRow[b * 4 + 1] = uint8_t(bits >> 16);
            dstRow[b * 4 + 2] = uint8_t(bits >> 8);
            dstRow[b * 4 + 3] = uint8_t(bits);
            if (fmt.qtype == 0u) {
                int w32[32];
                for (int j = 0; j < 16; ++j) {
                    w32[j]      = (int(blk[2 + j] & 0x0F) - 8) & 0x0F;
                    w32[16 + j] = (int((blk[2 + j] >> 4) & 0x0F) - 8) & 0x0F;
                }
                for (int k = 0; k < 16; ++k) qDst[b * 16 + k] = uint8_t(w32[2 * k] | (w32[2 * k + 1] << 4));
            } else {
                std::memcpy(qDst + b * 16, blk + 2, 16);
            }
        }
        return true;
    }
    std::memcpy(dstRow, srcRow, fmt.raw_row_bytes(cols));
    return true;
}

inline void pack_q4_0_from_f32(const float* blk, uint8_t* scaleDst, uint8_t* qDst) {
    float amax = 0.f, mx = 0.f;
    for (int k = 0; k < 32; ++k) {
        float a = std::fabs(blk[k]);
        if (a > amax) { amax = a; mx = blk[k]; }
    }
    float d = amax / 8.0f, inv = (d > 0.f) ? 1.0f / d : 0.f;
    uint32_t u; std::memcpy(&u, &d, 4); u = __builtin_bswap32(u);
    std::memcpy(scaleDst, &u, 4);
    for (int k = 0; k < 16; ++k) {
        int lo = std::clamp(int(blk[2*k]     * inv + 8.5f), 0, 15);
        int hi = std::clamp(int(blk[2*k + 1] * inv + 8.5f), 0, 15);
        qDst[k] = uint8_t(((lo - 8) & 0xF) | (((hi - 8) & 0xF) << 4));
    }
}

} // namespace pxvc
