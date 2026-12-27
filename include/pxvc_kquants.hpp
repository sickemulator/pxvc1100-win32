#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <vector>
#include <omp.h>

namespace pxvc {

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <typename Fp16Fn>
inline bool dequant_gguf_stream(uint32_t type, std::ifstream& f, float* out, size_t count, Fp16Fn fp16_fn) {
    if (type == 0u) { return bool(f.read(reinterpret_cast<char*>(out), count * 4)); }
    if (type == 1u) {
        std::vector<uint16_t> h(count); if (!f.read(reinterpret_cast<char*>(h.data()), count * 2)) return false;
        for (size_t i = 0; i < count; ++i) out[i] = fp16_fn(h[i]);
        return true;
    }
    if (type == 8u) {
        size_t nb = count >> 5; std::vector<uint8_t> raw(nb * 34u);
        if (!f.read(reinterpret_cast<char*>(raw.data()), raw.size())) return false;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw.data() + b * 34u;
            float d = fp16_fn(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            for (int k = 0; k < 32; ++k) out[b * 32 + k] = d * float(int8_t(blk[2 + k]));
        }
        return true;
    }
    if (type == 2u) {
        size_t nb = count >> 5; std::vector<uint8_t> raw(nb * 18u);
        if (!f.read(reinterpret_cast<char*>(raw.data()), raw.size())) return false;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw.data() + b * 18u;
            float d = fp16_fn(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            for (int k = 0; k < 16; ++k) {
                out[b * 32 + k] = d * float(int(blk[2 + k] & 0x0F) - 8);
                out[b * 32 + 16 + k] = d * float(int((blk[2 + k] >> 4) & 0x0F) - 8);
            }
        }
        return true;
    }
    if (type == 6u) { // Q5_0 (22 B / 32 weights)
        size_t nb = count >> 5; std::vector<uint8_t> raw(nb * 22u);
        if (!f.read(reinterpret_cast<char*>(raw.data()), raw.size())) return false;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw.data() + b * 22u;
            float d = fp16_fn(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            uint32_t qh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8) | (uint32_t(blk[4]) << 16) | (uint32_t(blk[5]) << 24);
            for (int j = 0; j < 16; ++j) {
                uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
                uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;
                int32_t x0 = int32_t((blk[6 + j] & 0x0F) | xh_0) - 16;
                int32_t x1 = int32_t((blk[6 + j] >>   4) | xh_1) - 16;
                out[b * 32 + j]      = float(x0) * d;
                out[b * 32 + 16 + j] = float(x1) * d;
            }
        }
        return true;
    }
    if (type == 7u) { // Q5_1 (24 B / 32 weights)
        size_t nb = count >> 5; std::vector<uint8_t> raw(nb * 24u);
        if (!f.read(reinterpret_cast<char*>(raw.data()), raw.size())) return false;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw.data() + b * 24u;
            float d = fp16_fn(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            float m = fp16_fn(uint16_t(blk[2]) | (uint16_t(blk[3]) << 8));
            uint32_t qh = uint32_t(blk[4]) | (uint32_t(blk[5]) << 8) | (uint32_t(blk[6]) << 16) | (uint32_t(blk[7]) << 24);
            for (int j = 0; j < 16; ++j) {
                uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
                uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;
                uint8_t x0 = (blk[8 + j] & 0x0F) | xh_0;
                uint8_t x1 = (blk[8 + j] >>   4) | xh_1;
                out[b * 32 + j]      = float(x0) * d + m;
                out[b * 32 + 16 + j] = float(x1) * d + m;
            }
        }
        return true;
    }
    if (type == 12u) { // Q4_K (144 B / 256 weights)
        size_t nb = count >> 8; std::vector<uint8_t> raw(nb * 144u);
        if (!f.read(reinterpret_cast<char*>(raw.data()), raw.size())) return false;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw.data() + b * 144u;
            float d = fp16_fn(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            float dm = fp16_fn(uint16_t(blk[2]) | (uint16_t(blk[3]) << 8));
            const uint8_t* sc = blk + 4; const uint8_t* qs = blk + 16; float* dst = out + b * 256;
            for (int j = 0, is = 0; j < 256; j += 64, qs += 32, is += 2) {
                uint8_t sc1, m1, sc2, m2; get_scale_min_k4(is, sc, sc1, m1); get_scale_min_k4(is + 1, sc, sc2, m2);
                for (int l = 0; l < 32; ++l) dst[j + l]      = (d * sc1) * float(qs[l] & 0x0F) - (dm * m1);
                for (int l = 0; l < 32; ++l) dst[j + 32 + l] = (d * sc2) * float(qs[l] >> 4)   - (dm * m2);
            }
        }
        return true;
    }
    if (type == 14u) { // Q6_K (210 B / 256 weights)
        size_t nb = count >> 8; std::vector<uint8_t> raw(nb * 210u);
        if (!f.read(reinterpret_cast<char*>(raw.data()), raw.size())) return false;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw.data() + b * 210u;
            const uint8_t* ql = blk; const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            float d = fp16_fn(uint16_t(blk[208]) | (uint16_t(blk[209]) << 8));
            float* dst = out + b * 256;
            for (int n = 0; n < 256; n += 128, dst += 128, ql += 64, qh += 32, sc += 8) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    dst[l +  0] = d * sc[is + 0] * (int8_t((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    dst[l + 32] = d * sc[is + 2] * (int8_t((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    dst[l + 64] = d * sc[is + 4] * (int8_t((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    dst[l + 96] = d * sc[is + 6] * (int8_t((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                }
            }
        }
        return true;
    }
    return false;
}


static inline float kq_fp16_to_fp32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu, bits = 0;
    if (exp == 0) {
        if (mant != 0) { exp = 1; while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; } mant &= 0x03FFu; bits = sign | ((exp + 112u) << 23) | (mant << 13); }
        else bits = sign;
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}

inline bool dequant_kquant_row(uint32_t ggmlType, const uint8_t* srcRow, float* out, uint32_t cols) {
    if ((cols & 255u) != 0u) return false;
    size_t nb = size_t(cols) >> 8;
    if (ggmlType == 12u) { // GGML_TYPE_Q4_K (144 B / 256 weights)
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = srcRow + b * 144u;
            float d  = kq_fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            float dm = kq_fp16_to_fp32(uint16_t(blk[2]) | (uint16_t(blk[3]) << 8));
            const uint8_t* sc = blk + 4; const uint8_t* qs = blk + 16; float* dst = out + b * 256u;
            for (int j = 0, is = 0; j < 256; j += 64, qs += 32, is += 2) {
                uint8_t sc1, m1, sc2, m2; get_scale_min_k4(is, sc, sc1, m1); get_scale_min_k4(is + 1, sc, sc2, m2);
                for (int l = 0; l < 32; ++l) dst[j + l]      = (d * sc1) * float(qs[l] & 0x0F) - (dm * m1);
                for (int l = 0; l < 32; ++l) dst[j + 32 + l] = (d * sc2) * float(qs[l] >> 4)   - (dm * m2);
            }
        }
        return true;
    }
    if (ggmlType == 13u) { // GGML_TYPE_Q5_K (176 B / 256 weights)
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = srcRow + b * 176u;
            float d  = kq_fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            float dm = kq_fp16_to_fp32(uint16_t(blk[2]) | (uint16_t(blk[3]) << 8));
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            float* dst = out + b * 256u;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0, is = 0; j < 256; j += 64, ql += 32, is += 2) {
                uint8_t sc1, m1, sc2, m2; get_scale_min_k4(is, sc, sc1, m1); get_scale_min_k4(is + 1, sc, sc2, m2);
                const float d1 = d * sc1, min1 = dm * m1;
                const float d2 = d * sc2, min2 = dm * m2;
                for (int l = 0; l < 32; ++l) {
                    dst[j + l]      = d1 * float((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - min1;
                    dst[j + 32 + l] = d2 * float((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - min2;
                }
                u1 <<= 2; u2 <<= 2;
            }
        }
        return true;
    }    if (ggmlType == 14u) { // GGML_TYPE_Q6_K (210 B / 256 weights)
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = srcRow + b * 210u;
            const uint8_t* ql = blk; const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            float d = kq_fp16_to_fp32(uint16_t(blk[208]) | (uint16_t(blk[209]) << 8));
            float* dst = out + b * 256u;
            for (int n = 0; n < 256; n += 128, dst += 128, ql += 64, qh += 32, sc += 8) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    dst[l +  0] = d * sc[is + 0] * (int8_t((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    dst[l + 32] = d * sc[is + 2] * (int8_t((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    dst[l + 64] = d * sc[is + 4] * (int8_t((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    dst[l + 96] = d * sc[is + 6] * (int8_t((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                }
            }
        }
        return true;
    }
    return false;
}
inline void host_matmul_f32_omp(float* out, const float* w, const float* x, int cols, int rows) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* row = w + size_t(r) * cols;
        float s = 0.0f;
        #pragma omp simd reduction(+:s)
        for (int c = 0; c < cols; ++c) s += row[c] * x[c];
        out[r] = s;
    }
}

} // namespace pxvc
#include <regex>
#include <string>

namespace pxvc {
struct TensorOverride { std::regex re; bool useSpu; };
inline int match_tensor_override(const std::string& name, const std::vector<TensorOverride>& rules) {
    for (size_t i = rules.size(); i > 0; --i) {
        if (std::regex_search(name, rules[i - 1].re)) return rules[i - 1].useSpu ? 1 : 0;
    }
    return -1; // default auto-policy
}
} // namespace pxvc
