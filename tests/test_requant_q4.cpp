#include "pxvc_quant_layout.hpp"
#include <algorithm>
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

// Vendored ggml Q4_0 reference quantizer (MIT, ggml-org/llama.cpp quantize_row_q4_0_ref)
static uint16_t f32_to_f16_ref(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t s = (u >> 16) & 0x8000u; int32_t e = int32_t((u >> 23) & 0xFFu) - 112; uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return uint16_t(s);
    if (e >= 31) return uint16_t(s | 0x7C00u);
    return uint16_t(s | (uint32_t(e) << 10) | (m >> 13));
}
static float f16_to_f32_ref(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x03FFu, f = 0;
    if (e == 0) { if (m) { e = 1; while (!(m & 0x0400u)) { m <<= 1; --e; } m &= 0x03FFu; f = s | ((e + 112u) << 23) | (m << 13); } else f = s; }
    else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out; std::memcpy(&out, &f, 4); return out;
}
static void ggml_quantize_q4_0_ref(const float* src, uint8_t blk18[18]) {
    float amax = 0.0f, max = 0.0f;
    for (int j = 0; j < 32; ++j) { float v = src[j]; if (amax < std::fabs(v)) { amax = std::fabs(v); max = v; } }
    const float d = max / -8.0f, id = (d != 0.0f) ? 1.0f / d : 0.0f;
    uint16_t hd = f32_to_f16_ref(d); blk18[0] = uint8_t(hd & 0xFFu); blk18[1] = uint8_t(hd >> 8);
    for (int j = 0; j < 16; ++j) {
        uint8_t xi0 = uint8_t(std::min(15, std::max(0, int(src[j] * id + 8.5f))));
        uint8_t xi1 = uint8_t(std::min(15, std::max(0, int(src[16 + j] * id + 8.5f))));
        blk18[2 + j] = uint8_t(xi0 | (xi1 << 4));
    }
}
static bool check_be_scale_and_bounds(const float blk[32], const uint8_t sc[4], const uint8_t qb[16], float expected_d) {
    uint32_t expBits = 0; std::memcpy(&expBits, &expected_d, 4);
    bool beMatch = (sc[0] == uint8_t(expBits >> 24)) && (sc[1] == uint8_t(expBits >> 16)) &&
                   (sc[2] == uint8_t(expBits >> 8))  && (sc[3] == uint8_t(expBits));
    if (!beMatch) return false;
    float ad = std::fabs(expected_d);
    for (int k = 0; k < 16; ++k) {
        int s0 = int(qb[k] & 0x0Fu); if (s0 >= 8) s0 -= 16;
        int s1 = int((qb[k] >> 4) & 0x0Fu); if (s1 >= 8) s1 -= 16;
        float lim0 = (ad > 0.0f && std::fabs(blk[2 * k] / ad) > 7.5f) ? ad : 0.5f * ad;
        float lim1 = (ad > 0.0f && std::fabs(blk[2 * k + 1] / ad) > 7.5f) ? ad : 0.5f * ad;
        if (std::fabs(float(s0) * expected_d - blk[2 * k])     > lim0 + 1e-5f) return false;
        if (std::fabs(float(s1) * expected_d - blk[2 * k + 1]) > lim1 + 1e-5f) return false;
    }
    return true;
}

int main() {
    std::mt19937 rng(42u); std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
    // 1. Edge cases: all-zero, negative-only, positive-only, mixed-sign with opposite-sign saturation
    float edges[4][32]{};
    for (int k = 0; k < 32; ++k) { edges[1][k] = -0.25f * float((k % 8) + 1); edges[2][k] = 0.25f * float((k % 8) + 1); }
    edges[3][0] = -8.0f; edges[3][1] = 8.0f; // d = +1.0f; +8.0f saturates to +7 (+7*1.0 vs 8.0 -> err = 1.0 == |d|)
    for (int e = 0; e < 4; ++e) {
        float amax = 0.0f, mx = 0.0f;
        for (int k = 0; k < 32; ++k) if (std::fabs(edges[e][k]) > amax) { amax = std::fabs(edges[e][k]); mx = edges[e][k]; }
        uint8_t sc[4]{}, qb[16]{}; pxvc::pack_q4_0_from_f32(edges[e], sc, qb);
        CHECK(check_be_scale_and_bounds(edges[e], sc, qb, mx / -8.0f));
        // Regression: little-endian scale bytes must fail check_be_scale_and_bounds for non-zero d
        if (mx != 0.0f) { uint8_t le[4] = { sc[3], sc[2], sc[1], sc[0] }; CHECK(!check_be_scale_and_bounds(edges[e], le, qb, mx / -8.0f)); }
    }
    // 2. Cross-check pack_q4_0_from_f32 vs vendored ggml quantizer + repack_quant_row on fp16-exact d
    const auto* q4Fmt = pxvc::find_spurs_quant(2u, 32u); CHECK(q4Fmt != nullptr);
    for (int t = 0; t < 256; ++t) {
        float d_fp16 = f16_to_f32_ref(uint16_t(0x2800u + (t * 13u) % 0x1000u));
        if (t & 1) d_fp16 = -d_fp16;
        float blk[32]; blk[0] = d_fp16 * -8.0f;
        std::uniform_real_distribution<float> sub(-7.5f * std::fabs(d_fp16), 7.5f * std::fabs(d_fp16));
        for (int k = 1; k < 32; ++k) blk[k] = sub(rng);
        uint8_t sc[4]{}, qb[16]{}; pxvc::pack_q4_0_from_f32(blk, sc, qb);
        CHECK(check_be_scale_and_bounds(blk, sc, qb, d_fp16));
        uint8_t ggmlBlk[18]{}, repacked[128]{};
        ggml_quantize_q4_0_ref(blk, ggmlBlk);
        CHECK(pxvc::repack_quant_row(*q4Fmt, ggmlBlk, repacked, 32u, f16_to_f32_ref));
        CHECK(std::memcmp(sc, repacked, 4) == 0);
        CHECK(std::memcmp(qb, repacked + 16, 16) == 0);
    }
    std::printf("[PASS] Gate 1 test_requant_q4 (BE scale, d=max/-8 saturation bound, vendored ggml Q4_0 parity)\n");
    return 0;
}
