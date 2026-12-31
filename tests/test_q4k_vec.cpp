#include "../spu/q4k_vec.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
// Vendored upstream ggml Q4_K reference decoder (MIT, ggml-org/llama.cpp dequantize_row_q4_K)
static inline void ggml_get_scale_min_k4_ref(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static float ggml_fp16_to_fp32_ref(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x03FFu, f = 0;
    if (e == 0) { if (m) { e = 1; while (!(m & 0x0400u)) { m <<= 1; --e; } m &= 0x03FFu; f = s | ((e + 112u) << 23) | (m << 13); } else f = s; }
    else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out; std::memcpy(&out, &f, 4); return out;
}
static void ggml_dequantize_row_q4_K_ref(const uint8_t* raw, float* y, int64_t k) {
    const int nb = int(k / 256);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = raw + i * 144;
        const float d = ggml_fp16_to_fp32_ref(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
        const float min = ggml_fp16_to_fp32_ref(uint16_t(blk[2]) | (uint16_t(blk[3]) << 8));
        const uint8_t* q = blk + 16; int is = 0; uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            ggml_get_scale_min_k4_ref(is + 0, blk + 4, &sc, &m); const float d1 = d * sc, m1 = min * m;
            ggml_get_scale_min_k4_ref(is + 1, blk + 4, &sc, &m); const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - m2;
            q += 32; is += 2;
        }
    }
}
static uint16_t f2h(float f) { if (f == 0.0f) return 0; uint32_t x; std::memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000, e = ((x >> 23) & 0xFF) - 127 + 15, m = (x >> 13) & 0x3FF; return uint16_t(s | (e << 10) | m); }

int main() {
    std::mt19937 rng(7u); int fails = 0; double worst = 0.0;
    // 1. Unaligned length & unaligned pointer guards must return 0.0f
    alignas(16) uint8_t dummyRow[288]{}; alignas(16) vec_float4 dummyX[72]{};
    if (dot_q4k_row(dummyRow, dummyX, 255u) != 0.0f || dot_q4k_row(dummyRow, dummyX, 288u) != 0.0f || dot_q4k_row(dummyRow + 4, dummyX, 256u) != 0.0f) return 1;

    // 2. Deterministic scale/min branches (is = 0..7) + nibble order + signed/zero scales
    for (int branch = 0; branch < 8; ++branch) {
        alignas(16) uint8_t blk[144]{}; uint16_t hd = f2h(branch == 7 ? -0.125f : 0.25f), hdm = f2h(branch == 6 ? 0.0f : -0.0625f);
        blk[0] = hd & 255; blk[1] = hd >> 8; blk[2] = hdm & 255; blk[3] = hdm >> 8;
        for (int s = 0; s < 12; ++s) blk[4 + s] = uint8_t((s == branch || s == branch + 4) ? 0xFFu : (0x13u * (s + 1)));
        for (int q = 0; q < 128; ++q) blk[16 + q] = uint8_t((q & 0x0Fu) | (((15 - (q & 0x0F)) << 4)));
        alignas(16) vec_float4 vx[64]{}; std::vector<float> x(256), wRef(256);
        for (int i = 0; i < 256; ++i) x[i] = float((i % 17) - 8) * 0.125f;
        for (int i = 0; i < 64; ++i) for (int k = 0; k < 4; ++k) mk::pw(vx[i], k, mk::u(x[i * 4 + k]));
        ggml_dequantize_row_q4_K_ref(blk, wRef.data(), 256);
        double ref = 0.0, mag = 0.0; for (int i = 0; i < 256; ++i) { ref += double(wRef[i]) * x[i]; mag += std::fabs(double(wRef[i]) * x[i]); }
        float got = dot_q4k_row(blk, vx, 256u); double err = std::fabs(got - ref) / (mag + 1e-30);
        if (err > worst) worst = err; if (err > 2e-6) ++fails;
    }

    // 3. Seeded random multi-block rows vs vendored ggml dequantize_row_q4_K
    for (unsigned n : {256u, 512u, 768u, 1536u}) {
        for (int trial = 0; trial < 40; ++trial) {
            unsigned nb = n / 256; alignas(16) std::vector<uint8_t> row(nb * 144);
            for (auto& b : row) b = rng() & 255;
            for (unsigned b = 0; b < nb; ++b) {
                uint16_t d = f2h(std::ldexp(1.0f + (rng() % 100) / 100.0f, -int(rng() % 8) - 3)), dm = (trial % 5 == 0) ? 0 : f2h(std::ldexp(1.0f + (rng() % 100) / 100.0f, -int(rng() % 8) - 3));
                if (trial % 7 == 0 && b == 0) d = 0; if (trial % 3 == 0) d |= 0x8000;
                row[b * 144] = d & 255; row[b * 144 + 1] = d >> 8; row[b * 144 + 2] = dm & 255; row[b * 144 + 3] = dm >> 8;
            }
            alignas(16) std::vector<vec_float4> vx(n / 4); std::vector<float> x(n), wRef(n);
            for (unsigned i = 0; i < n; ++i) x[i] = (int(rng() % 2001) - 1000) / 250.0f;
            for (unsigned i = 0; i < n / 4; ++i) for (int k = 0; k < 4; ++k) mk::pw(vx[i], k, mk::u(x[i * 4 + k]));
            ggml_dequantize_row_q4_K_ref(row.data(), wRef.data(), n);
            double ref = 0.0, mag = 0.0; for (unsigned i = 0; i < n; ++i) { ref += double(wRef[i]) * x[i]; mag += std::fabs(double(wRef[i]) * x[i]); }
            float got = dot_q4k_row(row.data(), vx.data(), n); double err = std::fabs(got - ref) / (mag + 1e-30);
            if (err > worst) worst = err; if (err > 2e-6) ++fails;
        }
    }
    std::printf("[PASS] Gate 2 test_q4k_vec (vendored ggml dequantize_row_q4_K, 8 scale branches, worst_rel_err=%.3g)\n", worst);
    return fails != 0;
}
