#include "../spu/q4_vec.h"
#include "../spu/iq4nl_vec.h"
#include "../spu/q4k_vec.h"
#include "../spu/q6k_vec.h"
#include "../spu/iq4xs_vec.h"
#include "../spu/q5k_vec.h"
#include "../spu/q8_vec.h"
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

// Vendored upstream ggml dequantization references (MIT License, Copyright (c) 2023-2024 The ggml authors)
static float ggml_fp16_to_fp32(uint16_t h) {
    uint32_t s = (uint32_t(h & 0x8000u)) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits = 0;
    if (e == 0) { if (m != 0) { e = 113; while ((m & 0x400u) == 0) { m <<= 1; --e; } m &= 0x3FFu; bits = s | (e << 23) | (m << 13); } else bits = s; }
    else if (e == 31) bits = s | 0x7F800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}
static void dequantize_row_q8_0(const uint8_t* raw, float* y, int64_t k) {
    for (int64_t i = 0; i < k / 32; ++i) {
        const uint8_t* blk = raw + i * 34; uint16_t hd; std::memcpy(&hd, blk, 2); float d = ggml_fp16_to_fp32(hd);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int j = 0; j < 32; ++j) y[i * 32 + j] = qs[j] * d;
    }
}
static void dequantize_row_q4_K(const uint8_t* raw, float* y, int64_t k) {
    for (int64_t i = 0; i < k / 256; ++i) {
        const uint8_t* blk = raw + i * 144; uint16_t hd, hdm; std::memcpy(&hd, blk, 2); std::memcpy(&hdm, blk + 2, 2);
        float d = ggml_fp16_to_fp32(hd), dm = ggml_fp16_to_fp32(hdm); const uint8_t* q = blk + 16; int is = 0;
        for (int j = 0; j < 256; j += 64, q += 32, is += 2) {
            uint8_t sc1, m1, sc2, m2; get_scale_min_k4(is, blk + 4, &sc1, &m1); get_scale_min_k4(is + 1, blk + 4, &sc2, &m2);
            for (int l = 0; l < 32; ++l) y[i * 256 + j + l]      = d * sc1 * (q[l] & 0xF) - dm * m1;
            for (int l = 0; l < 32; ++l) y[i * 256 + j + 32 + l] = d * sc2 * (q[l] >> 4)  - dm * m2;
        }
    }
}
static void dequantize_row_q5_K(const uint8_t* raw, float* y, int64_t k) {
    for (int64_t i = 0; i < k / 256; ++i) {
        const uint8_t* blk = raw + i * 176; uint16_t hd, hdm; std::memcpy(&hd, blk, 2); std::memcpy(&hdm, blk + 2, 2);
        float d = ggml_fp16_to_fp32(hd), dm = ggml_fp16_to_fp32(hdm); const uint8_t* qh = blk + 16; const uint8_t* ql = blk + 48;
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64, ql += 32, is += 2, u1 <<= 2, u2 <<= 2) {
            uint8_t sc1, m1, sc2, m2; get_scale_min_k4(is, blk + 4, &sc1, &m1); get_scale_min_k4(is + 1, blk + 4, &sc2, &m2);
            for (int l = 0; l < 32; ++l) y[i * 256 + j + l]      = d * sc1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - dm * m1;
            for (int l = 0; l < 32; ++l) y[i * 256 + j + 32 + l] = d * sc2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - dm * m2;
        }
    }
}
static void dequantize_row_q6_K(const uint8_t* raw, float* y, int64_t k) {
    for (int64_t i = 0; i < k / 256; ++i) {
        const uint8_t* blk = raw + i * 210; uint16_t hd; std::memcpy(&hd, blk + 208, 2); float d = ggml_fp16_to_fp32(hd);
        const uint8_t* ql = blk; const uint8_t* qh = blk + 128; const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = int8_t((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = int8_t((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = int8_t((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = int8_t((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[i * 256 + n + l +  0] = d * sc[is + 0] * q1; y[i * 256 + n + l + 32] = d * sc[is + 2] * q2;
                y[i * 256 + n + l + 64] = d * sc[is + 4] * q3; y[i * 256 + n + l + 96] = d * sc[is + 6] * q4;
            }
        }
    }
}
static void dequantize_row_iq4_xs(const uint8_t* raw, float* y, int64_t k) {
    static const int8_t kvalues[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    for (int64_t i = 0; i < k / 256; ++i) {
        const uint8_t* blk = raw + i * 136; uint16_t hd; std::memcpy(&hd, blk, 2); float d = ggml_fp16_to_fp32(hd);
        uint16_t sh; std::memcpy(&sh, blk + 2, 2); const uint8_t* sl = blk + 4; const uint8_t* qs = blk + 8;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            float dl = d * float(ls - 32);
            for (int j = 0; j < 16; ++j) { y[i*256 + ib*32 + j] = dl * kvalues[qs[ib*16 + j] & 0xF]; y[i*256 + ib*32 + j + 16] = dl * kvalues[qs[ib*16 + j] >> 4]; }
        }
    }
}
static double rel_abs_err(float got, const std::vector<float>& w, const std::vector<float>& x) {
    double ref = 0.0, mag = 0.0; for (size_t i = 0; i < x.size(); ++i) { ref += double(w[i]) * double(x[i]); mag += std::fabs(double(w[i]) * double(x[i])); }
    return std::fabs(double(got) - ref) / std::max(1e-12, mag);
}
int main() {
    const uint32_t N = 1024, nb32 = N / 32; std::mt19937 rng(42u); std::uniform_real_distribution<float> xf(-1.0f, 1.0f); std::uniform_int_distribution<int> bd(0, 255);
    std::vector<float> x(N), wf(N); alignas(16) vec_float4 vx[N / 4];
    for (uint32_t i = 0; i < N; ++i) x[i] = xf(rng);
    for (uint32_t i = 0; i < N / 4; ++i) vx[i] = spu_make_f4(x[4*i], x[4*i+1], x[4*i+2], x[4*i+3]);
    double worst = 0.0;
    // 1. Q4_0 & IQ4_NL (split-scale SPU layout)
    static const int8_t iq_lut[16] = { -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113 };
    alignas(16) uint8_t r32[128 + 32 * 16] = {}; float* sc32 = reinterpret_cast<float*>(r32); uint8_t* qs32 = r32 + 128;
    for (uint32_t b = 0; b < nb32; ++b) { sc32[b] = (b & 1) ? 0.125f : -0.075f; for (int j = 0; j < 16; ++j) qs32[b*16+j] = uint8_t(bd(rng)); }
    for (uint32_t b = 0; b < nb32; ++b) for (int j = 0; j < 16; ++j) { uint8_t q = qs32[b*16+j]; wf[b*32+2*j] = sc32[b] * float(int(int8_t((q & 0xF) << 4)) >> 4); wf[b*32+2*j+1] = sc32[b] * float(int(int8_t(q & 0xF0)) >> 4); }
    worst = std::max(worst, rel_abs_err(dot_q4_row(r32, vx, N), wf, x));
    for (uint32_t b = 0; b < nb32; ++b) for (int j = 0; j < 16; ++j) { uint8_t q = qs32[b*16+j]; wf[b*32+j] = sc32[b] * float(iq_lut[q & 0xF]); wf[b*32+j+16] = sc32[b] * float(iq_lut[q >> 4]); }
    worst = std::max(worst, rel_abs_err(dot_iq4nl_row(r32, vx, N), wf, x));
    // 2. Q8_0 (vectorized memcpy + spu_convtf)
    alignas(16) uint8_t r8[32 * 34]; for (auto& v : r8) v = uint8_t(bd(rng));
    for (int b = 0; b < 32; ++b) { uint16_t d = (b & 1) ? 0x2400u : 0xA200u; std::memcpy(&r8[b * 34], &d, 2); }
    dequantize_row_q8_0(r8, wf.data(), N); worst = std::max(worst, rel_abs_err(dot_q8_row(r8, vx, N), wf, x));
    // 3. Q4_K (all 8 scale branches)
    alignas(16) uint8_t r4k[4 * 144]; for (auto& v : r4k) v = uint8_t(bd(rng));
    for (int b = 0; b < 4; ++b) { uint16_t d = 0x2400u, dm = 0x2000u; std::memcpy(&r4k[b*144], &d, 2); std::memcpy(&r4k[b*144+2], &dm, 2); }
    dequantize_row_q4_K(r4k, wf.data(), N); worst = std::max(worst, rel_abs_err(dot_q4k_row(r4k, vx, N), wf, x));
    // 4. Q5_K (8 scale branches + qh=0x00 and qh=0xFF)
    for (uint8_t qhFill : { uint8_t(0x00u), uint8_t(0xFFu), uint8_t(0xA5u) }) {
        alignas(16) uint8_t r5k[4 * 176]; for (auto& v : r5k) v = uint8_t(bd(rng));
        for (int b = 0; b < 4; ++b) { uint16_t d = 0x2400u, dm = 0x2000u; std::memcpy(&r5k[b*176], &d, 2); std::memcpy(&r5k[b*176+2], &dm, 2); std::memset(&r5k[b*176+16], qhFill, 32); }
        dequantize_row_q5_K(r5k, wf.data(), N); worst = std::max(worst, rel_abs_err(dot_q5k_row(r5k, vx, N), wf, x));
    }
    // 5. Q6_K (all-zero -> -32, all-63 -> +31, and random signed int8 scales)
    for (int mode = 0; mode < 3; ++mode) {
        alignas(16) uint8_t r6k[4 * 210]; for (auto& v : r6k) v = (mode == 0) ? 0u : (mode == 1) ? 0xFFu : uint8_t(bd(rng));
        for (int b = 0; b < 4; ++b) { uint16_t d = 0x2200u; std::memcpy(&r6k[b*210+208], &d, 2); if (mode < 2) std::memset(&r6k[b*210+192], 0xF9, 16); }
        dequantize_row_q6_K(r6k, wf.data(), N); worst = std::max(worst, rel_abs_err(dot_q6k_row(r6k, vx, N), wf, x));
    }
    // 6. IQ4_XS
    alignas(16) uint8_t rixs[4 * 136]; for (auto& v : rixs) v = uint8_t(bd(rng));
    for (int b = 0; b < 4; ++b) { uint16_t d = 0x2300u; std::memcpy(&rixs[b*136], &d, 2); }
    dequantize_row_iq4_xs(rixs, wf.data(), N); worst = std::max(worst, rel_abs_err(dot_iq4xs_row(rixs, vx, N), wf, x));

    CHECK(dot_q4_row(r32+4, vx, N) == 0.0f && dot_iq4nl_row(r32+4, vx, N) == 0.0f && dot_q4k_row(r4k+4, vx, N) == 0.0f && dot_q5k_row(r4k+4, vx, N) == 0.0f && dot_q6k_row(r4k+4, vx, N) == 0.0f && dot_iq4xs_row(rixs+4, vx, N) == 0.0f);
    CHECK(worst < 1e-7);
    std::printf("[PASS] Gate 2 test_q4k_vec (all 7 formats Q4_0/IQ4_NL/Q4_K/Q6_K/IQ4_XS/Q5_K/Q8_0, worst_rel_err=%.3e)\n", worst);
    return 0;
}
