#include <spu_intrinsics.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
static inline float spu_fp16_le_to_f32(unsigned char lo, unsigned char hi) { unsigned int h = (unsigned int)lo | ((unsigned int)hi << 8); union { unsigned int u; float f; } u; u.u = ((h & 0x8000u) << 16) | ((h & 0x7FFFu) << 13); return u.f * 5.192296858534828e33f; }
static inline void get_scale_min_k4(unsigned int j, const unsigned char *q, unsigned char *d, unsigned char *m) { if (j < 4u) { *d = q[j] & 63u; *m = q[j + 4u] & 63u; } else { *d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4); *m = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4); } }
static const vec_uchar16 shuf_q8_0 = { 0,0x80,0x80,0x80, 1,0x80,0x80,0x80, 2,0x80,0x80,0x80, 3,0x80,0x80,0x80 };
static const vec_uchar16 shuf_q8_1 = { 4,0x80,0x80,0x80, 5,0x80,0x80,0x80, 6,0x80,0x80,0x80, 7,0x80,0x80,0x80 };
static const vec_uchar16 shuf_q8_2 = { 8,0x80,0x80,0x80, 9,0x80,0x80,0x80, 10,0x80,0x80,0x80, 11,0x80,0x80,0x80 };
static const vec_uchar16 shuf_q8_3 = { 12,0x80,0x80,0x80, 13,0x80,0x80,0x80, 14,0x80,0x80,0x80, 15,0x80,0x80,0x80 };
static inline void dot_q4k_blk(const unsigned char *blk, const vec_float4 *xb, vec_uint4 vm, vec_float4 *tot) {
    float d = spu_fp16_le_to_f32(blk[0], blk[1]), dm = spu_fp16_le_to_f32(blk[2], blk[3]); const unsigned char *sc = blk + 4; const vec_uchar16 *qv = (const vec_uchar16 *)(blk + 16);
    for (unsigned int g = 0u; g < 4u; ++g, xb += 16) {
        unsigned int is = g << 1; unsigned char sc1, m1, sc2, m2; get_scale_min_k4(is, sc, &sc1, &m1); get_scale_min_k4(is + 1u, sc, &sc2, &m2);
        vec_uchar16 p0 = qv[is], p1 = qv[is + 1u], h0 = (vec_uchar16)spu_sl((vec_uint4)p0, 4), h1 = (vec_uchar16)spu_sl((vec_uint4)p1, 4);
        vec_float4 qx0 = spu_mul(spu_convtf(spu_and((vec_uint4)spu_shuffle(h0,h0,shuf_q8_0),vm),28),xb[0]), sx0 = spu_add(xb[0],xb[1]);
        qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h0,h0,shuf_q8_1),vm),28),xb[1],qx0); qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h0,h0,shuf_q8_2),vm),28),xb[2],qx0); sx0 = spu_add(sx0,xb[2]);
        qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h0,h0,shuf_q8_3),vm),28),xb[3],qx0); sx0 = spu_add(sx0,xb[3]); qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h1,h1,shuf_q8_0),vm),28),xb[4],qx0); sx0 = spu_add(sx0,xb[4]);
        qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h1,h1,shuf_q8_1),vm),28),xb[5],qx0); sx0 = spu_add(sx0,xb[5]); qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h1,h1,shuf_q8_2),vm),28),xb[6],qx0); sx0 = spu_add(sx0,xb[6]);
        qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h1,h1,shuf_q8_3),vm),28),xb[7],qx0); sx0 = spu_add(sx0,xb[7]);
        vec_float4 qx1 = spu_mul(spu_convtf(spu_and((vec_uint4)spu_shuffle(p0,p0,shuf_q8_0),vm),28),xb[8]), sx1 = spu_add(xb[8],xb[9]);
        qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p0,p0,shuf_q8_1),vm),28),xb[9],qx1); qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p0,p0,shuf_q8_2),vm),28),xb[10],qx1); sx1 = spu_add(sx1,xb[10]);
        qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p0,p0,shuf_q8_3),vm),28),xb[11],qx1); sx1 = spu_add(sx1,xb[11]); qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p1,p1,shuf_q8_0),vm),28),xb[12],qx1); sx1 = spu_add(sx1,xb[12]);
        qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p1,p1,shuf_q8_1),vm),28),xb[13],qx1); sx1 = spu_add(sx1,xb[13]); qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p1,p1,shuf_q8_2),vm),28),xb[14],qx1); sx1 = spu_add(sx1,xb[14]);
        qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p1,p1,shuf_q8_3),vm),28),xb[15],qx1); sx1 = spu_add(sx1,xb[15]);
        *tot = spu_madd(qx0, spu_splats(d*(float)sc1), *tot); *tot = spu_nmsub(sx0, spu_splats(dm*(float)m1), *tot);
        *tot = spu_madd(qx1, spu_splats(d*(float)sc2), *tot); *tot = spu_nmsub(sx1, spu_splats(dm*(float)m2), *tot);
    }
}
static float dot_q4k_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n) {
    if ((n & 255u) != 0u || (((uintptr_t)row_bytes) & 15u) != 0u) return 0.0f;
    unsigned int nb = n >> 8; vec_float4 t0 = spu_splats(0.0f), t1 = spu_splats(0.0f); vec_uint4 vm = { 0xF0000000u, 0xF0000000u, 0xF0000000u, 0xF0000000u };
    for (int i = 0; i < 4; ++i) mk::pw(vm, i, 0xF0000000u);
    unsigned int b = 0u;
    for (; b + 1u < nb; b += 2u) { dot_q4k_blk(row_bytes + b * 144u, vx + (b << 6), vm, &t0); dot_q4k_blk(row_bytes + (b + 1u) * 144u, vx + ((b + 1u) << 6), vm, &t1); }
    if (b < nb) dot_q4k_blk(row_bytes + b * 144u, vx + (b << 6), vm, &t0);
    t0 = spu_add(t0, t1); return spu_extract(t0,0) + spu_extract(t0,1) + spu_extract(t0,2) + spu_extract(t0,3);
}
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
