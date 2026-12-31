#ifndef PXVC_SPU_Q4K_VEC_H
#define PXVC_SPU_Q4K_VEC_H
#include <spu_intrinsics.h>
#include <stdint.h>
#ifdef __SPU__
#define spu_make_f4(a,b,c,d) ((vec_float4){(a),(b),(c),(d)})
#endif
static inline float spu_fp16_le_to_f32(unsigned char lo, unsigned char hi) {
    unsigned int h = (unsigned int)lo | ((unsigned int)hi << 8);
    union { unsigned int u; float f; } u;
    u.u = ((h & 0x8000u) << 16) | ((h & 0x7FFFu) << 13);
    return u.f * 5.192296858534828e33f;
}
static inline void get_scale_min_k4(unsigned int j, const unsigned char *q, unsigned char *d, unsigned char *m) {
    if (j < 4u) { *d = q[j] & 63u; *m = q[j + 4u] & 63u; }
    else { *d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4); *m = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4); }
}
static const vec_uchar16 q4k_shuf_0 = { 0,0x80,0x80,0x80, 1,0x80,0x80,0x80, 2,0x80,0x80,0x80, 3,0x80,0x80,0x80 };
static const vec_uchar16 q4k_shuf_1 = { 4,0x80,0x80,0x80, 5,0x80,0x80,0x80, 6,0x80,0x80,0x80, 7,0x80,0x80,0x80 };
static const vec_uchar16 q4k_shuf_2 = { 8,0x80,0x80,0x80, 9,0x80,0x80,0x80, 10,0x80,0x80,0x80, 11,0x80,0x80,0x80 };
static const vec_uchar16 q4k_shuf_3 = { 12,0x80,0x80,0x80, 13,0x80,0x80,0x80, 14,0x80,0x80,0x80, 15,0x80,0x80,0x80 };
static inline void dot_q4k_blk(const unsigned char *blk, const vec_float4 *xb, vec_uint4 vm, vec_float4 *tot) {
    float d = spu_fp16_le_to_f32(blk[0], blk[1]), dm = spu_fp16_le_to_f32(blk[2], blk[3]);
    const unsigned char *sc = blk + 4; const vec_uchar16 *qv = (const vec_uchar16 *)(blk + 16);
    for (unsigned int g = 0u; g < 4u; ++g, xb += 16) {
        unsigned int is = g << 1; unsigned char sc1, m1, sc2, m2; get_scale_min_k4(is, sc, &sc1, &m1); get_scale_min_k4(is + 1u, sc, &sc2, &m2);
        vec_uchar16 p0 = qv[is], p1 = qv[is + 1u], h0 = (vec_uchar16)spu_sl((vec_uint4)p0, 4), h1 = (vec_uchar16)spu_sl((vec_uint4)p1, 4);
        vec_float4 qx0 = spu_mul(spu_convtf(spu_and((vec_uint4)spu_shuffle(h0,h0,q4k_shuf_0),vm),28),xb[0]), sx0 = spu_add(xb[0],xb[1]);
        qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h0,h0,q4k_shuf_1),vm),28),xb[1],qx0); qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h0,h0,q4k_shuf_2),vm),28),xb[2],qx0); sx0 = spu_add(sx0,xb[2]);
        qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h0,h0,q4k_shuf_3),vm),28),xb[3],qx0); sx0 = spu_add(sx0,xb[3]); qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h1,h1,q4k_shuf_0),vm),28),xb[4],qx0); sx0 = spu_add(sx0,xb[4]);
        qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h1,h1,q4k_shuf_1),vm),28),xb[5],qx0); sx0 = spu_add(sx0,xb[5]); qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h1,h1,q4k_shuf_2),vm),28),xb[6],qx0); sx0 = spu_add(sx0,xb[6]);
        qx0 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(h1,h1,q4k_shuf_3),vm),28),xb[7],qx0); sx0 = spu_add(sx0,xb[7]);
        vec_float4 qx1 = spu_mul(spu_convtf(spu_and((vec_uint4)spu_shuffle(p0,p0,q4k_shuf_0),vm),28),xb[8]), sx1 = spu_add(xb[8],xb[9]);
        qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p0,p0,q4k_shuf_1),vm),28),xb[9],qx1); qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p0,p0,q4k_shuf_2),vm),28),xb[10],qx1); sx1 = spu_add(sx1,xb[10]);
        qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p0,p0,q4k_shuf_3),vm),28),xb[11],qx1); sx1 = spu_add(sx1,xb[11]); qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p1,p1,q4k_shuf_0),vm),28),xb[12],qx1); sx1 = spu_add(sx1,xb[12]);
        qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p1,p1,q4k_shuf_1),vm),28),xb[13],qx1); sx1 = spu_add(sx1,xb[13]); qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p1,p1,q4k_shuf_2),vm),28),xb[14],qx1); sx1 = spu_add(sx1,xb[14]);
        qx1 = spu_madd(spu_convtf(spu_and((vec_uint4)spu_shuffle(p1,p1,q4k_shuf_3),vm),28),xb[15],qx1); sx1 = spu_add(sx1,xb[15]);
        *tot = spu_madd(qx0, spu_splats(d*(float)sc1), *tot); *tot = spu_nmsub(sx0, spu_splats(dm*(float)m1), *tot);
        *tot = spu_madd(qx1, spu_splats(d*(float)sc2), *tot); *tot = spu_nmsub(sx1, spu_splats(dm*(float)m2), *tot);
    }
}
static __attribute__((noinline)) float dot_q4k_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n) {
    if ((n & 255u) != 0u || (((uintptr_t)row_bytes) & 15u) != 0u) return 0.0f;
    unsigned int nb = n >> 8; vec_float4 t0 = spu_splats(0.0f), t1 = spu_splats(0.0f); vec_uint4 vm = spu_splats(0xF0000000u); unsigned int b = 0u;
    for (; b + 1u < nb; b += 2u) { dot_q4k_blk(row_bytes + b * 144u, vx + (b << 6), vm, &t0); dot_q4k_blk(row_bytes + (b + 1u) * 144u, vx + ((b + 1u) << 6), vm, &t1); }
    if (b < nb) dot_q4k_blk(row_bytes + b * 144u, vx + (b << 6), vm, &t0);
    t0 = spu_add(t0, t1); return spu_extract(t0,0) + spu_extract(t0,1) + spu_extract(t0,2) + spu_extract(t0,3);
}
#endif
