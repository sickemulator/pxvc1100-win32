#ifndef PXVC_SPU_Q5K_VEC_H
#define PXVC_SPU_Q5K_VEC_H
#include "q4k_vec.h"
static __attribute__((noinline)) float dot_q5k_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n) {
    if ((n & 255u) != 0u || (((uintptr_t)row_bytes) & 15u) != 0u) return 0.0f;
    unsigned int nb = n >> 8; vec_float4 total = spu_splats(0.0f); vec_uchar16 nib = spu_splats((unsigned char)0x0Fu), b16 = spu_splats((unsigned char)16u);
    for (unsigned int b = 0u; b < nb; ++b) {
        const unsigned char *blk = row_bytes + b * 176u; float d = spu_fp16_le_to_f32(blk[0], blk[1]), dm = spu_fp16_le_to_f32(blk[2], blk[3]);
        const unsigned char *sc = blk + 4; const vec_uchar16 *qhv = (const vec_uchar16 *)(blk + 16); const vec_uchar16 *qv = (const vec_uchar16 *)(blk + 48); const vec_float4 *xb = vx + (b << 6); unsigned char u1 = 1u, u2 = 2u;
        for (unsigned int g = 0u; g < 4u; ++g, xb += 16, u1 <<= 2, u2 <<= 2) {
            unsigned int is = g << 1; unsigned char sc1, m1, sc2, m2; get_scale_min_k4(is, sc, &sc1, &m1); get_scale_min_k4(is + 1u, sc, &sc2, &m2);
            vec_uchar16 p0 = qv[is], p1 = qv[is + 1u], m1a = spu_splats(u1), m1b = spu_splats(u2);
            vec_uchar16 q0a = spu_or(spu_and(p0, nib), spu_and(spu_cmpeq(spu_and(qhv[0], m1a), m1a), b16)), q0b = spu_or(spu_and(p1, nib), spu_and(spu_cmpeq(spu_and(qhv[1], m1a), m1a), b16));
            vec_uchar16 q1a = spu_or(spu_and((vec_uchar16)spu_rlmask((vec_uint4)p0, -4), nib), spu_and(spu_cmpeq(spu_and(qhv[0], m1b), m1b), b16)), q1b = spu_or(spu_and((vec_uchar16)spu_rlmask((vec_uint4)p1, -4), nib), spu_and(spu_cmpeq(spu_and(qhv[1], m1b), m1b), b16));
            vec_float4 qx0 = spu_mul(spu_convtf((vec_uint4)spu_shuffle(q0a, q0a, q4k_shuf_0), 24), xb[0]), sx0 = spu_add(xb[0], xb[1]);
            qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0a, q0a, q4k_shuf_1), 24), xb[1], qx0); qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0a, q0a, q4k_shuf_2), 24), xb[2], qx0); sx0 = spu_add(sx0, xb[2]);
            qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0a, q0a, q4k_shuf_3), 24), xb[3], qx0); sx0 = spu_add(sx0, xb[3]); qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0b, q0b, q4k_shuf_0), 24), xb[4], qx0); sx0 = spu_add(sx0, xb[4]);
            qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0b, q0b, q4k_shuf_1), 24), xb[5], qx0); sx0 = spu_add(sx0, xb[5]); qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0b, q0b, q4k_shuf_2), 24), xb[6], qx0); sx0 = spu_add(sx0, xb[6]);
            qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0b, q0b, q4k_shuf_3), 24), xb[7], qx0); sx0 = spu_add(sx0, xb[7]);
            vec_float4 qx1 = spu_mul(spu_convtf((vec_uint4)spu_shuffle(q1a, q1a, q4k_shuf_0), 24), xb[8]), sx1 = spu_add(xb[8], xb[9]);
            qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1a, q1a, q4k_shuf_1), 24), xb[9], qx1); qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1a, q1a, q4k_shuf_2), 24), xb[10], qx1); sx1 = spu_add(sx1, xb[10]);
            qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1a, q1a, q4k_shuf_3), 24), xb[11], qx1); sx1 = spu_add(sx1, xb[11]); qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1b, q1b, q4k_shuf_0), 24), xb[12], qx1); sx1 = spu_add(sx1, xb[12]);
            qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1b, q1b, q4k_shuf_1), 24), xb[13], qx1); sx1 = spu_add(sx1, xb[13]); qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1b, q1b, q4k_shuf_2), 24), xb[14], qx1); sx1 = spu_add(sx1, xb[14]);
            qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1b, q1b, q4k_shuf_3), 24), xb[15], qx1); sx1 = spu_add(sx1, xb[15]);
            total = spu_madd(qx0, spu_splats(d * (float)sc1), total); total = spu_nmsub(sx0, spu_splats(dm * (float)m1), total);
            total = spu_madd(qx1, spu_splats(d * (float)sc2), total); total = spu_nmsub(sx1, spu_splats(dm * (float)m2), total);
        }
    }
    return spu_extract(total, 0) + spu_extract(total, 1) + spu_extract(total, 2) + spu_extract(total, 3);
}
#endif
