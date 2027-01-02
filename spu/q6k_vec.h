#ifndef PXVC_SPU_Q6K_VEC_H
#define PXVC_SPU_Q6K_VEC_H

#include "q4k_vec.h"

/*
 * Computes dot product of a single ggml Q6_K row (n weights, n % 256 == 0)
 * against a float vector vx[n] (packed as n/4 vec_float4 elements).
 *
 * Q6_K block layout (210 bytes per 256 weights):
 *   ql[128]   : lower 4 bits of quants
 *   qh[64]    : upper 2 bits of quants
 *   scales[16]: signed int8 scales (1 per 16 weights)
 *   d         : fp16 little-endian super-block scale
 */
static __attribute__((noinline)) float dot_q6k_row(
    const unsigned char *row_bytes,
    const vec_float4 *vx,
    unsigned int n)
{
    if ((n & 255u) != 0u || (((uintptr_t)row_bytes) & 15u) != 0u) {
        return 0.0f;
    }

    const unsigned int nb = n >> 8;
    const float *x = (const float *)vx;
    vec_float4 acc = spu_splats(0.0f);

    for (unsigned int b = 0u; b < nb; ++b) {
        const unsigned char *blk = row_bytes + b * 210u;
        const unsigned char *ql  = blk;
        const unsigned char *qh  = blk + 128;
        const signed char   *sc  = (const signed char *)(blk + 192);
        const float d = spu_fp16_le_to_f32(blk[208], blk[209]);
        const float *xb = x + (b << 8);

        /* Two 128-weight halves per Q6_K super-block */
        for (unsigned int h = 0u; h < 2u; ++h) {
            const unsigned char *qlh = ql + h * 64u;
            const unsigned char *qhh = qh + h * 32u;
            const signed char   *sch = sc + h * 8u;
            const float         *xh  = xb + h * 128u;

            /* 32 lanes across 4 sub-blocks of 32 weights each (8 groups of 16) */
            for (unsigned int l = 0u; l < 32u; l += 4u) {
                const unsigned int is = l >> 4; /* 0 for l=0..15, 1 for l=16..31 */

                const float ds0 = d * (float)sch[is + 0];
                const float ds1 = d * (float)sch[is + 2];
                const float ds2 = d * (float)sch[is + 4];
                const float ds3 = d * (float)sch[is + 6];

                float f0[4], f1[4], f2[4], f3[4];
                for (unsigned int lane = 0u; lane < 4u; ++lane) {
                    const unsigned int idx = l + lane;
                    const unsigned char qh_val = qhh[idx];
                    const unsigned char ql0    = qlh[idx];
                    const unsigned char ql1    = qlh[idx + 32u];
                    f0[lane] = (float)((int)((ql0 & 0x0Fu) | (((qh_val >> 0) & 0x03u) << 4)) - 32);
                    f1[lane] = (float)((int)((ql1 & 0x0Fu) | (((qh_val >> 2) & 0x03u) << 4)) - 32);
                    f2[lane] = (float)((int)((ql0 >> 4)    | (((qh_val >> 4) & 0x03u) << 4)) - 32);
                    f3[lane] = (float)((int)((ql1 >> 4)    | (((qh_val >> 6) & 0x03u) << 4)) - 32);
                }
                const vec_float4 q0 = spu_make_f4(f0[0], f0[1], f0[2], f0[3]);
                const vec_float4 q1 = spu_make_f4(f1[0], f1[1], f1[2], f1[3]);
                const vec_float4 q2 = spu_make_f4(f2[0], f2[1], f2[2], f2[3]);
                const vec_float4 q3 = spu_make_f4(f3[0], f3[1], f3[2], f3[3]);

                const vec_float4 x0 = *(const vec_float4 *)(xh + l +  0u);
                const vec_float4 x1 = *(const vec_float4 *)(xh + l + 32u);
                const vec_float4 x2 = *(const vec_float4 *)(xh + l + 64u);
                const vec_float4 x3 = *(const vec_float4 *)(xh + l + 96u);

                acc = spu_madd(spu_mul(q0, spu_splats(ds0)), x0, acc);
                acc = spu_madd(spu_mul(q1, spu_splats(ds1)), x1, acc);
                acc = spu_madd(spu_mul(q2, spu_splats(ds2)), x2, acc);
                acc = spu_madd(spu_mul(q3, spu_splats(ds3)), x3, acc);
            }
        }
    }

    return spu_extract(acc, 0) + spu_extract(acc, 1) +
           spu_extract(acc, 2) + spu_extract(acc, 3);
}

#endif
