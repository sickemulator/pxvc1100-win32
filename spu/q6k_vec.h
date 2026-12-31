#ifndef PXVC_SPU_Q6K_VEC_H
#define PXVC_SPU_Q6K_VEC_H
#include "q4k_vec.h"
static __attribute__((noinline)) float dot_q6k_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n) {
    if ((n & 255u) != 0u || (((uintptr_t)row_bytes) & 15u) != 0u) return 0.0f;
    unsigned int nb = n >> 8; vec_float4 total = spu_splats(0.0f); vec_uchar16 nib = spu_splats((unsigned char)0x0Fu), m2 = spu_splats((unsigned char)0x03u);
    for (unsigned int b = 0u; b < nb; ++b) {
        const unsigned char *blk = row_bytes + b * 210u; const signed char *sc = (const signed char *)(blk + 192);
        float d = spu_fp16_le_to_f32(blk[208], blk[209]); vec_uchar16 qlv[8], qhv[4]; __builtin_memcpy(qlv, blk, 128); __builtin_memcpy(qhv, blk + 128, 64); const vec_float4 *xb = vx + (b << 6);
        for (unsigned int h = 0u; h < 2u; ++h, xb += 32, sc += 8) {
            vec_uchar16 l0a = qlv[h*4+0], l0b = qlv[h*4+1], l1a = qlv[h*4+2], l1b = qlv[h*4+3], ha = qhv[h*2+0], hb = qhv[h*2+1];
            vec_uchar16 qs[8] = {
                spu_or(spu_and(l0a, nib), (vec_uchar16)spu_sl((vec_uint4)spu_and(ha, m2), 4)), spu_or(spu_and(l0b, nib), (vec_uchar16)spu_sl((vec_uint4)spu_and(hb, m2), 4)),
                spu_or(spu_and(l1a, nib), (vec_uchar16)spu_sl((vec_uint4)spu_and((vec_uchar16)spu_rlmask((vec_uint4)ha, -2), m2), 4)), spu_or(spu_and(l1b, nib), (vec_uchar16)spu_sl((vec_uint4)spu_and((vec_uchar16)spu_rlmask((vec_uint4)hb, -2), m2), 4)),
                spu_or(spu_and((vec_uchar16)spu_rlmask((vec_uint4)l0a, -4), nib), (vec_uchar16)spu_sl((vec_uint4)spu_and((vec_uchar16)spu_rlmask((vec_uint4)ha, -4), m2), 4)), spu_or(spu_and((vec_uchar16)spu_rlmask((vec_uint4)l0b, -4), nib), (vec_uchar16)spu_sl((vec_uint4)spu_and((vec_uchar16)spu_rlmask((vec_uint4)hb, -4), m2), 4)),
                spu_or(spu_and((vec_uchar16)spu_rlmask((vec_uint4)l1a, -4), nib), (vec_uchar16)spu_sl((vec_uint4)spu_and((vec_uchar16)spu_rlmask((vec_uint4)ha, -6), m2), 4)), spu_or(spu_and((vec_uchar16)spu_rlmask((vec_uint4)l1b, -4), nib), (vec_uchar16)spu_sl((vec_uint4)spu_and((vec_uchar16)spu_rlmask((vec_uint4)hb, -6), m2), 4))
            };
            for (unsigned int g = 0u; g < 8u; ++g) {
                vec_uchar16 q = qs[g]; const vec_float4 *xg = xb + (g << 2);
                vec_float4 qx = spu_mul(spu_convtf((vec_uint4)spu_shuffle(q, q, q4k_shuf_0), 24), xg[0]), sx = spu_add(xg[0], xg[1]);
                qx = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q, q, q4k_shuf_1), 24), xg[1], qx); qx = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q, q, q4k_shuf_2), 24), xg[2], qx); sx = spu_add(sx, xg[2]);
                qx = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q, q, q4k_shuf_3), 24), xg[3], qx); sx = spu_add(sx, xg[3]);
                total = spu_madd(spu_nmsub(sx, spu_splats(32.0f), qx), spu_splats(d * (float)sc[g]), total);
            }
        }
    }
    return spu_extract(total, 0) + spu_extract(total, 1) + spu_extract(total, 2) + spu_extract(total, 3);
}
#endif
