#ifndef PXVC_SPU_Q8_VEC_H
#define PXVC_SPU_Q8_VEC_H
#include "q4k_vec.h"
static inline float dot_q8_row(const unsigned char *row, const vec_float4 *vx, unsigned int n) {
    unsigned int nb = n >> 5;
    vec_float4 tot = spu_splats(0.0f);
    for (unsigned int b = 0u; b < nb; ++b) {
        const unsigned char *blk = row + b * 34u;
        float d = spu_fp16_le_to_f32(blk[0], blk[1]);
        const signed char *qs = (const signed char *)(blk + 2);
        const vec_float4 *xb = vx + (b << 3);
        vec_float4 bsum = spu_splats(0.0f);
        for (unsigned int g = 0u; g < 8u; ++g) {
            vec_float4 wv = spu_make_f4((float)qs[g*4+0], (float)qs[g*4+1], (float)qs[g*4+2], (float)qs[g*4+3]);
            bsum = spu_madd(wv, xb[g], bsum);
        }
        tot = spu_madd(bsum, spu_splats(d), tot);
    }
    return spu_extract(tot, 0) + spu_extract(tot, 1) + spu_extract(tot, 2) + spu_extract(tot, 3);
}
#endif
