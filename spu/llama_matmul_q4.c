#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include "f5_plan.h"

static unsigned int  ctrl[32]       __attribute__((aligned(128)));
static unsigned int  stat[32]       __attribute__((aligned(128)));
static unsigned int  peer_stat[32]  __attribute__((aligned(128)));
static float         x_ls[2048]     __attribute__((aligned(128)));
#ifndef SPU_COMPACT_BSS
static unsigned char w_row[2][2][2048] __attribute__((aligned(128)));
#endif
static float         y_out[16384]   __attribute__((aligned(128)));

/* Chunked multi-row weight streaming (replaces one-row-per-DMA).
 * Build with -DUSE_CHUNKED_DMA=0 to get the original row-at-a-time path back.
 * Each stream has NBUF buffers of CHUNK_BYTES; one chunk = as many whole rows as fit.
 * CHUNK_BYTES <= 16384 (MFC hard limit); row_stride is always a multiple of 128. */
#ifndef USE_CHUNKED_DMA
#define USE_CHUNKED_DMA 1
#endif
#define NBUF        3u
#define CHUNK_BYTES 8192u
static unsigned char wbuf[2][NBUF][CHUNK_BYTES] __attribute__((aligned(128)));
#ifdef SPU_COMPACT_BSS
typedef char wbuf_alias_ok[(sizeof(wbuf) >= 16384u) ? 1 : -1];
#define w_row ((unsigned char (*)[2][2048])(void *)wbuf)
#endif

static const vec_uchar16 shuf_b0 = { 0,0x80,0x80,0x80, 0,0x80,0x80,0x80, 1,0x80,0x80,0x80, 1,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b1 = { 2,0x80,0x80,0x80, 2,0x80,0x80,0x80, 3,0x80,0x80,0x80, 3,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b2 = { 4,0x80,0x80,0x80, 4,0x80,0x80,0x80, 5,0x80,0x80,0x80, 5,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b3 = { 6,0x80,0x80,0x80, 6,0x80,0x80,0x80, 7,0x80,0x80,0x80, 7,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b4 = { 8,0x80,0x80,0x80, 8,0x80,0x80,0x80, 9,0x80,0x80,0x80, 9,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b5 = { 10,0x80,0x80,0x80, 10,0x80,0x80,0x80, 11,0x80,0x80,0x80, 11,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b6 = { 12,0x80,0x80,0x80, 12,0x80,0x80,0x80, 13,0x80,0x80,0x80, 13,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b7 = { 14,0x80,0x80,0x80, 14,0x80,0x80,0x80, 15,0x80,0x80,0x80, 15,0x80,0x80,0x80 };

static const vec_uchar16 shuf_n0 = { 16,0x80,0x80,0x80, 0,0x80,0x80,0x80, 17,0x80,0x80,0x80, 1,0x80,0x80,0x80 };
static const vec_uchar16 shuf_n1 = { 18,0x80,0x80,0x80, 2,0x80,0x80,0x80, 19,0x80,0x80,0x80, 3,0x80,0x80,0x80 };
static const vec_uchar16 shuf_n2 = { 20,0x80,0x80,0x80, 4,0x80,0x80,0x80, 21,0x80,0x80,0x80, 5,0x80,0x80,0x80 };
static const vec_uchar16 shuf_n3 = { 22,0x80,0x80,0x80, 6,0x80,0x80,0x80, 23,0x80,0x80,0x80, 7,0x80,0x80,0x80 };
static const vec_uchar16 shuf_n4 = { 24,0x80,0x80,0x80, 8,0x80,0x80,0x80, 25,0x80,0x80,0x80, 9,0x80,0x80,0x80 };
static const vec_uchar16 shuf_n5 = { 26,0x80,0x80,0x80, 10,0x80,0x80,0x80, 27,0x80,0x80,0x80, 11,0x80,0x80,0x80 };
static const vec_uchar16 shuf_n6 = { 28,0x80,0x80,0x80, 12,0x80,0x80,0x80, 29,0x80,0x80,0x80, 13,0x80,0x80,0x80 };
static const vec_uchar16 shuf_n7 = { 30,0x80,0x80,0x80, 14,0x80,0x80,0x80, 31,0x80,0x80,0x80, 15,0x80,0x80,0x80 };

static inline float fast_silu(float x)
{
    // Schraudolph + 1-step Taylor exp(-x) approximation (zero libm dependency)
    float z = -x;
    if (z > 80.0f) return 0.0f;
    if (z < -80.0f) return x;
    union { float f; int i; } u;
    u.i = (int)(12102203.0f * z) + 1064866805;
    return x / (1.0f + u.f);
}

static __attribute__((noinline)) float dot_q4_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n) {
    if ((n & 31u) != 0u || (((unsigned int)(unsigned long)row_bytes) & 15u) != 0u) return 0.0f;
    unsigned int nb = n >> 5, sb = (nb * 4u + 15u) & ~15u; const float *scales = (const float *)row_bytes; const vec_uchar16 *qv = (const vec_uchar16 *)(row_bytes + sb);
    vec_float4 t0 = spu_splats(0.0f), t1 = spu_splats(0.0f); vec_uint4 vm = spu_splats(0xF0000000u); unsigned int b = 0;
    for (; b + 1u < nb; b += 2u) {
        vec_float4 s0 = spu_splats(scales[b]), s1 = spu_splats(scales[b+1u]); vec_uchar16 p0 = qv[b], p1 = qv[b+1u], h0 = (vec_uchar16)spu_sl((vec_uint4)p0, 4), h1 = (vec_uchar16)spu_sl((vec_uint4)p1, 4); const vec_float4 *xa = vx + (b<<3), *xb = xa + 8;
        vec_float4 a0 = spu_mul(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n0),vm),28),xa[0]), a1 = spu_mul(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n1),vm),28),xa[1]);
        vec_float4 c0 = spu_mul(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p1,h1,shuf_n0),vm),28),xb[0]), c1 = spu_mul(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p1,h1,shuf_n1),vm),28),xb[1]);
        a0 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n2),vm),28),xa[2],a0); a1 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n3),vm),28),xa[3],a1);
        c0 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p1,h1,shuf_n2),vm),28),xb[2],c0); c1 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p1,h1,shuf_n3),vm),28),xb[3],c1);
        a0 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n4),vm),28),xa[4],a0); a1 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n5),vm),28),xa[5],a1);
        c0 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p1,h1,shuf_n4),vm),28),xb[4],c0); c1 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p1,h1,shuf_n5),vm),28),xb[5],c1);
        a0 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n6),vm),28),xa[6],a0); a1 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n7),vm),28),xa[7],a1);
        c0 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p1,h1,shuf_n6),vm),28),xb[6],c0); c1 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p1,h1,shuf_n7),vm),28),xb[7],c1);
        t0 = spu_madd(spu_add(a0,a1),s0,t0); t1 = spu_madd(spu_add(c0,c1),s1,t1);
    }
    if (b < nb) { vec_float4 s0 = spu_splats(scales[b]); vec_uchar16 p0 = qv[b], h0 = (vec_uchar16)spu_sl((vec_uint4)p0, 4); const vec_float4 *xa = vx + (b<<3); vec_float4 a0 = spu_mul(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n0),vm),28),xa[0]), a1 = spu_mul(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n1),vm),28),xa[1]); a0 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n2),vm),28),xa[2],a0); a1 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n3),vm),28),xa[3],a1); a0 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n4),vm),28),xa[4],a0); a1 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n5),vm),28),xa[5],a1); a0 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n6),vm),28),xa[6],a0); a1 = spu_madd(spu_convtf((vec_int4)spu_and((vec_uint4)spu_shuffle(p0,h0,shuf_n7),vm),28),xa[7],a1); t0 = spu_madd(spu_add(a0,a1),s0,t0); }
    t0 = spu_add(t0, t1); return spu_extract(t0,0) + spu_extract(t0,1) + spu_extract(t0,2) + spu_extract(t0,3);
}

static const vec_uchar16 iq4nl_lut = {
    (unsigned char)-127, (unsigned char)-104, (unsigned char)-83, (unsigned char)-65,
    (unsigned char)-49,  (unsigned char)-35,  (unsigned char)-22, (unsigned char)-10,
    1, 13, 25, 38, 53, 69, 89, 113
};
static const vec_uchar16 shuf_q8_0 = { 0,0x80,0x80,0x80, 1,0x80,0x80,0x80, 2,0x80,0x80,0x80, 3,0x80,0x80,0x80 };
static const vec_uchar16 shuf_q8_1 = { 4,0x80,0x80,0x80, 5,0x80,0x80,0x80, 6,0x80,0x80,0x80, 7,0x80,0x80,0x80 };
static const vec_uchar16 shuf_q8_2 = { 8,0x80,0x80,0x80, 9,0x80,0x80,0x80, 10,0x80,0x80,0x80, 11,0x80,0x80,0x80 };
static const vec_uchar16 shuf_q8_3 = { 12,0x80,0x80,0x80, 13,0x80,0x80,0x80, 14,0x80,0x80,0x80, 15,0x80,0x80,0x80 };

static __attribute__((noinline)) float dot_iq4nl_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n)
{
    unsigned int num_blocks   = n >> 5;
    unsigned int scales_bytes = (num_blocks * 4u + 15u) & ~15u;
    const float *scales       = (const float *)row_bytes;
    const vec_uchar16 *qvecs  = (const vec_uchar16 *)(row_bytes + scales_bytes);

    vec_float4  total   = spu_splats(0.0f);
    vec_uchar16 nibMask = spu_splats((unsigned char)0x0Fu);

    for (unsigned int b = 0; b < num_blocks; ++b) {
        vec_float4  vscale = spu_splats(scales[b]);
        vec_uchar16 packed = qvecs[b];
        vec_uchar16 lo_idx = spu_and(packed, nibMask);
        vec_uchar16 hi_idx = spu_and((vec_uchar16)spu_rlmask((vec_uint4)packed, -4), nibMask);
        vec_uchar16 q0     = spu_shuffle(iq4nl_lut, iq4nl_lut, lo_idx);
        vec_uchar16 q1     = spu_shuffle(iq4nl_lut, iq4nl_lut, hi_idx);

        const vec_float4 *xb = vx + (b << 3);
        vec_float4 bsum0 = spu_mul(spu_convtf((vec_int4)spu_shuffle(q0, q0, shuf_q8_0), 24), xb[0]);
        vec_float4 bsum1 = spu_mul(spu_convtf((vec_int4)spu_shuffle(q0, q0, shuf_q8_1), 24), xb[1]);
        bsum0 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q0, q0, shuf_q8_2), 24), xb[2], bsum0);
        bsum1 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q0, q0, shuf_q8_3), 24), xb[3], bsum1);
        bsum0 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q1, q1, shuf_q8_0), 24), xb[4], bsum0);
        bsum1 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q1, q1, shuf_q8_1), 24), xb[5], bsum1);
        bsum0 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q1, q1, shuf_q8_2), 24), xb[6], bsum0);
        bsum1 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q1, q1, shuf_q8_3), 24), xb[7], bsum1);
        total = spu_madd(spu_add(bsum0, bsum1), vscale, total);
    }
    return spu_extract(total, 0) + spu_extract(total, 1)
         + spu_extract(total, 2) + spu_extract(total, 3);
}

/* ---- original row-at-a-time path: fallback for row_stride > CHUNK_BYTES, and test reference ---- */
static void run_matmul_slice_rowwise(unsigned long long w_ea, unsigned int n,
                                     unsigned int row_start, unsigned int row_count, unsigned int row_stride)
{
    const vec_float4 *vx = (const vec_float4 *)x_ls;
    if (row_count == 0u || row_stride == 0u || (row_stride & 15u) != 0u || row_stride > sizeof(w_row[0][0]) || n > 2048u || row_count > 16384u) return;
    unsigned long long base_row_ea = w_ea + (unsigned long long)row_start * (unsigned long long)row_stride;
    mfc_get(w_row[0][0], base_row_ea, row_stride, 0, 0, 0);

    for (unsigned int r = 0; r < row_count; ++r) {
        unsigned int cur = r & 1u;
        unsigned int nxt = cur ^ 1u;
        if (r + 1 < row_count) {
            mfc_get(w_row[nxt][0], base_row_ea + (unsigned long long)(r + 1) * (unsigned long long)row_stride,
                    row_stride, nxt, 0, 0);
        }
        mfc_write_tag_mask(1u << cur);
        mfc_read_tag_status_all();
        y_out[r] = dot_q4_row(w_row[cur][0], vx, n);
    }
}

#if USE_CHUNKED_DMA
static inline void issue_chunk(unsigned int c, unsigned int b, unsigned long long ea0, unsigned long long ea1,
                               unsigned int nstreams, unsigned int rpc, unsigned int row_count,
                               unsigned int stride)
{
    unsigned int first = c * rpc;
    unsigned int rows  = row_count - first;
    if (rows > rpc) rows = rpc;
    unsigned int bytes = rows * stride;                 /* multiple of 128, <= CHUNK_BYTES */
    mfc_get(wbuf[0][b], ea0 + (unsigned long long)first * stride, bytes, b, 0, 0);
    if (nstreams > 1u)
        mfc_get(wbuf[1][b], ea1 + (unsigned long long)first * stride, bytes, b, 0, 0);
}

/* Streams row_count contiguous rows of one matrix (nstreams == 1, plain dot) or of two matrices
 * (nstreams == 2, gate/up with SwiGLU) through triple-buffered multi-row DMA chunks.
 * Same arithmetic and row order as the row-wise path, so results are bit-identical. */
/* Branchless fp16 -> fp32 (normal numbers and +-0 exact; fp16 subnormals flush to 0 on Cell SPU FPU) */
static inline float spu_fp16_le_to_f32(unsigned char lo, unsigned char hi)
{
    unsigned int h = (unsigned int)lo | ((unsigned int)hi << 8);
    union { unsigned int u; float f; } u;
    u.u = ((h & 0x8000u) << 16) | ((h & 0x7FFFu) << 13);
    return u.f * 5.192296858534828e33f;
}

static inline void get_scale_min_k4(unsigned int j, const unsigned char *q, unsigned char *d, unsigned char *m)
{
    if (j < 4u) { *d = q[j] & 63u; *m = q[j + 4u] & 63u; }
    else { *d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4); *m = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4); }
}

/* Alignment & tail contract: 256-elem K-quants require (n & 255u) == 0 and 16B-aligned row_bytes.
 * Q4_K (144B = 9x16B, qs@+16) & Q5_K (176B = 11x16B, qh@+16, qs@+48) stay 16B-aligned on every block (direct vec_uchar16*).
 * Q6_K (210B) & IQ4_XS (136B) are not multiples of 16B, so odd blocks require __builtin_memcpy to avoid SPU lqd truncation. */
static inline void dot_q4k_blk(const unsigned char *blk, const vec_float4 *xb, vec_uint4 vm, vec_float4 *tot) {
    float d = spu_fp16_le_to_f32(blk[0], blk[1]), dm = spu_fp16_le_to_f32(blk[2], blk[3]);
    const unsigned char *sc = blk + 4; const vec_uchar16 *qv = (const vec_uchar16 *)(blk + 16);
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
static __attribute__((noinline)) float dot_q4k_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n) {
    if ((n & 255u) != 0u || (((unsigned int)(unsigned long)row_bytes) & 15u) != 0u) return 0.0f;
    unsigned int nb = n >> 8; vec_float4 t0 = spu_splats(0.0f), t1 = spu_splats(0.0f); vec_uint4 vm = spu_splats(0xF0000000u); unsigned int b = 0u;
    for (; b + 1u < nb; b += 2u) { dot_q4k_blk(row_bytes + b * 144u, vx + (b << 6), vm, &t0); dot_q4k_blk(row_bytes + (b + 1u) * 144u, vx + ((b + 1u) << 6), vm, &t1); }
    if (b < nb) dot_q4k_blk(row_bytes + b * 144u, vx + (b << 6), vm, &t0);
    t0 = spu_add(t0, t1); return spu_extract(t0,0) + spu_extract(t0,1) + spu_extract(t0,2) + spu_extract(t0,3);
}
static __attribute__((noinline)) float dot_q6k_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n) {
    if ((n & 255u) != 0u || (((unsigned int)(unsigned long)row_bytes) & 15u) != 0u) return 0.0f;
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
                vec_float4 qx = spu_mul(spu_convtf((vec_uint4)spu_shuffle(q, q, shuf_q8_0), 24), xg[0]), sx = spu_add(xg[0], xg[1]);
                qx = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q, q, shuf_q8_1), 24), xg[1], qx); qx = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q, q, shuf_q8_2), 24), xg[2], qx); sx = spu_add(sx, xg[2]);
                qx = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q, q, shuf_q8_3), 24), xg[3], qx); sx = spu_add(sx, xg[3]);
                total = spu_madd(spu_nmsub(sx, spu_splats(32.0f), qx), spu_splats(d * (float)sc[g]), total);
            }
        }
    }
    return spu_extract(total, 0) + spu_extract(total, 1) + spu_extract(total, 2) + spu_extract(total, 3);
}
static __attribute__((noinline)) float dot_iq4xs_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n)
{
    if ((n & 255u) != 0u || (((unsigned int)(unsigned long)row_bytes) & 15u) != 0u) return 0.0f;
    unsigned int nb = n >> 8;
    vec_float4 total = spu_splats(0.0f);
    vec_uchar16 nibMask = spu_splats((unsigned char)0x0Fu);
    for (unsigned int b = 0u; b < nb; ++b) {
        const unsigned char *blk = row_bytes + b * 136u;
        float d = spu_fp16_le_to_f32(blk[0], blk[1]);
        unsigned int scales_h = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);
        const unsigned char *scales_l = blk + 4;
        vec_uchar16 qvecs[8]; __builtin_memcpy(qvecs, blk + 8, 128);
        const vec_float4 *xb0 = vx + (b << 6);
        for (unsigned int ib = 0u; ib < 8u; ++ib) {
            unsigned int ls = ((scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) | (((scales_h >> (2u * ib)) & 3u) << 4);
            vec_float4 vscale = spu_splats(d * (float)((int)ls - 32));
            vec_uchar16 packed = qvecs[ib];
            vec_uchar16 q0 = spu_shuffle(iq4nl_lut, iq4nl_lut, spu_and(packed, nibMask));
            vec_uchar16 q1 = spu_shuffle(iq4nl_lut, iq4nl_lut, spu_and((vec_uchar16)spu_rlmask((vec_uint4)packed, -4), nibMask));
            const vec_float4 *xb = xb0 + (ib << 3);
            vec_float4 s0 = spu_mul(spu_convtf((vec_int4)spu_shuffle(q0, q0, shuf_q8_0), 24), xb[0]);
            vec_float4 s1 = spu_mul(spu_convtf((vec_int4)spu_shuffle(q0, q0, shuf_q8_1), 24), xb[1]);
            s0 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q0, q0, shuf_q8_2), 24), xb[2], s0);
            s1 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q0, q0, shuf_q8_3), 24), xb[3], s1);
            s0 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q1, q1, shuf_q8_0), 24), xb[4], s0);
            s1 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q1, q1, shuf_q8_1), 24), xb[5], s1);
            s0 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q1, q1, shuf_q8_2), 24), xb[6], s0);
            s1 = spu_madd(spu_convtf((vec_int4)spu_shuffle(q1, q1, shuf_q8_3), 24), xb[7], s1);
            total = spu_madd(spu_add(s0, s1), vscale, total);
        }
    }
    return spu_extract(total, 0) + spu_extract(total, 1) + spu_extract(total, 2) + spu_extract(total, 3);
}

static __attribute__((noinline)) float dot_q5k_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n) {
    if ((n & 255u) != 0u || (((unsigned int)(unsigned long)row_bytes) & 15u) != 0u) return 0.0f;
    unsigned int nb = n >> 8; vec_float4 total = spu_splats(0.0f); vec_uchar16 nib = spu_splats((unsigned char)0x0Fu), b16 = spu_splats((unsigned char)16u);
    for (unsigned int b = 0u; b < nb; ++b) {
        const unsigned char *blk = row_bytes + b * 176u; float d = spu_fp16_le_to_f32(blk[0], blk[1]), dm = spu_fp16_le_to_f32(blk[2], blk[3]);
        const unsigned char *sc = blk + 4; const vec_uchar16 *qhv = (const vec_uchar16 *)(blk + 16); const vec_uchar16 *qv = (const vec_uchar16 *)(blk + 48); const vec_float4 *xb = vx + (b << 6); unsigned char u1 = 1u, u2 = 2u;
        for (unsigned int g = 0u; g < 4u; ++g, xb += 16, u1 <<= 2, u2 <<= 2) {
            unsigned int is = g << 1; unsigned char sc1, m1, sc2, m2; get_scale_min_k4(is, sc, &sc1, &m1); get_scale_min_k4(is + 1u, sc, &sc2, &m2);
            vec_uchar16 p0 = qv[is], p1 = qv[is + 1u], m1a = spu_splats(u1), m1b = spu_splats(u2);
            vec_uchar16 q0a = spu_or(spu_and(p0, nib), spu_and(spu_cmpeq(spu_and(qhv[0], m1a), m1a), b16)), q0b = spu_or(spu_and(p1, nib), spu_and(spu_cmpeq(spu_and(qhv[1], m1a), m1a), b16));
            vec_uchar16 q1a = spu_or(spu_and((vec_uchar16)spu_rlmask((vec_uint4)p0, -4), nib), spu_and(spu_cmpeq(spu_and(qhv[0], m1b), m1b), b16)), q1b = spu_or(spu_and((vec_uchar16)spu_rlmask((vec_uint4)p1, -4), nib), spu_and(spu_cmpeq(spu_and(qhv[1], m1b), m1b), b16));
            vec_float4 qx0 = spu_mul(spu_convtf((vec_uint4)spu_shuffle(q0a, q0a, shuf_q8_0), 24), xb[0]), sx0 = spu_add(xb[0], xb[1]);
            qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0a, q0a, shuf_q8_1), 24), xb[1], qx0); qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0a, q0a, shuf_q8_2), 24), xb[2], qx0); sx0 = spu_add(sx0, xb[2]);
            qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0a, q0a, shuf_q8_3), 24), xb[3], qx0); sx0 = spu_add(sx0, xb[3]); qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0b, q0b, shuf_q8_0), 24), xb[4], qx0); sx0 = spu_add(sx0, xb[4]);
            qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0b, q0b, shuf_q8_1), 24), xb[5], qx0); sx0 = spu_add(sx0, xb[5]); qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0b, q0b, shuf_q8_2), 24), xb[6], qx0); sx0 = spu_add(sx0, xb[6]);
            qx0 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q0b, q0b, shuf_q8_3), 24), xb[7], qx0); sx0 = spu_add(sx0, xb[7]);
            vec_float4 qx1 = spu_mul(spu_convtf((vec_uint4)spu_shuffle(q1a, q1a, shuf_q8_0), 24), xb[8]), sx1 = spu_add(xb[8], xb[9]);
            qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1a, q1a, shuf_q8_1), 24), xb[9], qx1); qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1a, q1a, shuf_q8_2), 24), xb[10], qx1); sx1 = spu_add(sx1, xb[10]);
            qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1a, q1a, shuf_q8_3), 24), xb[11], qx1); sx1 = spu_add(sx1, xb[11]); qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1b, q1b, shuf_q8_0), 24), xb[12], qx1); sx1 = spu_add(sx1, xb[12]);
            qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1b, q1b, shuf_q8_1), 24), xb[13], qx1); sx1 = spu_add(sx1, xb[13]); qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1b, q1b, shuf_q8_2), 24), xb[14], qx1); sx1 = spu_add(sx1, xb[14]);
            qx1 = spu_madd(spu_convtf((vec_uint4)spu_shuffle(q1b, q1b, shuf_q8_3), 24), xb[15], qx1); sx1 = spu_add(sx1, xb[15]);
            total = spu_madd(qx0, spu_splats(d * (float)sc1), total); total = spu_nmsub(sx0, spu_splats(dm * (float)m1), total);
            total = spu_madd(qx1, spu_splats(d * (float)sc2), total); total = spu_nmsub(sx1, spu_splats(dm * (float)m2), total);
        }
    }
    return spu_extract(total, 0) + spu_extract(total, 1) + spu_extract(total, 2) + spu_extract(total, 3);
}

typedef struct { unsigned short block_elems; unsigned short block_bytes; unsigned char align_mask; } QuantFormatSpec;
static const QuantFormatSpec kQuantSpecs[] = {
    {  32u,  18u,  31u }, /* 0: Q4_0   */
    {  32u,  18u,  31u }, /* 1: IQ4_NL */
    { 256u, 144u, 255u }, /* 2: Q4_K   */
    { 256u, 210u, 255u }, /* 3: Q6_K   */
    { 256u, 136u, 255u }, /* 4: IQ4_XS */
    { 256u, 176u, 255u }, /* 5: Q5_K   */
    {  32u,  34u,  31u }, /* 6: Q8_0   */
};
#define NUM_QUANT_SPECS (sizeof(kQuantSpecs) / sizeof(kQuantSpecs[0]))

static inline unsigned int spec_min_stride(unsigned int qtype, unsigned int n)
{
    if (qtype <= 1u) return ((((n >> 5) * 4u + 15u) & ~15u) + (n >> 1) + 15u) & ~15u;
    const QuantFormatSpec *sp = &kQuantSpecs[qtype];
    return (((n / (unsigned int)sp->block_elems) * (unsigned int)sp->block_bytes) + 15u) & ~15u;
}

static inline float dot_q8_row(const unsigned char *row, const vec_float4 *vx, unsigned int n)
{
    unsigned int nb = n >> 5;
    vec_float4 tot = spu_splats(0.0f);
    for (unsigned int b = 0u; b < nb; ++b) {
        const unsigned char *blk = row + b * 34u;
        float d = spu_fp16_le_to_f32(blk[0], blk[1]);
        const signed char *qs = (const signed char *)(blk + 2);
        const vec_float4 *xb = vx + (b << 3);
        vec_float4 bsum = spu_splats(0.0f);
        for (unsigned int g = 0u; g < 8u; ++g) {
            vec_float4 wv = (vec_float4){ (float)qs[g*4+0], (float)qs[g*4+1], (float)qs[g*4+2], (float)qs[g*4+3] };
            bsum = spu_madd(wv, xb[g], bsum);
        }
        tot = spu_madd(bsum, spu_splats(d), tot);
    }
    return spu_extract(tot, 0) + spu_extract(tot, 1) + spu_extract(tot, 2) + spu_extract(tot, 3);
}
static inline float eval_row_qtype(const unsigned char *row, const vec_float4 *vx, unsigned int n, int qtype)
{
    if (qtype == 1) return dot_iq4nl_row(row, vx, n);
    if (qtype == 2) return dot_q4k_row(row, vx, n);
    if (qtype == 3) return dot_q6k_row(row, vx, n);
    if (qtype == 4) return dot_iq4xs_row(row, vx, n);
    if (qtype == 5) return dot_q5k_row(row, vx, n);
    if (qtype == 6) return dot_q8_row(row, vx, n);
    return dot_q4_row(row, vx, n);
}

static void stream_rows_q(unsigned long long ea0, unsigned long long ea1, unsigned int nstreams,
                          unsigned int n, unsigned int row_count, unsigned int stride, unsigned int swiglu, int is_iq4nl)
{
    if (row_count == 0u || stride == 0u || (stride & 15u) != 0u || stride > CHUNK_BYTES || n > 2048u || row_count > 16384u) return;
    const vec_float4 *vx = (const vec_float4 *)x_ls;
    unsigned int rpc     = CHUNK_BYTES / stride;                    /* rows per chunk, >= 1 */
    unsigned int nchunks = (row_count + rpc - 1u) / rpc;

    issue_chunk(0u, 0u, ea0, ea1, nstreams, rpc, row_count, stride);
    if (nchunks > 1u) issue_chunk(1u, 1u, ea0, ea1, nstreams, rpc, row_count, stride);

    unsigned int b = 0u, row0 = 0u;
    for (unsigned int c = 0u; c < nchunks; ++c) {
        mfc_write_tag_mask(1u << b);
        mfc_read_tag_status_all();                                  /* chunk c has landed */
        if (c + 2u < nchunks) {                                     /* buffer (b+2)%3 held chunk c-1: done */
            unsigned int pb = (b == 0u) ? 2u : (b - 1u);
            issue_chunk(c + 2u, pb, ea0, ea1, nstreams, rpc, row_count, stride);
        }
        unsigned int rows = row_count - row0;
        if (rows > rpc) rows = rpc;
        for (unsigned int r = 0u; r < rows; ++r) {
            if (swiglu) {
                float gate = eval_row_qtype(wbuf[0][b] + r * stride, vx, n, is_iq4nl);
                float up   = eval_row_qtype(wbuf[1][b] + r * stride, vx, n, is_iq4nl);
                y_out[row0 + r] = fast_silu(gate) * up;
            } else {
                y_out[row0 + r] = eval_row_qtype(wbuf[0][b] + r * stride, vx, n, is_iq4nl);
            }
        }
        row0 += rows;
        if (++b == NBUF) b = 0u;
    }
}
#endif

static void stream_rows(unsigned long long ea0, unsigned long long ea1, unsigned int nstreams,
                        unsigned int n, unsigned int row_count, unsigned int stride, unsigned int swiglu)
{
    stream_rows_q(ea0, ea1, nstreams, n, row_count, stride, swiglu, 0);
}

#ifdef SPU_COMPACT_BSS
static float x_tile[4][2048] __attribute__((aligned(128)));
#define MAX_TILE_M 4u
#else
static float x_tile[8][2048] __attribute__((aligned(128)));
#define MAX_TILE_M 8u
#endif

static inline void dot_q4_row_m(const unsigned char *row_bytes, unsigned int M, unsigned int n, float *out_m)
{
    unsigned int num_blocks   = n >> 5;
    unsigned int scales_bytes = (num_blocks * 4u + 15u) & ~15u;
    const float *scales       = (const float *)row_bytes;
    const vec_uchar16 *qvecs  = (const vec_uchar16 *)(row_bytes + scales_bytes);

    vec_float4 tot[8];
    for (unsigned int m = 0; m < M; ++m) tot[m] = spu_splats(0.0f);
    vec_uint4 vshift = { 4u, 0u, 4u, 0u };
    vec_uint4 vmask  = spu_splats(0xF0000000u);

    for (unsigned int b = 0; b < num_blocks; ++b) {
        vec_float4  vscale = spu_splats(scales[b]);
        vec_uchar16 packed = qvecs[b];

        vec_float4 w0 = spu_convtf((vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b0), vshift), vmask), 28);
        vec_float4 w1 = spu_convtf((vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b1), vshift), vmask), 28);
        vec_float4 w2 = spu_convtf((vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b2), vshift), vmask), 28);
        vec_float4 w3 = spu_convtf((vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b3), vshift), vmask), 28);
        vec_float4 w4 = spu_convtf((vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b4), vshift), vmask), 28);
        vec_float4 w5 = spu_convtf((vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b5), vshift), vmask), 28);
        vec_float4 w6 = spu_convtf((vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b6), vshift), vmask), 28);
        vec_float4 w7 = spu_convtf((vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b7), vshift), vmask), 28);

        unsigned int boff = b << 3;
        for (unsigned int m = 0; m < M; ++m) {
            const vec_float4 *xb = ((const vec_float4 *)x_tile[m]) + boff;
            vec_float4 s0 = spu_mul(w0, xb[0]);
            vec_float4 s1 = spu_mul(w1, xb[1]);
            s0 = spu_madd(w2, xb[2], s0);
            s1 = spu_madd(w3, xb[3], s1);
            s0 = spu_madd(w4, xb[4], s0);
            s1 = spu_madd(w5, xb[5], s1);
            s0 = spu_madd(w6, xb[6], s0);
            s1 = spu_madd(w7, xb[7], s1);
            tot[m] = spu_madd(spu_add(s0, s1), vscale, tot[m]);
        }
    }
    for (unsigned int m = 0; m < M; ++m) {
        out_m[m] = spu_extract(tot[m], 0) + spu_extract(tot[m], 1) + spu_extract(tot[m], 2) + spu_extract(tot[m], 3);
    }
}

static void run_matmul_slice_m(unsigned long long w_ea, unsigned int M, unsigned int n,
                               unsigned int row_start, unsigned int row_count, unsigned int stride)
{
    if (row_count == 0u || M == 0u || M > 8u || stride == 0u || (stride & 15u) != 0u || stride > CHUNK_BYTES || n > 2048u || (M * row_count) > 16384u) return;
    unsigned long long ea0 = w_ea + (unsigned long long)row_start * (unsigned long long)stride;
    unsigned int rpc       = CHUNK_BYTES / stride;
    if (rpc == 0u) rpc = 1u;
    unsigned int nchunks   = (row_count + rpc - 1u) / rpc;
    float tmp_m[8];

    issue_chunk(0u, 0u, ea0, 0ULL, 1u, rpc, row_count, stride);
    if (nchunks > 1u) issue_chunk(1u, 1u, ea0, 0ULL, 1u, rpc, row_count, stride);

    unsigned int b = 0u, row0 = 0u;
    for (unsigned int c = 0u; c < nchunks; ++c) {
        mfc_write_tag_mask(1u << b);
        mfc_read_tag_status_all();
        if (c + 2u < nchunks) {
            unsigned int pb = (b == 0u) ? 2u : (b - 1u);
            issue_chunk(c + 2u, pb, ea0, 0ULL, 1u, rpc, row_count, stride);
        }
        unsigned int rows = row_count - row0;
        if (rows > rpc) rows = rpc;
        for (unsigned int r = 0u; r < rows; ++r) {
            dot_q4_row_m(wbuf[0][b] + r * stride, M, n, tmp_m);
            for (unsigned int m = 0u; m < M; ++m) {
                y_out[m * row_count + row0 + r] = tmp_m[m];
            }
        }
        row0 += rows;
        if (++b == NBUF) b = 0u;
    }
}
static void run_matmul_slice(unsigned long long w_ea, unsigned int n,
                             unsigned int row_start, unsigned int row_count, unsigned int row_stride)
{
#if USE_CHUNKED_DMA
    if (row_stride != 0u && row_stride <= CHUNK_BYTES) {
        stream_rows(w_ea + (unsigned long long)row_start * (unsigned long long)row_stride, 0ULL, 1u,
                    n, row_count, row_stride, 0u);
        return;
    }
#endif
    run_matmul_slice_rowwise(w_ea, n, row_start, row_count, row_stride);
}

/* Fused gate/up (W1 rows [0,hidden), W3 rows [hidden,2*hidden)) + SwiGLU for this SPE's h-slice. */
static void run_w13_slice_rowwise(unsigned long long w13_ea, unsigned int h_start, unsigned int h_per_spe,
                                  unsigned int hidden_dim, unsigned int n, unsigned int stride)
{
    const vec_float4 *vx = (const vec_float4 *)x_ls;
    if (h_per_spe == 0u || stride == 0u || (stride & 15u) != 0u || stride > sizeof(w_row[0][0]) || n > 2048u || h_per_spe > 16384u) return;
    mfc_get(w_row[0][0], w13_ea + (unsigned long long)h_start * stride, stride, 0, 0, 0);
    mfc_get(w_row[0][1], w13_ea + (unsigned long long)(hidden_dim + h_start) * stride, stride, 0, 0, 0);
    for (unsigned int r = 0; r < h_per_spe; ++r) {
        unsigned int cur = r & 1u;
        unsigned int nxt = cur ^ 1u;
        if (r + 1 < h_per_spe) {
            mfc_get(w_row[nxt][0], w13_ea + (unsigned long long)(h_start + r + 1) * stride, stride, nxt, 0, 0);
            mfc_get(w_row[nxt][1], w13_ea + (unsigned long long)(hidden_dim + h_start + r + 1) * stride, stride, nxt, 0, 0);
        }
        mfc_write_tag_mask(1u << cur);
        mfc_read_tag_status_all();
        float gate = dot_q4_row(w_row[cur][0], vx, n);
        float up   = dot_q4_row(w_row[cur][1], vx, n);
        y_out[r]   = fast_silu(gate) * up;
    }
}

static void run_w13_slice(unsigned long long w13_ea, unsigned int h_start, unsigned int h_per_spe,
                          unsigned int hidden_dim, unsigned int n, unsigned int stride)
{
#if USE_CHUNKED_DMA
    if (stride != 0u && stride <= CHUNK_BYTES) {
        stream_rows(w13_ea + (unsigned long long)h_start * stride,
                    w13_ea + (unsigned long long)(hidden_dim + h_start) * stride, 2u,
                    n, h_per_spe, stride, 1u);
        return;
    }
#endif
    run_w13_slice_rowwise(w13_ea, h_start, h_per_spe, hidden_dim, n, stride);
}

static void put_y_slice(unsigned long long dst_y_ea, unsigned int row_count)
{
    unsigned int done_rows = 0;
    while (done_rows < row_count) {
        unsigned int chunk_rows = row_count - done_rows;
        if (chunk_rows > 4096u) chunk_rows = 4096u;
        mfc_put(&y_out[done_rows], dst_y_ea + (unsigned long long)done_rows * sizeof(float),
                chunk_rows * sizeof(float), 0, 0, 0);
        mfc_write_tag_mask(1u << 0);
        mfc_read_tag_status_all();
        done_rows += chunk_rows;
    }
}

static float rms_buf[2048] __attribute__((aligned(128)));
static float res_buf[2048] __attribute__((aligned(128)));

static inline float fast_rsqrt(float x)
{
    vec_float4 vx = spu_splats(x);
    vec_float4 est = spu_rsqrte(vx);
    // One Newton-Raphson step: est = est * (1.5 - 0.5 * x * est * est)
    vec_float4 half = spu_splats(0.5f);
    vec_float4 three_half = spu_splats(1.5f);
    est = spu_mul(est, spu_nmsub(spu_mul(half, vx), spu_mul(est, est), three_half));
    return spu_extract(est, 0);
}

static unsigned int bar_buf[32] __attribute__((aligned(128)));

static int barrier_sync(unsigned int seq, unsigned int phase, unsigned int spe_id,
                        unsigned long long bar_base_ea)
{
    unsigned int tag = (seq << 2) | (phase & 3u);
    bar_buf[0] = tag;
    mfc_put(bar_buf, bar_base_ea + spe_id * 128u, 128, 0, 0, 0);
    mfc_write_tag_mask(1u << 0);
    mfc_read_tag_status_all();

    for (unsigned int p = 0; p < 4u; ++p) {
        if (p == spe_id) continue;
        unsigned int spins = 0;
        do {
            mfc_get(peer_stat, bar_base_ea + p * 128u, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            if (++spins > 50000000u) {
                stat[2] = 0xDEAD0000u | (phase << 8) | p;
                return 0;
            }
        /* Tags increase monotonically (seq<<2 | phase). A peer that already passed this barrier and
         * moved on to a later phase must still release us, so accept tag..tag+7 instead of ==tag.
         * Stale/garbage values far from tag (unsigned wrap) are still rejected. */
        } while ((unsigned int)(peer_stat[0] - tag) >= 8u);
    }
    return 1;
}

static inline int stride_ok(unsigned int qt, unsigned int n, unsigned int stride) { if (qt >= NUM_QUANT_SPECS || (n & (unsigned int)kQuantSpecs[qt].align_mask) != 0u) return 0; return stride != 0u && stride <= CHUNK_BYTES && (stride & 15u) == 0u && stride >= spec_min_stride(qt, n); }
static void run_matmul_slice_q(unsigned long long w_ea, unsigned int n, unsigned int row_start, unsigned int row_count, unsigned int stride, unsigned int qt) { if (qt == 0u) { run_matmul_slice(w_ea, n, row_start, row_count, stride); return; } stream_rows_q(w_ea + (unsigned long long)row_start * stride, 0ULL, 1u, n, row_count, stride, 0u, (int)qt); }
static void run_w13_slice_q(unsigned long long w1_ea, unsigned long long w3_ea, unsigned int h_start, unsigned int h_per_spe, unsigned int n, unsigned int stride, unsigned int qt) { stream_rows_q(w1_ea + (unsigned long long)h_start * stride, w3_ea + (unsigned long long)h_start * stride, 2u, n, h_per_spe, stride, 1u, (int)qt); }

/* ---- decrementer stamps -------------------------------------------------------------------
 * SPU_RdDec is a free-running 32-bit DOWN counter, started once by SPU_WrDec in main().
 * interval = prev - now (mod 2^32) is correct across one wrap; an interval >= 2^31 ticks means the
 * counter was reloaded under us (or garbage) -> clamp to 0 and raise flag bit0.
 * Stat words: [4..10] per-phase ticks, [11] total, [12] flags (bit0 bad interval, bit1 barrier timeout). */
static unsigned int st_prev, st_t0, st_flags, *stk_lo, *stk_hi_g;
static inline void stamp_begin(void)
{
    unsigned int k;
    for (k = 4u; k < 13u; ++k) stat[k] = 0u;
    st_flags = 0u;
    st_t0 = st_prev = spu_readch(SPU_RdDec);
}
static inline void stamp_lap(unsigned int k)
{
    unsigned int now = spu_readch(SPU_RdDec), d = st_prev - now;
    if (d >= 0x80000000u) { d = 0u; st_flags |= 1u; }
    stat[4u + k] += d;
    st_prev = now;
}
static inline void stamp_end(int ok)
{
    unsigned int now = spu_readch(SPU_RdDec), d = st_t0 - now;
    if (d >= 0x80000000u) { d = 0u; st_flags |= 1u; }
    if (!ok) st_flags |= 2u;
    stat[11] = d;
    stat[12] = st_flags;
}

int main(vector unsigned int arg)
{
    unsigned long long ea_hi   = (unsigned long long)spu_extract(arg, 0) << 32;
    unsigned long long ctrl_ea = ea_hi | (unsigned long long)spu_extract(arg, 1);
    unsigned long long stat_ea = ea_hi | (unsigned long long)spu_extract(arg, 2);
    unsigned int last_seq = 0;

    unsigned int *stk_hi;
    __asm__ volatile ("ori %0, $sp, 0" : "=r"(stk_hi));
    extern char _end[]; stk_lo = (unsigned int *)(((unsigned long)_end + 15UL) & ~15UL); stk_hi -= 64; stk_hi_g = stk_hi;
    for (unsigned int *p = stk_lo; p < stk_hi; ++p) *p = 0xA5A5A5A5u;
    spu_writech(SPU_WrDec, 0xFFFFFFFFu);   /* start the decrementer (down counter) */

    while (1) {
        do {
            mfc_get(ctrl, ctrl_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
        } while (ctrl[0] == last_seq);

        last_seq = ctrl[0];
        if (ctrl[1] == 2u) {
            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            break;
        }

        if (ctrl[1] == 7u) {
    { unsigned int *p = stk_lo; while (p < stk_hi_g && *p == 0xA5A5A5A5u) ++p; stat[14] = 0x40000u - (unsigned int)(unsigned long)p; }
            /* cmd 7: decrementer calibration probe. Spins re-reading ctrl until the host sets ctrl[31],
             * then reports elapsed decrementer ticks in stat[4]. Host divides by its own wall time. */
            unsigned int t0 = spu_readch(SPU_RdDec), spins = 0u;
            do {
                mfc_get(ctrl, ctrl_ea, 128, 0, 0, 0);
                mfc_write_tag_mask(1u << 0);
                mfc_read_tag_status_all();
            } while (ctrl[31] == 0u && ++spins < 4000000u);
            unsigned int d = t0 - spu_readch(SPU_RdDec);
            stat[4] = d; stat[2] = (ctrl[31] != 0u) ? 0u : 0xDEAD0007u; stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
            continue;
        }

        if (ctrl[1] == 4u) {
            unsigned long long wo_ea      = ea_hi | (unsigned long long)ctrl[2];
            unsigned long long x_attn_ea  = ea_hi | (unsigned long long)ctrl[3];
            unsigned long long x_res_ea   = ea_hi | (unsigned long long)ctrl[4];
            unsigned long long y_ea       = ea_hi | (unsigned long long)ctrl[5];
            unsigned int dim              = ctrl[6];
            unsigned int hidden_dim       = ctrl[7];
            unsigned long long w13_ea     = ea_hi | (unsigned long long)ctrl[8];
            unsigned long long w2_ea      = ea_hi | (unsigned long long)ctrl[9];
            unsigned long long norm_ea    = ea_hi | (unsigned long long)ctrl[10];
            unsigned int dim_stride       = ctrl[11];
            unsigned int hid_stride       = ctrl[12];
            unsigned long long scratch_ea = ea_hi | (unsigned long long)ctrl[13];
            unsigned int spe_id           = ctrl[15];

            #if USE_CHUNKED_DMA
            const unsigned int max_s4 = CHUNK_BYTES;
#else
            const unsigned int max_s4 = (unsigned int)sizeof(w_row[0][0]);
#endif
            if (spe_id >= 4u || dim == 0u || dim > 2048u || (dim & 31u) != 0u ||
                hidden_dim == 0u || hidden_dim > 2048u || (hidden_dim & 31u) != 0u ||
                dim_stride == 0u || dim_stride > max_s4 || dim_stride < ((((dim >> 5) * 4u + 15u) & ~15u) + ((dim >> 5) * 16u)) || (dim_stride & 15u) != 0u ||
                hid_stride == 0u || hid_stride > max_s4 || hid_stride < ((((hidden_dim >> 5) * 4u + 15u) & ~15u) + ((hidden_dim >> 5) * 16u)) || (hid_stride & 15u) != 0u) {
                stat[2] = 0xBAD00001u;
                stat[0] = last_seq;
                mfc_put(stat, stat_ea, 128, 0, 0, 0);
                mfc_write_tag_mask(1u << 0);
                mfc_read_tag_status_all();
                continue;
            }

            unsigned int d_per_spe = dim >> 2;
            unsigned int d_start   = spe_id * d_per_spe;
            unsigned int h_per_spe = hidden_dim >> 2;
            unsigned int h_start   = spe_id * h_per_spe;

            // Step 1: Wo * x_attn -> scratch + 0 (xb2)
            mfc_get(x_ls, x_attn_ea, dim * sizeof(float), 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            run_matmul_slice(wo_ea, dim, d_start, d_per_spe, dim_stride);
            put_y_slice(scratch_ea + (unsigned long long)d_start * sizeof(float), d_per_spe);

            if (!barrier_sync(last_seq, 1u, spe_id, scratch_ea + 24576ULL)) {
                stat[0] = last_seq;
                mfc_put(stat, stat_ea, 128, 0, 0, 0);
                mfc_write_tag_mask(1u << 0);
                mfc_read_tag_status_all();
                continue;
            }

            // Step 2: x_mid = x_res + xb2, x_norm = rmsnorm(x_mid, ffn_norm) -> x_ls
            mfc_get(res_buf, x_res_ea, dim * sizeof(float), 0, 0, 0);
            mfc_get(x_ls, scratch_ea, dim * sizeof(float), 1, 0, 0);
            mfc_get(rms_buf, norm_ea, dim * sizeof(float), 2, 0, 0);
            mfc_write_tag_mask(7u);
            mfc_read_tag_status_all();

            float ss = 0.0f;
            for (unsigned int j = 0; j < dim; ++j) {
                float v = res_buf[j] + x_ls[j];
                res_buf[j] = v;
                ss += v * v;
            }
            float inv_rms = fast_rsqrt(ss / (float)dim + 1e-5f);
            for (unsigned int j = 0; j < dim; ++j) {
                x_ls[j] = rms_buf[j] * (inv_rms * res_buf[j]);
            }

            // Step 3: Fused W1/W3 + SwiGLU -> scratch + 16384 (hb)
            run_w13_slice(w13_ea, h_start, h_per_spe, hidden_dim, dim, dim_stride);
            put_y_slice(scratch_ea + 16384ULL + (unsigned long long)h_start * sizeof(float), h_per_spe);

            if (!barrier_sync(last_seq, 2u, spe_id, scratch_ea + 24576ULL)) {
                stat[0] = last_seq;
                mfc_put(stat, stat_ea, 128, 0, 0, 0);
                mfc_write_tag_mask(1u << 0);
                mfc_read_tag_status_all();
                continue;
            }

            // Step 4: Read hb -> W2 slice + final residual (res_buf[d_start..]) -> y_out_ea
            mfc_get(x_ls, scratch_ea + 16384ULL, hidden_dim * sizeof(float), 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            run_matmul_slice(w2_ea, hidden_dim, d_start, d_per_spe, hid_stride);
            for (unsigned int r = 0; r < d_per_spe; ++r) {
                y_out[r] += res_buf[d_start + r];
            }
            put_y_slice(y_ea + (unsigned long long)d_start * sizeof(float), d_per_spe);

            stat[2] = 0u;
            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            continue;
        }

        if (ctrl[1] == 6u) {

        unsigned long long w_ea = ea_hi | (unsigned long long)ctrl[2];
            unsigned long long x_ea = ea_hi | (unsigned long long)ctrl[3];
            unsigned long long y_ea = ea_hi | (unsigned long long)ctrl[4];
            unsigned int n          = ctrl[5];
            unsigned int row_start  = ctrl[6];
            unsigned int row_count  = ctrl[7];
            unsigned int row_stride = ctrl[8];
            unsigned int M          = ctrl[9];

                        if (M == 0u || M > MAX_TILE_M || n == 0u || n > 2048u || (n & 31u) != 0u ||
                row_count > 2048u || (M * row_count) > 16384u ||
                (row_count > 0u && (row_stride == 0u || row_stride > CHUNK_BYTES || row_stride < ((((n >> 5) * 4u + 15u) & ~15u) + ((n >> 5) * 16u)) || (row_stride & 15u) != 0u))) {
                stat[2] = 0xBAD00006u;
                stat[0] = last_seq;
                mfc_put(stat, stat_ea, 128, 0, 0, 0);
                mfc_write_tag_mask(1u << 0);
                mfc_read_tag_status_all();
                continue;
            }
            for (unsigned int m = 0u; m < M; ++m) {
                mfc_get(x_tile[m], x_ea + (unsigned long long)m * (unsigned long long)n * sizeof(float),
                        n * sizeof(float), 0, 0, 0);
            }
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            run_matmul_slice_m(w_ea, M, n, row_start, row_count, row_stride);

            unsigned int d_total = row_count << 2;
            for (unsigned int m = 0u; m < M; ++m) {
                mfc_put(&y_out[m * row_count],
                        y_ea + ((unsigned long long)m * (unsigned long long)d_total + (unsigned long long)row_start) * sizeof(float),
                        row_count * sizeof(float), 0, 0, 0);
            }
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            stat[2] = 0u;
            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            continue;
        }
        if (ctrl[1] == 5u) {
            /* cmd 5: cross-layer fusion with a device-resident residual stream.
             *   mode bit0 LAYER  : Wo + residual + RMSNorm + W1/W3/SwiGLU + W2 + residual (as cmd 4), but the
             *                      new residual is written to persist_ea; barrier 3 makes it visible to all SPEs
             *   mode bit1 NEXT   : RMSNorm(residual, next_norm) -> matmul(next_w, next_rows rows) -> y_ea
             *                      (next layer's QKV, or final norm + wcls logits)
             *   mode bit2 COPYRES: SPE 0 copies the residual source (host-uploaded x) to persist_ea
             * ctrl words: 2 wo, 3 x_attn, 4 residual src, 5 y, 6 dim, 7 hidden, 8 w13, 9 w2, 10 ffn_norm,
             *   11 dim_stride, 12 hid_stride, 13 scratch, 15 spe_id, 16 mode, 17 next_norm, 18 next_w,
             *   19 next_rows, 20 persist residual EA */
            unsigned long long wo_ea      = ea_hi | (unsigned long long)ctrl[2];
            unsigned long long x_attn_ea  = ea_hi | (unsigned long long)ctrl[3];
            unsigned long long x_res_ea   = ea_hi | (unsigned long long)ctrl[4];
            unsigned long long y_ea       = ea_hi | (unsigned long long)ctrl[5];
            unsigned int dim              = ctrl[6];
            unsigned int hidden_dim       = ctrl[7];
            unsigned long long w13_ea     = ea_hi | (unsigned long long)ctrl[8];
            unsigned long long w2_ea      = ea_hi | (unsigned long long)ctrl[9];
            unsigned long long norm_ea    = ea_hi | (unsigned long long)ctrl[10];
            unsigned int dim_stride       = ctrl[11];
            unsigned int hid_stride       = ctrl[12];
            unsigned long long scratch_ea = ea_hi | (unsigned long long)ctrl[13];
            unsigned int spe_id           = ctrl[15];
            unsigned int pmode = ctrl[16], mode = pmode & 0xFFu;
            unsigned int qWo = (pmode >> 8) & 15u, q13 = (pmode >> 12) & 15u, q2 = (pmode >> 16) & 15u, qNw = (pmode >> 20) & 15u;
            unsigned long long nnorm_ea   = ea_hi | (unsigned long long)ctrl[17];
            unsigned long long nw_ea      = ea_hi | (unsigned long long)ctrl[18];
            unsigned int next_rows        = ctrl[19];
            unsigned long long persist_ea = ea_hi | (unsigned long long)ctrl[20];
            unsigned int w13_stride = (ctrl[21] != 0u) ? ctrl[21] : dim_stride, nw_stride = (ctrl[22] != 0u) ? ctrl[22] : dim_stride; unsigned long long w3_ea = (ctrl[23] != 0u) ? (ea_hi | (unsigned long long)ctrl[23]) : (w13_ea + (unsigned long long)hidden_dim * (unsigned long long)w13_stride);

            if (spe_id > 3u || !f5_mode_ok(mode) || dim == 0u || dim > 2048u || (dim & 31u) != 0u ||
            hidden_dim == 0u || hidden_dim > 2048u || (hidden_dim & 31u) != 0u ||
            (next_rows & 3u) != 0u || (next_rows >> 2) > 16384u ||
            (f5_run_layer(mode) && ((f5_run_wo(mode) && !stride_ok(qWo, dim, dim_stride)) || !stride_ok(q13, dim, w13_stride) || !stride_ok(q2, hidden_dim, hid_stride))) ||
            (f5_run_next(mode) && !stride_ok(qNw, dim, nw_stride))) {
            stat[2] = 0xBAD00005u; stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all(); continue;
        }
        unsigned int d_per_spe = dim >> 2, d_start = spe_id * d_per_spe, h_per_spe = hidden_dim >> 2, h_start = spe_id * h_per_spe;
        int ok = 1; stamp_begin();
        if (f5_run_wo(mode)) {
            mfc_get(x_ls, x_attn_ea, dim * sizeof(float), 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
            run_matmul_slice_q(wo_ea, dim, d_start, d_per_spe, dim_stride, qWo);
            put_y_slice(scratch_ea + (unsigned long long)d_start * sizeof(float), d_per_spe);
            stamp_lap(0u); ok = barrier_sync(last_seq, 1u, spe_id, scratch_ea + 24576ULL); stamp_lap(1u);
        } else if (f5_run_layer(mode)) { stamp_lap(0u); stamp_lap(1u); }
        if (ok && f5_run_layer(mode)) {
            if (mode & F5_RAWFFN) {
                mfc_get(x_ls, x_res_ea, dim * sizeof(float), 0, 0, 0); mfc_write_tag_mask(1u); mfc_read_tag_status_all();
            } else {
                const int add_wo = f5_run_wo(mode);
                mfc_get(res_buf, x_res_ea, dim * sizeof(float), 0, 0, 0);
                if (add_wo) mfc_get(x_ls, scratch_ea, dim * sizeof(float), 1, 0, 0);
                mfc_get(rms_buf, norm_ea, dim * sizeof(float), 2, 0, 0);
                mfc_write_tag_mask(add_wo ? 7u : 5u); mfc_read_tag_status_all();
                float ss = 0.0f;
                for (unsigned int j = 0; j < dim; ++j) { float v = add_wo ? (res_buf[j] + x_ls[j]) : res_buf[j]; res_buf[j] = v; ss += v * v; }
                float inv_rms = fast_rsqrt(ss / (float)dim + 1e-5f);
                for (unsigned int j = 0; j < dim; ++j) x_ls[j] = rms_buf[j] * (inv_rms * res_buf[j]);
            }
                run_w13_slice_q(w13_ea, w3_ea, h_start, h_per_spe, dim, w13_stride, q13);
                put_y_slice(scratch_ea + 16384ULL + (unsigned long long)h_start * sizeof(float), h_per_spe);
                stamp_lap(2u); ok = barrier_sync(last_seq, 2u, spe_id, scratch_ea + 24576ULL); stamp_lap(3u);
            }
            if (ok && (mode & 1u)) {                           /* Step 4: W2 + residual -> persistent residual */
                mfc_get(x_ls, scratch_ea + 16384ULL, hidden_dim * sizeof(float), 0, 0, 0);
                mfc_write_tag_mask(1u << 0);
                mfc_read_tag_status_all();
                run_matmul_slice_q(w2_ea, hidden_dim, d_start, d_per_spe, hid_stride, q2);
                if ((mode & F5_RAWFFN) == 0u) for (unsigned int r = 0; r < d_per_spe; ++r) y_out[r] += res_buf[d_start + r];
                put_y_slice(persist_ea + (unsigned long long)d_start * sizeof(float), d_per_spe);
                stamp_lap(4u); ok = barrier_sync(last_seq, 3u, spe_id, scratch_ea + 24576ULL); stamp_lap(5u);   /* all slices visible */
            }
            if (ok && (mode & 2u)) {                           /* NEXT: RMSNorm + matmul on the full residual */
                mfc_get(res_buf, x_res_ea, dim * sizeof(float), 0, 0, 0);
                mfc_get(rms_buf, nnorm_ea, dim * sizeof(float), 2, 0, 0);
                mfc_write_tag_mask(5u);
                mfc_read_tag_status_all();
                if ((mode & 4u) && spe_id == 0u) {
                    mfc_put(res_buf, persist_ea, dim * sizeof(float), 0, 0, 0);
                    mfc_write_tag_mask(1u << 0);
                    mfc_read_tag_status_all();
                }
                float ss2 = 0.0f;
                for (unsigned int j = 0; j < dim; ++j) ss2 += res_buf[j] * res_buf[j];
                float inv2 = fast_rsqrt(ss2 / (float)dim + 1e-5f);
                for (unsigned int j = 0; j < dim; ++j) x_ls[j] = rms_buf[j] * (inv2 * res_buf[j]);
                unsigned int n_per   = next_rows >> 2;
                unsigned int n_start = spe_id * n_per;
                run_matmul_slice_q(nw_ea, dim, n_start, n_per, nw_stride, qNw);
                put_y_slice(y_ea + (unsigned long long)n_start * sizeof(float), n_per);
            }

            stamp_lap(6u);
            stamp_end(ok);
            if (ok) stat[2] = 0u;                              /* on barrier timeout stat[2] holds 0xDEAD.... */
            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            continue;
        }

#if USE_CHUNKED_DMA
        const unsigned int max_stride = CHUNK_BYTES;
#else
        const unsigned int max_stride = (unsigned int)sizeof(w_row[0][0]);
#endif
        const unsigned int max_x = (unsigned int)(sizeof(x_ls) / sizeof(x_ls[0]));
        const unsigned int max_y = (unsigned int)(sizeof(y_out) / sizeof(y_out[0]));
        if (ctrl[1] == 3u) {
            // Stage 1: w13 slice + SwiGLU -> xdrScratch
            unsigned long long w13_ea     = ea_hi | (unsigned long long)ctrl[2];
            unsigned long long x_ea       = ea_hi | (unsigned long long)ctrl[3];
            unsigned long long y_ea       = ea_hi | (unsigned long long)ctrl[4];
            unsigned int dim              = ctrl[5];
            unsigned int hidden_dim       = ctrl[6];
            unsigned long long w2_ea      = ea_hi | (unsigned long long)ctrl[7];
            unsigned int w13_stride       = ctrl[8];
            unsigned int w2_stride        = ctrl[9];
            unsigned long long scratch_ea = ea_hi | (unsigned long long)ctrl[10];
            unsigned long long sbase_ea   = ea_hi | (unsigned long long)ctrl[11];
            unsigned int spe_id           = ctrl[12];

            unsigned int h_per_spe = hidden_dim >> 2;
            if (spe_id >= 4u || dim == 0u || dim > max_x || (dim & 31u) != 0u ||
                hidden_dim == 0u || hidden_dim > max_x || (hidden_dim & 31u) != 0u ||
                h_per_spe > max_y || (dim >> 2) > max_y ||
                w13_stride == 0u || w13_stride > max_stride || w13_stride < ((((dim >> 5) * 4u + 15u) & ~15u) + ((dim >> 5) * 16u)) || (w13_stride & 15u) != 0u ||
                w2_stride == 0u  || w2_stride > max_stride  || w2_stride < ((((hidden_dim >> 5) * 4u + 15u) & ~15u) + ((hidden_dim >> 5) * 16u)) || (w2_stride & 15u) != 0u) {
                stat[2] = 0xDEAD0002u; stat[0] = last_seq;
                mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
                continue;
            }
            unsigned int h_start   = spe_id * h_per_spe;

            mfc_get(x_ls, x_ea, dim * sizeof(float), 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            run_w13_slice(w13_ea, h_start, h_per_spe, hidden_dim, dim, w13_stride);
            put_y_slice(scratch_ea + (unsigned long long)h_start * sizeof(float), h_per_spe);

            // Onboard XDR Barrier across all 4 SPEs (using word 1 of stat slot)
            stat[1] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            for (unsigned int p = 0; p < 4u; ++p) {
                if (p == spe_id) continue;
                do {
                    mfc_get(peer_stat, sbase_ea + p * 128u, 128, 0, 0, 0);
                    mfc_write_tag_mask(1u << 0);
                    mfc_read_tag_status_all();
                } while (peer_stat[1] != last_seq);
            }

            // Stage 2: Read complete hidden_dim scratch vector & compute w2 slice
            mfc_get(x_ls, scratch_ea, hidden_dim * sizeof(float), 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            unsigned int d_per_spe = dim >> 2;
            unsigned int d_start   = spe_id * d_per_spe;
            run_matmul_slice(w2_ea, hidden_dim, d_start, d_per_spe, w2_stride);
            put_y_slice(y_ea + (unsigned long long)d_start * sizeof(float), d_per_spe);

            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            continue;
        }
        if (ctrl[1] == 20u || ctrl[1] == 21u) {
            int is_swiglu = (ctrl[1] == 21u);
            unsigned int geom = is_swiglu ? ctrl[10] : ctrl[9];
            unsigned int qtype = geom & 0xFFu, blk_elems = (geom >> 8) & 0xFFFu, blk_bytes = (geom >> 20) & 0xFFFu;
            unsigned int n = is_swiglu ? ctrl[6] : ctrl[5];
            unsigned int row_start = is_swiglu ? ctrl[7] : ctrl[6];
            unsigned int row_count = is_swiglu ? ctrl[8] : ctrl[7];
            unsigned int row_stride = is_swiglu ? ctrl[9] : ctrl[8];
            if (qtype >= NUM_QUANT_SPECS || blk_elems != kQuantSpecs[qtype].block_elems || blk_bytes != kQuantSpecs[qtype].block_bytes ||
                n == 0u || n > max_x || (n & (unsigned int)kQuantSpecs[qtype].align_mask) != 0u || row_count > max_y ||
                (row_count > 0u && (row_stride < spec_min_stride(qtype, n) || row_stride > max_stride || (row_stride & 15u) != 0u))) {
                stat[2] = 0xDEAD0002u; stat[0] = last_seq; mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all(); continue;
            }
            unsigned long long w0_ea = ea_hi | (unsigned long long)ctrl[2];
            unsigned long long w1_ea = is_swiglu ? (ea_hi | (unsigned long long)ctrl[3]) : 0ULL;
            unsigned long long x_ea  = ea_hi | (unsigned long long)(is_swiglu ? ctrl[4] : ctrl[3]);
            unsigned long long y_ea  = ea_hi | (unsigned long long)(is_swiglu ? ctrl[5] : ctrl[4]);
            mfc_get(x_ls, x_ea, n * sizeof(float), 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
            stream_rows_q(w0_ea + (unsigned long long)row_start * row_stride, is_swiglu ? (w1_ea + (unsigned long long)row_start * row_stride) : 0ULL,
                          is_swiglu ? 2u : 1u, n, row_count, row_stride, is_swiglu ? 1u : 0u, (int)qtype);
            put_y_slice(y_ea + (unsigned long long)row_start * sizeof(float), row_count);
            stat[2] = 0u; stat[0] = last_seq; mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all(); continue;
        }
        if (ctrl[1] == 13u || ctrl[1] == 16u || ctrl[1] == 18u) {
            unsigned long long w_gate_ea = ea_hi | (unsigned long long)ctrl[2], w_up_ea = ea_hi | (unsigned long long)ctrl[3];
            unsigned long long x_ea = ea_hi | (unsigned long long)ctrl[4], y_ea = ea_hi | (unsigned long long)ctrl[5];
            unsigned int n = ctrl[6], row_start = ctrl[7], row_count = ctrl[8], row_stride = ctrl[9];
            int qts = (ctrl[1] == 13u) ? 2 : ((ctrl[1] == 16u) ? 4 : 5);
            unsigned int min_s = (((n >> 8) * ((qts == 2) ? 144u : ((qts == 4) ? 136u : 176u))) + 15u) & ~15u;
            if (n == 0u || n > max_x || (n & 255u) != 0u || row_count > max_y ||
                (row_count > 0u && (row_stride < min_s || row_stride > max_stride || (row_stride & 15u) != 0u))) {
                stat[2] = 0xDEAD0002u; stat[0] = last_seq; mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all(); continue;
            }
            mfc_get(x_ls, x_ea, n * sizeof(float), 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
            stream_rows_q(w_gate_ea + (unsigned long long)row_start * row_stride, w_up_ea + (unsigned long long)row_start * row_stride, 2u, n, row_count, row_stride, 1u, qts);
            put_y_slice(y_ea + (unsigned long long)row_start * sizeof(float), row_count);
            stat[2] = 0u; stat[0] = last_seq; mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all(); continue;
        }
        if (ctrl[1] == 12u || ctrl[1] == 14u || ctrl[1] == 15u || ctrl[1] == 17u) {
            int qt = (ctrl[1] == 12u) ? 2 : ((ctrl[1] == 14u) ? 3 : ((ctrl[1] == 15u) ? 4 : 5));
            unsigned long long w_ea = ea_hi | (unsigned long long)ctrl[2], x_ea = ea_hi | (unsigned long long)ctrl[3], y_ea = ea_hi | (unsigned long long)ctrl[4];
            unsigned int n = ctrl[5], row_start = ctrl[6], row_count = ctrl[7], row_stride = ctrl[8];
            unsigned int min_s = (((n >> 8) * ((qt == 2) ? 144u : ((qt == 3) ? 210u : ((qt == 4) ? 136u : 176u)))) + 15u) & ~15u;
            if (n == 0u || n > max_x || (n & 255u) != 0u || row_count > max_y ||
                (row_count > 0u && (row_stride < min_s || row_stride > max_stride || (row_stride & 15u) != 0u))) {
                stat[2] = 0xDEAD0002u; stat[0] = last_seq; mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all(); continue;
            }
            mfc_get(x_ls, x_ea, n * sizeof(float), 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
            stream_rows_q(w_ea + (unsigned long long)row_start * row_stride, 0ULL, 1u, n, row_count, row_stride, 0u, qt);
            put_y_slice(y_ea + (unsigned long long)row_start * sizeof(float), row_count);
            stat[2] = 0u; stat[0] = last_seq; mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all(); continue;
        }
        if (ctrl[1] == 10u) {
            unsigned long long w_gate_ea = ea_hi | (unsigned long long)ctrl[2];
            unsigned long long w_up_ea   = ea_hi | (unsigned long long)ctrl[3];
            unsigned long long x_ea      = ea_hi | (unsigned long long)ctrl[4];
            unsigned long long y_ea      = ea_hi | (unsigned long long)ctrl[5];
            unsigned int n               = ctrl[6];
            unsigned int row_start       = ctrl[7];
            unsigned int row_count       = ctrl[8];
            unsigned int row_stride      = ctrl[9];

            if (n == 0u || n > max_x || (n & 31u) != 0u || row_count > max_y ||
                (row_count > 0u && (row_stride == 0u || row_stride > max_stride || row_stride < ((((n >> 5) * 4u + 15u) & ~15u) + ((n >> 5) * 16u)) || (row_stride & 15u) != 0u))) {
                stat[2] = 0xDEAD0002u; stat[0] = last_seq;
                mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
                continue;
            }
            mfc_get(x_ls, x_ea, n * sizeof(float), 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            stream_rows_q(w_gate_ea + (unsigned long long)row_start * (unsigned long long)row_stride,
                          w_up_ea   + (unsigned long long)row_start * (unsigned long long)row_stride,
                          2u, n, row_count, row_stride, 1u, 1);
            put_y_slice(y_ea + (unsigned long long)row_start * sizeof(float), row_count);

            stat[2] = 0u;
            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            continue;
        }
        if (ctrl[1] == 9u) {
            unsigned long long w_ea = ea_hi | (unsigned long long)ctrl[2];
            unsigned long long x_ea = ea_hi | (unsigned long long)ctrl[3];
            unsigned long long y_ea = ea_hi | (unsigned long long)ctrl[4];
            unsigned int n          = ctrl[5];
            unsigned int row_start  = ctrl[6];
            unsigned int row_count  = ctrl[7];
            unsigned int row_stride = ctrl[8];

            if (n == 0u || n > max_x || (n & 31u) != 0u || row_count > max_y ||
                (row_count > 0u && (row_stride == 0u || row_stride > max_stride || row_stride < ((((n >> 5) * 4u + 15u) & ~15u) + ((n >> 5) * 16u)) || (row_stride & 15u) != 0u))) {
                stat[2] = 0xDEAD0002u; stat[0] = last_seq;
                mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
                continue;
            }
            mfc_get(x_ls, x_ea, n * sizeof(float), 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            stream_rows_q(w_ea + (unsigned long long)row_start * (unsigned long long)row_stride, 0ULL,
                          1u, n, row_count, row_stride, 0u, 1);
            put_y_slice(y_ea + (unsigned long long)row_start * sizeof(float), row_count);

            stat[2] = 0u;
            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            continue;
        }
        if (ctrl[1] == 8u) {
            unsigned long long w_gate_ea = ea_hi | (unsigned long long)ctrl[2];
            unsigned long long w_up_ea   = ea_hi | (unsigned long long)ctrl[3];
            unsigned long long x_ea      = ea_hi | (unsigned long long)ctrl[4];
            unsigned long long y_ea      = ea_hi | (unsigned long long)ctrl[5];
            unsigned int n               = ctrl[6];
            unsigned int row_start       = ctrl[7];
            unsigned int row_count       = ctrl[8];
            unsigned int row_stride      = ctrl[9];

            if (n == 0u || n > max_x || (n & 31u) != 0u || row_count > max_y ||
                (row_count > 0u && (row_stride == 0u || row_stride > max_stride || row_stride < ((((n >> 5) * 4u + 15u) & ~15u) + ((n >> 5) * 16u)) || (row_stride & 15u) != 0u))) {
                stat[2] = 0xDEAD0002u; stat[0] = last_seq;
                mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
                continue;
            }
            mfc_get(x_ls, x_ea, n * sizeof(float), 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            stream_rows(w_gate_ea + (unsigned long long)row_start * (unsigned long long)row_stride,
                        w_up_ea   + (unsigned long long)row_start * (unsigned long long)row_stride,
                        2u, n, row_count, row_stride, 1u);
            put_y_slice(y_ea + (unsigned long long)row_start * sizeof(float), row_count);

            stat[2] = 0u;
            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            continue;
        }


        if (ctrl[1] != 1u) {      /* unknown command: fail loudly instead of running a matmul on garbage */
            stat[2] = 0xBAD0FFFFu; stat[3] = ctrl[1]; stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
            continue;
        }
        unsigned long long w_ea = ea_hi | (unsigned long long)ctrl[2];
        unsigned long long x_ea = ea_hi | (unsigned long long)ctrl[3];
        unsigned long long y_ea = ea_hi | (unsigned long long)ctrl[4];
        unsigned int n          = ctrl[5];
        unsigned int row_start  = ctrl[6];
        unsigned int row_count  = ctrl[7];
        unsigned int row_stride = ctrl[8];

        if (n == 0u || n > max_x || (n & 31u) != 0u || row_count > max_y ||
            (row_count > 0u && (row_stride == 0u || row_stride > max_stride || row_stride < ((((n >> 5) * 4u + 15u) & ~15u) + ((n >> 5) * 16u)) || (row_stride & 15u) != 0u))) {
            stat[2] = 0xDEAD0002u; stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0); mfc_write_tag_mask(1u << 0); mfc_read_tag_status_all();
            continue;
        }
        stat[2] = 0u;
        mfc_get(x_ls, x_ea, n * sizeof(float), 0, 0, 0);
        mfc_write_tag_mask(1u << 0);
        mfc_read_tag_status_all();

  	run_matmul_slice(w_ea, n, row_start, row_count, row_stride);
        put_y_slice(y_ea + (unsigned long long)row_start * sizeof(float), row_count);

        stat[0] = last_seq;
        mfc_put(stat, stat_ea, 128, 0, 0, 0);
        mfc_write_tag_mask(1u << 0);
        mfc_read_tag_status_all();
    }

    spu_stop(0x2042);
    return 0;
}
