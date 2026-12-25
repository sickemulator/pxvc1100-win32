#include <spu_intrinsics.h>
#include <spu_mfcio.h>

#define STAMP(k) (stat[4 + (k)] = t0 - spu_readch(SPU_RdDec))

static unsigned int  ctrl[32]       __attribute__((aligned(128)));
static unsigned int  stat[32]       __attribute__((aligned(128)));
static unsigned int  peer_stat[32]  __attribute__((aligned(128)));
static float         x_ls[2048]     __attribute__((aligned(128)));
static unsigned char w_row[2][2][2048] __attribute__((aligned(128)));
static float         y_out[16384]   __attribute__((aligned(128)));

static const vec_uchar16 shuf_b0 = { 0,0x80,0x80,0x80, 0,0x80,0x80,0x80, 1,0x80,0x80,0x80, 1,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b1 = { 2,0x80,0x80,0x80, 2,0x80,0x80,0x80, 3,0x80,0x80,0x80, 3,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b2 = { 4,0x80,0x80,0x80, 4,0x80,0x80,0x80, 5,0x80,0x80,0x80, 5,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b3 = { 6,0x80,0x80,0x80, 6,0x80,0x80,0x80, 7,0x80,0x80,0x80, 7,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b4 = { 8,0x80,0x80,0x80, 8,0x80,0x80,0x80, 9,0x80,0x80,0x80, 9,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b5 = { 10,0x80,0x80,0x80, 10,0x80,0x80,0x80, 11,0x80,0x80,0x80, 11,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b6 = { 12,0x80,0x80,0x80, 12,0x80,0x80,0x80, 13,0x80,0x80,0x80, 13,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b7 = { 14,0x80,0x80,0x80, 14,0x80,0x80,0x80, 15,0x80,0x80,0x80, 15,0x80,0x80,0x80 };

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

static inline float dot_q4_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n)
{
    unsigned int num_blocks   = n >> 5;
    unsigned int scales_bytes = (num_blocks * 4u + 15u) & ~15u;
    const float *scales       = (const float *)row_bytes;
    const vec_uchar16 *qvecs  = (const vec_uchar16 *)(row_bytes + scales_bytes);

    vec_float4 total  = spu_splats(0.0f);
    vec_uint4  vshift = { 4u, 0u, 4u, 0u };
    vec_uint4  vmask  = spu_splats(0xF0000000u);

    for (unsigned int b = 0; b < num_blocks; ++b) {
        vec_float4  vscale = spu_splats(scales[b]);
        vec_uchar16 packed = qvecs[b];

        vec_int4 i0 = (vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b0), vshift), vmask);
        vec_int4 i1 = (vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b1), vshift), vmask);
        vec_int4 i2 = (vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b2), vshift), vmask);
        vec_int4 i3 = (vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b3), vshift), vmask);
        vec_int4 i4 = (vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b4), vshift), vmask);
        vec_int4 i5 = (vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b5), vshift), vmask);
        vec_int4 i6 = (vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b6), vshift), vmask);
        vec_int4 i7 = (vec_int4)spu_and(spu_sl((vec_uint4)spu_shuffle(packed, packed, shuf_b7), vshift), vmask);

        const vec_float4 *xb = vx + (b << 3);
        vec_float4 bsum0 = spu_mul(spu_convtf(i0, 28), xb[0]);
        vec_float4 bsum1 = spu_mul(spu_convtf(i1, 28), xb[1]);
        bsum0 = spu_madd(spu_convtf(i2, 28), xb[2], bsum0);
        bsum1 = spu_madd(spu_convtf(i3, 28), xb[3], bsum1);
        bsum0 = spu_madd(spu_convtf(i4, 28), xb[4], bsum0);
        bsum1 = spu_madd(spu_convtf(i5, 28), xb[5], bsum1);
        bsum0 = spu_madd(spu_convtf(i6, 28), xb[6], bsum0);
        bsum1 = spu_madd(spu_convtf(i7, 28), xb[7], bsum1);

        total = spu_madd(spu_add(bsum0, bsum1), vscale, total);
    }

    return spu_extract(total, 0) + spu_extract(total, 1)
         + spu_extract(total, 2) + spu_extract(total, 3);
}

static void run_matmul_slice(unsigned long long w_ea, unsigned int n,
                             unsigned int row_start, unsigned int row_count, unsigned int row_stride)
{
    const vec_float4 *vx = (const vec_float4 *)x_ls;
    if (row_count == 0) return;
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
        } while (peer_stat[0] != tag);
    }
    return 1;
}

int main(vector unsigned int arg)
{
    unsigned long long ea_hi   = (unsigned long long)spu_extract(arg, 0) << 32;
    unsigned long long ctrl_ea = ea_hi | (unsigned long long)spu_extract(arg, 1);
    unsigned long long stat_ea = ea_hi | (unsigned long long)spu_extract(arg, 2);
    unsigned int last_seq = 0;
    spu_writech(SPU_WrDec, 0xFFFFFFFFu);

    while (1) {
        do {
            mfc_get(ctrl, ctrl_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
        } while (ctrl[0] == last_seq);

        last_seq = ctrl[0];
        unsigned int t0 = spu_readch(SPU_RdDec);

        if (ctrl[1] == 6u) {   // spin ctrl[2] decrementer ticks, then report done
            unsigned int c0 = spu_readch(SPU_RdDec);
            while ((unsigned int)(c0 - spu_readch(SPU_RdDec)) < ctrl[2]) { }
            stat[4] = c0 - spu_readch(SPU_RdDec);
            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            continue;
        }
        if (ctrl[1] == 2u) {
            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            break;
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
            unsigned long long sbase_ea   = ea_hi | (unsigned long long)ctrl[14];
            unsigned int spe_id           = ctrl[15];

            if (dim > 2048u || hidden_dim > 2048u || (dim & 3u) != 0u || (hidden_dim & 3u) != 0u) {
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
            STAMP(0); run_matmul_slice(wo_ea, dim, d_start, d_per_spe, dim_stride); STAMP(1);
            put_y_slice(scratch_ea + (unsigned long long)d_start * sizeof(float), d_per_spe);
            STAMP(2);

            if (!barrier_sync(last_seq, 1u, spe_id, scratch_ea + 24576ULL)) {
                stat[0] = last_seq;
                mfc_put(stat, stat_ea, 128, 0, 0, 0);
                mfc_write_tag_mask(1u << 0);
                mfc_read_tag_status_all();
                continue;
            }

            STAMP(3);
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

            STAMP(4);
            // Step 3: Fused W1/W3 + SwiGLU -> scratch + 16384 (hb)
            const vec_float4 *vx = (const vec_float4 *)x_ls;
            if (h_per_spe > 0) {
                mfc_get(w_row[0][0], w13_ea + (unsigned long long)h_start * dim_stride, dim_stride, 0, 0, 0);
                mfc_get(w_row[0][1], w13_ea + (unsigned long long)(hidden_dim + h_start) * dim_stride, dim_stride, 0, 0, 0);
                for (unsigned int r = 0; r < h_per_spe; ++r) {
                    unsigned int cur = r & 1u;
                    unsigned int nxt = cur ^ 1u;
                    if (r + 1 < h_per_spe) {
                        mfc_get(w_row[nxt][0], w13_ea + (unsigned long long)(h_start + r + 1) * dim_stride, dim_stride, nxt, 0, 0);
                        mfc_get(w_row[nxt][1], w13_ea + (unsigned long long)(hidden_dim + h_start + r + 1) * dim_stride, dim_stride, nxt, 0, 0);
                    }
                    mfc_write_tag_mask(1u << cur);
                    mfc_read_tag_status_all();
                    float gate = dot_q4_row(w_row[cur][0], vx, dim);
                    float up   = dot_q4_row(w_row[cur][1], vx, dim);
                    y_out[r]   = fast_silu(gate) * up;
                }
            }
            put_y_slice(scratch_ea + 16384ULL + (unsigned long long)h_start * sizeof(float), h_per_spe);
            STAMP(5);

            if (!barrier_sync(last_seq, 2u, spe_id, scratch_ea + 24576ULL)) {
                stat[0] = last_seq;
                mfc_put(stat, stat_ea, 128, 0, 0, 0);
                mfc_write_tag_mask(1u << 0);
                mfc_read_tag_status_all();
                continue;
            }

            STAMP(6);
            // Step 4: Read hb -> W2 slice + final residual (res_buf[d_start..]) -> y_out_ea
            mfc_get(x_ls, scratch_ea + 16384ULL, hidden_dim * sizeof(float), 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            run_matmul_slice(w2_ea, hidden_dim, d_start, d_per_spe, hid_stride);
            for (unsigned int r = 0; r < d_per_spe; ++r) {
                y_out[r] += res_buf[d_start + r];
            }
            put_y_slice(y_ea + (unsigned long long)d_start * sizeof(float), d_per_spe);

            STAMP(7);
            stat[2] = 0u;
            stat[0] = last_seq;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            continue;
        }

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
            unsigned int h_start   = spe_id * h_per_spe;

            mfc_get(x_ls, x_ea, dim * sizeof(float), 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();

            const vec_float4 *vx = (const vec_float4 *)x_ls;
            if (h_per_spe > 0) {
                mfc_get(w_row[0][0], w13_ea + (unsigned long long)h_start * w13_stride, w13_stride, 0, 0, 0);
                mfc_get(w_row[0][1], w13_ea + (unsigned long long)(hidden_dim + h_start) * w13_stride, w13_stride, 0, 0, 0);
                for (unsigned int r = 0; r < h_per_spe; ++r) {
                    unsigned int cur = r & 1u;
                    unsigned int nxt = cur ^ 1u;
                    if (r + 1 < h_per_spe) {
                        mfc_get(w_row[nxt][0], w13_ea + (unsigned long long)(h_start + r + 1) * w13_stride, w13_stride, nxt, 0, 0);
                        mfc_get(w_row[nxt][1], w13_ea + (unsigned long long)(hidden_dim + h_start + r + 1) * w13_stride, w13_stride, nxt, 0, 0);
                    }
                    mfc_write_tag_mask(1u << cur);
                    mfc_read_tag_status_all();
                    float gate = dot_q4_row(w_row[cur][0], vx, dim);
                    float up   = dot_q4_row(w_row[cur][1], vx, dim);
                    y_out[r]   = fast_silu(gate) * up;
                }
            }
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

        unsigned long long w_ea = ea_hi | (unsigned long long)ctrl[2];
        unsigned long long x_ea = ea_hi | (unsigned long long)ctrl[3];
        unsigned long long y_ea = ea_hi | (unsigned long long)ctrl[4];
        unsigned int n          = ctrl[5];
        unsigned int row_start  = ctrl[6];
        unsigned int row_count  = ctrl[7];
        unsigned int row_stride = ctrl[8];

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
