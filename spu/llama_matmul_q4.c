#include <spu_intrinsics.h>
#include <spu_mfcio.h>

static unsigned int  ctrl[32]       __attribute__((aligned(128)));
static unsigned int  stat[32]       __attribute__((aligned(128)));
static float         x_ls[2048]     __attribute__((aligned(128)));
static unsigned char w_row[2][2048] __attribute__((aligned(128)));
static float         y_out[8192]    __attribute__((aligned(128)));

// Place byte idx into MSB (byte 0, bits 31..24) of each 32-bit lane
static const vec_uchar16 shuf_b0 = { 0,0x80,0x80,0x80, 0,0x80,0x80,0x80, 1,0x80,0x80,0x80, 1,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b1 = { 2,0x80,0x80,0x80, 2,0x80,0x80,0x80, 3,0x80,0x80,0x80, 3,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b2 = { 4,0x80,0x80,0x80, 4,0x80,0x80,0x80, 5,0x80,0x80,0x80, 5,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b3 = { 6,0x80,0x80,0x80, 6,0x80,0x80,0x80, 7,0x80,0x80,0x80, 7,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b4 = { 8,0x80,0x80,0x80, 8,0x80,0x80,0x80, 9,0x80,0x80,0x80, 9,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b5 = { 10,0x80,0x80,0x80, 10,0x80,0x80,0x80, 11,0x80,0x80,0x80, 11,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b6 = { 12,0x80,0x80,0x80, 12,0x80,0x80,0x80, 13,0x80,0x80,0x80, 13,0x80,0x80,0x80 };
static const vec_uchar16 shuf_b7 = { 14,0x80,0x80,0x80, 14,0x80,0x80,0x80, 15,0x80,0x80,0x80, 15,0x80,0x80,0x80 };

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

int main(vector unsigned int arg)
{
    unsigned long long ea_hi   = (unsigned long long)spu_extract(arg, 0) << 32;
    unsigned long long ctrl_ea = ea_hi | (unsigned long long)spu_extract(arg, 1);
    unsigned long long stat_ea = ea_hi | (unsigned long long)spu_extract(arg, 2);
    unsigned int last_seq = 0;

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

        const vec_float4 *vx = (const vec_float4 *)x_ls;

        if (row_count > 0) {
            unsigned long long base_row_ea = w_ea + (unsigned long long)row_start * (unsigned long long)row_stride;
            mfc_get(w_row[0], base_row_ea, row_stride, 0, 0, 0);

            for (unsigned int r = 0; r < row_count; ++r) {
                unsigned int cur = r & 1u;
                unsigned int nxt = cur ^ 1u;

                if (r + 1 < row_count) {
                    mfc_get(w_row[nxt], base_row_ea + (unsigned long long)(r + 1) * (unsigned long long)row_stride,
                            row_stride, nxt, 0, 0);
                }

                mfc_write_tag_mask(1u << cur);
                mfc_read_tag_status_all();

                y_out[r] = dot_q4_row(w_row[cur], vx, n);
            }
        }

        unsigned long long dst_y_ea = y_ea + (unsigned long long)row_start * sizeof(float);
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

        stat[0] = last_seq;
        mfc_put(stat, stat_ea, 128, 0, 0, 0);
        mfc_write_tag_mask(1u << 0);
        mfc_read_tag_status_all();
    }

    spu_stop(0x2042);
    return 0;
}

