#include <spu_intrinsics.h>
#include <spu_mfcio.h>

static unsigned int  ctrl[32]       __attribute__((aligned(128)));
static unsigned int  stat[32]       __attribute__((aligned(128)));
static float         x_ls[2048]     __attribute__((aligned(128)));
static unsigned char w_row[2][4096] __attribute__((aligned(128)));
static float         y_out[8192]    __attribute__((aligned(128)));

// Place signed int8 byte directly into MSB (byte 0, bits 31..24) of each 32-bit lane
static const vec_uchar16 shuf0 = { 0,0x80,0x80,0x80, 1,0x80,0x80,0x80, 2,0x80,0x80,0x80, 3,0x80,0x80,0x80 };
static const vec_uchar16 shuf1 = { 4,0x80,0x80,0x80, 5,0x80,0x80,0x80, 6,0x80,0x80,0x80, 7,0x80,0x80,0x80 };
static const vec_uchar16 shuf2 = { 8,0x80,0x80,0x80, 9,0x80,0x80,0x80, 10,0x80,0x80,0x80, 11,0x80,0x80,0x80 };
static const vec_uchar16 shuf3 = { 12,0x80,0x80,0x80, 13,0x80,0x80,0x80, 14,0x80,0x80,0x80, 15,0x80,0x80,0x80 };

static inline float dot_q8_row(const unsigned char *row_bytes, const vec_float4 *vx, unsigned int n)
{
    unsigned int num_blocks   = n >> 5;
    unsigned int scales_bytes = (num_blocks * 4u + 15u) & ~15u;
    const float *scales       = (const float *)row_bytes;
    const vec_uchar16 *qvecs  = (const vec_uchar16 *)(row_bytes + scales_bytes);

    vec_float4 total = spu_splats(0.0f);

    for (unsigned int b = 0; b < num_blocks; ++b) {
        vec_float4  vscale = spu_splats(scales[b]);
        vec_uchar16 q0     = qvecs[b * 2];
        vec_uchar16 q1     = qvecs[b * 2 + 1];

        // spu_convtf(..., 24) converts signed (int8 << 24) directly to float4 in 1 instruction
        vec_int4 i0 = (vec_int4)spu_shuffle(q0, q0, shuf0);
        vec_int4 i1 = (vec_int4)spu_shuffle(q0, q0, shuf1);
        vec_int4 i2 = (vec_int4)spu_shuffle(q0, q0, shuf2);
        vec_int4 i3 = (vec_int4)spu_shuffle(q0, q0, shuf3);

        vec_int4 i4 = (vec_int4)spu_shuffle(q1, q1, shuf0);
        vec_int4 i5 = (vec_int4)spu_shuffle(q1, q1, shuf1);
        vec_int4 i6 = (vec_int4)spu_shuffle(q1, q1, shuf2);
        vec_int4 i7 = (vec_int4)spu_shuffle(q1, q1, shuf3);

        const vec_float4 *xb = vx + (b << 3);
        vec_float4 bsum0 = spu_mul(spu_convtf(i0, 24), xb[0]);
        vec_float4 bsum1 = spu_mul(spu_convtf(i1, 24), xb[1]);
        bsum0 = spu_madd(spu_convtf(i2, 24), xb[2], bsum0);
        bsum1 = spu_madd(spu_convtf(i3, 24), xb[3], bsum1);
        bsum0 = spu_madd(spu_convtf(i4, 24), xb[4], bsum0);
        bsum1 = spu_madd(spu_convtf(i5, 24), xb[5], bsum1);
        bsum0 = spu_madd(spu_convtf(i6, 24), xb[6], bsum0);
        bsum1 = spu_madd(spu_convtf(i7, 24), xb[7], bsum1);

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

        unsigned int num_blocks   = n >> 5;
        unsigned int scales_bytes = (num_blocks * 4u + 15u) & ~15u;
        unsigned int min_stride   = scales_bytes + num_blocks * 32u;

        if (n == 0u || n > 2048u || (n & 31u) != 0u ||
            row_count > 8192u || (row_count & 3u) != 0u ||
            row_stride > 4096u || row_stride < min_stride || (row_stride & 15u) != 0u) {
            stat[0] = last_seq;
            stat[1] = 0xDEAD0001u;
            mfc_put(stat, stat_ea, 128, 0, 0, 0);
            mfc_write_tag_mask(1u << 0);
            mfc_read_tag_status_all();
            continue;
        }
        stat[1] = 0u;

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

                y_out[r] = dot_q8_row(w_row[cur], vx, n);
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

