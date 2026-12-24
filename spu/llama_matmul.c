#include <spu_intrinsics.h>
#include <spu_mfcio.h>

static unsigned int ctrl[32] __attribute__((aligned(128)));
static unsigned int stat[32] __attribute__((aligned(128)));
static float x_ls[2048]      __attribute__((aligned(128)));
static float w_row[2][2048]  __attribute__((aligned(128))); /* double-buffered DMA */
static float y_out[8192]     __attribute__((aligned(128)));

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
        unsigned int row_bytes  = n * sizeof(float);

        /* Fetch input vector x on tag 0 */
        mfc_get(x_ls, x_ea, row_bytes, 0, 0, 0);
        mfc_write_tag_mask(1u << 0);
        mfc_read_tag_status_all();

        const vec_float4 *vx = (const vec_float4 *)x_ls;
        unsigned int n_vec = n >> 2;

        if (row_count > 0) {
            /* Prefetch row 0 into buffer 0 (tag 0) */
            unsigned long long base_row_ea = w_ea + (unsigned long long)row_start * (unsigned long long)row_bytes;
            mfc_get(w_row[0], base_row_ea, row_bytes, 0, 0, 0);

            for (unsigned int r = 0; r < row_count; ++r) {
                unsigned int cur = r & 1u;
                unsigned int nxt = cur ^ 1u;

                /* Kick off DMA prefetch for row r+1 into alternate buffer while waiting/computing */
                if (r + 1 < row_count) {
                    mfc_get(w_row[nxt], base_row_ea + (unsigned long long)(r + 1) * (unsigned long long)row_bytes,
                            row_bytes, nxt, 0, 0);
                }

                /* Wait only for current buffer's tag */
                mfc_write_tag_mask(1u << cur);
                mfc_read_tag_status_all();

                const vec_float4 *vw = (const vec_float4 *)w_row[cur];
                vec_float4 sum0 = spu_splats(0.0f);
                vec_float4 sum1 = spu_splats(0.0f);
                vec_float4 sum2 = spu_splats(0.0f);
                vec_float4 sum3 = spu_splats(0.0f);

                unsigned int j = 0;
                for (; j + 3 < n_vec; j += 4) {
                    sum0 = spu_madd(vw[j],     vx[j],     sum0);
                    sum1 = spu_madd(vw[j + 1], vx[j + 1], sum1);
                    sum2 = spu_madd(vw[j + 2], vx[j + 2], sum2);
                    sum3 = spu_madd(vw[j + 3], vx[j + 3], sum3);
                }
                for (; j < n_vec; ++j) {
                    sum0 = spu_madd(vw[j], vx[j], sum0);
                }
                sum0 = spu_add(spu_add(sum0, sum1), spu_add(sum2, sum3));

                y_out[r] = spu_extract(sum0, 0) + spu_extract(sum0, 1)
                         + spu_extract(sum0, 2) + spu_extract(sum0, 3);
            }
        }

        /* Push output slice in <= 16 KB (4096-float) chunks */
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


