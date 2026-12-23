#include <spu_intrinsics.h>
#include <spu_mfcio.h>

static unsigned char buf[128] __attribute__((aligned(128)));

int main(vector unsigned int arg)
{
    unsigned long long ea = ((unsigned long long)spu_extract(arg, 0) << 32) | spu_extract(arg, 1);

    /* Pull 128 bytes from XDR DRAM into SPE Local Store */
    mfc_get(buf, ea, sizeof(buf), 0, 0, 0);
    mfc_write_tag_mask(1);
    mfc_read_tag_status_all();

    /* Perform 128-bit SIMD vector addition */
    vec_uint4 v = *(vec_uint4 *)buf;
    vec_uint4 add = { 0x13370000u, 1u, 2u, 3u };
    *(vec_uint4 *)buf = spu_add(v, add);

    /* Push 128 bytes back to XDR DRAM */
    mfc_put(buf, ea, sizeof(buf), 0, 0, 0);
    mfc_write_tag_mask(1);
    mfc_read_tag_status_all();

    spu_stop(0x2042);
    return 0;
}
