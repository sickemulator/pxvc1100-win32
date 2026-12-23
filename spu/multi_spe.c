#include <spu_intrinsics.h>
#include <spu_mfcio.h>

static unsigned char buf[128] __attribute__((aligned(128)));

int main(vector unsigned int arg)
{
    unsigned long long ea = ((unsigned long long)spu_extract(arg, 0) << 32) | spu_extract(arg, 1);
    unsigned int worker_id = spu_extract(arg, 2);
    unsigned int loops     = spu_extract(arg, 3);

    /* Read start decrementer (counts down at timebase frequency) */
    unsigned int t_start = spu_readch(SPU_RdDec);

    /* Burn real SIMD cycles so all 4 SPEs execute concurrently */
    vec_uint4 acc = { worker_id, 1u, 2u, 3u };
    vec_uint4 inc = { 1u, 3u, 5u, 7u };
    for (unsigned int i = 0; i < loops; ++i) {
        acc = spu_add(acc, inc);
        __asm__ volatile("" : "+r"(acc));
    }

    unsigned int t_end = spu_readch(SPU_RdDec);
    unsigned int elapsed = t_start - t_end;

    unsigned int *out = (unsigned int *)buf;
    out[0] = 0xCAFE0000u | worker_id;
    out[1] = worker_id;
    out[2] = elapsed;
    out[3] = spu_extract(acc, 0);

    mfc_put(buf, ea, sizeof(buf), 0, 0, 0);
    mfc_write_tag_mask(1);
    mfc_read_tag_status_all();

    spu_stop(0x2042);
    return 0;
}
