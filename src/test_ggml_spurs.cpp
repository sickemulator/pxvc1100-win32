#include "pxvc_transport.hpp"
#include "../include/ggml_spursengine.h"
#include <cstdio>
#include <vector>

int main() {
    std::string elfStr = pxvc::resolve_asset("", "SPURS_ELF_PATH", "spu", "llama_matmul_q4.elf");
    auto ctx = ggml_backend_spurs_init(elfStr.c_str());
    if (!ctx) return 1;

    uint32_t b1 = ggml_backend_spurs_alloc_buffer(ctx, 64u * 1024u * 1024u, "blk.0..15.weights");
    uint32_t b2 = ggml_backend_spurs_alloc_buffer(ctx, 20u * 1024u * 1024u, "blk.16..22.weights");
    uint32_t b3 = ggml_backend_spurs_alloc_buffer(ctx, 16u * 1024u * 1024u, "overflow.spills_to_cpu");

    std::vector<float> w(512 * 512, 0.25f), x(4 * 512, 1.0f), y(4 * 512, 0.0f);
    bool okUp = ggml_backend_spurs_set_tensor_q4(ctx, b2, 0, w.data(), 512, 512);
    bool okMm = true; for (int it = 0; it < 400 && okMm; ++it) okMm = ggml_backend_spurs_mul_mat(ctx, b2, 0, x.data(), y.data(), 512, 512, 4);
    std::printf("[test] overflow_rejected=%s, upload=%s, mul_mat(M=4)=%s, y[0]=%.2f (expected 128.00)\n",
                (b3 == 0) ? "YES" : "NO", okUp ? "OK" : "FAIL", okMm ? "OK" : "FAIL", y[0]);

    ggml_backend_spurs_free_buffer(ctx, b2);
    ggml_backend_spurs_free_buffer(ctx, b1);
    ggml_backend_spurs_free(ctx);
    return 0;
}
