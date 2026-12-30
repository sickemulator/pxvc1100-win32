#include "ggml_spursengine.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
bool ggml_backend_spurs_ffn_fused(ggml_backend_spurs_t, uint32_t, size_t, uint32_t, size_t, uint32_t, size_t, const float*, float, const float*, float*, uint32_t, uint32_t);
bool ggml_backend_spurs_layer_fused(ggml_backend_spurs_t, uint32_t, size_t, uint32_t, size_t, uint32_t, size_t, uint32_t, size_t, const float*, const float*, const float*, float*, uint32_t, uint32_t);
int main() {
    auto ctx = ggml_backend_spurs_init("spu\\llama_matmul_q4.elf");
    if (!ctx) { std::printf("FAIL: init\n"); return 1; }
    const uint32_t cols = 576, inter = 1536;
    const size_t s576 = 512, s1536 = 1152;
    uint32_t bWo = ggml_backend_spurs_alloc_buffer(ctx, cols * s576, "wo");
    uint32_t bG  = ggml_backend_spurs_alloc_buffer(ctx, inter * s576, "gate");
    uint32_t bU  = ggml_backend_spurs_alloc_buffer(ctx, inter * s576, "up");
    uint32_t bD  = ggml_backend_spurs_alloc_buffer(ctx, cols * s1536, "down");
    std::mt19937 rng(123u); std::uniform_real_distribution<float> d(-0.25f, 0.25f);
    std::vector<float> wo(cols * cols), wg(inter * cols), wu(inter * cols), wd(cols * inter), xa(cols), xr(cols), nw(cols);
    for (float& v : wo) v = d(rng); for (float& v : wg) v = d(rng); for (float& v : wu) v = d(rng); for (float& v : wd) v = d(rng);
    for (uint32_t i = 0; i < cols; ++i) { xa[i] = d(rng) * 4.0f; xr[i] = d(rng) * 4.0f; nw[i] = 0.8f + 0.4f * std::fabs(d(rng)); }
    ggml_backend_spurs_set_tensor_q4(ctx, bWo, 0, wo.data(), cols, cols);
    ggml_backend_spurs_set_tensor_q4(ctx, bG,  0, wg.data(), inter, cols);
    ggml_backend_spurs_set_tensor_q4(ctx, bU,  0, wu.data(), inter, cols);
    ggml_backend_spurs_set_tensor_q4(ctx, bD,  0, wd.data(), cols, inter);
    std::vector<float> y_wo(cols), res1(cols), ffn_out(cols), y_ref(cols), y_fused(cols);
    if (!ggml_backend_spurs_mul_mat(ctx, bWo, 0, xa.data(), y_wo.data(), cols, cols, 1)) return 1;
    for (uint32_t i = 0; i < cols; ++i) res1[i] = xr[i] + y_wo[i];
    if (!ggml_backend_spurs_ffn_fused(ctx, bG, 0, bU, 0, bD, 0, nw.data(), 1e-5f, res1.data(), ffn_out.data(), cols, inter)) return 1;
    for (uint32_t i = 0; i < cols; ++i) y_ref[i] = res1[i] + ffn_out[i];
    if (!ggml_backend_spurs_layer_fused(ctx, bWo, 0, bG, 0, bU, 0, bD, 0, nw.data(), xa.data(), xr.data(), y_fused.data(), cols, inter)) { std::printf("FAIL: layer_fused\n"); return 1; }
    double num = 0.0, den = 0.0;
    for (uint32_t i = 0; i < cols; ++i) { double diff = double(y_fused[i]) - double(y_ref[i]); num += diff * diff; den += double(y_ref[i]) * double(y_ref[i]); }
    double rel_l2 = std::sqrt(num / std::max(1e-12, den));
    std::printf("PASS: test_layer_fused (576x1536) rel_l2=%.6e\n", rel_l2);
    ggml_backend_spurs_free_buffer(ctx, bWo); ggml_backend_spurs_free_buffer(ctx, bG); ggml_backend_spurs_free_buffer(ctx, bU); ggml_backend_spurs_free_buffer(ctx, bD);
    ggml_backend_spurs_free(ctx);
    return (rel_l2 < 1e-3) ? 0 : 1;
}