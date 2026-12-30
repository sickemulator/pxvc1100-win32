#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <windows.h>
int main() {
    typedef ggml_backend_reg_t (*reg_fn)(void); auto load_reg = [](const char* n) { HMODULE m = LoadLibraryA(n); auto f = m ? reinterpret_cast<reg_fn>(GetProcAddress(m, "ggml_backend_init")) : nullptr; return f ? f() : nullptr; }; ggml_backend_reg_t reg = load_reg("ggml-spursengine.dll");
    if (!reg) { std::printf("FAIL: load reg=null\n"); return 1; } ggml_backend_t be = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr); ggml_backend_t cbe = ggml_backend_cpu_init();
    struct ggml_init_params ip = { 4 * 1024 * 1024, nullptr, false };
    ggml_context* ctx = ggml_init(ip);
    _putenv("PXVC_SPURS_EXTRA_OPS=1");
    float max_err = 0.0f;
    int modes[2] = { 0, int(GGML_ROPE_TYPE_NEOX) };
    for (int mode : modes) {
        ggml_tensor* base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 96, 9, 3);
        ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
        ggml_tensor* ff   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
        for (int i = 0; i < 96 * 9 * 3; ++i) ((float*)base->data)[i] = std::sin(0.013f * i);
        ((int32_t*)pos->data)[0] = 0; ((int32_t*)pos->data)[1] = 7; ((int32_t*)pos->data)[2] = 42;
        for (int k = 0; k < 32; ++k) ((float*)ff->data)[k] = 1.0f + 0.05f * k;
        ggml_tensor* v = ggml_view_3d(ctx, base, 64, 9, 3, base->nb[1], base->nb[2], 0);
        ggml_tensor* r_spu = ggml_rope_ext(ctx, v, pos, ff, 64, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor* r_cpu = ggml_rope_ext(ctx, v, pos, ff, 64, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_cgraph* gf1 = ggml_new_graph(ctx); ggml_build_forward_expand(gf1, r_spu);
        ggml_cgraph* gf2 = ggml_new_graph(ctx); ggml_build_forward_expand(gf2, r_cpu);
        if (ggml_backend_graph_compute(be, gf1) != GGML_STATUS_SUCCESS || ggml_backend_graph_compute(cbe, gf2) != GGML_STATUS_SUCCESS) { std::printf("FAIL: ROPE compute mode=%d\n", mode); return 1; }
        for (int i = 0; i < 64 * 9 * 3; ++i) max_err = std::max(max_err, std::fabs(((float*)r_spu->data)[i] - ((float*)r_cpu->data)[i]));
    }
    if (max_err > 1e-5f) { std::printf("FAIL: ROPE max_err=%g\n", max_err); return 1; }
    ggml_free(ctx); ggml_backend_free(be); ggml_backend_free(cbe);
    std::printf("PASS: test_extra_ops Patch D ROPE vs %s (max_err=%g)\n", "ggml-cpu.dll", max_err);
    return 0;
}