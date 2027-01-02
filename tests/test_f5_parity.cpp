#include "ggml_spursengine.h"
#include "pxvc_quant_layout.hpp"
#include "pxvc_kquants.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

bool ggml_backend_spurs_ffn_fused(ggml_backend_spurs_t, uint32_t, size_t, uint32_t, size_t, uint32_t, size_t, const float*, float, const float*, float*, uint32_t, uint32_t);
bool ggml_backend_spurs_layer_fused(ggml_backend_spurs_t, uint32_t, size_t, uint32_t, size_t, uint32_t, size_t, uint32_t, size_t, const float*, const float*, const float*, float*, uint32_t, uint32_t);

static inline float cpu_silu_exact(float x) { return x / (1.0f + std::exp(-x)); }
static inline float cpu_silu_spu(float x) {
    float z = -x; if (z > 80.0f) return 0.0f; if (z < -80.0f) return x;
    union { float f; int i; } u; u.i = int(12102203.0f * z) + 1064866805; return x / (1.0f + u.f);
}
static void cpu_matvec(const std::vector<float>& w, const std::vector<float>& x, std::vector<float>& y, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; ++r) { double s = 0.0; for (uint32_t c = 0; c < cols; ++c) s += double(w[size_t(r) * cols + c]) * double(x[c]); y[r] = float(s); }
}
static double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) { double d = double(got[i]) - double(ref[i]); num += d * d; den += double(ref[i]) * double(ref[i]); }
    return std::sqrt(num / std::max(1e-12, den));
}
static void make_q4k_matrix(std::mt19937& rng, uint32_t rows, uint32_t cols, std::vector<uint8_t>& raw, std::vector<float>& deq) {
    const uint32_t nb = cols >> 8; raw.resize(size_t(rows) * nb * 144u); deq.resize(size_t(rows) * cols);
    std::uniform_int_distribution<int> byteDist(0, 255);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t* blk = &raw[(size_t(r) * nb + b) * 144u];
            for (int k = 0; k < 144; ++k) blk[k] = uint8_t(byteDist(rng));
            uint16_t hd = 0x2000u, hdm = 0x1C00u; std::memcpy(blk, &hd, 2); std::memcpy(blk + 2, &hdm, 2);
            float d = pxvc::kq_fp16_to_fp32(hd), dm = pxvc::kq_fp16_to_fp32(hdm);
            const uint8_t* q = blk + 16; int is = 0;
            for (int j = 0; j < 256; j += 64, q += 32, is += 2) {
                uint8_t sc1 = (is < 4) ? (blk[4+is] & 63) : ((blk[8+is] & 0xF) | ((blk[is] >> 6) << 4));
                uint8_t m1  = (is < 4) ? (blk[8+is] & 63) : ((blk[8+is] >> 4)  | ((blk[4+is] >> 6) << 4));
                uint8_t sc2 = (is+1 < 4) ? (blk[5+is] & 63) : ((blk[9+is] & 0xF) | ((blk[1+is] >> 6) << 4));
                uint8_t m2  = (is+1 < 4) ? (blk[9+is] & 63) : ((blk[9+is] >> 4)  | ((blk[5+is] >> 6) << 4));
                for (int l = 0; l < 32; ++l) deq[size_t(r) * cols + b * 256 + j + l]      = d * sc1 * (q[l] & 0xF) - dm * m1;
                for (int l = 0; l < 32; ++l) deq[size_t(r) * cols + b * 256 + j + 32 + l] = d * sc2 * (q[l] >> 4)  - dm * m2;
            }
        }
    }
}

int main() {
    struct SpursGuard { ggml_backend_spurs_t c; ~SpursGuard() { if (c) ggml_backend_spurs_free(c); } } guard{ ggml_backend_spurs_init("spu\\llama_matmul_q4.elf") };
    auto ctx = guard.c; if (!ctx) { std::printf("NOT RUN: no PxVC1100 device\n"); return 77; }
    std::mt19937 rng(2026u); std::uniform_real_distribution<float> dist(-0.25f, 0.25f);



    const uint32_t shapes[][2] = { {576u, 1536u}, {960u, 2560u}, {896u, 4864u}, {2048u, 2048u} };
    for (const auto& sh : shapes) {
        const uint32_t cols = sh[0], inter = sh[1];
        const size_t sCols = pxvc::find_spurs_quant(2u, cols)->row_stride(cols);
        const size_t sInter = pxvc::find_spurs_quant(2u, inter)->row_stride(inter);
        uint32_t bWo = ggml_backend_spurs_alloc_buffer(ctx, size_t(cols) * sCols, "wo");
        uint32_t bG  = ggml_backend_spurs_alloc_buffer(ctx, size_t(inter) * sCols, "gate");
        uint32_t bU  = ggml_backend_spurs_alloc_buffer(ctx, size_t(inter) * sCols, "up");
        uint32_t bD  = ggml_backend_spurs_alloc_buffer(ctx, size_t(cols) * sInter, "down_q4");
        if (!bWo || !bG || !bU || !bD) return 1;

        std::vector<float> wo(size_t(cols)*cols), wg(size_t(inter)*cols), wu(size_t(inter)*cols), wd(size_t(cols)*inter);
        std::vector<float> xa(cols), xr(cols), nw(cols);
        if (ggml_backend_spurs_layer_fused(ctx, bWo, 0, bG, 0, bU, 0, bD, 0, nw.data(), xa.data(), xr.data(), xa.data(), 2080u, inter)) return 1;
        if (ggml_backend_spurs_layer_fused(ctx, bWo, 0, bG, 0, bU, 0, bD, 0, nw.data(), xa.data(), xr.data(), xa.data(), cols - 1u, inter)) return 1;
        for (float& v : wo) v = dist(rng); for (float& v : wg) v = dist(rng); for (float& v : wu) v = dist(rng); for (float& v : wd) v = dist(rng);
        for (uint32_t i = 0; i < cols; ++i) { xa[i] = dist(rng) * 3.0f; xr[i] = dist(rng) * 3.0f; nw[i] = 0.8f + 0.4f * std::fabs(dist(rng)); }
        if (!ggml_backend_spurs_set_tensor_q4(ctx, bWo, 0, wo.data(), cols, cols) ||
            !ggml_backend_spurs_set_tensor_q4(ctx, bG,  0, wg.data(), inter, cols) ||
            !ggml_backend_spurs_set_tensor_q4(ctx, bU,  0, wu.data(), inter, cols) ||
            !ggml_backend_spurs_set_tensor_q4(ctx, bD,  0, wd.data(), cols, inter)) return 1;

        auto deq_q4_0 = [](std::vector<float>& w) {
            for (size_t b = 0; b < w.size() / 32u; ++b) {
                uint8_t sc[4]{}, qb[16]{}; pxvc::pack_q4_0_from_f32(&w[b * 32u], sc, qb);
                uint32_t bits = (uint32_t(sc[0]) << 24) | (uint32_t(sc[1]) << 16) | (uint32_t(sc[2]) << 8) | uint32_t(sc[3]);
                float d; std::memcpy(&d, &bits, 4);
                for (int k = 0; k < 16; ++k) {
                    int s0 = int(qb[k] & 0x0Fu); if (s0 >= 8) s0 -= 16;
                    int s1 = int((qb[k] >> 4) & 0x0Fu); if (s1 >= 8) s1 -= 16;
                    w[b * 32u + 2 * k] = float(s0) * d; w[b * 32u + 2 * k + 1] = float(s1) * d;
                }
            }
        };
        deq_q4_0(wo); deq_q4_0(wg); deq_q4_0(wu); deq_q4_0(wd);
        // Independent scalar CPU reference on dequantized Q4_0 weights
        std::vector<float> yWoCpu(cols), res1Cpu(cols), xNormCpu(cols), gCpu(inter), uCpu(inter), hCpu(inter), dCpu(cols), yLayerCpu(cols);
        cpu_matvec(wo, xa, yWoCpu, cols, cols);
        double ss = 0.0; for (uint32_t i = 0; i < cols; ++i) { res1Cpu[i] = xr[i] + yWoCpu[i]; ss += double(res1Cpu[i]) * res1Cpu[i]; }
        float invRms = 1.0f / std::sqrt(float(ss / double(cols)) + 1e-5f);
        for (uint32_t i = 0; i < cols; ++i) xNormCpu[i] = nw[i] * (invRms * res1Cpu[i]);
        cpu_matvec(wg, xNormCpu, gCpu, inter, cols); cpu_matvec(wu, xNormCpu, uCpu, inter, cols);
        std::vector<float> hExact(inter), dExact(cols), yExact(cols); for (uint32_t i = 0; i < inter; ++i) { hCpu[i] = cpu_silu_spu(gCpu[i]) * uCpu[i]; hExact[i] = cpu_silu_exact(gCpu[i]) * uCpu[i]; }
        cpu_matvec(wd, hCpu, dCpu, cols, inter); cpu_matvec(wd, hExact, dExact, cols, inter);
        for (uint32_t i = 0; i < cols; ++i) { yLayerCpu[i] = res1Cpu[i] + dCpu[i]; yExact[i] = res1Cpu[i] + dExact[i]; }

        // 1. Fused FFN (op 5) vs explicit fallback vs scalar CPU reference
        std::vector<float> yFfnFused(cols, -999.0f), yFfnFb(cols, -999.0f), hFb(inter, -999.0f);
        if (!ggml_backend_spurs_ffn_fused(ctx, bG, 0, bU, 0, bD, 0, nw.data(), 1e-5f, res1Cpu.data(), yFfnFused.data(), cols, inter)) return 1;
        if (!ggml_backend_spurs_swiglu_q4(ctx, bG, 0, bU, 0, xNormCpu.data(), hFb.data(), cols, inter) ||
            !ggml_backend_spurs_mul_mat(ctx, bD, 0, hFb.data(), yFfnFb.data(), inter, cols, 1u)) return 1;
        double errFfn = rel_l2(yFfnFused, dCpu), errFb = rel_l2(yFfnFb, dCpu);

        if (inter > 2048u) { std::printf("[f5_parity] (%u x %u) ffn_rel_l2=%.3e fb_rel_l2=%.3e (F5_RAWFFN 4864)\n", cols, inter, errFfn, errFb); ggml_backend_spurs_free_buffer(ctx, bWo); ggml_backend_spurs_free_buffer(ctx, bG); ggml_backend_spurs_free_buffer(ctx, bU); ggml_backend_spurs_free_buffer(ctx, bD); if (errFfn > 5e-5 || errFb > 5e-5) return 1; continue; }
        // 2. Full Layer (F5_LAYER = 1u) uniform Q4_0 vs scalar CPU reference
        std::vector<float> yLayerQ4(cols, -999.0f);
        if (!ggml_backend_spurs_layer_fused(ctx, bWo, 0, bG, 0, bU, 0, bD, 0, nw.data(), xa.data(), xr.data(), yLayerQ4.data(), cols, inter)) return 1;
        double errLayerQ4 = rel_l2(yLayerQ4, yLayerCpu);

        // 3. Mixed-format Full Layer (Q4_0 wo/gate/up + Q4_K down) vs scalar CPU reference
        std::vector<uint8_t> rawK4; std::vector<float> wdK4; make_q4k_matrix(rng, cols, inter, rawK4, wdK4);
        const size_t sK4 = pxvc::find_spurs_quant(12u, inter)->row_stride(inter);
        uint32_t bDK4 = ggml_backend_spurs_alloc_buffer(ctx, size_t(cols) * sK4, "down_q4k");
        if (!bDK4 || !ggml_backend_spurs_set_tensor_kquant(ctx, bDK4, 0, 12u, rawK4.data(), cols, inter)) return 1;
        std::vector<float> dK4Cpu(cols), yMixCpu(cols), yMixSpu(cols, -999.0f);
        cpu_matvec(wdK4, hCpu, dK4Cpu, cols, inter);
        for (uint32_t i = 0; i < cols; ++i) yMixCpu[i] = res1Cpu[i] + dK4Cpu[i];
        if (!ggml_backend_spurs_layer_fused(ctx, bWo, 0, bG, 0, bU, 0, bDK4, 0, nw.data(), xa.data(), xr.data(), yMixSpu.data(), cols, inter)) return 1;
        double errMix = rel_l2(yMixSpu, yMixCpu);

        std::printf("[f5_parity] (%u x %u) ffn_rel_l2=%.3e fb_rel_l2=%.3e layer_q4_rel_l2=%.3e layer_mix_q4k_rel_l2=%.3e exact_silu_rel_l2=%.3e\n", cols, inter, errFfn, errFb, errLayerQ4, errMix, rel_l2(yLayerQ4, yExact));
        ggml_backend_spurs_free_buffer(ctx, bWo); ggml_backend_spurs_free_buffer(ctx, bG);
        ggml_backend_spurs_free_buffer(ctx, bU); ggml_backend_spurs_free_buffer(ctx, bD); ggml_backend_spurs_free_buffer(ctx, bDK4);
        if (errFfn > 5e-5 || errFb > 5e-5 || errLayerQ4 > 5e-5 || errMix > 5e-4 || rel_l2(yLayerQ4, yExact) > 2e-3) return 1;
    }

    // 4. Bit-exact 3-way Q/K/V batch (cmd=11) vs 3 separate mul_mat dispatches (n_tokens == 1)
    {
        const uint32_t cQ = 896u, rQ = 896u, rK = 128u, rV = 128u;
        const size_t st = pxvc::find_spurs_quant(2u, cQ)->row_stride(cQ);
        std::vector<float> xQ(cQ), wQ(size_t(rQ)*cQ), wK(size_t(rK)*cQ), wV(size_t(rV)*cQ);
        for (uint32_t j = 0; j < cQ; ++j) xQ[j] = ((j % 17u) - 8.0f) * 0.05f;
        for (size_t j = 0; j < wQ.size(); ++j) wQ[j] = ((j % 13u) - 6.0f) * 0.04f;
        for (size_t j = 0; j < wK.size(); ++j) wK[j] = ((j % 11u) - 5.0f) * 0.04f;
        for (size_t j = 0; j < wV.size(); ++j) wV[j] = ((j % 19u) - 9.0f) * 0.04f;
        uint32_t bQ = ggml_backend_spurs_alloc_buffer(ctx, size_t(rQ)*st, "q_cmd11");
        uint32_t bK = ggml_backend_spurs_alloc_buffer(ctx, size_t(rK)*st, "k_cmd11");
        uint32_t bV = ggml_backend_spurs_alloc_buffer(ctx, size_t(rV)*st, "v_cmd11");
        if (!bQ || !bK || !bV) return 1;
        if (!ggml_backend_spurs_set_tensor_q4(ctx, bQ, 0, wQ.data(), rQ, cQ) ||
            !ggml_backend_spurs_set_tensor_q4(ctx, bK, 0, wK.data(), rK, cQ) ||
            !ggml_backend_spurs_set_tensor_q4(ctx, bV, 0, wV.data(), rV, cQ)) return 1;
        std::vector<float> yQ1(rQ), yK1(rK), yV1(rV), yQb(rQ, -999.0f), yKb(rK, -999.0f), yVb(rV, -999.0f);
        if (!ggml_backend_spurs_mul_mat(ctx, bQ, 0, xQ.data(), yQ1.data(), cQ, rQ, 1u) ||
            !ggml_backend_spurs_mul_mat(ctx, bK, 0, xQ.data(), yK1.data(), cQ, rK, 1u) ||
            !ggml_backend_spurs_mul_mat(ctx, bV, 0, xQ.data(), yV1.data(), cQ, rV, 1u)) return 1;
        spurs_batch_op ops3[3] = {
            { bQ, 0, yQb.data(), rQ },
            { bK, 0, yKb.data(), rK },
            { bV, 0, yVb.data(), rV },
        };
        if (!ggml_backend_spurs_mul_mat_batch(ctx, xQ.data(), cQ, 1u, ops3, 3u)) return 1;
        double dQ = rel_l2(yQb, yQ1), dK = rel_l2(yKb, yK1), dV = rel_l2(yVb, yV1);
        std::printf("[f5_parity] cmd=11 3-way Q/K/V (896x896 + 896x128 + 896x128) rel_l2=(%.3e, %.3e, %.3e)\n", dQ, dK, dV);
        ggml_backend_spurs_free_buffer(ctx, bQ); ggml_backend_spurs_free_buffer(ctx, bK); ggml_backend_spurs_free_buffer(ctx, bV);
        if (dQ > 0.0 || dK > 0.0 || dV > 0.0) return 1;
    }

    std::printf("[PASS] Gate 3 test_f5_parity\n");
    return 0;
}
