#include "ggml_spursengine.h"
extern "C" bool ggml_backend_spurs_set_tensor_iq4nl_blocks(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, const void* src_iq4_nl, uint32_t rows, uint32_t cols);
#include "pxvc_quant_layout.hpp"
#include "pxvc_kquants.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
static void legacy_q4_repack_row(const uint8_t* srcRow, uint8_t* dstRow, uint32_t cols) {
    uint32_t nb = cols >> 5, sb = (nb * 4u + 15u) & ~15u, stride = (sb + (cols >> 1) + 127u) & ~127u;
    std::memset(dstRow, 0, stride); uint8_t* qDst = dstRow + sb;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = srcRow + b * 18u; float sc = pxvc::kq_fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
        uint32_t u = 0; std::memcpy(&u, &sc, 4);
        dstRow[b*4]=uint8_t(u>>24); dstRow[b*4+1]=uint8_t(u>>16); dstRow[b*4+2]=uint8_t(u>>8); dstRow[b*4+3]=uint8_t(u);
        int w32[32]; for (int j = 0; j < 16; ++j) { w32[j] = (int(blk[2+j] & 0xF) - 8) & 0xF; w32[16+j] = (int((blk[2+j] >> 4) & 0xF) - 8) & 0xF; }
        for (int k = 0; k < 16; ++k) qDst[b * 16 + k] = uint8_t(w32[2*k] | (w32[2*k+1] << 4));
    }
}
static void ref_dequant_row(uint32_t ggmlType, const uint8_t* raw, float* out, uint32_t cols) {
    if (ggmlType == 8u) { for (uint32_t b = 0; b < (cols >> 5); ++b) { float d = pxvc::kq_fp16_to_fp32(uint16_t(raw[b*34]) | (uint16_t(raw[b*34+1]) << 8)); for (int k = 0; k < 32; ++k) out[b*32+k] = d * float(int8_t(raw[b*34+2+k])); } return; }
    if (ggmlType == 2u) { for (uint32_t b = 0; b < (cols >> 5); ++b) { float d = pxvc::kq_fp16_to_fp32(uint16_t(raw[b*18]) | (uint16_t(raw[b*18+1]) << 8)); for (int k = 0; k < 16; ++k) { out[b*32+k] = d * float(int(raw[b*18+2+k] & 0xF) - 8); out[b*32+16+k] = d * float(int(raw[b*18+2+k] >> 4) - 8); } } return; }
    if (ggmlType == 20u) { static const int8_t lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}; for (uint32_t b = 0; b < (cols >> 5); ++b) { float d = pxvc::kq_fp16_to_fp32(uint16_t(raw[b*18]) | (uint16_t(raw[b*18+1]) << 8)); for (int k = 0; k < 16; ++k) { out[b*32+k] = d * float(lut[raw[b*18+2+k] & 0xF]); out[b*32+16+k] = d * float(lut[raw[b*18+2+k] >> 4]); } } return; }
    if (ggmlType == 23u) { static const int8_t lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}; for (uint32_t b = 0; b < (cols >> 8); ++b) { const uint8_t* blk = raw + b * 136u; float d = pxvc::kq_fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8)); uint16_t sh = uint16_t(blk[2]) | (uint16_t(blk[3]) << 8); const uint8_t* sl = blk + 4; const uint8_t* qs = blk + 8; for (int ib = 0; ib < 8; ++ib) { int ls = ((sl[ib>>1] >> (4*(ib&1))) & 0xF) | (((sh >> (2*ib)) & 3) << 4); float dl = d * float(ls - 32); for (int k = 0; k < 16; ++k) { out[b*256+ib*32+k] = dl * float(lut[qs[ib*16+k] & 0xF]); out[b*256+ib*32+16+k] = dl * float(lut[qs[ib*16+k] >> 4]); } } } return; }
    pxvc::dequant_kquant_row(ggmlType, raw, out, cols);
}
int main() {
    if (pxvc::find_spurs_quant(12u, 576u) != nullptr || pxvc::find_spurs_quant(2u, 576u) == nullptr) { std::printf("FAIL: edge alignment check\n"); return 1; }
    const uint32_t rows = 512, cols = 1024;
    auto ctx = ggml_backend_spurs_init("spu\\\\llama_matmul_q4.elf"); if (!ctx) return 1;
    std::vector<float> x(cols), y_spu(rows), y_ref(rows), wrow(cols); for (uint32_t c = 0; c < cols; ++c) x[c] = std::sin(0.017f * float(c));
    for (const auto& fmt : pxvc::kSpursQuantFormats) {
        uint32_t stride = fmt.row_stride(cols); if ((stride & 127u) != 0u) { std::printf("FAIL: %s stride=%u not 128B aligned\n", fmt.name, stride); return 1; }
        size_t rawRow = fmt.raw_row_bytes(cols); std::vector<uint8_t> raw(size_t(rows) * rawRow);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t((i * 73u + 19u) & 0xFFu);
        for (size_t r = 0; r < rows; ++r) { for (size_t b = 0; b < (cols / fmt.blockElems); ++b) { uint8_t* blk = &raw[r * rawRow + b * fmt.blockBytes]; uint16_t d = 0x2400u, dm = 0x2000u; if (fmt.ggmlType == 14u) { std::memcpy(blk + 208, &d, 2); } else { std::memcpy(blk, &d, 2); if (fmt.ggmlType == 12u || fmt.ggmlType == 13u) std::memcpy(blk + 2, &dm, 2); } } }
        if (fmt.ggmlType == 2u) { std::vector<uint8_t> a(stride), b(stride); pxvc::repack_quant_row(fmt, raw.data(), a.data(), cols, pxvc::kq_fp16_to_fp32); legacy_q4_repack_row(raw.data(), b.data(), cols); if (std::memcmp(a.data(), b.data(), stride) != 0) { std::printf("FAIL: Q4_0 repack not bit-identical\n"); return 1; } }
        uint32_t bid = ggml_backend_spurs_alloc_buffer(ctx, size_t(rows) * stride, fmt.name);
        if (fmt.ggmlType == 2u) ggml_backend_spurs_set_tensor_q4_blocks(ctx, bid, 0, raw.data(), rows, cols); else if (fmt.ggmlType == 20u) ggml_backend_spurs_set_tensor_iq4nl_blocks(ctx, bid, 0, raw.data(), rows, cols); else ggml_backend_spurs_set_tensor_kquant(ctx, bid, 0, fmt.ggmlType, raw.data(), rows, cols);
        for (uint32_t r = 0; r < rows; ++r) { ref_dequant_row(fmt.ggmlType, &raw[r * rawRow], wrow.data(), cols); double acc = 0; for (uint32_t c = 0; c < cols; ++c) acc += double(wrow[c]) * double(x[c]); y_ref[r] = float(acc); }
        ggml_backend_spurs_mul_mat(ctx, bid, 0, x.data(), y_spu.data(), cols, rows, 1);
        float maxErr = 0.0f; for (uint32_t r = 0; r < rows; ++r) maxErr = std::max(maxErr, std::fabs(y_spu[r] - y_ref[r]));
        std::printf("[golden] %-6s stride=%4u (128B-aligned) max_abs_err=%.6f %s\n", fmt.name, stride, maxErr, (maxErr < 1e-2f) ? "PASS" : "FAIL");
        ggml_backend_spurs_free_buffer(ctx, bid); if (maxErr >= 1e-2f) return 1;
    }
    // Negative tail/alignment/bounds checks across all native formats
    for (const auto& fmt : pxvc::kSpursQuantFormats) {
        if (pxvc::find_spurs_quant(fmt.ggmlType, fmt.blockElems - 1u) != nullptr || pxvc::find_spurs_quant(fmt.ggmlType, fmt.blockElems + 32u) != nullptr && fmt.blockElems == 256u) { std::printf("FAIL: unaligned cols accepted for %s\n", fmt.name); return 1; }
    }
    {
        uint32_t bid = ggml_backend_spurs_alloc_buffer(ctx, 4096u, "neg_guard");
        std::vector<uint8_t> dummy(4096u, 0); std::vector<float> xv(576u, 0.0f), yv(16u, 0.0f);
        if (ggml_backend_spurs_set_tensor_kquant(ctx, bid, 0, 12u, dummy.data(), 4u, 576u)) { std::printf("FAIL: Q4_K accepted cols=576\n"); return 1; }
        if (ggml_backend_spurs_mul_mat(ctx, bid, 0, xv.data(), yv.data(), 575u, 4u, 1u) || ggml_backend_spurs_mul_mat(ctx, bid, 0, xv.data(), yv.data(), 256u, 5u, 1u) || ggml_backend_spurs_mul_mat(ctx, bid, 4096u, xv.data(), yv.data(), 256u, 4u, 1u)) { std::printf("FAIL: mul_mat accepted unaligned/OOB geometry\n"); return 1; }
        ggml_backend_spurs_free_buffer(ctx, bid);
        std::printf("[golden] negative tail/alignment/bounds guards PASS\n");
    }
    {
        // Multi-token K-quant prefill regression: batched token 3 must match single-token result (cmd 6 vs step=1 addressing)
        const auto* q4k = pxvc::find_spurs_quant(12u, cols);
        uint32_t stride = q4k->row_stride(cols);
        size_t rawRow = q4k->raw_row_bytes(cols);
        std::vector<uint8_t> raw(size_t(rows) * rawRow);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t((i * 41u + 7u) & 0xFFu);
        uint32_t bid = ggml_backend_spurs_alloc_buffer(ctx, size_t(rows) * stride, "q4k_prefill_reg");
        ggml_backend_spurs_set_tensor_kquant(ctx, bid, 0, 12u, raw.data(), rows, cols);
        std::vector<float> x4(4u * cols), y4(4u * rows), y1(rows);
        for (size_t i = 0; i < x4.size(); ++i) x4[i] = std::cos(0.011f * float(i));
        if (!ggml_backend_spurs_mul_mat(ctx, bid, 0, x4.data(), y4.data(), cols, rows, 4u) ||
            !ggml_backend_spurs_mul_mat(ctx, bid, 0, x4.data() + 3u * cols, y1.data(), cols, rows, 1u)) {
            std::printf("FAIL: Q4_K multi-token prefill call failed\n"); return 1;
        }
        float tok3Err = 0.0f;
        for (uint32_t r = 0; r < rows; ++r) tok3Err = std::max(tok3Err, std::fabs(y4[3u * rows + r] - y1[r]));
        ggml_backend_spurs_free_buffer(ctx, bid);
        std::printf("[golden] Q4_K 4-token prefill token[3] parity max_err=%.6e %s\n", tok3Err, (tok3Err < 1e-5f) ? "PASS" : "FAIL");
        if (tok3Err >= 1e-5f) return 1;
    }
    ggml_backend_spurs_free(ctx); return 0;
}
