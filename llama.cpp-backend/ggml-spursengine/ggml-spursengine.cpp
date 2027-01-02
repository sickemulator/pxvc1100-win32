#include <algorithm>
#include "ggml-spursengine.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml_spursengine.h"
extern "C" bool ggml_backend_spurs_set_tensor_iq4nl_blocks(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, const void* src_iq4_nl, uint32_t rows, uint32_t cols);
bool ggml_backend_spurs_fused5_enabled(ggml_backend_spurs_t ctx);
bool ggml_backend_spurs_ffn_fused(ggml_backend_spurs_t ctx, uint32_t gate_buf_id, size_t gate_offset, uint32_t up_buf_id, size_t up_offset, uint32_t down_buf_id, size_t down_offset, const float* norm_w, float eps, const float* x, float* y, uint32_t cols, uint32_t inter);
bool ggml_backend_spurs_layer_fused(ggml_backend_spurs_t ctx, uint32_t wo_buf_id, size_t wo_offset, uint32_t gate_buf_id, size_t gate_offset, uint32_t up_buf_id, size_t up_offset, uint32_t down_buf_id, size_t down_offset, const float* norm_w, const float* x_attn, const float* x_res, float* y_out, uint32_t cols, uint32_t inter);
static inline bool spurs_nodes_unshared(const ggml_cgraph* cg, int lo, int hi, int after) { for (int k = after; k < cg->n_nodes; ++k) { const ggml_tensor* t = cg->nodes[k]; for (int j = lo; j <= hi; ++j) { const ggml_tensor* p = cg->nodes[j]; if (t->view_src == p) return false; for (int s = 0; s < GGML_MAX_SRC; ++s) if (t->src[s] == p) return false; } } return true; }
#include "pxvc_quant_layout.hpp"
#include "pxvc_qkv_batch.hpp"
#include <vector>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_set>
#include <cstring>
#include <malloc.h>
#include <string>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace {

static std::string resolve_spurs_elf_path() {
    HMODULE hm = nullptr;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCSTR>(&resolve_spurs_elf_path), &hm)) {
        char path[MAX_PATH]{};
        DWORD len = GetModuleFileNameA(hm, path, MAX_PATH);
        if (len > 0 && len < MAX_PATH) {
            std::string dir(path, len);
            size_t pos = dir.find_last_of("\\/");
            if (pos != std::string::npos) {
                std::string localElf = dir.substr(0, pos + 1) + "llama_matmul_q4.elf";
                if (GetFileAttributesA(localElf.c_str()) != INVALID_FILE_ATTRIBUTES) {
                    return localElf;
                }
                std::string subElf = dir.substr(0, pos + 1) + "spu\\llama_matmul_q4.elf";
                if (GetFileAttributesA(subElf.c_str()) != INVALID_FILE_ATTRIBUTES) {
                    return subElf;
                }
            }
        }
    }
    return "spu\\llama_matmul_q4.elf";
}

static inline float spurs_fp16_to_fp32(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x03FFu, f;
    if (e == 0u) { if (m == 0u) f = s; else { e = 1u; while ((m & 0x0400u) == 0u) { m <<= 1; --e; } m &= 0x03FFu; f = s | ((e + 112u) << 23) | (m << 13); } }
    else if (e == 31u) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out; std::memcpy(&out, &f, 4); return out;
}
static void spurs_diag_write(const char* fmt, ...) {
    const char* path = std::getenv("PXVC_SPURS_DIAG_LOG");
    if (!path || !path[0]) return;
    char buf[1024];
    va_list ap; va_start(ap, fmt);
    int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    DWORD len = DWORD(std::min<int>(n, int(sizeof(buf) - 1)));
    HANDLE h = CreateFileA(path, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD wr = 0;
        WriteFile(h, buf, len, &wr, nullptr);
        CloseHandle(h);
    }
}
static void spurs_diag_once(uint32_t stage, int op, int type, uint32_t cols, uint32_t rows, const char* msg) {
    static std::mutex mtx; static std::unordered_set<uint64_t> seen;
    std::lock_guard<std::mutex> lk(mtx);
    uint64_t key = (uint64_t(stage & 0xFu) << 60) | (uint64_t(uint32_t(op) & 0xFFu) << 52) |
                   (uint64_t(uint32_t(type) & 0xFFu) << 44) | (uint64_t(cols & 0xFFFFFu) << 22) | uint64_t(rows & 0x3FFFFFu);
    if (!seen.insert(key).second) return;
    spurs_diag_write("[diag] %s op=%s type=%d (%ux%u)\n", msg, ggml_op_name(ggml_op(op)), type, cols, rows);
}
extern ggml_backend_buffer_type g_spursBuft;
static inline size_t spurs_tensor_offset(const ggml_tensor* t) {
    if (!t || !t->buffer || t->buffer->buft != &g_spursBuft) return 0u;
    uintptr_t p = reinterpret_cast<uintptr_t>(t->data);
    if (p >= uintptr_t(0x10000000u)) return size_t(p - uintptr_t(0x10000000u));
    return t->extra ? size_t(t->extra) : 0u;
}
struct SpursDeviceContext { ggml_backend_spurs_t ctx = nullptr; };
struct SpursBufferContext {
    ggml_backend_spurs_t ctx      = nullptr;
    uint32_t             bufferId = 0;
    size_t               size     = 0;
    void*                hostPtr  = nullptr;
};

static SpursDeviceContext g_devCtx{};
extern ggml_backend_reg         g_spursReg;
extern ggml_backend_device      g_spursDev;
extern ggml_backend_buffer_type g_spursBuft;

static ggml_backend_spurs_t ensure_spurs_ctx() {
    if (!g_devCtx.ctx) g_devCtx.ctx = ggml_backend_spurs_init(resolve_spurs_elf_path().c_str());
    return g_devCtx.ctx;
}

static inline uint32_t spurs_max_ffn_cols() { const char* v = std::getenv("PXVC_SPURS_NO_FFN_4864"); return (v && v[0] == '1') ? 2048u : 4864u; }
static bool spurs_is_supported_weight(ggml_type t, uint32_t cols, uint32_t rows) {
    if (cols < 32u || cols > spurs_max_ffn_cols() || (cols & 31u) != 0u) return false;
    if (rows < 4u  || rows > 16384u || (rows & 3u) != 0u) return false;
    if (t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_F32) return true;
    if (t == GGML_TYPE_Q5_0) {
        const char* rq = std::getenv("PXVC_SPURS_REQUANT");
        return !(rq && rq[0] == '0');
    }
    if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_IQ4_XS) return (cols & 255u) == 0u;
    return false;
}
static size_t spurs_q4_stride(uint32_t cols) {
    size_t sb = ((size_t(cols) >> 5) * 4u + 15u) & ~size_t(15u);
    return (sb + (size_t(cols) >> 1) + 127u) & ~size_t(127u);
}

static void spurs_buf_free(ggml_backend_buffer_t buffer) {
    auto* bc = static_cast<SpursBufferContext*>(buffer->context);
    if (!bc) return;
    if (bc->bufferId && bc->ctx) ggml_backend_spurs_free_buffer(bc->ctx, bc->bufferId);
    if (bc->hostPtr) _aligned_free(bc->hostPtr);
    delete bc;
}

static void* spurs_buf_get_base(ggml_backend_buffer_t buffer) {
    auto* bc = static_cast<SpursBufferContext*>(buffer->context);
    return (bc && bc->hostPtr) ? bc->hostPtr : reinterpret_cast<void*>(uintptr_t(0x10000000u));
}

static void spurs_buf_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor, const void* data, size_t offset, size_t size) {
    auto* bc = static_cast<SpursBufferContext*>(buffer->context);
    if (!bc || !tensor || !data || size == 0) return;
    if (bc->hostPtr) { std::memcpy(static_cast<uint8_t*>(tensor->data) + offset, data, size); return; }
    uint32_t cols = uint32_t(tensor->ne[0]), totalRows = uint32_t(ggml_nrows(tensor));
    size_t rowBytes = ggml_row_size(tensor->type, cols);
    if (rowBytes == 0 || (offset % rowBytes) != 0 || (size % rowBytes) != 0) {
        spurs_diag_write("[diag] WARN unaligned set_tensor name=%s type=%d offset=%zu size=%zu rowBytes=%zu\n", tensor->name, int(tensor->type), offset, size, rowBytes);
        return;
    }
    uint32_t startRow = uint32_t(offset / rowBytes), rows = uint32_t(size / rowBytes);
    if (startRow + rows > totalRows) return;
    uint32_t dstStride = (tensor->type == GGML_TYPE_Q8_0) ? ((((cols >> 5) * 34u) + 127u) & ~127u) :
                         (tensor->type == GGML_TYPE_Q4_K) ? ((((cols >> 8) * 144u) + 127u) & ~127u) :
                         (tensor->type == GGML_TYPE_Q5_K) ? ((((cols >> 8) * 176u) + 127u) & ~127u) :
                         (tensor->type == GGML_TYPE_Q6_K) ? ((((cols >> 8) * 210u) + 127u) & ~127u) :
                         (tensor->type == GGML_TYPE_IQ4_XS) ? ((((cols >> 8) * 136u) + 127u) & ~127u) :
                         uint32_t(spurs_q4_stride(cols));
    if (bc->bufferId == 0u) { spurs_diag_write("[diag] WARN set_tensor bid=0 name=%s type=%d\n", tensor->name, int(tensor->type)); return; }
    size_t baseOff = spurs_tensor_offset(tensor);
    size_t dstOff  = baseOff + size_t(startRow) * size_t(dstStride);
    bool ok = false;
    if (tensor->type == GGML_TYPE_Q4_0) ok = ggml_backend_spurs_set_tensor_q4_blocks(bc->ctx, bc->bufferId, dstOff, data, rows, cols);
    else if (tensor->type == GGML_TYPE_IQ4_NL) ok = ggml_backend_spurs_set_tensor_iq4nl_blocks(bc->ctx, bc->bufferId, dstOff, data, rows, cols);
    else if (tensor->type == GGML_TYPE_Q8_0 || tensor->type == GGML_TYPE_Q4_K || tensor->type == GGML_TYPE_Q5_K || tensor->type == GGML_TYPE_Q6_K || tensor->type == GGML_TYPE_IQ4_XS) {
        ok = ggml_backend_spurs_set_tensor_kquant(bc->ctx, bc->bufferId, dstOff, uint32_t(tensor->type), data, rows, cols);
        if (ok && startRow != 0u) ggml_backend_spurs_set_tensor_kquant(bc->ctx, bc->bufferId, baseOff, uint32_t(tensor->type), data, 0u, cols);
    }
    else if (tensor->type == GGML_TYPE_Q5_0) {
        std::vector<float> tmp(size_t(rows) * size_t(cols));
        const auto* raw = static_cast<const uint8_t*>(data);
        const size_t nb = size_t(rows) * (size_t(cols) >> 5);
        for (size_t b = 0; b < nb; ++b) {
            if (tensor->type == GGML_TYPE_Q8_0) {
                const uint8_t* blk = raw + b * 34u;
                float d = spurs_fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
                for (int k = 0; k < 32; ++k) tmp[b * 32 + k] = d * float(int8_t(blk[2 + k]));
            } else {
                const uint8_t* blk = raw + b * 22u;
                float d = spurs_fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
                uint32_t qh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8) | (uint32_t(blk[4]) << 16) | (uint32_t(blk[5]) << 24);
                for (int j = 0; j < 16; ++j) {
                    uint8_t xh0 = ((qh >> (j + 0)) << 4) & 0x10, xh1 = ((qh >> (j + 12))) & 0x10;
                    tmp[b * 32 + j]      = float(int32_t((blk[6 + j] & 0x0F) | xh0) - 16) * d;
                    tmp[b * 32 + 16 + j] = float(int32_t((blk[6 + j] >>   4) | xh1) - 16) * d;
                }
            }
        }
        ok = ggml_backend_spurs_set_tensor_q4(bc->ctx, bc->bufferId, dstOff, tmp.data(), rows, cols);
        if (ok && startRow == 0u && std::strstr(tensor->name, "blk.0.attn_output.weight")) {
            uint8_t sb[4]{}, qb[16]{}; pxvc::pack_q4_0_from_f32(tmp.data(), sb, qb);
            spurs_diag_write("[diag] Q5_0->Q4_0 scale_bytes=%02X %02X %02X %02X q_bytes=%02X %02X %02X %02X\n", sb[0], sb[1], sb[2], sb[3], qb[0], qb[1], qb[2], qb[3]);
        }
    }
    else if (tensor->type == GGML_TYPE_F32) ok = ggml_backend_spurs_set_tensor_q4(bc->ctx, bc->bufferId, dstOff, static_cast<const float*>(data), rows, cols);
    if (!ok) spurs_diag_write("[diag] WARN set_tensor failed name=%s type=%d rows=%u cols=%u\n", tensor->name, int(tensor->type), rows, cols);
}

static void spurs_buf_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* tensor, void* data, size_t offset, size_t size) {
    auto* bc = static_cast<SpursBufferContext*>(buffer->context);
    if (bc && bc->hostPtr && tensor && data) { std::memcpy(data, static_cast<const uint8_t*>(tensor->data) + offset, size); return; } if (bc && !bc->hostPtr && tensor) { spurs_diag_once(1u, int(tensor->op), int(tensor->type), uint32_t(tensor->ne[0]), uint32_t(tensor->ne[1]), "GET_TENSOR_DEV"); }
}

static void spurs_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto* bc = static_cast<SpursBufferContext*>(buffer->context);
    if (bc && bc->hostPtr) std::memset(bc->hostPtr, value, bc->size);
}

static ggml_backend_buffer_i g_spursBufIface = {
    spurs_buf_free, spurs_buf_get_base, nullptr, nullptr,
    spurs_buf_set_tensor, spurs_buf_get_tensor, nullptr, nullptr,
    nullptr, spurs_buf_clear, nullptr, nullptr, nullptr, nullptr,
};

static const char* spurs_buft_get_name(ggml_backend_buffer_type_t) { return "SpursEngine_XDR"; }
static size_t      spurs_buft_get_alignment(ggml_backend_buffer_type_t) { return 128; }
static size_t      spurs_buft_get_max_size(ggml_backend_buffer_type_t)  { return SPURS_XDR_WEIGHT_BUDGET; }

static bool spurs_buft_is_host(ggml_backend_buffer_type_t) { return false; }

static size_t spurs_buft_get_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor* tensor) {
    uint32_t cols = uint32_t(tensor->ne[0]), rows = uint32_t(ggml_nrows(tensor));
    if (tensor->op == GGML_OP_NONE && spurs_is_supported_weight(tensor->type, cols, rows)) {
        if (tensor->type == GGML_TYPE_Q8_0) return size_t(rows) * ((((size_t(cols) >> 5) * 34u) + 127u) & ~size_t(127u));
        if (tensor->type == GGML_TYPE_Q4_K) return size_t(rows) * ((((size_t(cols) >> 8) * 144u) + 127u) & ~size_t(127u)); if (tensor->type == GGML_TYPE_Q5_K) return size_t(rows) * ((((size_t(cols) >> 8) * 176u) + 127u) & ~size_t(127u)); if (tensor->type == GGML_TYPE_Q6_K) return size_t(rows) * ((((size_t(cols) >> 8) * 210u) + 127u) & ~size_t(127u)); if (tensor->type == GGML_TYPE_IQ4_XS) return size_t(rows) * ((((size_t(cols) >> 8) * 136u) + 127u) & ~size_t(127u));
        return size_t(rows) * spurs_q4_stride(cols);
    }
    if (tensor->op == GGML_OP_NONE) spurs_diag_once(2u, int(tensor->op), int(tensor->type), cols, rows, "get_alloc_size fallback_nbytes");
    return ggml_nbytes(tensor);
}

static ggml_backend_buffer_t spurs_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto* ctx = ensure_spurs_ctx();
    if (!ctx) return nullptr;
    size_t aligned = (size + 127u) & ~size_t(127u);
    void* hp = (aligned > 0) ? _aligned_malloc(aligned, 128) : nullptr;
    if (aligned > 0 && !hp) return nullptr;
    spurs_diag_write("[diag] alloc_buffer compute_scratch size=%zu aligned=%zu hostPtr=%p\n", size, aligned, hp);
    return ggml_backend_buffer_init(buft, g_spursBufIface, new SpursBufferContext{ctx, 0u, aligned, hp}, aligned);
}

static ggml_backend_buffer_t spurs_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor** tensors, int n_tensors) {
    auto* ctx = ensure_spurs_ctx();
    if (!ctx) return nullptr;
    size_t total = 0;
    for (int i = 0; i < n_tensors; ++i) {
        tensors[i]->extra = reinterpret_cast<void*>(total);
        total += (spurs_buft_get_alloc_size(buft, tensors[i]) + 127u) & ~size_t(127u);
    }
    uint32_t bid = ggml_backend_spurs_alloc_buffer(ctx, total, "llama_weights");
    {
        uint32_t cnt[32]{}; size_t bytes[32]{};
        for (int ti = 0; ti < n_tensors; ++ti) {
            int tp = int(tensors[ti]->type);
            if (tp >= 0 && tp < 32) { ++cnt[tp]; bytes[tp] += spurs_buft_get_alloc_size(buft, tensors[ti]); }
        }
        for (int tp = 0; tp < 32; ++tp) if (cnt[tp] > 0) spurs_diag_write("[diag] alloc_buffer_n type=%d count=%u bytes=%zu\n", tp, cnt[tp], bytes[tp]);
    }
    spurs_diag_write("[diag] alloc_buffer_n n=%d total=%zu -> bid=%u\n", n_tensors, total, bid);
    if (!bid) return nullptr;
    auto* bc = new SpursBufferContext{ctx, bid, total, nullptr};
    ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, g_spursBufIface, bc, total);
    for (int i = 0; i < n_tensors; ++i) {
        tensors[i]->buffer = buf;
        tensors[i]->data   = reinterpret_cast<void*>(uintptr_t(0x10000000u) + uintptr_t(tensors[i]->extra));
    }
    return buf;
}

ggml_backend_buffer_type g_spursBuft = {
    { spurs_buft_get_name, spurs_buft_alloc_buffer, spurs_buft_alloc_buffer_n,
      spurs_buft_get_alignment, spurs_buft_get_max_size, spurs_buft_get_alloc_size, nullptr, spurs_buft_is_host },
    &g_spursDev, nullptr,
};

static void spurs_exec_rms_norm_f32(const ggml_tensor* src0, const ggml_tensor* weight, ggml_tensor* dst, float eps) {
    const int64_t ne0 = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
    const float* wp = weight ? static_cast<const float*>(weight->data) : nullptr;
    for (int64_t row = 0; row < nrows; ++row) {
        int64_t i3 = row / (src0->ne[1] * src0->ne[2]);
        int64_t rem = row - i3 * (src0->ne[1] * src0->ne[2]);
        int64_t i2 = rem / src0->ne[1];
        int64_t i1 = rem - i2 * src0->ne[1];
        const float* sp = reinterpret_cast<const float*>(
            static_cast<const uint8_t*>(src0->data) + i1 * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3]);
        float* dp = reinterpret_cast<float*>(
            static_cast<uint8_t*>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        double ss = 0.0;
        for (int64_t j = 0; j < ne0; ++j) ss += double(sp[j]) * double(sp[j]);
        float scale = 1.0f / std::sqrt(float(ss / double(ne0)) + eps);
        if (wp) {
            for (int64_t j = 0; j < ne0; ++j) dp[j] = sp[j] * scale * wp[j];
        } else {
            for (int64_t j = 0; j < ne0; ++j) dp[j] = sp[j] * scale;
        }
    }
}

static inline bool spurs_qkv_batch_enabled() {
    const char* v = std::getenv("PXVC_SPURS_NO_QKV_BATCH");
    return !(v && v[0] == '1');
}
static inline bool spurs_is_qkv_bypass_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_ROPE ||
           op == GGML_OP_ADD || op == GGML_OP_MUL || op == GGML_OP_PERMUTE ||
           op == GGML_OP_TRANSPOSE || op == GGML_OP_CONT;
}static inline bool spurs_extra_ops_enabled() {
    const char* v = std::getenv("PXVC_SPURS_EXTRA_OPS");
    return v && v[0] != '\0' && v[0] != '0';
}
static inline bool spurs_buffer_is_host_accessible(const ggml_tensor* t) {
    if (!t) return false;
    const ggml_tensor* base = t;
    while (base->view_src) base = base->view_src;
    if (!base->buffer || base->buffer->buft != &g_spursBuft) return true;
    auto* bc = static_cast<const SpursBufferContext*>(base->buffer->context);
    return bc && bc->hostPtr != nullptr;
}
static inline bool spurs_tensor_is_host_accessible(const ggml_tensor* t) {
    if (!t || !t->data || !spurs_buffer_is_host_accessible(t)) return false;
    uintptr_t ptr = reinterpret_cast<uintptr_t>(t->data);
    return ptr >= uintptr_t(0x10000u) && (ptr < uintptr_t(0x10000000u) || ptr >= uintptr_t(0x20000000u));
}
static void spurs_exec_add_f32(const ggml_tensor* s0, const ggml_tensor* s1, ggml_tensor* dst) {
    const int64_t ne0 = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    const bool bcast1 = (s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1);
    const float* p0 = static_cast<const float*>(s0->data);
    const float* p1 = static_cast<const float*>(s1->data);
    float* dp = static_cast<float*>(dst->data);
    if (!bcast1) {
        const int64_t ne = ne0 * nrows;
        for (int64_t j = 0; j < ne; ++j) dp[j] = p0[j] + p1[j];
    } else {
        for (int64_t row = 0; row < nrows; ++row) {
            const float* r0 = p0 + row * ne0;
            float* dr = dp + row * ne0;
            for (int64_t j = 0; j < ne0; ++j) dr[j] = r0[j] + p1[j];
        }
    }
}
static void spurs_exec_mul_f32(const ggml_tensor* s0, const ggml_tensor* s1, ggml_tensor* dst) {
    const int64_t ne0 = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    const bool bcast1 = (s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1);
    for (int64_t row = 0; row < nrows; ++row) {
        int64_t i3 = row / (dst->ne[1] * dst->ne[2]);
        int64_t rem = row - i3 * (dst->ne[1] * dst->ne[2]);
        int64_t i2 = rem / dst->ne[1];
        int64_t i1 = rem - i2 * dst->ne[1];
        const float* p0 = reinterpret_cast<const float*>(
            static_cast<const uint8_t*>(s0->data) + i1 * s0->nb[1] + i2 * s0->nb[2] + i3 * s0->nb[3]);
        const float* p1 = bcast1 ? static_cast<const float*>(s1->data) : reinterpret_cast<const float*>(
            static_cast<const uint8_t*>(s1->data) + i1 * s1->nb[1] + i2 * s1->nb[2] + i3 * s1->nb[3]);
        float* dp = reinterpret_cast<float*>(
            static_cast<uint8_t*>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        for (int64_t j = 0; j < ne0; ++j) dp[j] = p0[j] * p1[j];
    }
}

static void spurs_exec_rope_f32(ggml_tensor* dst) {
    const ggml_tensor* src0 = dst->src[0];
    const ggml_tensor* src1 = dst->src[1];
    const ggml_tensor* src2 = dst->src[2];
    const int32_t* iparams  = static_cast<const int32_t*>(dst->op_params);
    const int n_dims        = iparams[1];
    const int mode          = iparams[2];
    float freq_base = 10000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
    std::memcpy(&freq_base,   iparams + 5, sizeof(float));
    std::memcpy(&freq_scale,  iparams + 6, sizeof(float));
    std::memcpy(&attn_factor, iparams + 8, sizeof(float));

    const int64_t ne0 = src0->ne[0], ne1 = src0->ne[1], ne2 = src0->ne[2], ne3 = src0->ne[3];
    const int32_t* pos = static_cast<const int32_t*>(src1->data);
    const float* freq_factors = src2 ? static_cast<const float*>(src2->data) : nullptr;
    const float theta_scale = std::pow(freq_base, -2.0f / float(n_dims));
    const bool is_neox = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const int64_t half = n_dims / 2;

    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            const float p = float(pos[i2]);
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                const float* sp = reinterpret_cast<const float*>(
                    static_cast<const uint8_t*>(src0->data) + i1 * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3]);
                float* dp = reinterpret_cast<float*>(
                    static_cast<uint8_t*>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
                float theta_base = p;
                for (int64_t k = 0; k < half; ++k) {
                    const float ff = freq_factors ? freq_factors[k] : 1.0f;
                    const float angle = (theta_base / ff) * freq_scale;
                    const float c = std::cos(angle) * attn_factor;
                    const float s = std::sin(angle) * attn_factor;
                    const int64_t idx0 = is_neox ? k : (2 * k);
                    const int64_t idx1 = is_neox ? (k + half) : (2 * k + 1);
                    const float x0 = sp[idx0];
                    const float x1 = sp[idx1];
                    dp[idx0] = x0 * c - x1 * s;
                    dp[idx1] = x0 * s + x1 * c;
                    theta_base *= theta_scale;
                }
                for (int64_t d = n_dims; d < ne0; ++d) dp[d] = sp[d];
            }
        }
    }
}
struct SpursBackendState {
    ggml_backend_spurs_t ctx = nullptr;
    uint64_t graphs = 0, layer5 = 0, fused5 = 0, swiglu = 0, batch = 0, qkv3 = 0, perop = 0, extra = 0;
};
static const char* spurs_backend_get_name(ggml_backend_t) { return "SpursEngine"; }
static void spurs_backend_free(ggml_backend_t backend) {
    auto* st = static_cast<SpursBackendState*>(backend->context);
    if (st) {
        spurs_diag_write("[prof final] graphs=%llu layer5=%llu fused5=%llu swiglu=%llu batch=%llu qkv3=%llu perop=%llu extra=%llu\n", (unsigned long long)st->graphs, (unsigned long long)st->layer5, (unsigned long long)st->fused5, (unsigned long long)st->swiglu, (unsigned long long)st->batch, (unsigned long long)st->qkv3, (unsigned long long)st->perop, (unsigned long long)st->extra);
        delete st;
    }
    delete backend;
}

static enum ggml_status spurs_backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) {
    auto* st = static_cast<SpursBackendState*>(backend->context);
    if (!st || !st->ctx) return GGML_STATUS_FAILED;
    auto* ctx = st->ctx;
    ++st->graphs;
    if (st->graphs <= 3) {
        spurs_diag_write("[diag] graph #%llu n_nodes=%d:", (unsigned long long)st->graphs, cgraph->n_nodes);
        for (int k = 0; k < std::min(cgraph->n_nodes, 16); ++k) spurs_diag_write(" %s", ggml_op_name(cgraph->nodes[k]->op));
        spurs_diag_write("\n");
    }
    if (const char* pe = std::getenv("PXVC_SPURS_PROF_EVERY")) {
        uint64_t mod = std::strtoull(pe, nullptr, 10);
        if (mod > 0 && (st->graphs % mod) == 0) spurs_diag_write("[prof] graphs=%llu layer5=%llu fused5=%llu swiglu=%llu batch=%llu qkv3=%llu perop=%llu extra=%llu\n", (unsigned long long)st->graphs, (unsigned long long)st->layer5, (unsigned long long)st->fused5, (unsigned long long)st->swiglu, (unsigned long long)st->batch, (unsigned long long)st->qkv3, (unsigned long long)st->perop, (unsigned long long)st->extra);
    }
    std::vector<uint8_t> completed(size_t(std::max(0, cgraph->n_nodes)), 0);
    int i = 0;
    while (i < cgraph->n_nodes) {
        if (completed[i]) { ++i; continue; }
        ggml_tensor* node = cgraph->nodes[i];
        if (node->op == GGML_OP_RMS_NORM) {
            if (!spurs_tensor_is_host_accessible(node->src[0]) || !spurs_tensor_is_host_accessible(node)) return GGML_STATUS_FAILED;
            float eps = 1e-5f;
            std::memcpy(&eps, node->op_params, sizeof(float));
            if ((i + 1) < cgraph->n_nodes) {
                ggml_tensor* nxt = cgraph->nodes[i + 1];
                if (nxt->op == GGML_OP_MUL && (nxt->src[0] == node || nxt->src[1] == node)) {
                    const ggml_tensor* w = (nxt->src[0] == node) ? nxt->src[1] : nxt->src[0];
                    bool shared = false;
                    for (int k = i + 2; k < cgraph->n_nodes && !shared; ++k) {
                        const ggml_tensor* later = cgraph->nodes[k];
                        if (later->view_src == node) shared = true;
                        for (int s = 0; s < GGML_MAX_SRC; ++s) if (later->src[s] == node) shared = true;
                    }
                    if (!shared && w && w->ne[0] == node->ne[0] && w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
                        spurs_tensor_is_host_accessible(w) && spurs_tensor_is_host_accessible(nxt)) {
                        spurs_exec_rms_norm_f32(node->src[0], w, nxt, eps);
                        i += 2;
                        continue;
                    }
                }
            }
            spurs_exec_rms_norm_f32(node->src[0], nullptr, node, eps);
            ++i;
            continue;
        }
        if (node->op == GGML_OP_MUL) {
            if (!spurs_tensor_is_host_accessible(node->src[0]) ||
                !spurs_tensor_is_host_accessible(node->src[1]) ||
                !spurs_tensor_is_host_accessible(node)) return GGML_STATUS_FAILED;
            spurs_exec_mul_f32(node->src[0], node->src[1], node);
            ++i;
            continue;
        }
        if (node->op == GGML_OP_ROPE) {
            if (!spurs_tensor_is_host_accessible(node->src[0]) ||
                !spurs_tensor_is_host_accessible(node->src[1]) ||
                (node->src[2] && !spurs_tensor_is_host_accessible(node->src[2])) ||
                !spurs_tensor_is_host_accessible(node)) return GGML_STATUS_FAILED;
            spurs_exec_rope_f32(node);
            ++st->extra;
            ++i;
            continue;
        }
        if (node->op == GGML_OP_ADD) {
            if (!spurs_tensor_is_host_accessible(node->src[0]) ||
                !spurs_tensor_is_host_accessible(node->src[1]) ||
                !spurs_tensor_is_host_accessible(node)) return GGML_STATUS_FAILED;
            spurs_exec_add_f32(node->src[0], node->src[1], node); ++st->extra;
            ++i;
            continue;
        }
        if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU) {
            const ggml_tensor* g_t = node->src[0];
            const ggml_tensor* u_t = node->src[1];
            const int32_t swapped = static_cast<const int32_t*>(node->op_params)[1];
            float* dp = static_cast<float*>(node->data);
            if (!g_t || !g_t->data || !dp) return GGML_STATUS_FAILED;
            if (u_t && u_t->data) {
                const float* gp = static_cast<const float*>(swapped ? u_t->data : g_t->data);
                const float* up = static_cast<const float*>(swapped ? g_t->data : u_t->data);
                int64_t ne = ggml_nelements(node);
                for (int64_t k = 0; k < ne; ++k) { float gv = gp[k]; dp[k] = (gv / (1.0f + std::exp(-gv))) * up[k]; }
            } else {
                const int64_t ne0 = node->ne[0], nrows = ggml_nrows(node);
                const float* sp = static_cast<const float*>(g_t->data);
                for (int64_t r = 0; r < nrows; ++r) {
                    const float* row = sp + r * (2 * ne0);
                    const float* gp = swapped ? (row + ne0) : row;
                    const float* up = swapped ? row : (row + ne0);
                    float* drow = dp + r * ne0;
                    for (int64_t k = 0; k < ne0; ++k) { float gv = gp[k]; drow[k] = (gv / (1.0f + std::exp(-gv))) * up[k]; }
                }
            }
            ++i;
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT) { ++i; continue; }

        const ggml_tensor* src0 = node->src[0];
        const ggml_tensor* src1 = node->src[1];
        if (!src0 || !src1 || !src0->buffer || src0->buffer->buft != &g_spursBuft) return GGML_STATUS_FAILED;
        auto* bc = static_cast<SpursBufferContext*>(src0->buffer->context);
        if (!bc || bc->bufferId == 0u) return GGML_STATUS_FAILED;
        uint32_t cols     = uint32_t(src0->ne[0]);
        uint32_t n_tokens = uint32_t(src1->ne[1]);

        if (n_tokens == 1u && uint32_t(src0->ne[1]) == cols && (i + 8) < cgraph->n_nodes && ggml_backend_spurs_fused5_enabled(ctx)) {
            ggml_tensor* add1 = cgraph->nodes[i + 1]; ggml_tensor* rn = cgraph->nodes[i + 2]; ggml_tensor* mul = cgraph->nodes[i + 3];
            ggml_tensor* gate = cgraph->nodes[i + 4]; ggml_tensor* up = cgraph->nodes[i + 5]; ggml_tensor* glu = cgraph->nodes[i + 6];
            ggml_tensor* dn   = cgraph->nodes[i + 7]; ggml_tensor* add2 = cgraph->nodes[i + 8];
            if (add1->op == GGML_OP_ADD && (add1->src[0] == node || add1->src[1] == node) &&
                rn->op == GGML_OP_RMS_NORM && rn->src[0] == add1 &&
                mul->op == GGML_OP_MUL && (mul->src[0] == rn || mul->src[1] == rn) &&
                gate->op == GGML_OP_MUL_MAT && gate->src[1] == mul &&
                up->op == GGML_OP_MUL_MAT && up->src[1] == mul &&
                glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                static_cast<const int32_t*>(glu->op_params)[1] == 0 && glu->src[0] == gate && glu->src[1] == up &&
                dn->op == GGML_OP_MUL_MAT && dn->src[1] == glu &&
                add2->op == GGML_OP_ADD && ((add2->src[0] == dn && add2->src[1] == add1) || (add2->src[1] == dn && add2->src[0] == add1))) {
                const ggml_tensor* x_res = (add1->src[0] == node) ? add1->src[1] : add1->src[0];
                const ggml_tensor* nw    = (mul->src[0] == rn) ? mul->src[1] : mul->src[0];
                const ggml_tensor* gs0 = gate->src[0]; const ggml_tensor* us0 = up->src[0]; const ggml_tensor* ds0 = dn->src[0];
                float norm_eps = 1e-5f; std::memcpy(&norm_eps, rn->op_params, sizeof(float));
                if (std::fabs(norm_eps - 1e-5f) <= 1e-7f && gs0 && us0 && ds0 &&
                    gs0->buffer && gs0->buffer->buft == &g_spursBuft &&
                    us0->buffer && us0->buffer->buft == &g_spursBuft &&
                    ds0->buffer && ds0->buffer->buft == &g_spursBuft &&
                    gs0->ne[0] == cols && us0->ne[0] == cols && us0->ne[1] == gs0->ne[1] &&
                    ds0->ne[0] == gs0->ne[1] && ds0->ne[1] == cols &&
                    nw && nw->ne[0] == cols && nw->ne[1] == 1 && nw->ne[2] == 1 && nw->ne[3] == 1 &&
                    spurs_tensor_is_host_accessible(src1) && spurs_tensor_is_host_accessible(x_res) &&
                    spurs_tensor_is_host_accessible(nw) && spurs_tensor_is_host_accessible(add2) &&
                    spurs_nodes_unshared(cgraph, i, i + 7, i + 9)) {
                    auto* gbc = static_cast<SpursBufferContext*>(gs0->buffer->context);
                    auto* ubc = static_cast<SpursBufferContext*>(us0->buffer->context);
                    auto* dbc = static_cast<SpursBufferContext*>(ds0->buffer->context);
                    if (gbc && gbc->bufferId != 0u && ubc && ubc->bufferId != 0u && dbc && dbc->bufferId != 0u &&
                        ggml_backend_spurs_layer_fused(ctx, bc->bufferId, spurs_tensor_offset(src0),
                                                       gbc->bufferId, spurs_tensor_offset(gs0),
                                                       ubc->bufferId, spurs_tensor_offset(us0),
                                                       dbc->bufferId, spurs_tensor_offset(ds0),
                                                       static_cast<const float*>(nw->data),
                                                       static_cast<const float*>(src1->data),
                                                       static_cast<const float*>(x_res->data),
                                                       static_cast<float*>(add2->data),
                                                       cols, uint32_t(gs0->ne[1]))) {
                        ++st->layer5; i += 9; continue;
                    }
                }
            }
        }
        if (n_tokens == 1u && (i + 3) < cgraph->n_nodes && ggml_backend_spurs_fused5_enabled(ctx)) {
            ggml_tensor* up_node = cgraph->nodes[i + 1]; ggml_tensor* glu_node = cgraph->nodes[i + 2]; ggml_tensor* dn_node = cgraph->nodes[i + 3];
            if (up_node->op == GGML_OP_MUL_MAT && up_node->src[1] == src1 &&
                glu_node->op == GGML_OP_GLU && ggml_get_glu_op(glu_node) == GGML_GLU_OP_SWIGLU &&
                static_cast<const int32_t*>(glu_node->op_params)[1] == 0 &&
                glu_node->src[0] == node && glu_node->src[1] == up_node && dn_node->op == GGML_OP_MUL_MAT && dn_node->src[1] == glu_node) {
                const ggml_tensor* us0 = up_node->src[0]; const ggml_tensor* ds0 = dn_node->src[0];
                if (us0 && ds0 && us0->buffer && us0->buffer->buft == &g_spursBuft && ds0->buffer && ds0->buffer->buft == &g_spursBuft &&
                    us0->ne[0] == cols && us0->ne[1] == src0->ne[1] && ds0->ne[0] == src0->ne[1] && ds0->ne[1] == cols && src1->data && dn_node->data) {
                    auto* ubc = static_cast<SpursBufferContext*>(us0->buffer->context);
                    auto* dbc = static_cast<SpursBufferContext*>(ds0->buffer->context);
                    const float* norm_w = nullptr; float norm_eps = 1e-5f; const float* x_in = static_cast<const float*>(src1->data);
                    if (src1->op == GGML_OP_MUL && src1->src[0] && src1->src[1]) {
                        const ggml_tensor* rn = (src1->src[0]->op == GGML_OP_RMS_NORM) ? src1->src[0] : (src1->src[1]->op == GGML_OP_RMS_NORM ? src1->src[1] : nullptr);
                        const ggml_tensor* nw = (rn == src1->src[0]) ? src1->src[1] : src1->src[0];
                        if (rn && rn->src[0] && rn->src[0]->data && nw && nw->data && (!nw->buffer || nw->buffer->buft != &g_spursBuft) && nw->ne[0] == cols) {
                            std::memcpy(&norm_eps, rn->op_params, sizeof(float)); norm_w = static_cast<const float*>(nw->data); x_in = static_cast<const float*>(rn->src[0]->data);
                        }
                    }
                    if (ubc && ubc->bufferId != 0u && dbc && dbc->bufferId != 0u &&
                        ggml_backend_spurs_ffn_fused(ctx, bc->bufferId, spurs_tensor_offset(src0), ubc->bufferId, spurs_tensor_offset(us0),
                                                     dbc->bufferId, spurs_tensor_offset(ds0), norm_w, norm_eps,
                                                     x_in, static_cast<float*>(dn_node->data),
                                                     cols, uint32_t(src0->ne[1]))) {
                        ++st->fused5; i += 4; continue;
                    }
                }
            }
        }
        if (n_tokens == 1u && (i + 2) < cgraph->n_nodes) {
            ggml_tensor* up_node  = cgraph->nodes[i + 1];
            ggml_tensor* glu_node = cgraph->nodes[i + 2];
            if (up_node->op == GGML_OP_MUL_MAT && up_node->src[1] == src1 &&
                glu_node->op == GGML_OP_GLU && ggml_get_glu_op(glu_node) == GGML_GLU_OP_SWIGLU &&
                glu_node->src[0] == node && glu_node->src[1] == up_node) {
                const ggml_tensor* us0 = up_node->src[0];
                uint32_t rows = uint32_t(src0->ne[1]);
                if (us0 && us0->buffer && us0->buffer->buft == &g_spursBuft && uint32_t(us0->ne[0]) == cols && uint32_t(us0->ne[1]) == rows && rows <= 16384u) {
                    auto* ubc = static_cast<SpursBufferContext*>(us0->buffer->context);
                    if (!ubc || ubc->bufferId == 0u) return GGML_STATUS_FAILED;
                    const float* x = static_cast<const float*>(src1->data);
                    float* y       = static_cast<float*>(glu_node->data);
                    if (!x || !y) return GGML_STATUS_FAILED;
                    if (ggml_backend_spurs_swiglu_q4(ctx, bc->bufferId, spurs_tensor_offset(src0),
                                                     ubc->bufferId, spurs_tensor_offset(us0), x, y, cols, rows)) {
                        ++st->swiglu; i += 3;
                        continue;
                    }
                }
            }
        }

        // Coalesce up to 4 MUL_MAT nodes sharing src1 across intervening VIEW/RESHAPE/ROPE/bias ADD nodes
        auto picked = pxvc::find_qkv_batch_indices(
            i, cgraph->n_nodes, completed, spurs_qkv_batch_enabled(), 24, 4u,
            [&](int idx) -> pxvc::QkvNodeView {
                ggml_tensor* t = cgraph->nodes[idx];
                const ggml_tensor* w = t->src[0];
                const ggml_tensor* a = t->src[1];
                const ggml_tensor* a_root = (a && a->view_src) ? a->view_src : a;
                void* r_data = t->view_src ? t->view_src->data : t->data;
                bool on_spu = false;
                uint32_t c_dim = 0, r_dim = 0;
                if (t->op == GGML_OP_MUL_MAT && w && w->buffer && w->buffer->buft == &g_spursBuft &&
                    w->ne[2] == 1 && w->ne[3] == 1 && a && a->type == GGML_TYPE_F32 && a->ne[2] == 1 && a->ne[3] == 1 &&
                    uint32_t(a->ne[1]) == n_tokens && a->nb[0] == sizeof(float) && t->nb[0] == sizeof(float)) {
                    auto* wbc = static_cast<SpursBufferContext*>(w->buffer->context);
                    if (wbc && wbc->bufferId != 0u) {
                        on_spu = true;
                        c_dim = uint32_t(w->ne[0]);
                        r_dim = uint32_t(w->ne[1]);
                    }
                }
                return pxvc::QkvNodeView{
                    int(t->op), w, a, a_root, t->data, r_data, c_dim, r_dim, on_spu,
                    t->op == GGML_OP_MUL_MAT,
                    t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE,
                    spurs_is_qkv_bypass_op(t->op)
                };
            });

        spurs_batch_op batch[4]{};
        const uint32_t n_ops = uint32_t(picked.size());
        for (uint32_t b = 0; b < n_ops; ++b) {
            ggml_tensor* mt = cgraph->nodes[picked[b]];
            const ggml_tensor* mw = mt->src[0];
            auto* mbc = static_cast<SpursBufferContext*>(mw->buffer->context);
            batch[b] = { mbc->bufferId, spurs_tensor_offset(mw), static_cast<float*>(mt->data), uint32_t(mw->ne[1]) };
        }

        const float* x = static_cast<const float*>(src1->data); if (!x || !node->data) return GGML_STATUS_FAILED;
        if (n_ops >= 2u && n_tokens <= 32u) {
            if (ggml_backend_spurs_mul_mat_batch(ctx, x, cols, n_tokens, batch, n_ops)) {
                ++st->batch;
                if (n_ops >= 3u) { ++st->qkv3; }
                for (int idx : picked) completed[idx] = 1;
                ++i;
                continue;
            }
        }

        // Single-op path (chunked by 32 tokens for long prompts)
        uint32_t rows = uint32_t(src0->ne[1]);
        float*   y    = static_cast<float*>(node->data);
        for (uint32_t t0 = 0; t0 < n_tokens; t0 += 32u) {
            uint32_t chunk = (n_tokens - t0 > 32u) ? 32u : (n_tokens - t0);
            if (!ggml_backend_spurs_mul_mat(ctx, bc->bufferId, spurs_tensor_offset(src0),
                                            x + size_t(t0) * cols, y + size_t(t0) * rows, cols, rows, chunk)) {
                return GGML_STATUS_FAILED;
            }
        }
        ++st->perop;
        ++i;
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_i g_spursBackendIface = {
    spurs_backend_get_name, spurs_backend_free,
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    nullptr, nullptr, nullptr, nullptr, spurs_backend_graph_compute, nullptr, nullptr, nullptr,
};

static const char* spurs_dev_get_name(ggml_backend_dev_t) { return "SpursEngine0"; }
static const char* spurs_dev_get_desc(ggml_backend_dev_t) { return "Leadtek WinFast PxVC1100 (Toshiba SpursEngine SE1000, 4x SPE)"; }
static void spurs_dev_get_memory(ggml_backend_dev_t, size_t* free_b, size_t* total_b) {
    ggml_backend_spurs_get_memory(ensure_spurs_ctx(), free_b, total_b);
}
static enum ggml_backend_dev_type spurs_dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void spurs_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    props->name = spurs_dev_get_name(dev);
    props->description = spurs_dev_get_desc(dev);
    props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
    spurs_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {};
}
static ggml_backend_t spurs_dev_init_backend(ggml_backend_dev_t dev, const char*) {
    auto* ctx = ensure_spurs_ctx();
    return ctx ? new ggml_backend{ {0}, g_spursBackendIface, dev, new SpursBackendState{ctx} } : nullptr;
}
static ggml_backend_buffer_type_t spurs_dev_get_buft(ggml_backend_dev_t) { return &g_spursBuft; }
static bool spurs_dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) {
    if (op->op == GGML_OP_NONE || op->op == GGML_OP_VIEW || op->op == GGML_OP_RESHAPE) { return true; }
    if (spurs_extra_ops_enabled() && op->op == GGML_OP_RMS_NORM) {
        const ggml_tensor* s0 = op->src[0];
        if (!s0 || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32) return false;
        if (!ggml_is_contiguous(s0) || !ggml_is_contiguous(op)) return false;
        if (s0->ne[2] != 1 || s0->ne[3] != 1 || s0->ne[0] > 2048) return false;
        return spurs_buffer_is_host_accessible(s0) && spurs_buffer_is_host_accessible(op);
    }
    if (spurs_extra_ops_enabled() && op->op == GGML_OP_MUL) {
        const ggml_tensor* s0 = op->src[0];
        const ggml_tensor* s1 = op->src[1];
        if (!s0 || !s1 || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) return false;
        if (!ggml_is_contiguous(s0) || !ggml_is_contiguous(s1) || !ggml_is_contiguous(op)) return false;
        if (s0->ne[2] != 1 || s0->ne[3] != 1 || s0->ne[0] > 2048) return false;
        if (!ggml_are_same_shape(s0, op) || !(s1->ne[0] == s0->ne[0] && s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1)) return false;
        return spurs_buffer_is_host_accessible(s0) && spurs_buffer_is_host_accessible(s1) && spurs_buffer_is_host_accessible(op);
    }
    if (false && spurs_extra_ops_enabled() && op->op == GGML_OP_ROPE) {
        const ggml_tensor* s0 = op->src[0];
        const ggml_tensor* s1 = op->src[1];
        const ggml_tensor* s2 = op->src[2];
        if (!s0 || !s1 || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_I32) return false;
        if (s2 && s2->type != GGML_TYPE_F32) return false;
        if (s0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float) || s1->nb[0] != sizeof(int32_t)) return false;
        if (s1->ne[0] < s0->ne[2] || s0->ne[3] != 1) return false;
        const int32_t* ip = static_cast<const int32_t*>(op->op_params);
        const int n_dims = ip[1], mode = ip[2];
        if (n_dims <= 0 || (n_dims & 1) != 0 || n_dims > s0->ne[0]) return false;
        if (s2 && (s2->ne[0] < n_dims / 2 || s2->nb[0] != sizeof(float))) return false;
        float ext_factor = 0.0f;
        std::memcpy(&ext_factor, ip + 7, sizeof(float));
        if (ext_factor != 0.0f || (mode != 0 && mode != GGML_ROPE_TYPE_NEOX)) return false;
        return spurs_buffer_is_host_accessible(s0) && spurs_buffer_is_host_accessible(s1) &&
               (!s2 || spurs_buffer_is_host_accessible(s2)) && spurs_buffer_is_host_accessible(op);
    }
    if (spurs_extra_ops_enabled() && op->op == GGML_OP_ADD) {
        const ggml_tensor* s0 = op->src[0];
        const ggml_tensor* s1 = op->src[1];
        if (!s0 || !s1 || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) return false;
        if (!ggml_is_contiguous(s0) || !ggml_is_contiguous(s1) || !ggml_is_contiguous(op)) return false;
        if (s0->ne[2] != 1 || s0->ne[3] != 1 || s0->ne[0] > 16384) return false;
        const bool same_or_bcast1 = ggml_are_same_shape(s1, op) || (s1->ne[0] == s0->ne[0] && s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1);
        if (!ggml_are_same_shape(s0, op) || !same_or_bcast1) return false;
        return spurs_buffer_is_host_accessible(s0) && spurs_buffer_is_host_accessible(s1) && spurs_buffer_is_host_accessible(op);
    }
    if (op->op == GGML_OP_GLU) {
        if (ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU) return false;
        const ggml_tensor* s0 = op->src[0];
        const ggml_tensor* s1 = op->src[1];
        if (!s0 || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32) return false;
        if (s1 && s1->type != GGML_TYPE_F32) return false;
        return op->ne[2] == 1 && op->ne[3] == 1 && op->ne[0] <= 16384;
    }
    if (op->op != GGML_OP_MUL_MAT) { spurs_diag_once(3u, int(op->op), int(op->type), uint32_t(op->ne[0]), uint32_t(op->ne[1]), "supports_op reject_op"); return false; }
    const ggml_tensor* src0 = op->src[0];
    const ggml_tensor* src1 = op->src[1];
    if (!src0 || !src1 || !src0->buffer || src0->buffer->buft != &g_spursBuft) { spurs_diag_once(5u, int(op->op), src0 ? int(src0->type) : -1, src0 ? uint32_t(src0->ne[0]) : 0u, src0 ? uint32_t(src0->ne[1]) : 0u, "supports_op reject_buft"); return false; }
    auto* bc = static_cast<SpursBufferContext*>(src0->buffer->context);
    if (!bc || bc->bufferId == 0u) {
        if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->type != GGML_TYPE_F32) return false;
        bool wok = spurs_is_supported_weight(src0->type, uint32_t(src0->ne[0]), uint32_t(src0->ne[1]));
        if (!wok) spurs_diag_once(8u, int(op->op), int(src0->type), uint32_t(src0->ne[0]), uint32_t(src0->ne[1]), "supports_op probe_reject_weight");
        return wok;
    }
    if (src1->type != GGML_TYPE_F32) { spurs_diag_once(6u, int(op->op), int(src1->type), uint32_t(src1->ne[0]), uint32_t(src1->ne[1]), "supports_op reject_src1_type"); return false; }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) { spurs_diag_once(7u, int(op->op), int(src0->type), uint32_t(src0->ne[0]), uint32_t(src0->ne[1]), "supports_op reject_3d4d"); return false; }
    uint32_t cols = uint32_t(src0->ne[0]), rows = uint32_t(src0->ne[1]);
    bool ok = (cols >= 32u && cols <= spurs_max_ffn_cols() && (cols & 31u) == 0u && rows >= 4u && rows <= 262144u && (rows & 3u) == 0u);
    if (!ok) spurs_diag_once(4u, int(op->op), int(src0->type), cols, rows, "supports_op reject_dim");
    return ok;
}
static bool spurs_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &g_spursBuft || buft == ggml_backend_cpu_buffer_type();
}

ggml_backend_device g_spursDev = {
    { spurs_dev_get_name, spurs_dev_get_desc, spurs_dev_get_memory, spurs_dev_get_type,
      spurs_dev_get_props, spurs_dev_init_backend, spurs_dev_get_buft, nullptr, nullptr,
      spurs_dev_supports_op, spurs_dev_supports_buft, nullptr, nullptr, nullptr, nullptr },
    &g_spursReg, &g_devCtx,
};

static const char*        spurs_reg_get_name(ggml_backend_reg_t) { return "SpursEngine"; }
static size_t             spurs_reg_dev_count(ggml_backend_reg_t) { return ensure_spurs_ctx() ? 1 : 0; }
static ggml_backend_dev_t spurs_reg_dev_get(ggml_backend_reg_t, size_t idx) { GGML_ASSERT(idx == 0); return &g_spursDev; }

ggml_backend_reg g_spursReg = {
    GGML_BACKEND_API_VERSION,
    { spurs_reg_get_name, spurs_reg_dev_count, spurs_reg_dev_get, nullptr },
    &g_devCtx,
};

} // namespace

extern "C" {
ggml_backend_t     ggml_backend_spurs_create(void) { return spurs_dev_init_backend(&g_spursDev, nullptr); }
bool               ggml_backend_is_spurs(ggml_backend_t b) { return b && b->iface.get_name == spurs_backend_get_name; }
ggml_backend_reg_t ggml_backend_spurs_reg(void) { return &g_spursReg; }
}
static int spurs_backend_score(void) {
    return ensure_spurs_ctx() ? 100 : 0;
}
GGML_BACKEND_DL_IMPL(ggml_backend_spurs_reg)
GGML_BACKEND_DL_SCORE_IMPL(spurs_backend_score)


