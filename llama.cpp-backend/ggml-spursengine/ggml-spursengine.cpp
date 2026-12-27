#include "ggml-spursengine.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml_spursengine.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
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
            }
        }
    }
    return "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\llama_matmul_q4.elf";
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

static bool spurs_is_supported_weight(ggml_type t, uint32_t cols, uint32_t rows) {
    if (cols < 32u || cols > 2048u || (cols & 31u) != 0u) return false;
    if (rows < 4u  || rows > 16384u || (rows & 3u) != 0u) return false;
    if (t == GGML_TYPE_Q4_0 || t == GGML_TYPE_F32) return true;
    if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K) return (cols & 255u) == 0u;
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
    if (!bc || !tensor || !data) return;
    if (bc->hostPtr) { std::memcpy(static_cast<uint8_t*>(tensor->data) + offset, data, size); return; }
    if (offset != 0) return;
    uint32_t cols = uint32_t(tensor->ne[0]), rows = uint32_t(ggml_nrows(tensor));
    if (tensor->type == GGML_TYPE_Q4_0) {
        ggml_backend_spurs_set_tensor_q4_blocks(bc->ctx, bc->bufferId, size_t(tensor->extra), data, rows, cols);
    } else if (tensor->type == GGML_TYPE_Q4_K || tensor->type == GGML_TYPE_Q6_K) {
        ggml_backend_spurs_set_tensor_kquant(bc->ctx, bc->bufferId, size_t(tensor->extra), uint32_t(tensor->type), data, rows, cols);
    } else if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_spurs_set_tensor_q4(bc->ctx, bc->bufferId, size_t(tensor->extra), static_cast<const float*>(data), rows, cols);
    }
}

static void spurs_buf_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* tensor, void* data, size_t offset, size_t size) {
    auto* bc = static_cast<SpursBufferContext*>(buffer->context);
    if (bc && bc->hostPtr && tensor && data) std::memcpy(data, static_cast<const uint8_t*>(tensor->data) + offset, size);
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
    if (spurs_is_supported_weight(tensor->type, cols, rows)) {
        return size_t(rows) * spurs_q4_stride(cols);
    }
    return ggml_nbytes(tensor);
}

static ggml_backend_buffer_t spurs_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto* ctx = ensure_spurs_ctx();
    if (!ctx) return nullptr;
    size_t aligned = (size + 127u) & ~size_t(127u);
    void* hp = _aligned_malloc(aligned, 128);
    if (!hp) return nullptr;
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

static const char* spurs_backend_get_name(ggml_backend_t) { return "SpursEngine"; }
static void spurs_backend_free(ggml_backend_t backend) { delete backend; }

static enum ggml_status spurs_backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) {
    auto* ctx = static_cast<ggml_backend_spurs_t>(backend->context);
    int i = 0;
    while (i < cgraph->n_nodes) {
        ggml_tensor* node = cgraph->nodes[i];
        if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU) {
            const ggml_tensor* g_t = node->src[0];
            const ggml_tensor* u_t = node->src[1];
            const float* gp = static_cast<const float*>(g_t ? g_t->data : nullptr);
            const float* up = static_cast<const float*>(u_t ? u_t->data : nullptr);
            float* dp       = static_cast<float*>(node->data);
            if (!gp || !up || !dp) return GGML_STATUS_FAILED;
            int64_t ne = ggml_nelements(node);
            for (int64_t k = 0; k < ne; ++k) {
                float gv = gp[k];
                dp[k] = (gv / (1.0f + std::exp(-gv))) * up[k];
            }
            ++i;
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT) { ++i; continue; }

        const ggml_tensor* src0 = node->src[0];
        const ggml_tensor* src1 = node->src[1];
        auto* bc = static_cast<SpursBufferContext*>(src0->buffer->context);
        uint32_t cols     = uint32_t(src0->ne[0]);
        uint32_t n_tokens = uint32_t(src1->ne[1]);

        if (n_tokens == 1u && (i + 2) < cgraph->n_nodes) {
            ggml_tensor* up_node  = cgraph->nodes[i + 1];
            ggml_tensor* glu_node = cgraph->nodes[i + 2];
            if (up_node->op == GGML_OP_MUL_MAT && up_node->src[1] == src1 &&
                glu_node->op == GGML_OP_GLU && ggml_get_glu_op(glu_node) == GGML_GLU_OP_SWIGLU &&
                glu_node->src[0] == node && glu_node->src[1] == up_node) {
                const ggml_tensor* us0 = up_node->src[0];
                uint32_t rows = uint32_t(src0->ne[1]);
                if (uint32_t(us0->ne[0]) == cols && uint32_t(us0->ne[1]) == rows && rows <= 16384u) {
                    auto* ubc = static_cast<SpursBufferContext*>(us0->buffer->context);
                    const float* x = static_cast<const float*>(src1->data);
                    float* y       = static_cast<float*>(glu_node->data);
                    if (!x || !y) return GGML_STATUS_FAILED;
                    if (ggml_backend_spurs_swiglu_q4(ctx, bc->bufferId, size_t(src0->extra),
                                                     ubc->bufferId, size_t(us0->extra), x, y, cols, rows)) {
                        i += 3;
                        continue;
                    }
                }
            }
        }

        // Coalesce up to 4 consecutive MUL_MAT nodes sharing identical src1 activations (e.g. Q/K/V or Gate/Up)
        spurs_batch_op batch[4]{};
        batch[0] = { bc->bufferId, size_t(src0->extra), static_cast<float*>(node->data), uint32_t(src0->ne[1]) };
        uint32_t n_ops = 1;
        while (n_ops < 4u && (i + int(n_ops)) < cgraph->n_nodes) {
            ggml_tensor* nxt = cgraph->nodes[i + int(n_ops)];
            if (nxt->op != GGML_OP_MUL_MAT || nxt->src[1] != src1) break;
            const ggml_tensor* ns0 = nxt->src[0];
            if (uint32_t(ns0->ne[0]) != cols || nxt->data == src1->data) break;
            auto* nbc = static_cast<SpursBufferContext*>(ns0->buffer->context);
            batch[n_ops] = { nbc->bufferId, size_t(ns0->extra), static_cast<float*>(nxt->data), uint32_t(ns0->ne[1]) };
            ++n_ops;
        }

        const float* x = static_cast<const float*>(src1->data); if (!x || !node->data) return GGML_STATUS_FAILED;
        if (n_ops >= 2u && n_tokens <= 32u) {
            if (ggml_backend_spurs_mul_mat_batch(ctx, x, cols, n_tokens, batch, n_ops)) {
                i += int(n_ops);
                continue;
            }
        }

        // Single-op path (chunked by 32 tokens for long prompts)
        uint32_t rows = uint32_t(src0->ne[1]);
        float*   y    = static_cast<float*>(node->data);
        for (uint32_t t0 = 0; t0 < n_tokens; t0 += 32u) {
            uint32_t chunk = (n_tokens - t0 > 32u) ? 32u : (n_tokens - t0);
            if (!ggml_backend_spurs_mul_mat(ctx, bc->bufferId, size_t(src0->extra),
                                            x + size_t(t0) * cols, y + size_t(t0) * rows, cols, rows, chunk)) {
                return GGML_STATUS_FAILED;
            }
        }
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
    return ctx ? new ggml_backend{ {0}, g_spursBackendIface, dev, ctx } : nullptr;
}
static ggml_backend_buffer_type_t spurs_dev_get_buft(ggml_backend_dev_t) { return &g_spursBuft; }
static bool spurs_dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) {
    if (op->op == GGML_OP_NONE) { return true; }
    if (op->op == GGML_OP_GLU) {
        if (ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU) return false;
        const ggml_tensor* s0 = op->src[0];
        const ggml_tensor* s1 = op->src[1];
        if (!s0 || !s1 || op->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) return false;
        return op->ne[2] == 1 && op->ne[3] == 1 && op->ne[0] <= 16384;
    }
    if (op->op != GGML_OP_MUL_MAT) return false;
    const ggml_tensor* src0 = op->src[0];
    const ggml_tensor* src1 = op->src[1];
    if (!src0 || !src1 || !src0->buffer || src0->buffer->buft != &g_spursBuft) return false;
    auto* bc = static_cast<SpursBufferContext*>(src0->buffer->context);
    if (!bc || bc->bufferId == 0u) return false;
    if (src1->type != GGML_TYPE_F32) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    uint32_t cols = uint32_t(src0->ne[0]), rows = uint32_t(src0->ne[1]);
    return (cols >= 32u && cols <= 2048u && (cols & 31u) == 0u && rows >= 4u && rows <= 262144u && (rows & 3u) == 0u);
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


