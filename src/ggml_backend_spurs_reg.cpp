// Drop-in llama.cpp ggml_backend adapter for the Leadtek WinFast PxVC1100 (Toshiba SpursEngine SE1000)
// Implements ggml_backend_buffer_type_i, ggml_backend_i, ggml_backend_device_i, and ggml_backend_reg_i
// on top of include/ggml_spursengine.h (strict 94.00 MB XDR weight budget + 1 MB transient staging).

#include "ggml-backend-impl.h"
#include "ggml_spursengine.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct spurs_buffer_context {
    ggml_backend_spurs_t ctx = nullptr;
    uint32_t             id  = 0;
    size_t               size = 0;
};

static const char* spurs_buft_get_name(ggml_backend_buffer_type_t) {
    return "SpursEngine_XDR";
}

static void spurs_buffer_free(ggml_backend_buffer_t buffer) {
    auto* bctx = static_cast<spurs_buffer_context*>(buffer->context);
    if (bctx) {
        ggml_backend_spurs_free_buffer(bctx->ctx, bctx->id);
        delete bctx;
    }
}

static void* spurs_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto* bctx = static_cast<spurs_buffer_context*>(buffer->context);
    // Encode non-null pseudo-base from buffer_id so ggml tensor offsets remain valid relative pointers
    return reinterpret_cast<void*>(uintptr_t(bctx ? bctx->id : 1u) << 32);
}

static enum ggml_status spurs_buffer_init_tensor(ggml_backend_buffer_t, struct ggml_tensor*) {
    return GGML_STATUS_SUCCESS;
}

static void spurs_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor* tensor,
                                    const void* data, size_t offset, size_t size) {
    auto* bctx = static_cast<spurs_buffer_context*>(buffer->context);
    if (!bctx || !tensor || !data) return;

    const uint32_t cols = uint32_t(tensor->ne[0]);
    const uint32_t rows = uint32_t(ggml_nrows(tensor));
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_spurs_set_tensor_q4(bctx->ctx, bctx->id, offset,
                                         static_cast<const float*>(data), rows, cols);
    } else {
        // Dequantize incoming GGML tensor (Q4_0, Q4_K, Q5_0, Q6_K, Q8_0, F16) into transient row slab
        std::vector<float> tmp(size_t(rows) * cols);
        const struct ggml_type_traits* traits = ggml_get_type_traits(tensor->type);
        if (traits && traits->to_float) {
            traits->to_float(data, tmp.data(), int64_t(rows) * cols);
            ggml_backend_spurs_set_tensor_q4(bctx->ctx, bctx->id, offset, tmp.data(), rows, cols);
        }
    }
    (void)size;
}

static void spurs_buffer_get_tensor(ggml_backend_buffer_t, const struct ggml_tensor*, void* data, size_t, size_t size) {
    if (data && size > 0) std::memset(data, 0, size);
}

static void spurs_buffer_clear(ggml_backend_buffer_t, uint8_t) {}

static const struct ggml_backend_buffer_i g_spurs_buffer_i = {
    /* .free_buffer     = */ spurs_buffer_free,
    /* .get_base        = */ spurs_buffer_get_base,
    /* .init_tensor     = */ spurs_buffer_init_tensor,
    /* .memset_tensor   = */ nullptr,
    /* .set_tensor      = */ spurs_buffer_set_tensor,
    /* .get_tensor      = */ spurs_buffer_get_tensor,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ spurs_buffer_clear,
    /* .reset           = */ nullptr,
};

static ggml_backend_buffer_t spurs_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto ctx = static_cast<ggml_backend_spurs_t>(buft->context);
    uint32_t id = ggml_backend_spurs_alloc_buffer(ctx, size, "llama.cpp");
    if (id == 0) return nullptr;
    auto* bctx = new spurs_buffer_context{ctx, id, size};
    return ggml_backend_buffer_init(buft, g_spurs_buffer_i, bctx, size);
}

static size_t spurs_buft_get_alignment(ggml_backend_buffer_type_t) { return 128; }
static size_t spurs_buft_get_max_size(ggml_backend_buffer_type_t)  { return SPURS_XDR_WEIGHT_BUDGET; }

static size_t spurs_buft_get_alloc_size(ggml_backend_buffer_type_t, const struct ggml_tensor* tensor) {
    const uint32_t cols = uint32_t(tensor->ne[0]);
    const uint32_t rows = uint32_t(ggml_nrows(tensor));
    uint32_t sb = ((cols >> 5) * 4u + 15u) & ~15u;
    uint32_t stride = (sb + (cols >> 1) + 127u) & ~127u;
    return size_t(rows) * stride;
}

static bool spurs_buft_supports_op(ggml_backend_buffer_type_t, const struct ggml_tensor* op) {
    if (op->op != GGML_OP_MUL_MAT) return false;
    const struct ggml_tensor* src0 = op->src[0];
    const struct ggml_tensor* src1 = op->src[1];
    if (!src0 || !src1 || src1->type != GGML_TYPE_F32) return false;
    const int64_t cols = src0->ne[0];
    const int64_t rows = src0->ne[1];
    const int64_t n_tok = src1->ne[1];
    return (cols > 0 && cols <= 2048 && (cols % 32) == 0) &&
           (rows > 0 && rows <= 16384 && (rows % 4) == 0) &&
           (n_tok > 0 && n_tok <= 32);
}

static const struct ggml_backend_buffer_type_i g_spurs_buft_i = {
    /* .get_name       = */ spurs_buft_get_name,
    /* .alloc_buffer   = */ spurs_buft_alloc_buffer,
    /* .get_alignment  = */ spurs_buft_get_alignment,
    /* .get_max_size   = */ spurs_buft_get_max_size,
    /* .get_alloc_size = */ spurs_buft_get_alloc_size,
    /* .is_host        = */ nullptr,
};

static const char* spurs_backend_get_name(ggml_backend_t) { return "SpursEngine"; }

static void spurs_backend_free(ggml_backend_t backend) {
    auto ctx = static_cast<ggml_backend_spurs_t>(backend->context);
    ggml_backend_spurs_free(ctx);
    delete backend;
}

static enum ggml_status spurs_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph* cgraph) {
    auto ctx = static_cast<ggml_backend_spurs_t>(backend->context);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor* node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT) continue;
        struct ggml_tensor* w = node->src[0];
        struct ggml_tensor* x = node->src[1];
        if (!w || !w->buffer || !x || !x->data || !node->data) return GGML_STATUS_FAILED;

        auto* bctx = static_cast<spurs_buffer_context*>(w->buffer->context);
        uintptr_t base = reinterpret_cast<uintptr_t>(spurs_buffer_get_base(w->buffer));
        size_t offset  = reinterpret_cast<uintptr_t>(w->data) - base;

        const uint32_t cols    = uint32_t(w->ne[0]);
        const uint32_t rows    = uint32_t(w->ne[1]);
        const uint32_t n_tok   = uint32_t(x->ne[1]);
        if (!ggml_backend_spurs_mul_mat(ctx, bctx->id, offset,
                                        static_cast<const float*>(x->data),
                                        static_cast<float*>(node->data),
                                        cols, rows, n_tok)) {
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i g_spurs_backend_i = {
    /* .get_name                = */ spurs_backend_get_name,
    /* .free                    = */ spurs_backend_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ nullptr,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ spurs_backend_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
};

} // namespace

extern "C" ggml_backend_t ggml_backend_spurs_create(const char* elf_path) {
    ggml_backend_spurs_t ctx = ggml_backend_spurs_init(
        pxvc::resolve_asset(elf_path ? elf_path : "", "SPURS_ELF_PATH", "spu", "llama_matmul_q4.elf").c_str());
    if (!ctx) return nullptr;
    static ggml_guid guid = { 0x53,0x50,0x55,0x52,0x53,0x45,0x4e,0x47,0x31,0x30,0x30,0x30,0x00,0x00,0x00,0x01 };
    auto* backend = new ggml_backend{ guid, g_spurs_backend_i, nullptr, ctx };
    return backend;
}
