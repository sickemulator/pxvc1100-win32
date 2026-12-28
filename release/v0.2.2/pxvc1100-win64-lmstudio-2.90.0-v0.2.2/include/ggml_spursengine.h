#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Hard XDR DRAM budget constants (verified 98.50 MB contiguous ceiling on WinFast PxVC1100)
#define SPURS_XDR_TOTAL_BYTES      (98u * 1024u * 1024u)
#define SPURS_XDR_RUNTIME_RESERVE  (4u  * 1024u * 1024u)
#define SPURS_XDR_WEIGHT_BUDGET    (94u * 1024u * 1024u)
#define SPURS_STAGING_CHUNK_BYTES  (1u  * 1024u * 1024u)

// Opaque handle for standalone & llama.cpp ggml_backend integration
typedef struct ggml_backend_spurs_context* ggml_backend_spurs_t;

ggml_backend_spurs_t ggml_backend_spurs_init(const char* elf_path);
void                 ggml_backend_spurs_free(ggml_backend_spurs_t ctx);
void                 ggml_backend_spurs_get_memory(ggml_backend_spurs_t ctx, size_t* free_bytes, size_t* total_bytes);

// Managed XDR buffer allocation with strict budget tracking & logging
uint32_t ggml_backend_spurs_alloc_buffer(ggml_backend_spurs_t ctx, size_t size_bytes, const char* tag);
void     ggml_backend_spurs_free_buffer(ggml_backend_spurs_t ctx, uint32_t buffer_id);
bool     ggml_backend_spurs_set_tensor_q4(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset,
                                          const float* src_f32, uint32_t rows, uint32_t cols);
bool     ggml_backend_spurs_set_tensor_q4_blocks(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, const void* src_q4_0, uint32_t rows, uint32_t cols);
bool     ggml_backend_spurs_set_tensor_iq4nl_blocks(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, const void* src_iq4_nl, uint32_t rows, uint32_t cols);
bool     ggml_backend_spurs_set_tensor_kquant(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, uint32_t ggml_type, const void* src_kquant, uint32_t rows, uint32_t cols);
struct spurs_batch_op {
    uint32_t buffer_id;
    size_t   offset;
    float*   dst_y;
    uint32_t rows;
};
bool     ggml_backend_spurs_mul_mat_batch(ggml_backend_spurs_t ctx, const float* src_x, uint32_t cols, uint32_t n_tokens, const spurs_batch_op* ops, uint32_t n_ops);
bool     ggml_backend_spurs_swiglu_q4(ggml_backend_spurs_t ctx, uint32_t gate_buf_id, size_t gate_offset, uint32_t up_buf_id, size_t up_offset, const float* x, float* y, uint32_t cols, uint32_t rows);
bool     ggml_backend_spurs_mul_mat(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset,
                                    const float* x, float* y, uint32_t cols, uint32_t rows, uint32_t n_tokens);

#ifdef __cplusplus
}
#endif
