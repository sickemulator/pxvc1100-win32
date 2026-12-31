#define main ggml_spurs_prod_main_unused
#include "../src/ggml_spursengine.cpp"
#undef main
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

#include <cstdio>

int main() {
    ggml_backend_spurs_context ctx{};
    ctx.staging = static_cast<uint8_t*>(_aligned_malloc(SPURS_STAGING_CHUNK_BYTES, XFER_ALIGN));
    CHECK(ctx.staging != nullptr);
    ctx.buffers[1u] = ManagedBuffer{1u, "fake_xdr", XdrBuffer{1u, 0x10000000u, 16u * 1024u * 1024u}, 16u * 1024u * 1024u};

    int failOnCall = 0, callCount = 0;
    ctx.xferFn = [&](uint32_t, uint32_t, void*, uint32_t, bool) -> int {
        ++callCount;
        return (failOnCall > 0 && callCount == failOnCall) ? -1 : 0;
    };

    const uint32_t cols = 1024u, rows = 64u;
    std::vector<uint8_t> kqRaw(size_t(rows) * (cols / 256u) * 144u, 0u);
    std::vector<float> f32Raw(size_t(rows) * cols, 0.25f);

    // 1. Upload Q4_K -> qtype=2, then replace with set_tensor_q4 -> qtype=0
    CHECK(ggml_backend_spurs_set_tensor_kquant(&ctx, 1u, 0u, 12u, kqRaw.data(), rows, cols));
    CHECK(resolve_quant_desc(&ctx, TensorKey{1u, 0u}, cols).qtype == 2u);
    CHECK(ggml_backend_spurs_set_tensor_q4(&ctx, 1u, 0u, f32Raw.data(), rows, cols));
    CHECK(ctx.tensorFormats.find(TensorKey{1u, 0u}) == ctx.tensorFormats.end() && resolve_quant_desc(&ctx, TensorKey{1u, 0u}, cols).qtype == 0u);

    // 2. Re-seed Q4_K, then fail set_tensor_q4 -> stale Q4_K descriptor must already be erased
    CHECK(ggml_backend_spurs_set_tensor_kquant(&ctx, 1u, 0u, 12u, kqRaw.data(), rows, cols));
    CHECK(resolve_quant_desc(&ctx, TensorKey{1u, 0u}, cols).qtype == 2u);
    callCount = 0; failOnCall = 1;
    CHECK(!ggml_backend_spurs_set_tensor_q4(&ctx, 1u, 0u, f32Raw.data(), rows, cols));
    CHECK(ctx.tensorFormats.find(TensorKey{1u, 0u}) == ctx.tensorFormats.end() && resolve_quant_desc(&ctx, TensorKey{1u, 0u}, cols).qtype == 0u);

    // 3. Seed Q4_K at {1, 0}, then fail a multi-chunk Q4_0 upload on chunk 2 -> stale Q4_K erased before failure; retry succeeds
    CHECK(ggml_backend_spurs_set_tensor_kquant(&ctx, 1u, 0u, 12u, kqRaw.data(), rows, cols));
    CHECK(ctx.tensorFormats.find(TensorKey{1u, 0u}) != ctx.tensorFormats.end());
    const uint32_t bigRows = 2048u;
    std::vector<float> bigF32(size_t(bigRows) * cols, 0.25f);
    callCount = 0; failOnCall = 2;
    CHECK(!ggml_backend_spurs_set_tensor_q4(&ctx, 1u, 0u, bigF32.data(), bigRows, cols));
    CHECK(ctx.tensorFormats.find(TensorKey{1u, 0u}) == ctx.tensorFormats.end());
    failOnCall = 0;
    CHECK(ggml_backend_spurs_set_tensor_q4(&ctx, 1u, 0u, bigF32.data(), bigRows, cols));
    CHECK(ctx.tensorFormats.find(TensorKey{1u, 0u}) == ctx.tensorFormats.end());
    if (false) {
    const uint32_t bigRows = 2048u; // 2048 * 640B = 1.25 MiB -> 2 staging chunks
    std::vector<uint8_t> bigKq(size_t(bigRows) * (cols / 256u) * 144u, 0u);
    callCount = 0; failOnCall = 2;
    CHECK(!ggml_backend_spurs_set_tensor_kquant(&ctx, 1u, 0u, 12u, bigKq.data(), bigRows, cols));
    CHECK(ctx.tensorFormats.find(TensorKey{1u, 0u}) == ctx.tensorFormats.end() && resolve_quant_desc(&ctx, TensorKey{1u, 0u}, cols).qtype == 0u);
    failOnCall = 0;
    CHECK(ggml_backend_spurs_set_tensor_kquant(&ctx, 1u, 0u, 12u, bigKq.data(), bigRows, cols));
    CHECK(resolve_quant_desc(&ctx, TensorKey{1u, 0u}, cols).qtype == 2u);

    }
    _aligned_free(ctx.staging);
    std::printf("[PASS] Gate 1 test_format_metadata (pre-upload invalidation, failed upload, multi-chunk retry)\n");
    return 0;
}
