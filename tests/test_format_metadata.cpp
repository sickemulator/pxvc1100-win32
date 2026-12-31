#define main ggml_spurs_prod_main_unused
#include "../src/ggml_spursengine.cpp"
#undef main
#include <cstdio>
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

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

    const uint32_t cols = 1024u, rows = 64u, bigRows = 2048u;
    std::vector<uint8_t> kqRaw(size_t(rows) * (cols / 256u) * 144u, 0u);
    std::vector<uint8_t> bigQ6k(size_t(bigRows) * (cols / 256u) * 210u, 0u);
    std::vector<float> f32Raw(size_t(rows) * cols, 0.25f);

    // 1. Upload Q4_K -> qtype=2, then replace with set_tensor_q4 -> map entry erased
    CHECK(ggml_backend_spurs_set_tensor_kquant(&ctx, 1u, 0u, 12u, kqRaw.data(), rows, cols));
    CHECK(resolve_quant_desc(&ctx, TensorKey{1u, 0u}, cols).qtype == 2u);
    CHECK(ggml_backend_spurs_set_tensor_q4(&ctx, 1u, 0u, f32Raw.data(), rows, cols));
    CHECK(ctx.tensorFormats.find(TensorKey{1u, 0u}) == ctx.tensorFormats.end());

    // 2. Seed Q4_K, then fail set_tensor_q4 -> stale Q4_K entry erased before upload failure
    CHECK(ggml_backend_spurs_set_tensor_kquant(&ctx, 1u, 0u, 12u, kqRaw.data(), rows, cols));
    callCount = 0; failOnCall = 1;
    CHECK(!ggml_backend_spurs_set_tensor_q4(&ctx, 1u, 0u, f32Raw.data(), rows, cols));
    CHECK(ctx.tensorFormats.find(TensorKey{1u, 0u}) == ctx.tensorFormats.end());

    // 3. Seed Q4_K, then fail multi-chunk Q6_K upload on chunk 2 -> stale Q4_K erased before chunk failure; retry succeeds
    failOnCall = 0;
    CHECK(ggml_backend_spurs_set_tensor_kquant(&ctx, 1u, 0u, 12u, kqRaw.data(), rows, cols));
    CHECK(resolve_quant_desc(&ctx, TensorKey{1u, 0u}, cols).qtype == 2u);
    callCount = 0; failOnCall = 2;
    CHECK(!ggml_backend_spurs_set_tensor_kquant(&ctx, 1u, 0u, 14u, bigQ6k.data(), bigRows, cols));
    CHECK(ctx.tensorFormats.find(TensorKey{1u, 0u}) == ctx.tensorFormats.end());
    failOnCall = 0;
    CHECK(ggml_backend_spurs_set_tensor_kquant(&ctx, 1u, 0u, 14u, bigQ6k.data(), bigRows, cols));
    CHECK(resolve_quant_desc(&ctx, TensorKey{1u, 0u}, cols).qtype == 3u);

    _aligned_free(ctx.staging);
    std::printf("[PASS] Gate 1 test_format_metadata\n");
    return 0;
}
