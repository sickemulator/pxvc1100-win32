#include "../include/pxvc_transport.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <vector>

using namespace pxvc;

static double now_ms() {
    static LARGE_INTEGER freq = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f; }();
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return (double(t.QuadPart) * 1000.0) / double(freq.QuadPart);
}

static inline uint32_t f2be(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline uint32_t q4_row_stride(uint32_t n) {
    uint32_t sb = ((n >> 5) * 4u + 15u) & ~15u;
    return (sb + (n >> 1) + 127u) & ~127u;
}

int main() {
    Device dev;
    if (!dev.open() || !dev.boot_if_needed()) { std::printf("Open/boot failed\n"); return 1; }
    SpursCmd conn{}; conn.op = SP3_SESSION_CONNECT; conn.len = 4;
    if (dev.cmd(conn) != 0) { std::printf("Session connect failed\n"); return 1; }

    constexpr uint32_t rwAttr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
    constexpr uint32_t rwMap  = SP3_MAP_READ | SP3_MAP_WRITE;
    constexpr int NUM_SPE = 4;
    constexpr uint32_t N = 768, D = 2048, MAX_M = 32;

    std::ifstream ef(pxvc::resolve_asset((argc > 1) ? argv[1] : "", "SPURS_ELF_PATH", "spu", "llama_matmul_q4.elf"), std::ios::binary);
    std::vector<uint8_t> elf((std::istreambuf_iterator<char>(ef)), std::istreambuf_iterator<char>());
    XdrBuffer prog{}, xdrW{}, xdrJob{}, xdrY{}, xdrStat{};
    dev.alloc_xdr(uint32_t(elf.size()), SP3_SPE_MAPPED(SP3_R) | SP3_HOST(SP3_R | SP3_W | SP3_X), SP3_MAP_READ, prog);
    void* pDma = _aligned_malloc(prog.size, XFER_ALIGN);
    std::memset(pDma, 0, prog.size); std::memcpy(pDma, elf.data(), elf.size());
    dev.xfer(prog.mem, 0, pDma, prog.size, true); _aligned_free(pDma);

    uint32_t stride = q4_row_stride(N);
    uint32_t wBytes = D * stride;
    dev.alloc_xdr(wBytes, rwAttr, rwMap, xdrW);
    uint8_t* wDma = static_cast<uint8_t*>(_aligned_malloc(wBytes, XFER_ALIGN));
    std::memset(wDma, 0, wBytes);
    uint32_t numBlocks = N >> 5, sb = (numBlocks * 4u + 15u) & ~15u;
    for (uint32_t r = 0; r < D; ++r) {
        uint8_t* row = wDma + r * stride;
        for (uint32_t b = 0; b < numBlocks; ++b) {
            put_be32(row + b * 4, f2be(0.05f * float((r + b) % 7 + 1)));
            for (uint32_t k = 0; k < 16; ++k) row[sb + b * 16 + k] = uint8_t(((r + k) & 0x0F) | (((r + k + 3) & 0x0F) << 4));
        }
    }
    dev.xfer(xdrW.mem, 0, wDma, wBytes, true); _aligned_free(wDma);

    uint32_t xStride = (N * 4u + 127u) & ~127u;
    uint32_t yStride = (D * 4u + 127u) & ~127u;
    uint32_t jobInBytes = MAX_M * xStride;
    dev.alloc_xdr(jobInBytes + NUM_SPE * 128, rwAttr, rwMap, xdrJob);
    dev.alloc_xdr(MAX_M * yStride, rwAttr, rwMap, xdrY);
    dev.alloc_xdr(NUM_SPE * 128, rwAttr, rwMap, xdrStat);

    uint8_t* dmaJob  = static_cast<uint8_t*>(_aligned_malloc(xdrJob.size, XFER_ALIGN));
    uint8_t* dmaY    = static_cast<uint8_t*>(_aligned_malloc(xdrY.size, XFER_ALIGN));
    uint8_t* dmaStat = static_cast<uint8_t*>(_aligned_malloc(xdrStat.size, XFER_ALIGN));
    std::memset(dmaJob, 0, xdrJob.size); std::memset(dmaStat, 0, xdrStat.size);
    dev.xfer(xdrJob.mem, 0, dmaJob, xdrJob.size, true);
    dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, true);

    uint32_t threads[NUM_SPE]{};
    for (int i = 0; i < NUM_SPE; ++i) {
        SpursCmd tc{}; tc.op = SP3_THREAD_CREATE; tc.len = 0xa0;
        put_be32(tc.data + 0x00, SP3_HOST(SP3_R | SP3_W | SP3_X));
        put_be32(tc.data + 0x1c, 12); put_be32(tc.data + 0x20, prog.ea);
        put_be32(tc.data + 0x24, prog.size);
        dev.cmd(tc); threads[i] = be32(tc.data);
        SpursCmd tr{}; tr.op = SP3_THREAD_RESUME; tr.len = 0x50;
        put_be32(tr.data + 0x00, threads[i]); put_be32(tr.data + 0x08, 0xFFFFFFFFu); put_be32(tr.data + 0x1c, 0x30);
        put_be32(tr.data + 0x24, xdrJob.ea + jobInBytes + i * 128);
        put_be32(tr.data + 0x28, xdrStat.ea + i * 128); put_be32(tr.data + 0x2c, uint32_t(i));
        dev.cmd(tr);
    }

    uint32_t seq = 0;
    std::vector<float> hostX(MAX_M * N);
    for (size_t i = 0; i < hostX.size(); ++i) hostX[i] = std::sin(float(i) * 0.013f);

    auto run_ubatch = [&](uint32_t M, std::vector<float>& outY) {
        for (uint32_t t = 0; t < M; ++t) {
            auto* dst = reinterpret_cast<uint32_t*>(dmaJob + t * xStride);
            const auto* src = reinterpret_cast<const uint32_t*>(hostX.data() + t * N);
            for (uint32_t c = 0; c < N; ++c) dst[c] = _byteswap_ulong(src[c]);
        }
        dev.xfer(xdrJob.mem, 0, dmaJob, M * xStride, true);
        for (uint32_t t0 = 0; t0 < M; t0 += 4u) {
            uint32_t curM = std::min(4u, M - t0);
            ++seq;
            uint32_t rowsPerSpe = D / NUM_SPE;
            for (int i = 0; i < NUM_SPE; ++i) {
                uint8_t* slot = dmaJob + jobInBytes + i * 128;
                put_be32(slot + 0,  seq); put_be32(slot + 4, 6u); put_be32(slot + 8, xdrW.ea);
                put_be32(slot + 12, xdrJob.ea + t0 * xStride);
                put_be32(slot + 16, xdrY.ea + t0 * yStride);
                put_be32(slot + 20, N); put_be32(slot + 24, uint32_t(i) * rowsPerSpe);
                put_be32(slot + 28, rowsPerSpe); put_be32(slot + 32, stride);
                put_be32(slot + 36, curM); put_be32(slot + 40, yStride);
            }
            dev.xfer(xdrJob.mem, jobInBytes, dmaJob + jobInBytes, NUM_SPE * 128, true);
            for (int p = 0; p < 3000; ++p) _mm_pause();
            while (true) {
                dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false);
                bool done = true;
                for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128) != seq) { done = false; break; }
                if (done) break;
                for (int p = 0; p < 1500; ++p) _mm_pause();
            }
        }
        dev.xfer(xdrY.mem, 0, dmaY, M * yStride, false);
        outY.resize(M * D);
        for (uint32_t t = 0; t < M; ++t) {
            const auto* src = reinterpret_cast<const uint32_t*>(dmaY + t * yStride);
            auto* dst = reinterpret_cast<uint32_t*>(outY.data() + t * D);
            for (uint32_t r = 0; r < D; ++r) dst[r] = _byteswap_ulong(src[r]);
        }
    };

    // 1. Verify bit-exact parity: 4x (M=1) vs 1x (M=4)
    std::vector<float> yM4, yRef(4 * D);
    run_ubatch(4, yM4);
    for (uint32_t t = 0; t < 4; ++t) {
        std::vector<float> singleX(hostX.begin() + t * N, hostX.begin() + (t + 1) * N);
        std::swap_ranges(hostX.begin(), hostX.begin() + N, singleX.begin());
        std::vector<float> y1; run_ubatch(1, y1);
        std::swap_ranges(hostX.begin(), hostX.begin() + N, singleX.begin());
        std::memcpy(yRef.data() + t * D, y1.data(), D * 4);
    }
    float maxDiff = 0.0f;
    for (size_t i = 0; i < yM4.size(); ++i) maxDiff = std::max(maxDiff, std::fabs(yM4[i] - yRef[i]));
    std::printf("Parity check (M=4 tiled GEMM vs 4x M=1 GEMV): max |diff| = %.6f\n\n", maxDiff);

    // 2. Benchmark prefill throughput across ubatch sizes M = 1, 4, 16, 32
    constexpr int ITERS = 40;
    for (uint32_t M : {1u, 4u, 16u, 32u}) {
        std::vector<float> outY;
        run_ubatch(M, outY); // warmup
        double t0 = now_ms();
        for (int it = 0; it < ITERS; ++it) run_ubatch(M, outY);
        double ms = now_ms() - t0;
        double tokPerSec = (double(ITERS) * M) / (ms / 1000.0);
        double gflops = (2.0 * double(N) * double(D) * double(M) * ITERS) / (ms * 1e6);
        std::printf("ubatch M=%2u | %d calls in %7.2f ms | %8.1f token-matmuls/s | %5.2f GFLOP/s\n",
                    M, ITERS, ms, tokPerSec, gflops);
    }

    ++seq;
    for (int i = 0; i < NUM_SPE; ++i) {
        uint8_t* slot = dmaJob + jobInBytes + i * 128;
        put_be32(slot + 0, seq); put_be32(slot + 4, 2u);
    }
    dev.xfer(xdrJob.mem, jobInBytes, dmaJob + jobInBytes, NUM_SPE * 128, true);
    for (int i = 0; i < NUM_SPE; ++i) {
        SpursCmd tw{}; tw.op = SP3_THREAD_WAIT; tw.len = 4; put_be32(tw.data, threads[i]); dev.cmd(tw);
        dev.cmd_words(SP3_THREAD_DELETE, &threads[i], 1, 4);
    }
    _aligned_free(dmaJob); _aligned_free(dmaY); _aligned_free(dmaStat);
    dev.free_xdr(xdrStat); dev.free_xdr(xdrY); dev.free_xdr(xdrJob); dev.free_xdr(xdrW); dev.free_xdr(prog);
    return 0;
}

