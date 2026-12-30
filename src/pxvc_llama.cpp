// ============================================================================
// PART 1: Headers, Config Structs & Endian/Timer Helpers
// ============================================================================
#include "../include/pxvc_transport.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <fstream>
#include <string>
#include <vector>

using namespace pxvc;

struct Config {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
};

struct HostWeights {
    std::vector<float> token_embedding_table;
    std::vector<float> rms_att_weight;
    std::vector<float> rms_ffn_weight;
    std::vector<float> rms_final_weight;
};

struct XdrWeightOffsets {
    uint32_t wq;
    uint32_t wk;
    uint32_t wv;
    uint32_t wo;
    uint32_t w1;
    uint32_t w2;
    uint32_t w3;
    uint32_t wcls;
};

static inline uint32_t f2be(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float be2f(const void* p) {
    uint32_t u = be32(p);
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static double now_ms() {
    static LARGE_INTEGER freq = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double(t.QuadPart) * 1000.0) / double(freq.QuadPart);
}

// ============================================================================
// PART 2: Persistent 4-SPE Matrix-Vector Multiplication Pool (FP32 + Q8 + Q4)
// ============================================================================
static double now_ms();

class SpuMatmulPool {
public:
    struct Timing {
        double submit_ms = 0.0;
        double wait_ms = 0.0;
        double retrieve_ms = 0.0;
        uint64_t calls = 0;
        uint64_t polls = 0;
    } timing;
    enum class QuantMode { FP32 = 0, Q8 = 1, Q4 = 2 };

    static constexpr int NUM_SPE = 4;
    static constexpr uint32_t CTRL_BYTES = NUM_SPE * 128; // 512 bytes
    Device& dev;
    XdrBuffer prog{}, xdrW{}, xdrJob{}, xdrY{}, xdrStat{}, xdrScratch{}, xdrNorm{}, xdrRes{};
    uint32_t threads[NUM_SPE]{};
    uint8_t* dmaJob     = nullptr;
    uint8_t* dmaY       = nullptr;
    uint8_t* dmaStat    = nullptr;
    uint32_t seq        = 0;
    uint32_t maxInBytes = 0;
    QuantMode qmode     = QuantMode::FP32;

    explicit SpuMatmulPool(Device& d) : dev(d) {}

    ~SpuMatmulPool() {
        shutdown();
        if (dmaJob)  _aligned_free(dmaJob);
        if (dmaY)    _aligned_free(dmaY);
        if (dmaStat) _aligned_free(dmaStat);
        dev.free_xdr(xdrRes); dev.free_xdr(xdrNorm); dev.free_xdr(xdrScratch); dev.free_xdr(xdrStat);
        dev.free_xdr(xdrY);
        dev.free_xdr(xdrJob);
        dev.free_xdr(xdrW);
        dev.free_xdr(prog);
    }

    static uint32_t q8_row_stride(uint32_t n) {
        uint32_t scalesBytes = ((n >> 5) * 4u + 15u) & ~15u;
        return (scalesBytes + n + 127u) & ~127u;
    }

    static uint32_t q4_row_stride(uint32_t n) {
        uint32_t scalesBytes = ((n >> 5) * 4u + 15u) & ~15u;
        return (scalesBytes + (n >> 1) + 127u) & ~127u;
    }

    uint32_t row_stride(uint32_t n) const {
        if (qmode == QuantMode::Q8) return q8_row_stride(n);
        if (qmode == QuantMode::Q4) return q4_row_stride(n);
        return n * sizeof(float);
    }

    static void quantize_append_q8(std::vector<uint8_t>& arena, const float* src, uint32_t rows, uint32_t cols) {
        uint32_t numBlocks   = cols >> 5;
        uint32_t scalesBytes = (numBlocks * 4u + 15u) & ~15u;
        uint32_t stride      = q8_row_stride(cols);
        size_t start         = arena.size();
        arena.resize(start + size_t(rows) * stride, 0);

        for (uint32_t r = 0; r < rows; ++r) {
            const float* wRow = src + size_t(r) * cols;
            uint8_t* dstRow   = arena.data() + start + size_t(r) * stride;
            int8_t* qDst      = reinterpret_cast<int8_t*>(dstRow + scalesBytes);

            for (uint32_t b = 0; b < numBlocks; ++b) {
                const float* blk = wRow + b * 32;
                float amax = 0.0f;
                for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(blk[k]));
                float scale = amax / 127.0f;
                float inv   = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                put_be32(dstRow + b * 4, f2be(scale));
                for (int k = 0; k < 32; ++k) {
                    int v = int(std::lrintf(blk[k] * inv));
                    qDst[b * 32 + k] = int8_t(std::clamp(v, -127, 127));
                }
            }
        }
    }

    static void quantize_append_q4(std::vector<uint8_t>& arena, const float* src, uint32_t rows, uint32_t cols) {
        uint32_t numBlocks   = cols >> 5;
        uint32_t scalesBytes = (numBlocks * 4u + 15u) & ~15u;
        uint32_t stride      = q4_row_stride(cols);
        size_t start         = arena.size();
        arena.resize(start + size_t(rows) * stride, 0);

        for (uint32_t r = 0; r < rows; ++r) {
            const float* wRow = src + size_t(r) * cols;
            uint8_t* dstRow   = arena.data() + start + size_t(r) * stride;
            uint8_t* qDst     = dstRow + scalesBytes;

            for (uint32_t b = 0; b < numBlocks; ++b) {
                const float* blk = wRow + b * 32;
                float amax = 0.0f;
                for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(blk[k]));
                float scale = amax / 7.0f;
                float inv   = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                put_be32(dstRow + b * 4, f2be(scale));
                for (int k = 0; k < 16; ++k) {
                    int lo = std::clamp(int(std::lrintf(blk[2 * k]     * inv)), -8, 7) & 0x0F;
                    int hi = std::clamp(int(std::lrintf(blk[2 * k + 1] * inv)), -8, 7) & 0x0F;
                    qDst[b * 16 + k] = uint8_t(lo | (hi << 4));
                }
            }
        }
    }

    bool init(const char* elfPath, const std::vector<uint8_t>& bigWBytes, uint32_t maxInDim, uint32_t maxOutDim) {
        constexpr uint32_t rwAttr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
        constexpr uint32_t rwMap  = SP3_MAP_READ | SP3_MAP_WRITE;

        std::ifstream ef(elfPath, std::ios::binary);
        if (!ef) return false;
        std::vector<uint8_t> elf((std::istreambuf_iterator<char>(ef)), std::istreambuf_iterator<char>());

        if (dev.alloc_xdr(uint32_t(elf.size()),
                          SP3_SPE_MAPPED(SP3_R) | SP3_HOST(SP3_R | SP3_W | SP3_X),
                          SP3_MAP_READ, prog) != 0) return false;
        void* elfDma = _aligned_malloc(prog.size, XFER_ALIGN);
        std::memset(elfDma, 0, prog.size);
        std::memcpy(elfDma, elf.data(), elf.size());
        int rc = dev.xfer(prog.mem, 0, elfDma, prog.size, true);
        _aligned_free(elfDma);
        if (rc != 0) return false;

        if (dev.alloc_xdr(uint32_t(bigWBytes.size()), rwAttr, rwMap, xdrW) != 0) return false;
        maxInBytes = ((2u * maxInDim * sizeof(float)) + 127u) & ~127u;
        if (dev.alloc_xdr(maxInBytes + CTRL_BYTES, rwAttr, rwMap, xdrJob) != 0) return false;
        if (dev.alloc_xdr(maxOutDim * sizeof(float), rwAttr, rwMap, xdrY) != 0) return false;
        if (dev.alloc_xdr(NUM_SPE * 128, rwAttr, rwMap, xdrStat) != 0) return false;
        if (dev.alloc_xdr(32768u, rwAttr, rwMap, xdrScratch) != 0) return false;
        {   // zero scratch + barrier slots so stale XDR contents can never look like a barrier tag
            void* z = _aligned_malloc(xdrScratch.size, XFER_ALIGN);
            if (!z) return false;
            std::memset(z, 0, xdrScratch.size);
            int zrc = dev.xfer(xdrScratch.mem, 0, z, xdrScratch.size, true);
            _aligned_free(z);
            if (zrc != 0) return false;
        }

        void* dmaW = _aligned_malloc(xdrW.size, XFER_ALIGN);
        std::memset(dmaW, 0, xdrW.size);
        std::memcpy(dmaW, bigWBytes.data(), bigWBytes.size());
        constexpr uint32_t CHUNK = 1024u * 1024u;
        for (uint32_t off = 0; off < xdrW.size; off += CHUNK) {
            uint32_t len = std::min(CHUNK, xdrW.size - off);
            if (dev.xfer(xdrW.mem, off, static_cast<uint8_t*>(dmaW) + off, len, true) != 0) {
                _aligned_free(dmaW);
                return false;
            }
        }
        _aligned_free(dmaW);

        dmaJob  = static_cast<uint8_t*>(_aligned_malloc(xdrJob.size, XFER_ALIGN));
        dmaY    = static_cast<uint8_t*>(_aligned_malloc(xdrY.size, XFER_ALIGN));
        dmaStat = static_cast<uint8_t*>(_aligned_malloc(xdrStat.size, XFER_ALIGN));
        std::memset(dmaJob,  0, xdrJob.size);
        std::memset(dmaStat, 0, xdrStat.size);
        dev.xfer(xdrJob.mem,  0, dmaJob,  xdrJob.size,  true);
        dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, true);

        for (int i = 0; i < NUM_SPE; ++i) {
            SpursCmd tCreate{};
            tCreate.op  = SP3_THREAD_CREATE;
            tCreate.len = 0xa0;
            put_be32(tCreate.data + 0x00, SP3_HOST(SP3_R | SP3_W | SP3_X));
            put_be32(tCreate.data + 0x1c, 12);
            put_be32(tCreate.data + 0x20, prog.ea);
            put_be32(tCreate.data + 0x24, prog.size);
            put_be32(tCreate.data + 0x28, 0);
            if (dev.cmd(tCreate) != 0) return false;
            threads[i] = be32(tCreate.data);

            SpursCmd tRun{};
            tRun.op  = SP3_THREAD_RESUME;
            tRun.len = 0x50;
            put_be32(tRun.data + 0x00, threads[i]);
            put_be32(tRun.data + 0x04, 0);
            put_be32(tRun.data + 0x08, 0xFFFFFFFFu);
            put_be32(tRun.data + 0x1c, 0x30);
            put_be32(tRun.data + 0x24, xdrJob.ea + maxInBytes + i * 128);
            put_be32(tRun.data + 0x28, xdrStat.ea + i * 128);
            put_be32(tRun.data + 0x2c, uint32_t(i));
            if (dev.cmd(tRun) != 0) return false;
        }
        return true;
    }

    void matmul(float* y, uint32_t wByteOffset, const float* x, uint32_t n, uint32_t d) {
        uint32_t xBytes        = n * sizeof(float);
        uint32_t xBytesAligned = (xBytes + 127u) & ~127u;
        uint32_t yBytes        = d * sizeof(float);
        uint32_t xOff          = maxInBytes - xBytesAligned;

        for (uint32_t i = 0; i < n; ++i) put_be32(dmaJob + xOff + i * 4, f2be(x[i]));

        ++seq;
        uint32_t rowsPerSpe = d / NUM_SPE;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaJob + maxInBytes + i * 128;
            put_be32(slot + 0,  seq);
            put_be32(slot + 4,  1u);
            put_be32(slot + 8,  xdrW.ea + wByteOffset);
            put_be32(slot + 12, xdrJob.ea + xOff);
            put_be32(slot + 16, xdrY.ea);
            put_be32(slot + 20, n);
            put_be32(slot + 24, uint32_t(i) * rowsPerSpe);
            put_be32(slot + 28, rowsPerSpe);
            put_be32(slot + 32, row_stride(n));
        }
        double phaseStart = now_ms();
        dev.xfer(xdrJob.mem, xOff, dmaJob + xOff, xBytesAligned + CTRL_BYTES, true);
        timing.submit_ms += now_ms() - phaseStart;

        phaseStart = now_ms();
        while (true) {
            dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false);
            ++timing.polls;
            bool done = true;
            for (int i = 0; i < NUM_SPE; ++i) {
                if (be32(dmaStat + i * 128) != seq) {
                    done = false;
                    break;
                }
            }
            if (done) break;
            for (int p = 0; p < 1500; ++p) _mm_pause();
        }
        timing.wait_ms += now_ms() - phaseStart;

        phaseStart = now_ms();
        dev.xfer(xdrY.mem, 0, dmaY, yBytes, false);
        timing.retrieve_ms += now_ms() - phaseStart;
        ++timing.calls;
        for (uint32_t r = 0; r < d; ++r) y[r] = be2f(dmaY + r * 4);
    }

    bool upload_ffn_norms(const std::vector<float>& norms) {
        uint32_t bytes = uint32_t(norms.size() * sizeof(float));
        if (dev.alloc_xdr(bytes, SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X), SP3_MAP_READ | SP3_MAP_WRITE, xdrNorm) != 0) return false;
        void* dma = _aligned_malloc(xdrNorm.size, XFER_ALIGN);
        std::memset(dma, 0, xdrNorm.size);
        for (size_t i = 0; i < norms.size(); ++i) put_be32(static_cast<uint8_t*>(dma) + i * 4, f2be(norms[i]));
        int rc = dev.xfer(xdrNorm.mem, 0, dma, xdrNorm.size, true);
        _aligned_free(dma);
        return rc == 0;
    }

    bool fused_attn_ffn(float* x_inout, const float* x_attn, uint32_t woOff, uint32_t w13Off, uint32_t w2Off,
                        uint32_t normByteOff, uint32_t dim, uint32_t hiddenDim) {
        uint32_t xBytes = dim * sizeof(float), xBytesAligned = (xBytes + 127u) & ~127u;
        uint32_t resOff = maxInBytes - xBytesAligned;
        uint32_t attnOff = resOff - xBytesAligned;
        for (uint32_t i = 0; i < dim; ++i) {
            put_be32(dmaJob + attnOff + i * 4, f2be(x_attn[i]));
            put_be32(dmaJob + resOff  + i * 4, f2be(x_inout[i]));
        }
        ++seq;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaJob + maxInBytes + i * 128;
            put_be32(slot + 0,  seq);
            put_be32(slot + 4,  4u);
            put_be32(slot + 8,  xdrW.ea + woOff);
            put_be32(slot + 12, xdrJob.ea + attnOff);
            put_be32(slot + 16, xdrJob.ea + resOff);
            put_be32(slot + 20, xdrY.ea);
            put_be32(slot + 24, dim);
            put_be32(slot + 28, hiddenDim);
            put_be32(slot + 32, xdrW.ea + w13Off);
            put_be32(slot + 36, xdrW.ea + w2Off);
            put_be32(slot + 40, xdrNorm.ea + normByteOff);
            put_be32(slot + 44, row_stride(dim));
            put_be32(slot + 48, row_stride(hiddenDim));
            put_be32(slot + 52, xdrScratch.ea);
            put_be32(slot + 56, xdrStat.ea);
            put_be32(slot + 60, uint32_t(i));
        }
        double phaseStart = now_ms();
        dev.xfer(xdrJob.mem, attnOff, dmaJob + attnOff, 2u * xBytesAligned + CTRL_BYTES, true);
        timing.submit_ms += now_ms() - phaseStart;
        phaseStart = now_ms();
        while (true) {
            dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false);
            ++timing.polls;
            bool done = true;
            for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128) != seq) { done = false; break; }
            if (done) break;
            for (int p = 0; p < 1500; ++p) _mm_pause();
        }
        timing.wait_ms += now_ms() - phaseStart;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint32_t err = be32(dmaStat + i * 128 + 8);
            if (err != 0u) {
                std::printf("\n[ERR] SPE %d cmd=4 fault: 0x%08X\n", i, err);
                return false;
            }
        }
        phaseStart = now_ms();
        dev.xfer(xdrY.mem, 0, dmaY, xBytes, false);
        timing.retrieve_ms += now_ms() - phaseStart;
        ++timing.calls;
        for (uint32_t r = 0; r < dim; ++r) x_inout[r] = be2f(dmaY + r * 4);
        return true;
    }

    // ---- cmd 5: cross-layer fusion with a device-resident residual stream ----
    static constexpr uint32_t F5_LAYER = 1u;    // Wo + residual + RMSNorm + W1/W3 + W2 + residual (as cmd 4)
    static constexpr uint32_t F5_NEXT = 2u;     // RMSNorm(residual, nextNorm) -> matmul(nextW, nextRows) -> out
    static constexpr uint32_t F5_COPYRES = 4u;  // token start: SPE 0 stores the uploaded x as the residual

    bool alloc_resident(uint32_t dim) {
        constexpr uint32_t rwAttr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
        return dev.alloc_xdr(dim * uint32_t(sizeof(float)), rwAttr, SP3_MAP_READ | SP3_MAP_WRITE, xdrRes) == 0;
    }

    // x_in: token embedding (mode without F5_LAYER) or attention output (mode with F5_LAYER).
    // out: nextRows floats (next layer's QKV, or the logits after the last layer).
    bool fused5(uint32_t mode, const float* x_in, uint32_t woOff, uint32_t w13Off, uint32_t w2Off,
                uint32_t ffnNormByteOff, uint32_t nextNormByteOff, uint32_t nextWOff, uint32_t nextRows,
                uint32_t dim, uint32_t hiddenDim, float* out) {
        uint32_t xBytesAligned = ((dim * uint32_t(sizeof(float))) + 127u) & ~127u;
        uint32_t xOff = maxInBytes - xBytesAligned;
        for (uint32_t i = 0; i < dim; ++i) put_be32(dmaJob + xOff + i * 4, f2be(x_in[i]));
        ++seq;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaJob + maxInBytes + i * 128;
            put_be32(slot + 0,  seq);
            put_be32(slot + 4,  5u);
            put_be32(slot + 8,  xdrW.ea + woOff);
            put_be32(slot + 12, xdrJob.ea + xOff);                                   // attention output
            put_be32(slot + 16, (mode & F5_LAYER) ? xdrRes.ea : (xdrJob.ea + xOff)); // residual source
            put_be32(slot + 20, xdrY.ea);
            put_be32(slot + 24, dim);
            put_be32(slot + 28, hiddenDim);
            put_be32(slot + 32, xdrW.ea + w13Off);
            put_be32(slot + 36, xdrW.ea + w2Off);
            put_be32(slot + 40, xdrNorm.ea + ffnNormByteOff);
            put_be32(slot + 44, row_stride(dim));
            put_be32(slot + 48, row_stride(hiddenDim));
            put_be32(slot + 52, xdrScratch.ea);
            put_be32(slot + 56, 0u);
            put_be32(slot + 60, uint32_t(i));
            put_be32(slot + 64, mode);
            put_be32(slot + 68, xdrNorm.ea + nextNormByteOff);
            put_be32(slot + 72, xdrW.ea + nextWOff);
            put_be32(slot + 76, nextRows);
            put_be32(slot + 80, xdrRes.ea);
        }
        double phaseStart = now_ms();
        if (dev.xfer(xdrJob.mem, xOff, dmaJob + xOff, xBytesAligned + CTRL_BYTES, true) != 0) return false;
        timing.submit_ms += now_ms() - phaseStart;
        phaseStart = now_ms();
        for (int p = 0; p < 3000; ++p) _mm_pause();
        while (true) {
            if (dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false) != 0) return false;
            ++timing.polls;
            bool done = true;
            for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128) != seq) { done = false; break; }
            if (done) break;
            for (int p = 0; p < 1500; ++p) _mm_pause();
        }
        timing.wait_ms += now_ms() - phaseStart;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint32_t err = be32(dmaStat + i * 128 + 8);
            if (err != 0u) {
                std::printf("\n[ERR] SPE %d cmd=5 fault: 0x%08X\n", i, err);
                return false;
            }
        }
        phaseStart = now_ms();
        if (nextRows > 0) {
            uint32_t outBytes = (nextRows * uint32_t(sizeof(float)) + 127u) & ~127u;
            if (dev.xfer(xdrY.mem, 0, dmaY, outBytes, false) != 0) return false;
            for (uint32_t r = 0; r < nextRows; ++r) out[r] = be2f(dmaY + r * 4);
        }
        timing.retrieve_ms += now_ms() - phaseStart;
        ++timing.calls;
        return true;
    }

    void fused_ffn(float* y, uint32_t w13Off, uint32_t w2Off, const float* x, uint32_t dim, uint32_t hiddenDim) {
        uint32_t xBytes = dim * sizeof(float), xBytesAligned = (xBytes + 127u) & ~127u;
        uint32_t yBytes = dim * sizeof(float), xOff = maxInBytes - xBytesAligned;
        for (uint32_t i = 0; i < dim; ++i) put_be32(dmaJob + xOff + i * 4, f2be(x[i]));
        ++seq;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaJob + maxInBytes + i * 128;
            put_be32(slot + 0,  seq);
            put_be32(slot + 4,  3u);
            put_be32(slot + 8,  xdrW.ea + w13Off);
            put_be32(slot + 12, xdrJob.ea + xOff);
            put_be32(slot + 16, xdrY.ea);
            put_be32(slot + 20, dim);
            put_be32(slot + 24, hiddenDim);
            put_be32(slot + 28, xdrW.ea + w2Off);
            put_be32(slot + 32, row_stride(dim));
            put_be32(slot + 36, row_stride(hiddenDim));
            put_be32(slot + 40, xdrScratch.ea);
            put_be32(slot + 44, xdrStat.ea);
            put_be32(slot + 48, uint32_t(i));
        }
        double phaseStart = now_ms();
        dev.xfer(xdrJob.mem, xOff, dmaJob + xOff, xBytesAligned + CTRL_BYTES, true);
        timing.submit_ms += now_ms() - phaseStart;
        phaseStart = now_ms();
        while (true) {
            dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false);
            ++timing.polls;
            bool done = true;
            for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128) != seq) { done = false; break; }
            if (done) break;
            for (int p = 0; p < 1500; ++p) _mm_pause();
        }
        timing.wait_ms += now_ms() - phaseStart;
        phaseStart = now_ms();
        dev.xfer(xdrY.mem, 0, dmaY, yBytes, false);
        timing.retrieve_ms += now_ms() - phaseStart;
        ++timing.calls;
        for (uint32_t r = 0; r < dim; ++r) y[r] = be2f(dmaY + r * 4);
    }

    void shutdown() {
        if (!threads[0]) return;
        ++seq;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaJob + maxInBytes + i * 128;
            put_be32(slot + 0, seq);
            put_be32(slot + 4, 2u);
        }
        dev.xfer(xdrJob.mem, maxInBytes, dmaJob + maxInBytes, CTRL_BYTES, true);
        for (int i = 0; i < NUM_SPE; ++i) {
            SpursCmd tWait{};
            tWait.op  = SP3_THREAD_WAIT;
            tWait.len = 4;
            put_be32(tWait.data + 0x00, threads[i]);
            dev.cmd(tWait);
            dev.cmd_words(SP3_THREAD_DELETE, &threads[i], 1, 4);
            threads[i] = 0;

        }
    }
};



// ============================================================================
// PART 3: SentencePiece BPE Tokenizer & 1D Vector Math (RMSNorm / Softmax)
// ============================================================================
struct Tokenizer {
    std::vector<std::string> vocab;
    std::vector<float> vocab_scores;
    int max_token_length = 0;

    bool load(const char* path, int vocab_size) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        f.read(reinterpret_cast<char*>(&max_token_length), sizeof(int));
        vocab.resize(vocab_size);
        vocab_scores.resize(vocab_size);
        for (int i = 0; i < vocab_size; ++i) {
            int len = 0;
            f.read(reinterpret_cast<char*>(&vocab_scores[i]), sizeof(float));
            f.read(reinterpret_cast<char*>(&len), sizeof(int));
            vocab[i].resize(len);
            f.read(&vocab[i][0], len);
        }
        return true;
    }

    int str_lookup(const std::string& s) const {
        for (int i = 0; i < int(vocab.size()); ++i) {
            if (vocab[i] == s) return i;
        }
        return -1;
    }

     std::vector<int> encode(const std::string& text) const {
     int uTok = str_lookup("<|user|>"), aTok = str_lookup("<|assistant|>"), eTok = str_lookup("<|end|>");
     bool isChat = (uTok != -1 && aTok != -1 && eTok != -1);

     std::vector<int> tokens;
     if (!isChat) tokens.push_back(1);
     if (!text.empty()) {
         int dummy = str_lookup(" ");
         if (dummy != -1) tokens.push_back(dummy);
     }
     for (size_t i = 0; i < text.size(); ++i) {
         std::string ch(1, text[i]);
         int id = str_lookup(ch);
         if (id != -1) tokens.push_back(id);
     }
     while (true) {
         float best_score = -1e10f;
         int best_id = -1;
         int best_idx = -1;
         for (size_t i = 0; i + 1 < tokens.size(); ++i) {
             std::string merged = vocab[tokens[i]] + vocab[tokens[i + 1]];
             int id = str_lookup(merged);
             if (id != -1 && vocab_scores[id] > best_score) {
                 best_score = vocab_scores[id];
                 best_id = id;
                 best_idx = int(i);
             }
         }
         if (best_idx == -1) break;
         tokens[best_idx] = best_id;
         tokens.erase(tokens.begin() + best_idx + 1);
     }
     if (isChat) {
         tokens.insert(tokens.begin(), uTok);
         tokens.push_back(eTok);
         tokens.push_back(aTok);
     }
     return tokens;
 }
};

static void rmsnorm(float* o, const float* x, const float* weight, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; ++j) ss += x[j] * x[j];
    ss /= float(size);
    ss += 1e-5f;
    ss = 1.0f / std::sqrt(ss);
    for (int j = 0; j < size; ++j) o[j] = weight[j] * (ss * x[j]);
}

static void softmax(float* x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; ++i) x[i] /= sum;
}

// ============================================================================
// PART 4: Model Loading (FP32, Q8_0, or Q4_0 Quantized) & Pool Initialization
// ============================================================================
static std::string resolve_repo_asset(const std::string& explicitPath, const char* envVar, const char* subDir, const char* fileName) {
    auto exists = [](const std::string& p) -> bool {
        if (p.empty()) return false;
        std::ifstream f(p, std::ios::binary);
        return f.good();
    };
    if (exists(explicitPath)) return explicitPath;
    if (envVar) {
        if (const char* ev = std::getenv(envVar)) {
            if (exists(ev)) return ev;
        }
    }
    char exeBuf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameA(nullptr, exeBuf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        std::string exeDir(exeBuf, len);
        size_t slash = exeDir.find_last_of("\\/");
        if (slash != std::string::npos) {
            exeDir.resize(slash);
            std::string candSub = exeDir + "\\" + subDir + "\\" + fileName;
            if (exists(candSub)) return candSub;
            std::string candFlat = exeDir + "\\" + fileName;
            if (exists(candFlat)) return candFlat;
        }
    }
    std::string relSub = std::string(subDir) + "\\" + fileName;
    if (exists(relSub)) return relSub;
    return relSub;
}
int main(int argc, char** argv) {
    std::string modelArg, tokArg, customElf;
    std::string promptStr = "Once upon a time";
    int steps = 64;
    float temp = 0.0f;
    uint64_t rngState = 42ULL;
    SpuMatmulPool::QuantMode qmode = SpuMatmulPool::QuantMode::FP32;
    bool useFused4 = false;
    bool useFused5 = false;
    bool useHostWcls = false;

    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--q8") {
            qmode = SpuMatmulPool::QuantMode::Q8;
        } else if (flag == "--q4") {
            qmode = SpuMatmulPool::QuantMode::Q4;
        } else if (flag == "--fused4") {
            qmode = SpuMatmulPool::QuantMode::Q4;
            useFused4 = true;
        } else if (flag == "--host-wcls") {
            useHostWcls = true;
        } else if (flag == "--fused5") {
            qmode = SpuMatmulPool::QuantMode::Q4;
            useFused5 = true;
        } else if (i + 1 < argc) {
            if      (flag == "-m") modelArg  = argv[++i];
            else if (flag == "-z") tokArg    = argv[++i];
            else if (flag == "--elf") customElf = argv[++i];
            else if (flag == "-i") promptStr = argv[++i];
            else if (flag == "-n") steps     = std::atoi(argv[++i]);
            else if (flag == "-t") temp      = float(std::atof(argv[++i]));
            else if (flag == "-s") rngState  = uint64_t(std::atoll(argv[++i]));
        }
    }

    std::string modelStr = resolve_repo_asset(modelArg, nullptr, "models", "stories15M.bin");
    std::string tokStr   = resolve_repo_asset(tokArg,   nullptr, "models", "tokenizer.bin");
    const char* modelPath = modelStr.c_str();
    const char* tokPath   = tokStr.c_str();
    std::ifstream mf(modelPath, std::ios::binary);
    if (!mf) {
        std::printf("Cannot open %s\n", modelPath);
        return 1;
    }

    Config cfg{};
    if (!mf.read(reinterpret_cast<char*>(&cfg), sizeof(cfg))) {
        std::printf("ERROR: Truncated model header in %s\n", modelPath);
        return 1;
    }
    if (cfg.dim <= 0 || cfg.dim > 16384 ||
        cfg.hidden_dim <= 0 || cfg.hidden_dim > 65536 ||
        cfg.n_layers <= 0 || cfg.n_layers > 256 ||
        cfg.n_heads <= 0 || cfg.n_heads > 256 ||
        cfg.n_kv_heads <= 0 || cfg.n_kv_heads > cfg.n_heads ||
        (cfg.dim % cfg.n_heads) != 0 ||
        (cfg.n_heads % cfg.n_kv_heads) != 0 ||
        cfg.vocab_size == 0 || cfg.vocab_size == INT32_MIN ||
        std::abs(cfg.vocab_size) > 1000000 ||
        cfg.seq_len <= 0 || cfg.seq_len > 131072) {
        std::printf("ERROR: Invalid model config in %s (dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq=%d)\n",
                    modelPath, cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.vocab_size, cfg.seq_len);
        return 1;
    }
    bool shared_weights = cfg.vocab_size > 0;
    cfg.vocab_size = std::abs(cfg.vocab_size);
    int kv_dim = (cfg.dim / cfg.n_heads) * cfg.n_kv_heads;
    int head_size = cfg.dim / cfg.n_heads;

    HostWeights hw;
    hw.token_embedding_table.resize(size_t(cfg.vocab_size) * cfg.dim);
    hw.rms_att_weight.resize(size_t(cfg.n_layers) * cfg.dim);
    hw.rms_ffn_weight.resize(size_t(cfg.n_layers) * cfg.dim);
    hw.rms_final_weight.resize(cfg.dim);

    mf.read(reinterpret_cast<char*>(hw.token_embedding_table.data()), hw.token_embedding_table.size() * 4);
    mf.read(reinterpret_cast<char*>(hw.rms_att_weight.data()),        hw.rms_att_weight.size() * 4);

    size_t wq_layer = size_t(cfg.dim) * cfg.dim;
    size_t wk_layer = size_t(cfg.dim) * kv_dim;
    std::vector<float> tmpWq(size_t(cfg.n_layers) * wq_layer);
    std::vector<float> tmpWk(size_t(cfg.n_layers) * wk_layer);
    std::vector<float> tmpWv(size_t(cfg.n_layers) * wk_layer);
    std::vector<float> tmpWo(size_t(cfg.n_layers) * wq_layer);
    mf.read(reinterpret_cast<char*>(tmpWq.data()), tmpWq.size() * 4);
    mf.read(reinterpret_cast<char*>(tmpWk.data()), tmpWk.size() * 4);
    mf.read(reinterpret_cast<char*>(tmpWv.data()), tmpWv.size() * 4);
    mf.read(reinterpret_cast<char*>(tmpWo.data()), tmpWo.size() * 4);

    mf.read(reinterpret_cast<char*>(hw.rms_ffn_weight.data()), hw.rms_ffn_weight.size() * 4);

    size_t w1_layer = size_t(cfg.hidden_dim) * cfg.dim;
    size_t w2_layer = size_t(cfg.dim) * cfg.hidden_dim;
    std::vector<float> tmpW1(size_t(cfg.n_layers) * w1_layer);
    std::vector<float> tmpW2(size_t(cfg.n_layers) * w2_layer);
    std::vector<float> tmpW3(size_t(cfg.n_layers) * w1_layer);
    mf.read(reinterpret_cast<char*>(tmpW1.data()), tmpW1.size() * 4);
    mf.read(reinterpret_cast<char*>(tmpW2.data()), tmpW2.size() * 4);
    mf.read(reinterpret_cast<char*>(tmpW3.data()), tmpW3.size() * 4);

    mf.read(reinterpret_cast<char*>(hw.rms_final_weight.data()), hw.rms_final_weight.size() * 4);
    mf.seekg(size_t(cfg.seq_len) * head_size * sizeof(float), std::ios::cur);

    std::vector<float> tmpWcls;
    if (!shared_weights) {
        tmpWcls.resize(size_t(cfg.vocab_size) * cfg.dim);
        mf.read(reinterpret_cast<char*>(tmpWcls.data()), tmpWcls.size() * 4);
    }

    // Pack weights into bigWBytes (Q4_0, Q8_0, or big-endian FP32)
    std::vector<uint8_t> bigWBytes;
    auto pack_matrix = [&](const float* src, uint32_t rows, uint32_t cols) {
        if (qmode == SpuMatmulPool::QuantMode::Q4) {
            SpuMatmulPool::quantize_append_q4(bigWBytes, src, rows, cols);
        } else if (qmode == SpuMatmulPool::QuantMode::Q8) {
            SpuMatmulPool::quantize_append_q8(bigWBytes, src, rows, cols);
        } else {
            size_t count = size_t(rows) * cols;
            size_t start = bigWBytes.size();
            bigWBytes.resize(start + count * 4);
            for (size_t i = 0; i < count; ++i) {
                put_be32(bigWBytes.data() + start + i * 4, f2be(src[i]));
            }
        }
    };

    XdrWeightOffsets off{};
    off.wq = uint32_t(bigWBytes.size());
    for (int l = 0; l < cfg.n_layers; ++l) {
        pack_matrix(tmpWq.data() + l * wq_layer, cfg.dim,    cfg.dim);
        pack_matrix(tmpWk.data() + l * wk_layer, kv_dim,     cfg.dim);
        pack_matrix(tmpWv.data() + l * wk_layer, kv_dim,     cfg.dim);
    }
    uint32_t qkv_stride_bytes = uint32_t((bigWBytes.size() - off.wq) / cfg.n_layers);

    off.wo = uint32_t(bigWBytes.size());
    pack_matrix(tmpWo.data(), uint32_t(cfg.n_layers * cfg.dim), cfg.dim);

    off.w1 = uint32_t(bigWBytes.size());
    for (int l = 0; l < cfg.n_layers; ++l) {
        pack_matrix(tmpW1.data() + l * w1_layer, cfg.hidden_dim, cfg.dim);
        pack_matrix(tmpW3.data() + l * w1_layer, cfg.hidden_dim, cfg.dim);
    }
    uint32_t w13_stride_bytes = uint32_t((bigWBytes.size() - off.w1) / cfg.n_layers);

    off.w2 = uint32_t(bigWBytes.size());
    pack_matrix(tmpW2.data(), uint32_t(cfg.n_layers * cfg.dim), cfg.hidden_dim);

    const float* wclsSrc = shared_weights ? hw.token_embedding_table.data() : tmpWcls.data();
    if (!useHostWcls) {
        off.wcls = uint32_t(bigWBytes.size());
        pack_matrix(wclsSrc, cfg.vocab_size, cfg.dim);
    }

    Tokenizer tok;
    if (!tok.load(tokPath, cfg.vocab_size)) {
        std::printf("Cannot open %s\n", tokPath);
        return 1;
    }

    Device dev;
    if (!dev.open() || !dev.boot_if_needed()) {
        std::printf("PxVC1100 open/boot failed\n");
        return 1;
    }
    SpursCmd conn{};
    conn.op = SP3_SESSION_CONNECT;
    conn.len = 4;
    if (dev.cmd(conn) != 0) {
        std::printf("SP3_SESSION_CONNECT failed\n");
        return 1;
    }

    SpuMatmulPool pool(dev);
    pool.qmode = qmode;
    const char* defaultElf = (qmode == SpuMatmulPool::QuantMode::Q4) ? "llama_matmul_q4.elf"
                           : (qmode == SpuMatmulPool::QuantMode::Q8) ? "llama_matmul_q8.elf" : "llama_matmul.elf";
    std::string elfStr = resolve_repo_asset(customElf, "SPURS_ELF_PATH", "spu", defaultElf);
    const char* selectedElf = elfStr.c_str();
    const char* modeLabel   = (qmode == SpuMatmulPool::QuantMode::Q4) ? "Q4_0"
                            : (qmode == SpuMatmulPool::QuantMode::Q8) ? "Q8_0"
                                                                      : "FP32";

    uint32_t maxDim = uint32_t(std::max({cfg.dim + 2 * kv_dim, 2 * cfg.hidden_dim, useHostWcls ? 0 : cfg.vocab_size}));
    if (!pool.init(selectedElf, bigWBytes, uint32_t(std::max(cfg.dim, cfg.hidden_dim)), maxDim)) {
        std::printf("Failed to initialize 4-SPE matmul pool\n");
        return 1;
    }
    if (useFused5) {
        if (((cfg.dim + 2 * kv_dim) & 15) != 0 || (!useHostWcls && (cfg.vocab_size & 15) != 0) || (cfg.dim & 15) != 0 ||
            (cfg.hidden_dim & 15) != 0 || cfg.dim > 2048 || cfg.hidden_dim > 2048 || (!useHostWcls && cfg.vocab_size > 65536)) {
            std::printf("--fused5 needs dim, hidden, dim+2*kv_dim and vocab divisible by 16, dim/hidden <= 2048, vocab <= 65536\n");
            return 1;
        }
        // XDR norm layout (floats): [ffn norms: L*dim | attention norms: L*dim | final norm: dim]
        std::vector<float> allNorms;
        allNorms.reserve(size_t(2 * cfg.n_layers + 1) * cfg.dim);
        allNorms.insert(allNorms.end(), hw.rms_ffn_weight.begin(), hw.rms_ffn_weight.end());
        allNorms.insert(allNorms.end(), hw.rms_att_weight.begin(), hw.rms_att_weight.end());
        allNorms.insert(allNorms.end(), hw.rms_final_weight.begin(), hw.rms_final_weight.end());
        if (!pool.upload_ffn_norms(allNorms) || !pool.alloc_resident(uint32_t(cfg.dim))) {
            std::printf("Failed to upload norms / allocate resident residual\n");
            return 1;
        }
    } else if (useFused4 && !pool.upload_ffn_norms(hw.rms_ffn_weight)) { std::printf("Failed to upload ffn norms\n"); return 1; }
    std::printf("Loaded %.2f MB (%s) weights into XDR DRAM across 4 SPEs.\n",
                double(bigWBytes.size()) / (1024.0 * 1024.0), modeLabel);

    std::vector<float> x(cfg.dim), xb(cfg.dim), xb2(cfg.dim);
    std::vector<float> qkv(cfg.dim + 2 * kv_dim), hb13(2 * cfg.hidden_dim);
    std::vector<float> att(cfg.n_heads * cfg.seq_len), logits(cfg.vocab_size);
    std::vector<float> key_cache(size_t(cfg.n_layers) * cfg.seq_len * kv_dim);
    std::vector<float> value_cache(size_t(cfg.n_layers) * cfg.seq_len * kv_dim);

    uint32_t wo_stride_bytes = uint32_t(cfg.dim) * pool.row_stride(cfg.dim);
    uint32_t w2_stride_bytes = uint32_t(cfg.dim) * pool.row_stride(cfg.hidden_dim);


	auto forward = [&](int token, int pos) -> float* {
        std::memcpy(x.data(), hw.token_embedding_table.data() + size_t(token) * cfg.dim, cfg.dim * sizeof(float));
        int kv_mul = cfg.n_heads / cfg.n_kv_heads;

        for (int l = 0; l < cfg.n_layers; ++l) {
            rmsnorm(xb.data(), x.data(), hw.rms_att_weight.data() + size_t(l) * cfg.dim, cfg.dim);

            uint32_t loff = uint32_t(l) * cfg.seq_len * kv_dim;
            float* k = key_cache.data() + loff + size_t(pos) * kv_dim;
            float* v = value_cache.data() + loff + size_t(pos) * kv_dim;

            pool.matmul(qkv.data(), off.wq + uint32_t(l) * qkv_stride_bytes,
                        xb.data(), cfg.dim, cfg.dim + 2 * kv_dim);
            float* q = qkv.data();
            std::memcpy(k, qkv.data() + cfg.dim,          kv_dim * sizeof(float));
            std::memcpy(v, qkv.data() + cfg.dim + kv_dim, kv_dim * sizeof(float));

            for (int i = 0; i < cfg.dim; i += 2) {
                int head_dim = i % head_size;
                float freq = 1.0f / std::pow(10000.0f, float(head_dim) / float(head_size));
                float val = float(pos) * freq;
                float fcr = std::cos(val);
                float fci = std::sin(val);
                int rotn = (i < kv_dim) ? 2 : 1;
                for (int vec = 0; vec < rotn; ++vec) {
                    float* vptr = (vec == 0) ? q : k;
                    float v0 = vptr[i], v1 = vptr[i + 1];
                    vptr[i]     = v0 * fcr - v1 * fci;
                    vptr[i + 1] = v0 * fci + v1 * fcr;
                }
            }


  	  for (int h = 0; h < cfg.n_heads; ++h) {
                float* qh = q + h * head_size;
                float* atth = att.data() + h * cfg.seq_len;
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = key_cache.data() + loff + size_t(t) * kv_dim + (h / kv_mul) * head_size;
                    float score = 0.0f;
                    for (int i = 0; i < head_size; ++i) score += qh[i] * kh[i];
                    atth[t] = score / std::sqrt(float(head_size));
                }
                softmax(atth, pos + 1);
                float* xbh = xb.data() + h * head_size;
                std::memset(xbh, 0, head_size * sizeof(float));
                for (int t = 0; t <= pos; ++t) {
                    const float* vh = value_cache.data() + loff + size_t(t) * kv_dim + (h / kv_mul) * head_size;
                    float a = atth[t];
                    for (int i = 0; i < head_size; ++i) xbh[i] += a * vh[i];
                }
            }

            if (useFused4) {
                if (!pool.fused_attn_ffn(x.data(), xb.data(),
                                         off.wo + uint32_t(l) * wo_stride_bytes,
                                         off.w1 + uint32_t(l) * w13_stride_bytes,
                                         off.w2 + uint32_t(l) * w2_stride_bytes,
                                         uint32_t(size_t(l) * cfg.dim * sizeof(float)),
                                         cfg.dim, cfg.hidden_dim)) return nullptr;
            } else {
  	    pool.matmul(xb2.data(), off.wo + uint32_t(l) * wo_stride_bytes, xb.data(), cfg.dim, cfg.dim);
            for (int i = 0; i < cfg.dim; ++i) x[i] += xb2[i];

            rmsnorm(xb.data(), x.data(), hw.rms_ffn_weight.data() + size_t(l) * cfg.dim, cfg.dim);
            if (pool.qmode == SpuMatmulPool::QuantMode::Q4) {
                pool.fused_ffn(xb.data(),
                               off.w1 + uint32_t(l) * w13_stride_bytes,
                               off.w2 + uint32_t(l) * w2_stride_bytes,
                               xb.data(), cfg.dim, cfg.hidden_dim);
            } else {
                pool.matmul(hb13.data(), off.w1 + uint32_t(l) * w13_stride_bytes,
                            xb.data(), cfg.dim, 2 * cfg.hidden_dim);
                float* hb  = hb13.data();
                float* hb2 = hb13.data() + cfg.hidden_dim;
                for (int i = 0; i < cfg.hidden_dim; ++i) {
                    float val = hb[i];
                    val *= (1.0f / (1.0f + std::exp(-val)));
                    hb[i] = val * hb2[i];
                }
                pool.matmul(xb.data(), off.w2 + uint32_t(l) * w2_stride_bytes, hb, cfg.hidden_dim, cfg.dim);
            }
            for (int i = 0; i < cfg.dim; ++i) x[i] += xb[i];
            }
        }

        rmsnorm(x.data(), x.data(), hw.rms_final_weight.data(), cfg.dim);
        if (useHostWcls) {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < cfg.vocab_size; ++r) {
                const float* wr = wclsSrc + size_t(r) * cfg.dim;
                float s = 0.0f;
                #pragma omp simd reduction(+:s)
                for (int c = 0; c < cfg.dim; ++c) s += wr[c] * x[c];
                logits[r] = s;
            }
        } else {
            pool.matmul(logits.data(), off.wcls, x.data(), cfg.dim, cfg.vocab_size);
        }
        return logits.data();
    };

    // --fused5: one accelerator dispatch per layer (+1 at token start). The residual stream stays in XDR;
    // the host only does RoPE + attention between dispatches. Same attention code as forward().
    auto forward5 = [&](int token, int pos) -> float* {
        std::memcpy(x.data(), hw.token_embedding_table.data() + size_t(token) * cfg.dim, cfg.dim * sizeof(float));
        int kv_mul = cfg.n_heads / cfg.n_kv_heads;
        const uint32_t qkvRows = uint32_t(cfg.dim + 2 * kv_dim);
        const uint32_t L = uint32_t(cfg.n_layers), D4 = uint32_t(cfg.dim) * 4u;

        // token start: residual := x, then layer 0's attention norm + QKV
        if (!pool.fused5(SpuMatmulPool::F5_NEXT | SpuMatmulPool::F5_COPYRES, x.data(), 0, 0, 0, 0,
                         L * D4, off.wq, qkvRows, uint32_t(cfg.dim), uint32_t(cfg.hidden_dim), qkv.data())) return nullptr;

        for (int l = 0; l < cfg.n_layers; ++l) {
            uint32_t loff = uint32_t(l) * cfg.seq_len * kv_dim;
            float* k = key_cache.data() + loff + size_t(pos) * kv_dim;
            float* v = value_cache.data() + loff + size_t(pos) * kv_dim;
            float* q = qkv.data();
            std::memcpy(k, qkv.data() + cfg.dim,          kv_dim * sizeof(float));
            std::memcpy(v, qkv.data() + cfg.dim + kv_dim, kv_dim * sizeof(float));

            for (int i = 0; i < cfg.dim; i += 2) {
                int head_dim = i % head_size;
                float freq = 1.0f / std::pow(10000.0f, float(head_dim) / float(head_size));
                float val = float(pos) * freq;
                float fcr = std::cos(val);
                float fci = std::sin(val);
                int rotn = (i < kv_dim) ? 2 : 1;
                for (int vec = 0; vec < rotn; ++vec) {
                    float* vptr = (vec == 0) ? q : k;
                    float v0 = vptr[i], v1 = vptr[i + 1];
                    vptr[i]     = v0 * fcr - v1 * fci;
                    vptr[i + 1] = v0 * fci + v1 * fcr;
                }
            }

            for (int h = 0; h < cfg.n_heads; ++h) {
                float* qh = q + h * head_size;
                float* atth = att.data() + h * cfg.seq_len;
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = key_cache.data() + loff + size_t(t) * kv_dim + (h / kv_mul) * head_size;
                    float score = 0.0f;
                    for (int i = 0; i < head_size; ++i) score += qh[i] * kh[i];
                    atth[t] = score / std::sqrt(float(head_size));
                }
                softmax(atth, pos + 1);
                float* xbh = xb.data() + h * head_size;
                std::memset(xbh, 0, head_size * sizeof(float));
                for (int t = 0; t <= pos; ++t) {
                    const float* vh = value_cache.data() + loff + size_t(t) * kv_dim + (h / kv_mul) * head_size;
                    float a = atth[t];
                    for (int i = 0; i < head_size; ++i) xbh[i] += a * vh[i];
                }
            }

            const bool last = (l + 1 == cfg.n_layers);
            if (last && useHostWcls) {
                if (!pool.fused5(SpuMatmulPool::F5_LAYER, xb.data(),
                                 off.wo + uint32_t(l) * wo_stride_bytes,
                                 off.w1 + uint32_t(l) * w13_stride_bytes,
                                 off.w2 + uint32_t(l) * w2_stride_bytes,
                                 uint32_t(l) * D4, 0u, 0u, 0u,
                                 uint32_t(cfg.dim), uint32_t(cfg.hidden_dim), nullptr)) return nullptr;
                uint32_t resBytes = (uint32_t(cfg.dim) * sizeof(float) + 127u) & ~127u;
                if (pool.dev.xfer(pool.xdrRes.mem, 0, pool.dmaY, resBytes, false) != 0) return nullptr;
                for (int i = 0; i < cfg.dim; ++i) x[i] = be2f(pool.dmaY + i * 4);
                rmsnorm(x.data(), x.data(), hw.rms_final_weight.data(), cfg.dim);
                #pragma omp parallel for schedule(static)
                for (int r = 0; r < cfg.vocab_size; ++r) {
                    const float* wr = wclsSrc + size_t(r) * cfg.dim;
                    float s = 0.0f;
                    #pragma omp simd reduction(+:s)
                    for (int c = 0; c < cfg.dim; ++c) s += wr[c] * x[c];
                    logits[r] = s;
                }
            } else {
                if (!pool.fused5(SpuMatmulPool::F5_LAYER | SpuMatmulPool::F5_NEXT, xb.data(),
                                 off.wo + uint32_t(l) * wo_stride_bytes,
                                 off.w1 + uint32_t(l) * w13_stride_bytes,
                                 off.w2 + uint32_t(l) * w2_stride_bytes,
                                 uint32_t(l) * D4,
                                 last ? 2u * L * D4 : (L + uint32_t(l) + 1u) * D4,
                                 last ? off.wcls : off.wq + uint32_t(l + 1) * qkv_stride_bytes,
                                 last ? uint32_t(cfg.vocab_size) : qkvRows,
                                 uint32_t(cfg.dim), uint32_t(cfg.hidden_dim),
                                 last ? logits.data() : qkv.data())) return nullptr;
            }
        }
        return logits.data();
    };

       auto sample_topp = [&](float* probs, int n) -> int {
        if (temp <= 0.0f) {
            return int(std::max_element(probs, probs + n) - probs);
        }
        for (int i = 0; i < n; ++i) probs[i] /= temp;
        softmax(probs, n);
        rngState ^= rngState >> 12;
        rngState ^= rngState << 25;
        rngState ^= rngState >> 27;
        float coin = float((rngState * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
        float cdf = 0.0f;
        for (int i = 0; i < n; ++i) {
            cdf += probs[i];
            if (coin < cdf) return i;
        }
        return n - 1;
       };

    std::vector<int> prompt = tok.encode(promptStr);
    if (steps > cfg.seq_len) steps = cfg.seq_len;
    int token = prompt[0];
    int pos = 0;

    std::printf("%s", promptStr.c_str());
    double tStart = now_ms();
    while (pos < steps) {
        float* l = useFused5 ? forward5(token, pos) : forward(token, pos);
        if (!l) {
            std::printf("\n[ERR] accelerator fault at position %d, aborting\n", pos);
            return 1;
        }
        int next = (pos + 1 < int(prompt.size()))
            ? prompt[pos + 1]
            : sample_topp(l, cfg.vocab_size);
     pos++;
     if (next == 1 || tok.vocab[next] == "<|end|>" || tok.vocab[next] == "<|endoftext|>") break;
     if (pos >= int(prompt.size())) {
         const std::string& piece = tok.vocab[next];
         if (piece.size() == 6 && piece.rfind("<0x", 0) == 0) {
             unsigned int byteVal = 0;
             std::sscanf(piece.c_str() + 3, "%02x", &byteVal);
             std::putchar(int(byteVal));
         } else {
             std::printf("%s", piece.c_str());
         }
         std::fflush(stdout);
     }
     token = next;
    }
    double elapsed = now_ms() - tStart;
    const auto& tm = pool.timing;
    const double card_ms = tm.submit_ms + tm.wait_ms + tm.retrieve_ms;
    std::printf("\n[profile] matmul calls: %llu; status polls: %llu\n",
                (unsigned long long)tm.calls, (unsigned long long)tm.polls);
    std::printf("[profile] submit: %.3f ms; wait+poll: %.3f ms; retrieve: %.3f ms\n",
                tm.submit_ms, tm.wait_ms, tm.retrieve_ms);
    std::printf("[profile] host+conversion+other: %.3f ms; elapsed: %.3f ms\n",
                elapsed - card_ms, elapsed);
    std::printf("\n\n4-SPE SpursEngine achieved tok/s: %.2f (%d tokens in %.1f ms)\n",
                double(pos - 1) / (elapsed / 1000.0), pos - 1, elapsed);
    return 0;
}




