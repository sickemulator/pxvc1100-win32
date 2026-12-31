// ============================================================================
// PART 1: Native GGUF v2/v3 Parser & FP16/Quantized Tensor Repacker for PxVC1100
// ============================================================================
#include "../include/pxvc_transport.hpp"
#include "../include/pxvc_telemetry.hpp"
#include "../include/pxvc_prof.hpp"
#include "../include/pxvc_kquants.hpp"
#include "../include/pxvc_quant_layout.hpp"
#include <algorithm>
#include <omp.h>
#include <immintrin.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace pxvc;

static inline uint32_t f2be(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float be2f(const void* p) { uint32_t u = be32(p); float f; std::memcpy(&f, &u, 4); return f; }

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant != 0) {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

enum GgufType : uint32_t {
    GGUF_UINT8 = 0, GGUF_INT8 = 1, GGUF_UINT16 = 2, GGUF_INT16 = 3,
    GGUF_UINT32 = 4, GGUF_INT32 = 5, GGUF_FLOAT32 = 6, GGUF_BOOL = 7,
    GGUF_STRING = 8, GGUF_ARRAY = 9, GGUF_UINT64 = 10, GGUF_INT64 = 11, GGUF_FLOAT64 = 12
};

enum GgmlTensorType : uint32_t {
    GGML_TYPE_F32 = 0, GGML_TYPE_F16 = 1, GGML_TYPE_Q4_0 = 2, GGML_TYPE_Q8_0 = 8
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
};

struct GgufReader {
    std::ifstream f;
    explicit GgufReader(const char* path) : f(path, std::ios::binary) {}
    bool ok() const { return bool(f); }

    template <typename T> T read() {
        T v{};
        f.read(reinterpret_cast<char*>(&v), sizeof(T));
        return v;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        std::string s(size_t(len), '\0');
        if (len > 0) f.read(&s[0], std::streamsize(len));
        return s;
    }

    void skip_val(uint32_t type) {
        switch (type) {
            case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: f.seekg(1, std::ios::cur); break;
            case GGUF_UINT16: case GGUF_INT16: f.seekg(2, std::ios::cur); break;
            case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: f.seekg(4, std::ios::cur); break;
            case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: f.seekg(8, std::ios::cur); break;
            case GGUF_STRING: { uint64_t l = read<uint64_t>(); f.seekg(std::streamoff(l), std::ios::cur); break; }
            case GGUF_ARRAY: {
                uint32_t elemType = read<uint32_t>();
                uint64_t count = read<uint64_t>();
                for (uint64_t i = 0; i < count; ++i) skip_val(elemType);
                break;
            }
        }
    }
};

// ============================================================================
// PART 2A: 4-SPE Matmul Pool & Direct GGUF Fast Repacker (Q4_0 / Q8_0)
// ============================================================================
class SpuMatmulPool {
public:
    enum class QuantMode { FP32 = 0, Q8 = 1, Q4 = 2 };
    static constexpr int NUM_SPE = 4;
    static constexpr uint32_t CTRL_BYTES = NUM_SPE * 128;

    Device& dev;
    XdrBuffer prog{}, xdrW{}, xdrJob{}, xdrY{}, xdrStat{}, xdrScratch{}, xdrNorm{}, xdrRes{};
    uint32_t threads[NUM_SPE]{};
    uint8_t* dmaJob = nullptr;
    uint8_t* dmaY = nullptr;
    uint8_t* dmaStat = nullptr;
    uint32_t seq = 0, maxInBytes = 0;
    QuantMode qmode = QuantMode::Q4;

    explicit SpuMatmulPool(Device& d) : dev(d) {}
    void release_resources() {
        shutdown();
        if (dmaJob)  { _aligned_free(dmaJob);  dmaJob  = nullptr; }
        if (dmaY)    { _aligned_free(dmaY);    dmaY    = nullptr; }
        if (dmaStat) { _aligned_free(dmaStat); dmaStat = nullptr; }
        if (!wedged) {
            dev.free_xdr(xdrRes); dev.free_xdr(xdrNorm); dev.free_xdr(xdrScratch); dev.free_xdr(xdrStat); dev.free_xdr(xdrY);
            dev.free_xdr(xdrJob);  dev.free_xdr(xdrW); dev.free_xdr(prog);
        } else {
            std::fprintf(stderr, "[warn] Skipping XDR free because one or more SPEs are wedged\n");
        }
        xdrRes = {}; xdrNorm = {}; xdrScratch = {}; xdrStat = {}; xdrY = {}; xdrJob = {}; xdrW = {}; prog = {};
        telem.set_xdr(0, 96ull * 1024ull * 1024ull);
    }
    ~SpuMatmulPool() { release_resources(); }

    static uint32_t q8_row_stride(uint32_t n) { return ((((n >> 5) * 4u + 15u) & ~15u) + n + 127u) & ~127u; }
    static uint32_t q4_row_stride(uint32_t n) { return ((((n >> 5) * 4u + 15u) & ~15u) + (n >> 1) + 127u) & ~127u; }
    static uint32_t tensor_row_stride(uint32_t t, uint32_t cols, QuantMode mode) {
        if (mode == QuantMode::Q4) {
            if (const auto* fmt = pxvc::find_spurs_quant(t, cols)) return fmt->row_stride(cols);
        }
        return (mode == QuantMode::Q4) ? q4_row_stride(cols) : (mode == QuantMode::Q8) ? q8_row_stride(cols) : (cols * 4u);
    }

    uint32_t row_stride(uint32_t n) const {
        if (qmode == QuantMode::Q8) return q8_row_stride(n);
        if (qmode == QuantMode::Q4) return q4_row_stride(n);
        return n * sizeof(float);
    }

    static void pack_row_f32(uint8_t* dstRow, const float* rowF32, uint32_t cols, QuantMode mode) {
        uint32_t numBlocks = cols >> 5, scalesBytes = (numBlocks * 4u + 15u) & ~15u;
        if (mode == QuantMode::FP32) {
            for (uint32_t c = 0; c < cols; ++c) put_be32(dstRow + c * 4, f2be(rowF32[c]));
        } else if (mode == QuantMode::Q8) {
            int8_t* qDst = reinterpret_cast<int8_t*>(dstRow + scalesBytes);
            for (uint32_t b = 0; b < numBlocks; ++b) {
                float amax = 0.0f;
                for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(rowF32[b * 32 + k]));
                float scale = amax / 127.0f, inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                put_be32(dstRow + b * 4, f2be(scale));
                for (int k = 0; k < 32; ++k)
                    qDst[b * 32 + k] = int8_t(std::clamp(int(std::lrintf(rowF32[b * 32 + k] * inv)), -127, 127));
            }
        } else {
            uint8_t* qDst = dstRow + scalesBytes;
            for (uint32_t b = 0; b < numBlocks; ++b) {
                float amax = 0.0f;
                for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(rowF32[b * 32 + k]));
                float scale = amax / 7.0f, inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                put_be32(dstRow + b * 4, f2be(scale));
                for (int k = 0; k < 16; ++k) {
                    int lo = std::clamp(int(std::lrintf(rowF32[b * 32 + 2 * k]     * inv)), -8, 7) & 0x0F;
                    int hi = std::clamp(int(std::lrintf(rowF32[b * 32 + 2 * k + 1] * inv)), -8, 7) & 0x0F;
                    qDst[b * 16 + k] = uint8_t(lo | (hi << 4));
                }
            }
        }
    }

    // ========================================================================
    // PART 2B: Direct GGUF Tensor Repacker (Zero-Dequant Q4_0/Q8_0 + F16/F32)
    // ========================================================================
    static uint32_t repack_gguf_tensor(
        std::ifstream& f, uint64_t dataStart, const GgufTensorInfo& info,
        std::vector<uint8_t>& arena, QuantMode targetMode)
    {
        uint32_t cols = uint32_t(info.dims[0]);
        uint32_t rows = (info.dims.size() > 1) ? uint32_t(info.dims[1]) : 1u;
        uint32_t stride = tensor_row_stride(info.type, cols, targetMode);
        uint32_t startOffset = uint32_t(arena.size());
        arena.resize(size_t(startOffset) + size_t(rows) * stride, 0);
        f.seekg(std::streamoff(dataStart + info.offset), std::ios::beg);
        if (targetMode == QuantMode::Q4) {
            if (const auto* fmt = pxvc::find_spurs_quant(info.type, cols)) {
                std::vector<uint8_t> raw(fmt->raw_row_bytes(cols));
                for (uint32_t r = 0; r < rows; ++r) {
                    f.read(reinterpret_cast<char*>(raw.data()), raw.size());
                    pxvc::repack_quant_row(*fmt, raw.data(), arena.data() + startOffset + size_t(r) * stride, cols, fp16_to_fp32);
                }
                return startOffset;
            }
        }
        std::vector<float> rowF32(cols);
        for (uint32_t r = 0; r < rows; ++r) {
            dequant_gguf_stream(info.type, f, rowF32.data(), cols, fp16_to_fp32);
            pack_row_f32(arena.data() + startOffset + size_t(r) * stride, rowF32.data(), cols, targetMode);
        }
        return startOffset;
    }

    // ========================================================================
    // PART 2C: 4-SPE Pool Init, Single-XFER Matmul & Shutdown
    // ========================================================================
    bool init(const char* elfPath, const std::vector<uint8_t>& bigWBytes, uint32_t maxInDim, uint32_t maxOutDim) {
        constexpr uint32_t rwAttr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
        constexpr uint32_t rwMap  = SP3_MAP_READ | SP3_MAP_WRITE;
        auto fail = [&]() -> bool { release_resources(); return false; };
        std::ifstream ef(elfPath, std::ios::binary);
        if (!ef) return fail();
        std::vector<uint8_t> elf((std::istreambuf_iterator<char>(ef)), std::istreambuf_iterator<char>());

        if (elf.empty() || elf.size() > size_t(UINT32_MAX) || dev.alloc_xdr(uint32_t(elf.size()), SP3_SPE_MAPPED(SP3_R) | SP3_HOST(SP3_R | SP3_W | SP3_X),
                          SP3_MAP_READ, prog) != 0) return fail();
        void* elfDma = _aligned_malloc(prog.size, XFER_ALIGN);
        std::memset(elfDma, 0, prog.size); std::memcpy(elfDma, elf.data(), elf.size());
        int rc = dev.xfer(prog.mem, 0, elfDma, prog.size, true);
        _aligned_free(elfDma);
        if (rc != 0) return fail();

        if (bigWBytes.empty() || bigWBytes.size() > size_t(UINT32_MAX)) return fail();
        int wRc = dev.alloc_xdr(uint32_t(bigWBytes.size()), rwAttr, rwMap, xdrW);
        if (wRc != 0) {
            std::printf("alloc_xdr(xdrW, %.2f MB) failed: rc=%d\n",
                        double(bigWBytes.size()) / (1024.0 * 1024.0), wRc);
            return fail();
        }
        maxInBytes = (maxInDim * sizeof(float) + 127u) & ~127u;
        if (dev.alloc_xdr(maxInBytes + CTRL_BYTES, rwAttr, rwMap, xdrJob) != 0) return fail();
        if (dev.alloc_xdr((maxOutDim * 2u) * sizeof(float), rwAttr, rwMap, xdrY) != 0) return fail();
        if (dev.alloc_xdr(NUM_SPE * 128, rwAttr, rwMap, xdrStat) != 0) return fail();
        if (dev.alloc_xdr(32768u, rwAttr, rwMap, xdrScratch) != 0) return fail();
        { void* z = _aligned_malloc(32768u, XFER_ALIGN); std::memset(z, 0, 32768u); int zrc = dev.xfer(xdrScratch.mem, 0, z, 32768u, true); _aligned_free(z); if (zrc != 0) return fail(); }

        void* dmaW = _aligned_malloc(xdrW.size, XFER_ALIGN);
        std::memset(dmaW, 0, xdrW.size); std::memcpy(dmaW, bigWBytes.data(), bigWBytes.size());
        for (uint32_t off = 0; off < xdrW.size; off += 1048576u) {
            uint32_t len = std::min(1048576u, xdrW.size - off);
            if (dev.xfer(xdrW.mem, off, static_cast<uint8_t*>(dmaW) + off, len, true) != 0) {
                _aligned_free(dmaW); return fail();
            }
        }
        _aligned_free(dmaW);

        dmaJob  = static_cast<uint8_t*>(_aligned_malloc(xdrJob.size, XFER_ALIGN));
        dmaY    = static_cast<uint8_t*>(_aligned_malloc(xdrY.size, XFER_ALIGN));
        dmaStat = static_cast<uint8_t*>(_aligned_malloc(xdrStat.size, XFER_ALIGN));
        std::memset(dmaJob, 0, xdrJob.size); std::memset(dmaStat, 0, xdrStat.size);
        if (dev.xfer(xdrJob.mem, 0, dmaJob, xdrJob.size, true) != 0 || dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, true) != 0) return fail();

        for (int i = 0; i < NUM_SPE; ++i) {
            SpursCmd tCreate{}; tCreate.op = SP3_THREAD_CREATE; tCreate.len = 0xa0;
            put_be32(tCreate.data + 0x00, SP3_HOST(SP3_R | SP3_W | SP3_X));
            put_be32(tCreate.data + 0x1c, 12); put_be32(tCreate.data + 0x20, prog.ea);
            put_be32(tCreate.data + 0x24, prog.size); put_be32(tCreate.data + 0x28, 0);
            if (dev.cmd(tCreate) != 0) return fail();
            threads[i] = be32(tCreate.data);

            SpursCmd tRun{}; tRun.op = SP3_THREAD_RESUME; tRun.len = 0x50;
            put_be32(tRun.data + 0x00, threads[i]); put_be32(tRun.data + 0x04, 0);
            put_be32(tRun.data + 0x08, 0xFFFFFFFFu); put_be32(tRun.data + 0x1c, 0x30);
            put_be32(tRun.data + 0x24, xdrJob.ea + maxInBytes + i * 128);
            put_be32(tRun.data + 0x28, xdrStat.ea + i * 128); put_be32(tRun.data + 0x2c, uint32_t(i));
            if (dev.cmd(tRun) != 0) return fail();
        }
        return true;
    }

    void upload_x(const float* x, uint32_t n, uint32_t& xOff, uint32_t& xBytesAligned) {
        uint32_t xBytes = n * sizeof(float);
        xBytesAligned = (xBytes + 127u) & ~127u;
        xOff = maxInBytes - xBytesAligned;
        auto* dst = reinterpret_cast<uint32_t*>(dmaJob + xOff);
        const auto* src = reinterpret_cast<const uint32_t*>(x);
        for (uint32_t i = 0; i < n; ++i) dst[i] = _byteswap_ulong(src[i]);
    }

    bool wedged = false;
    pxvc::TelemetryWriter telem;
    pxvc::F5Prof prof;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> nativeMeta;
    bool dispatch_only(uint32_t wByteOffset, uint32_t xOff, uint32_t yByteOffset, uint32_t n, uint32_t d, bool sendX, uint32_t xBytesAligned) {
        if (wedged) return false;
        ++seq;
        uint32_t rowsPerSpe = d / NUM_SPE;
        auto mit = nativeMeta.find(wByteOffset);
        uint32_t geomWord = (mit != nativeMeta.end()) ? mit->second.first : 0u;
        uint32_t opCode   = (geomWord != 0u) ? 20u : 1u;
        uint32_t rStride  = (mit != nativeMeta.end()) ? mit->second.second : row_stride(n);
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaJob + maxInBytes + i * 128;
            put_be32(slot + 0, seq); put_be32(slot + 4, opCode); put_be32(slot + 8, xdrW.ea + wByteOffset);
            put_be32(slot + 12, xdrJob.ea + xOff); put_be32(slot + 16, xdrY.ea + yByteOffset); put_be32(slot + 20, n);
            put_be32(slot + 24, uint32_t(i) * rowsPerSpe); put_be32(slot + 28, rowsPerSpe);
            put_be32(slot + 32, rStride); put_be32(slot + 36, geomWord);
        }
        int xrc = sendX ? dev.xfer(xdrJob.mem, xOff, dmaJob + xOff, xBytesAligned + CTRL_BYTES, true)
                        : dev.xfer(xdrJob.mem, maxInBytes, dmaJob + maxInBytes, CTRL_BYTES, true);
        if (xrc != 0) { wedged = true; return false; }
        for (int p = 0; p < 4000; ++p) _mm_pause();
        uint64_t tUs0 = telem.now_us();
        ULONGLONG t0 = GetTickCount64();
        while (true) {
            if (GetTickCount64() - t0 > 3000ULL) { wedged = true; return false; }
            if (dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false) != 0) { wedged = true; return false; }
            bool done = true;
            for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128) != seq) { done = false; break; }
            if (done) break;
            for (int p = 0; p < 1500; ++p) _mm_pause();
        }
        for (int i = 0; i < NUM_SPE; ++i) { uint32_t st = be32(dmaStat + i * 128 + 8); if (st != 0u) { std::fprintf(stderr, "\n[fused5 fault] SPE %d stat=0x%08X seq=%u\n", i, st, seq); wedged = true; return false; } }
        telem.record_dispatch(telem.now_us() - tUs0, 2.0 * double(n) * double(d));
        return true;
    }

    bool matmul(float* y, uint32_t wByteOffset, const float* x, uint32_t n, uint32_t d) {
        uint32_t xOff = 0, xBytesAligned = 0;
        upload_x(x, n, xOff, xBytesAligned);
        if (!dispatch_only(wByteOffset, xOff, 0, n, d, true, xBytesAligned)) return false;
        uint32_t yBytesAligned = (d * sizeof(float) + 127u) & ~127u;
        if (dev.xfer(xdrY.mem, 0, dmaY, yBytesAligned, false) != 0) { wedged = true; return false; }
        const auto* src = reinterpret_cast<const uint32_t*>(dmaY);
        auto* dst = reinterpret_cast<uint32_t*>(y);
        for (uint32_t r = 0; r < d; ++r) dst[r] = _byteswap_ulong(src[r]);
        return true;
    }

    bool matmul_qkv(float* q, uint32_t wqOff, float* k, uint32_t wkOff, float* v, uint32_t wvOff,
                    const float* x, uint32_t n, uint32_t d, uint32_t kv_d) {
        uint32_t xOff = 0, xBytesAligned = 0;
        upload_x(x, n, xOff, xBytesAligned);
        uint32_t offK = d * sizeof(float), offV = (d + kv_d) * sizeof(float);
        if (!dispatch_only(wqOff, xOff, 0, n, d, true, xBytesAligned) || !dispatch_only(wkOff, xOff, offK, n, kv_d, false, 0) || !dispatch_only(wvOff, xOff, offV, n, kv_d, false, 0)) return false;
        uint32_t totAligned = ((d + 2 * kv_d) * sizeof(float) + 127u) & ~127u;
        if (dev.xfer(xdrY.mem, 0, dmaY, totAligned, false) != 0) { wedged = true; return false; }
        const auto* src = reinterpret_cast<const uint32_t*>(dmaY);
        auto* dq = reinterpret_cast<uint32_t*>(q);
        auto* dk = reinterpret_cast<uint32_t*>(k);
        auto* dv = reinterpret_cast<uint32_t*>(v);
        for (uint32_t r = 0; r < d; ++r)    dq[r] = _byteswap_ulong(src[r]);
        for (uint32_t r = 0; r < kv_d; ++r) dk[r] = _byteswap_ulong(src[d + r]);
        for (uint32_t r = 0; r < kv_d; ++r) dv[r] = _byteswap_ulong(src[d + kv_d + r]);
        return true;
    }

    static constexpr uint32_t F5_LAYER = 1u, F5_NEXT = 2u, F5_COPYRES = 4u;

    // Decrementer calibration: cmd 7 spins on the SPEs until we release it; ticks / host wall time = Hz (about +/-0.5%).
    bool calibrate_ticks() {
        if (wedged) return false;
        ++seq;
        const uint32_t s0 = seq;
        auto fill = [&](uint32_t release) {
            for (int i = 0; i < NUM_SPE; ++i) {
                uint8_t* slot = dmaJob + maxInBytes + i * 128; std::memset(slot, 0, 128);
                put_be32(slot + 0, s0); put_be32(slot + 4, 7u); put_be32(slot + 124, release);
            }
        };
        fill(0);
        if (dev.xfer(xdrJob.mem, maxInBytes, dmaJob + maxInBytes, CTRL_BYTES, true) != 0) { wedged = true; return false; }
        auto c0 = pxvc::prof_clock::now();
        Sleep(200);
        fill(1);
        if (dev.xfer(xdrJob.mem, maxInBytes, dmaJob + maxInBytes, CTRL_BYTES, true) != 0) { wedged = true; return false; }
        auto c1 = pxvc::prof_clock::now();
        ULONGLONG d0 = GetTickCount64();
        while (true) {
            if (GetTickCount64() - d0 > 3000ULL) { wedged = true; return false; }
            if (dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false) != 0) { wedged = true; return false; }
            bool done = true;
            for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128) != s0) { done = false; break; }
            if (done) break;
            for (int p = 0; p < 1500; ++p) _mm_pause();
        }
        double sec = pxvc::prof_ms(c0, c1) / 1e3, sum = 0.0;
        for (int i = 0; i < NUM_SPE; ++i) {
            if (be32(dmaStat + i * 128 + 8) != 0u) return false;   // ELF without cmd 7 (older build): not a wedge
            sum += double(be32(dmaStat + i * 128 + 16)) / sec;
        }
        double hz = sum / NUM_SPE;
        if (hz < 1e6 || hz > 1e9) { std::printf("[calib] implausible decrementer rate %.3f MHz; ignoring\n", hz / 1e6); return false; }
        prof.tick_hz = hz;
        std::printf("[calib] SPU decrementer = %.3f MHz (%.1f ms window, %d SPEs)\n", hz / 1e6, sec * 1e3, NUM_SPE);
        return true;
    }

    bool setup_fused5(const std::vector<float>& allNorms, uint32_t dim) {
        constexpr uint32_t rwAttr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
        constexpr uint32_t rwMap  = SP3_MAP_READ | SP3_MAP_WRITE;
        if (allNorms.empty() || allNorms.size() > (size_t(UINT32_MAX) / sizeof(float))) return false;
        uint32_t bytes = uint32_t(allNorms.size() * sizeof(float));
        if (dev.alloc_xdr(bytes, rwAttr, rwMap, xdrNorm) != 0) return false;
        void* dma = _aligned_malloc(xdrNorm.size, XFER_ALIGN);
        std::memset(dma, 0, xdrNorm.size);
        for (size_t i = 0; i < allNorms.size(); ++i) put_be32(static_cast<uint8_t*>(dma) + i * 4, f2be(allNorms[i]));
        int rc = dev.xfer(xdrNorm.mem, 0, dma, xdrNorm.size, true);
        _aligned_free(dma);
        uint32_t resBytes = (dim * 4u + 127u) & ~127u;
        return (rc == 0) && (dev.alloc_xdr(resBytes, rwAttr, rwMap, xdrRes) == 0);
    }

    bool fused5(uint32_t mode, const float* x_in, uint32_t woOff, uint32_t w13Off, uint32_t w2Off,
                uint32_t ffnNormByteOff, uint32_t nextNormByteOff, uint32_t nextWOff, uint32_t nextRows,
                uint32_t dim, uint32_t hiddenDim, float* out) {
        if (wedged) return false;
        auto pF0 = pxvc::prof_clock::now(); ++prof.calls;
        uint32_t xOff = 0, xBytesAligned = 0;
        upload_x(x_in, dim, xOff, xBytesAligned);
        ++seq;
        auto meta_for = [&](uint32_t off, uint32_t cols) -> std::pair<uint32_t, uint32_t> {
            auto it = nativeMeta.find(off);
            if (it == nativeMeta.end()) return {0u, row_stride(cols)};
            uint8_t qt = uint8_t(it->second.first & 0xFFu);
            return {uint32_t(pxvc::find_spurs_quant_by_qtype(qt)->fused5Qtype), it->second.second};
        };
        auto mWo = meta_for(woOff, dim), mW13 = meta_for(w13Off, dim), mW2 = meta_for(w2Off, hiddenDim), mNw = meta_for(nextWOff, dim);
        uint32_t packedMode = (mode & 0xFFu) | (mWo.first << 8) | (mW13.first << 12) | (mW2.first << 16) | (mNw.first << 20);
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaJob + maxInBytes + i * 128;
            put_be32(slot + 0,  seq); put_be32(slot + 4, 5u); put_be32(slot + 8, xdrW.ea + woOff);
            put_be32(slot + 12, xdrJob.ea + xOff);
            put_be32(slot + 16, (mode & F5_LAYER) ? xdrRes.ea : (xdrJob.ea + xOff));
            put_be32(slot + 20, xdrY.ea); put_be32(slot + 24, dim); put_be32(slot + 28, hiddenDim);
            put_be32(slot + 32, xdrW.ea + w13Off); put_be32(slot + 36, xdrW.ea + w2Off);
            put_be32(slot + 40, xdrNorm.ea + ffnNormByteOff); put_be32(slot + 44, mWo.second); put_be32(slot + 48, mW2.second);
            put_be32(slot + 52, xdrScratch.ea); put_be32(slot + 56, 0u); put_be32(slot + 60, uint32_t(i));
            put_be32(slot + 64, packedMode); put_be32(slot + 68, xdrNorm.ea + nextNormByteOff);
            put_be32(slot + 72, xdrW.ea + nextWOff); put_be32(slot + 76, nextRows); put_be32(slot + 80, xdrRes.ea);
            put_be32(slot + 84, mW13.second); put_be32(slot + 88, mNw.second);
        }
        auto pU0 = pxvc::prof_clock::now();
        if (dev.xfer(xdrJob.mem, xOff, dmaJob + xOff, xBytesAligned + CTRL_BYTES, true) != 0) { wedged = true; return false; }
        auto pU1 = pxvc::prof_clock::now();
        prof.xfer_up_ms += pxvc::prof_ms(pU0, pU1); prof.bytes_up += uint64_t(xBytesAligned) + CTRL_BYTES; ++prof.ioctls;
        for (int p = 0; p < 3000; ++p) _mm_pause();
        uint64_t tUs0 = telem.now_us();
        ULONGLONG t0 = GetTickCount64();
        uint64_t pollsThis = 0;
        while (true) {
            if (GetTickCount64() - t0 > 3000ULL) { wedged = true; return false; }
            if (dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false) != 0) { wedged = true; return false; }
            ++pollsThis;
            bool done = true;
            for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128) != seq) { done = false; break; }
            if (done) break;
            for (int p = 0; p < 1500; ++p) _mm_pause();
        }
        prof.poll_wait_ms += pxvc::prof_ms(pU1, pxvc::prof_clock::now());
        prof.polls += pollsThis; prof.ioctls += pollsThis; prof.bytes_dn += pollsThis * uint64_t(xdrStat.size);
        prof.add_stamps(dmaStat, NUM_SPE);
        for (int i = 0; i < NUM_SPE; ++i) { uint32_t st = be32(dmaStat + i * 128 + 8); if (st != 0u) { std::fprintf(stderr, "\n[fused5 fault] SPE %d stat=0x%08X seq=%u\n", i, st, seq); wedged = true; return false; } }
        telem.record_dispatch(telem.now_us() - tUs0, 2.0 * double(dim) * double(dim + 2 * hiddenDim + nextRows), 1u);
        if (nextRows > 0) {
            uint32_t outBytes = (nextRows * 4u + 127u) & ~127u;
            auto pD0 = pxvc::prof_clock::now();
            if (dev.xfer(xdrY.mem, 0, dmaY, outBytes, false) != 0) { wedged = true; return false; }
            prof.xfer_dn_ms += pxvc::prof_ms(pD0, pxvc::prof_clock::now()); prof.bytes_dn += outBytes; ++prof.ioctls;
            const auto* src = reinterpret_cast<const uint32_t*>(dmaY);
            auto* dst = reinterpret_cast<uint32_t*>(out);
            for (uint32_t r = 0; r < nextRows; ++r) dst[r] = _byteswap_ulong(src[r]);
        }
        prof.total_ms += pxvc::prof_ms(pF0, pxvc::prof_clock::now());
        return true;
    }

    bool matmul_pair(float* y1, uint32_t w1Off, float* y2, uint32_t w2Off, const float* x, uint32_t n, uint32_t d) {
        uint32_t xOff = 0, xBytesAligned = 0;
        upload_x(x, n, xOff, xBytesAligned);
        uint32_t off2 = d * sizeof(float);
        if (!dispatch_only(w1Off, xOff, 0, n, d, true, xBytesAligned) || !dispatch_only(w2Off, xOff, off2, n, d, false, 0)) return false;
        uint32_t totAligned = (2 * d * sizeof(float) + 127u) & ~127u;
        if (dev.xfer(xdrY.mem, 0, dmaY, totAligned, false) != 0) { wedged = true; return false; }
        const auto* src = reinterpret_cast<const uint32_t*>(dmaY);
        auto* d1 = reinterpret_cast<uint32_t*>(y1);
        auto* d2 = reinterpret_cast<uint32_t*>(y2);
        for (uint32_t r = 0; r < d; ++r) d1[r] = _byteswap_ulong(src[r]);
        for (uint32_t r = 0; r < d; ++r) d2[r] = _byteswap_ulong(src[d + r]);
        return true;
    }

    void shutdown() {
        if (!threads[0]) return;
        ++seq;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaJob + maxInBytes + i * 128;
            put_be32(slot + 0, seq); put_be32(slot + 4, 2u);
        }
        bool xok = (dev.xfer(xdrJob.mem, maxInBytes, dmaJob + maxInBytes, CTRL_BYTES, true) == 0);
        ULONGLONG t0 = GetTickCount64();
        while (xok && (GetTickCount64() - t0) <= 500ULL) {
            if (dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false) != 0) break;
            bool allAck = true;
            for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128) != seq) { allAck = false; break; }
            if (allAck) break;
            for (int p = 0; p < 1500; ++p) _mm_pause();
        }
        for (int i = 0; i < NUM_SPE; ++i) {
            if (!threads[i]) continue;
            bool ack = xok && (be32(dmaStat + i * 128) == seq);
            if (!ack) {
                wedged = true;
                std::fprintf(stderr, "[warn] SPE %d wedged at shutdown; skipping thread delete\n", i);
                threads[i] = 0; continue;
            }
            SpursCmd tWait{}; tWait.op = SP3_THREAD_WAIT; tWait.len = 4;
            put_be32(tWait.data + 0x00, threads[i]); dev.cmd(tWait);
            dev.cmd_words(SP3_THREAD_DELETE, &threads[i], 1, 4); threads[i] = 0;
        }
    }
};

// ============================================================================
// PART 3A: GGUF Metadata, Embedded Tokenizer & Math Helpers
// ============================================================================
struct GgufConfig {
    int dim = 0, hidden_dim = 0, n_layers = 0, n_heads = 0, n_kv_heads = 0;
    int vocab_size = 0, seq_len = 2048;
    int bos_id = 1, eos_id = 2;
    float rope_freq_base = 10000.0f;
    float rms_eps = 1e-5f;
};

struct GgufTokenizer {
    std::vector<std::string> vocab;
    std::vector<float> scores;
    std::unordered_map<std::string, int> lookup;

    void build_index() {
        lookup.clear();
        lookup.reserve(vocab.size());
        for (int i = 0; i < int(vocab.size()); ++i) lookup[vocab[i]] = i;
    }

    int find_tok(const std::string& s) const {
        auto it = lookup.find(s);
        return (it != lookup.end()) ? it->second : -1;
    }

    std::vector<int> encode(const std::string& text, int bos_id) const {
        std::vector<int> tokens;
        bool hasChatTags = (text.find("<|") != std::string::npos);
        if (!hasChatTags && bos_id >= 0 && bos_id != 1) tokens.push_back(bos_id);

        bool usesSp = (find_tok("\xE2\x96\x81") != -1);
        size_t cur = 0;
        while (cur < text.size()) {
            size_t tagStart = text.find("<|", cur);
            size_t tagEnd   = (tagStart != std::string::npos) ? text.find("|>", tagStart + 2) : std::string::npos;
            std::string chunk = (tagStart != std::string::npos && tagEnd != std::string::npos)
                              ? text.substr(cur, tagStart - cur) : text.substr(cur);
            if (!chunk.empty()) {
                std::string norm;
	        if (usesSp) norm += "\xE2\x96\x81";
                for (char c : chunk) norm += (c == ' ') ? (usesSp ? "\xE2\x96\x81" : "\xC4\xA0") : std::string(1, c);
                std::vector<int> sub;
                for (size_t i = 0; i < norm.size(); ) {
                    size_t len = ((uint8_t(norm[i]) & 0xE0) == 0xC0) ? 2 : ((uint8_t(norm[i]) & 0xF0) == 0xE0) ? 3
                               : ((uint8_t(norm[i]) & 0xF8) == 0xF0) ? 4 : 1;
                    if (i + len > norm.size()) len = 1;
                    int id = find_tok(norm.substr(i, len)); if (id != -1) sub.push_back(id);
                    i += len;
                }
                while (sub.size() >= 2) {
                    float best_sc = -1e10f; int best_id = -1, best_idx = -1;
                    for (size_t i = 0; i + 1 < sub.size(); ++i) {
                        int id = find_tok(vocab[sub[i]] + vocab[sub[i + 1]]);
                        if (id != -1) {
                            float sc = (id < int(scores.size())) ? scores[id] : -float(id);
                            if (sc > best_sc) { best_sc = sc; best_id = id; best_idx = int(i); }
                        }
                    }
                    if (best_idx == -1) break;
                    sub[best_idx] = best_id; sub.erase(sub.begin() + best_idx + 1);
                }
                tokens.insert(tokens.end(), sub.begin(), sub.end());
            }
            if (tagStart != std::string::npos && tagEnd != std::string::npos) {
                int spId = find_tok(text.substr(tagStart, tagEnd + 2 - tagStart));
                if (spId != -1) tokens.push_back(spId);
                cur = tagEnd + 2;
            } else break;
        }
        return tokens;
    }


    std::string decode(int id) const {
        if (id < 0 || id >= int(vocab.size())) return "";
        std::string s = vocab[id];
        auto rep = [&](const std::string& a, const std::string& b) {
            size_t p = 0;
            while ((p = s.find(a, p)) != std::string::npos) { s.replace(p, a.size(), b); p += b.size(); }
        };
        rep("\xE2\x96\x81", " ");
        rep("\xC4\xA0", " ");
        rep("\xC4\x8A", "\n");
        if (s.size() == 6 && s.rfind("<0x", 0) == 0) {
            unsigned int bv = 0;
            std::sscanf(s.c_str() + 3, "%02x", &bv);
            return std::string(1, char(bv));
        }
        return s;
    }
};

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static void rmsnorm(float* o, const float* x, const float* weight, int size, float eps) {
    float ss = 0.0f;
    for (int j = 0; j < size; ++j) ss += x[j] * x[j];
    ss = 1.0f / std::sqrt(ss / float(size) + eps);
    for (int j = 0; j < size; ++j) o[j] = weight[j] * (ss * x[j]);
}

static void softmax(float* x, int size) {
    float max_val = *std::max_element(x, x + size), sum = 0.0f;
    for (int i = 0; i < size; ++i) { x[i] = std::exp(x[i] - max_val); sum += x[i]; }
    for (int i = 0; i < size; ++i) x[i] /= sum;
}

// ============================================================================
// PART 3B: GGUF Header/Metadata Parser & Direct XDR Tensor Loader
// ============================================================================
struct LayerOffsets {
    uint32_t wq = 0, wk = 0, wv = 0, wo = 0, w1 = 0, w2 = 0, w3 = 0;
};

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
    bool forceHostWcls = false, noFused5 = false; float temp = 0.0f;
    std::vector<TensorOverride> overrides;
    const char* ggufPath  = nullptr;
    std::string customElf;
    std::string promptStr = "Once upon a time";
    int steps = 64;
    SpuMatmulPool::QuantMode qmode = SpuMatmulPool::QuantMode::Q4;

    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--fp32")     qmode = SpuMatmulPool::QuantMode::FP32;
        else if (flag == "--q8")  qmode = SpuMatmulPool::QuantMode::Q8;
        else if (flag == "--q4")  qmode = SpuMatmulPool::QuantMode::Q4;
        else if (flag == "--host-wcls") forceHostWcls = true; else if (flag == "--no-fused5") noFused5 = true;
        else if ((flag == "--override-tensor" || flag == "-ot") && i + 1 < argc) {
            std::string spec = argv[++i]; auto eq = spec.rfind('=');
            if (eq != std::string::npos) {
                std::string rhs = spec.substr(eq + 1);
                bool spu = (rhs == "SPE" || rhs == "SPU" || rhs == "GPU" || rhs == "1");
                overrides.push_back({std::regex(spec.substr(0, eq)), spu});
            }
        }
        else if (i + 1 < argc) {
            if      (flag == "-m") ggufPath  = argv[++i];
            else if (flag == "--elf") customElf = argv[++i];
            else if (flag == "-i") promptStr = argv[++i];
            else if (flag == "-n") steps     = std::atoi(argv[++i]);
            else if (flag == "-t") temp      = float(std::atof(argv[++i]));
        }
    }
    if (!ggufPath) {
        std::printf("Usage: pxvc_gguf.exe -m <model.gguf> [-i \"prompt\"] [-n 64] [-t 0.0] [--q4|--q8|--fp32]\n");
        return 1;
    }

    GgufReader gr(ggufPath);
    if (!gr.ok()) { std::printf("Cannot open %s\n", ggufPath); return 1; }
    if (gr.read<uint32_t>() != 0x46554747u) { std::printf("Invalid GGUF magic\n"); return 1; }
    uint32_t version = gr.read<uint32_t>();
    uint64_t tensorCount = gr.read<uint64_t>();
    uint64_t kvCount = gr.read<uint64_t>();
    if (!gr.f.good() || version < 2u || version > 3u || tensorCount == 0u || tensorCount > 65536u || kvCount > 65536u) {
        std::printf("ERROR: Invalid GGUF header (v%u, tensors=%llu, kv=%llu)\n",
                    version, (unsigned long long)tensorCount, (unsigned long long)kvCount);
        return 1;
    }

    GgufConfig cfg{};
    GgufTokenizer tok;
    uint32_t alignment = 32;

    for (uint64_t i = 0; i < kvCount; ++i) {
        std::string key = gr.read_str();
        uint32_t vtype = gr.read<uint32_t>();
        auto ends_with = [&](const char* suf) {
            size_t sl = std::strlen(suf);
            return key.size() >= sl && key.compare(key.size() - sl, sl, suf) == 0;
        };

        if (vtype == GGUF_UINT32 || vtype == GGUF_INT32) {
            uint32_t v = gr.read<uint32_t>();
            if      (ends_with(".embedding_length"))        cfg.dim = int(v);
            else if (ends_with(".feed_forward_length"))     cfg.hidden_dim = int(v);
            else if (ends_with(".block_count"))             cfg.n_layers = int(v);
            else if (ends_with(".attention.head_count"))    cfg.n_heads = int(v);
            else if (ends_with(".attention.head_count_kv")) cfg.n_kv_heads = int(v);
            else if (ends_with(".context_length"))          cfg.seq_len = int(std::min<uint64_t>(v, 2048ULL));
            else if (key == "tokenizer.ggml.bos_token_id")  cfg.bos_id = int(v);
            else if (key == "tokenizer.ggml.eos_token_id")  cfg.eos_id = int(v);
            else if (key == "general.alignment")            alignment = v;
        } else if (vtype == GGUF_FLOAT32) {
            float v = gr.read<float>();
            if      (ends_with(".rope.freq_base"))               cfg.rope_freq_base = v;
            else if (ends_with(".attention.layer_norm_rms_epsilon")) cfg.rms_eps = v;
        } else if (key == "tokenizer.ggml.tokens" && vtype == GGUF_ARRAY) {
            gr.read<uint32_t>();
            uint64_t cnt = gr.read<uint64_t>();
            cfg.vocab_size = int(cnt);
            tok.vocab.resize(size_t(cnt));
            for (uint64_t t = 0; t < cnt; ++t) tok.vocab[t] = gr.read_str();
        } else if (key == "tokenizer.ggml.scores" && vtype == GGUF_ARRAY) {
            gr.read<uint32_t>();
            uint64_t cnt = gr.read<uint64_t>();
            tok.scores.resize(size_t(cnt));
            for (uint64_t t = 0; t < cnt; ++t) tok.scores[t] = gr.read<float>();
        } else {
            gr.skip_val(vtype);
        }
    }
    if (cfg.n_kv_heads == 0) cfg.n_kv_heads = cfg.n_heads;
    if (!gr.f.good() || cfg.dim <= 0 || cfg.dim > 16384 || cfg.hidden_dim <= 0 || cfg.hidden_dim > 65536 ||
        cfg.n_layers <= 0 || cfg.n_layers > 256 || cfg.n_heads <= 0 || cfg.n_heads > 256 ||
        cfg.n_kv_heads <= 0 || cfg.n_kv_heads > cfg.n_heads || (cfg.dim % cfg.n_heads) != 0 ||
        (cfg.n_heads % cfg.n_kv_heads) != 0 || cfg.vocab_size <= 0 || cfg.vocab_size > 1000000 ||
        cfg.seq_len <= 0 || cfg.seq_len > 131072 || alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
        std::printf("ERROR: Invalid GGUF config (dim=%d hidden=%d layers=%d heads=%d/%d vocab=%d align=%u)\n",
                    cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.vocab_size, alignment);
        return 1;
    }
    tok.build_index();

    std::unordered_map<std::string, GgufTensorInfo> tensors;
    for (uint64_t i = 0; i < tensorCount; ++i) {
        GgufTensorInfo info{};
        info.name = gr.read_str();
        uint32_t ndims = gr.read<uint32_t>();
        info.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) info.dims[d] = gr.read<uint64_t>();
        info.type = gr.read<uint32_t>();
        info.offset = gr.read<uint64_t>();
        tensors[info.name] = info;
    }

    uint64_t posNow = uint64_t(gr.f.tellg());
    uint64_t dataStart = (posNow + alignment - 1) & ~uint64_t(alignment - 1);
    std::printf("GGUF v%u: dim=%d hidden=%d layers=%d heads=%d/%d vocab=%d rope_base=%.1f\n",
                version, cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads,
                cfg.vocab_size, cfg.rope_freq_base);

   // ========================================================================
    // PART 3C: Load Norm/Embedding Tensors, Repack XDR Weights & Run Inference
    // ========================================================================
    auto read_f32_tensor = [&](const std::string& name) -> std::vector<float> {
        auto it = tensors.find(name);
        if (it == tensors.end()) { std::printf("ERROR: Missing tensor '%s'\n", name.c_str()); std::exit(1); }
        const auto& info = it->second;
        uint64_t count = 1;
        for (uint64_t d : info.dims) {
            if (d == 0u || count > (256ULL * 1024ULL * 1024ULL) / d) { std::printf("ERROR: Tensor '%s' overflow\n", name.c_str()); std::exit(1); }
            count *= d;
        }
        std::vector<float> out(static_cast<size_t>(count));
        gr.f.seekg(std::streamoff(dataStart + info.offset), std::ios::beg);
        if (!dequant_gguf_stream(info.type, gr.f, out.data(), static_cast<size_t>(count), fp16_to_fp32)) { std::printf("ERROR: Unsupported/corrupt tensor '%s' (type=%u)\n", name.c_str(), info.type); std::exit(1); }
        return out;
    };

    std::vector<float> tok_emb = read_f32_tensor("token_embd.weight");
    std::vector<float> rms_final = read_f32_tensor("output_norm.weight");
    std::vector<std::vector<float>> rms_att(cfg.n_layers), rms_ffn(cfg.n_layers);
    std::vector<LayerOffsets> loff(cfg.n_layers);
    std::vector<uint8_t> bigWBytes;

    struct HostLayer { std::vector<float> wq, wk, wv, wo, w1, w3, w2; };
    std::vector<HostLayer> hlayers(cfg.n_layers);
    int spuTensors = 0, hostTensors = 0;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> nativeMeta;
    uint32_t dimStride = (qmode == SpuMatmulPool::QuantMode::Q4) ? SpuMatmulPool::q4_row_stride(cfg.dim)
                       : (qmode == SpuMatmulPool::QuantMode::Q8) ? SpuMatmulPool::q8_row_stride(cfg.dim)
                                                                 : uint32_t(cfg.dim) * 4u;

    auto place_weight = [&](const std::string& tname, uint32_t& spuOff, std::vector<float>& hostBuf) {
        if (!tensors.count(tname)) { std::printf("ERROR: Missing layer tensor '%s'\n", tname.c_str()); std::exit(1); }
        const auto& info = tensors.at(tname);
        uint32_t cols = uint32_t(info.dims[0]);
        uint32_t rows = (info.dims.size() > 1) ? uint32_t(info.dims[1]) : 1u;
        uint32_t rStride = SpuMatmulPool::tensor_row_stride(info.type, cols, qmode);
        size_t needBytes = size_t(rows) * rStride;
        int ov = match_tensor_override(tname, overrides);
        bool wantSpu = (ov == 1) || (ov == -1 && (bigWBytes.size() + needBytes <= (96u * 1024u * 1024u)));
        if (wantSpu && (bigWBytes.size() + needBytes <= (96u * 1024u * 1024u))) {
            spuOff = SpuMatmulPool::repack_gguf_tensor(gr.f, dataStart, info, bigWBytes, qmode);
            if (qmode == SpuMatmulPool::QuantMode::Q4) {
                if (const auto* fmt = pxvc::find_spurs_quant(info.type, cols)) {
                    if (fmt->qtype != 0u) nativeMeta[spuOff] = {fmt->geom_word(), rStride};
                    std::printf("[quant] %-32s (type=%2u, %ux%u) -> native(%s, stride=%u)\n", tname.c_str(), info.type, cols, rows, fmt->name, rStride);
                } else {
                    std::printf("[quant] %-32s (type=%2u, %ux%u) -> fallback(amax/7, stride=%u)\n", tname.c_str(), info.type, cols, rows, rStride);
                }
            }
            ++spuTensors;
        } else {
            spuOff = UINT32_MAX;
            hostBuf = read_f32_tensor(tname);
            ++hostTensors;
        }
    };

    for (int l = 0; l < cfg.n_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        rms_att[l] = read_f32_tensor(p + "attn_norm.weight");
        rms_ffn[l] = read_f32_tensor(p + "ffn_norm.weight");
        place_weight(p + "attn_q.weight",      loff[l].wq, hlayers[l].wq);
        place_weight(p + "attn_k.weight",      loff[l].wk, hlayers[l].wk);
        place_weight(p + "attn_v.weight",      loff[l].wv, hlayers[l].wv);
        place_weight(p + "attn_output.weight", loff[l].wo, hlayers[l].wo);
        place_weight(p + "ffn_gate.weight",    loff[l].w1, hlayers[l].w1);
        place_weight(p + "ffn_up.weight",      loff[l].w3, hlayers[l].w3);
        place_weight(p + "ffn_down.weight",    loff[l].w2, hlayers[l].w2);
    }    int wclsOv = match_tensor_override(tensors.count("output.weight") ? "output.weight" : "token_embd.weight", overrides);
    const auto& outInfo = tensors.count("output.weight") ? tensors.at("output.weight") : tensors.at("token_embd.weight");
    uint32_t wclsStride = SpuMatmulPool::tensor_row_stride(outInfo.type, uint32_t(cfg.dim), qmode);
    bool wclsOnSpu = ((wclsOv == 1) || (wclsOv == -1 && !forceHostWcls && (cfg.vocab_size <= 16384))) &&
                     ((bigWBytes.size() + size_t(cfg.vocab_size) * wclsStride) <= (68u * 1024u * 1024u));
    uint32_t wclsOff = wclsOnSpu ? SpuMatmulPool::repack_gguf_tensor(gr.f, dataStart, outInfo, bigWBytes, qmode) : 0u;
    if (wclsOnSpu && qmode == SpuMatmulPool::QuantMode::Q4) {
        if (const auto* fmt = pxvc::find_spurs_quant(outInfo.type, uint32_t(cfg.dim)); fmt && fmt->qtype != 0u)
            nativeMeta[wclsOff] = {fmt->geom_word(), fmt->row_stride(uint32_t(cfg.dim))};
    }
    std::vector<float> wcls_host;
    if (!wclsOnSpu) {
        if (tensors.count("output.weight")) wcls_host = read_f32_tensor("output.weight");
        else wcls_host = tok_emb;
    }

    Device dev;
    if (!dev.open() || !dev.boot_if_needed()) { std::printf("PxVC1100 open/boot failed\n"); return 1; }
    SpursCmd conn{}; conn.op = SP3_SESSION_CONNECT; conn.len = 4;
    if (dev.cmd(conn) != 0) { std::printf("SP3_SESSION_CONNECT failed\n"); return 1; }

    SpuMatmulPool pool(dev);
    pool.qmode = qmode;
    const char* defaultElf = (qmode == SpuMatmulPool::QuantMode::Q4) ? "llama_matmul_q4.elf"
                           : (qmode == SpuMatmulPool::QuantMode::Q8) ? "llama_matmul_q8.elf" : "llama_matmul.elf";
    std::string elfStr = resolve_repo_asset(customElf, "SPURS_ELF_PATH", "spu", defaultElf);
    const char* elfPath = elfStr.c_str();
    int kv_dim = (cfg.dim * cfg.n_kv_heads) / cfg.n_heads;
    int head_size = cfg.dim / cfg.n_heads;
    uint32_t maxDim = uint32_t(std::max({cfg.dim, cfg.hidden_dim, wclsOnSpu ? cfg.vocab_size : 0}));
    pool.nativeMeta = nativeMeta;
    if (!pool.init(elfPath, bigWBytes, uint32_t(std::max(cfg.dim, cfg.hidden_dim)), maxDim)) {
        std::printf("Failed to initialize 4-SPE pool\n"); return 1;
    }
    auto qt_of = [&](uint32_t o) { auto it = nativeMeta.find(o); return it == nativeMeta.end() ? 0u : (it->second.first & 0xFFu); };
    bool uniform = true;
    for (int l = 0; l < cfg.n_layers; ++l)
        uniform &= (qt_of(loff[l].wq) == qt_of(loff[l].wk)) && (qt_of(loff[l].wk) == qt_of(loff[l].wv)) && (qt_of(loff[l].w1) == qt_of(loff[l].w3));
    bool canFused5 = !noFused5 && uniform && (qmode == SpuMatmulPool::QuantMode::Q4) && (spuTensors == 7 * cfg.n_layers) &&
                     ((cfg.dim & 15) == 0) && ((cfg.hidden_dim & 15) == 0) && (((cfg.dim + 2 * kv_dim) & 15) == 0) &&
                     (cfg.dim <= 2048) && (cfg.hidden_dim <= 2048) && (!wclsOnSpu || ((cfg.vocab_size & 15) == 0 && cfg.vocab_size <= 65536));
    if (canFused5) {
        std::vector<float> allNorms;
        allNorms.reserve(size_t(2 * cfg.n_layers + 1) * cfg.dim);
        for (int l = 0; l < cfg.n_layers; ++l) allNorms.insert(allNorms.end(), rms_ffn[l].begin(), rms_ffn[l].end());
        for (int l = 0; l < cfg.n_layers; ++l) allNorms.insert(allNorms.end(), rms_att[l].begin(), rms_att[l].end());
        allNorms.insert(allNorms.end(), rms_final.begin(), rms_final.end());
        if (!pool.setup_fused5(allNorms, uint32_t(cfg.dim))) canFused5 = false;
        else if (!pool.calibrate_ticks()) std::printf("[calib] decrementer calibration unavailable (ELF without cmd 7?); SPE stamps stay raw ticks\n");
    }
    std::printf("Loaded %.2f MB GGUF weights into XDR DRAM across 4 SPEs (tensors=%d SPE / %d Host, wcls=%s%s).\n",
                double(bigWBytes.size()) / (1024.0 * 1024.0), spuTensors, hostTensors,
                wclsOnSpu ? "SPE" : "Host", canFused5 ? ", fused5" : "");
    std::vector<float> x(cfg.dim), xb(cfg.dim), xb2(cfg.dim);
    std::vector<float> q(cfg.dim), k_vec(kv_dim), v_vec(kv_dim), hb(cfg.hidden_dim), hb2(cfg.hidden_dim);
    std::vector<float> att(size_t(cfg.n_heads) * size_t(cfg.seq_len)), logits(cfg.vocab_size);
    std::vector<float> key_cache(size_t(cfg.n_layers) * cfg.seq_len * kv_dim);
    std::vector<float> value_cache(size_t(cfg.n_layers) * cfg.seq_len * kv_dim);

    std::vector<float> qkv_f5(cfg.dim + 2 * kv_dim);
    auto forward = [&](int token, int pos) -> float* {
        std::memcpy(x.data(), tok_emb.data() + size_t(token) * cfg.dim, cfg.dim * 4);
        int kv_mul = cfg.n_heads / cfg.n_kv_heads;
        if (canFused5) {
            const uint32_t qkvRows = uint32_t(cfg.dim + 2 * kv_dim);
            const uint32_t L = uint32_t(cfg.n_layers), D4 = uint32_t(cfg.dim) * 4u;
            if (!pool.fused5(SpuMatmulPool::F5_NEXT | SpuMatmulPool::F5_COPYRES, x.data(), 0, 0, 0, 0,
                             L * D4, loff[0].wq, qkvRows, uint32_t(cfg.dim), uint32_t(cfg.hidden_dim), qkv_f5.data())) return nullptr;
            for (int l = 0; l < cfg.n_layers; ++l) {
                auto pA0 = pxvc::prof_clock::now();
                float* q_p = qkv_f5.data(), *k_p = qkv_f5.data() + cfg.dim, *v_p = qkv_f5.data() + cfg.dim + kv_dim;
                for (int i = 0; i < cfg.dim; i += 2) {
                    int hd = i % head_size;
                    float freq = 1.0f / std::pow(cfg.rope_freq_base, float(hd) / float(head_size));
                    float fcr = std::cos(float(pos) * freq), fci = std::sin(float(pos) * freq);
                    float q0 = q_p[i], q1 = q_p[i + 1];
                    q_p[i] = q0 * fcr - q1 * fci; q_p[i + 1] = q0 * fci + q1 * fcr;
                    if (i < kv_dim) { float k0 = k_p[i], k1 = k_p[i + 1]; k_p[i] = k0 * fcr - k1 * fci; k_p[i + 1] = k0 * fci + k1 * fcr; }
                }
                size_t loff_kv = size_t(l) * size_t(cfg.seq_len) * size_t(kv_dim);
                std::memcpy(key_cache.data() + loff_kv + pos * kv_dim, k_p, kv_dim * sizeof(float));
                std::memcpy(value_cache.data() + loff_kv + pos * kv_dim, v_p, kv_dim * sizeof(float));
                for (int h = 0; h < cfg.n_heads; ++h) {
                    float* qh = q_p + h * head_size, *atth = att.data() + h * cfg.seq_len;
                    int kv_h = h / kv_mul;
                    for (int t = 0; t <= pos; ++t) {
                        const float* kh = key_cache.data() + loff_kv + t * kv_dim + kv_h * head_size;
                        float score = 0.0f;
                        for (int i = 0; i < head_size; ++i) score += qh[i] * kh[i];
                        atth[t] = score / std::sqrt(float(head_size));
                    }
                    softmax(atth, pos + 1);
                    float* xbh = xb.data() + h * head_size;
                    std::memset(xbh, 0, head_size * sizeof(float));
                    for (int t = 0; t <= pos; ++t) {
                        const float* vh = value_cache.data() + loff_kv + t * kv_dim + kv_h * head_size;
                        float a = atth[t];
                        for (int i = 0; i < head_size; ++i) xbh[i] += a * vh[i];
                    }
                }
                pool.prof.host_attn_ms += pxvc::prof_ms(pA0, pxvc::prof_clock::now());
                const bool last = (l + 1 == cfg.n_layers);
                if (last && !wclsOnSpu) {
                    if (!pool.fused5(SpuMatmulPool::F5_LAYER, xb.data(), loff[l].wo, loff[l].w1, loff[l].w2,
                                     uint32_t(l) * D4, 0u, 0u, 0u, uint32_t(cfg.dim), uint32_t(cfg.hidden_dim), nullptr)) return nullptr;
                    auto pW0 = pxvc::prof_clock::now();   // last-layer residual readback + host final norm + wcls
                    uint32_t resBytes = (uint32_t(cfg.dim) * sizeof(float) + 127u) & ~127u;
                    if (pool.dev.xfer(pool.xdrRes.mem, 0, pool.dmaY, resBytes, false) != 0) { pool.wedged = true; return nullptr; }
                    const auto* rsrc = reinterpret_cast<const uint32_t*>(pool.dmaY);
                    auto* rdst = reinterpret_cast<uint32_t*>(x.data());
                    for (int i = 0; i < cfg.dim; ++i) rdst[i] = _byteswap_ulong(rsrc[i]);
                    rmsnorm(x.data(), x.data(), rms_final.data(), cfg.dim, cfg.rms_eps);
                    host_matmul_f32_omp(logits.data(), wcls_host.data(), x.data(), cfg.dim, cfg.vocab_size);
                    pool.prof.host_wcls_ms += pxvc::prof_ms(pW0, pxvc::prof_clock::now());
                } else {
                    if (!pool.fused5(SpuMatmulPool::F5_LAYER | SpuMatmulPool::F5_NEXT, xb.data(),
                                     loff[l].wo, loff[l].w1, loff[l].w2, uint32_t(l) * D4,
                                     last ? 2u * L * D4 : (L + uint32_t(l) + 1u) * D4,
                                     last ? wclsOff : loff[l + 1].wq,
                                     last ? uint32_t(cfg.vocab_size) : qkvRows,
                                     uint32_t(cfg.dim), uint32_t(cfg.hidden_dim),
                                     last ? logits.data() : qkv_f5.data())) return nullptr;
                }
            }
            return logits.data();
        }
        for (int l = 0; l < cfg.n_layers; ++l) {
            rmsnorm(xb.data(), x.data(), rms_att[l].data(), cfg.dim, cfg.rms_eps);
            auto run_mm = [&](float* dst, uint32_t off, const std::vector<float>& hw, const float* in, int cols, int rows) -> bool {
                if (off != UINT32_MAX) return pool.matmul(dst, off, in, cols, rows);
                host_matmul_f32_omp(dst, hw.data(), in, cols, rows); return true;
            };
            if (loff[l].wq != UINT32_MAX && loff[l].wk != UINT32_MAX && loff[l].wv != UINT32_MAX) {
                if (!pool.matmul_qkv(q.data(), loff[l].wq, k_vec.data(), loff[l].wk, v_vec.data(), loff[l].wv, xb.data(), cfg.dim, cfg.dim, kv_dim)) return nullptr;
            } else {
                if (!run_mm(q.data(), loff[l].wq, hlayers[l].wq, xb.data(), cfg.dim, cfg.dim) ||
                    !run_mm(k_vec.data(), loff[l].wk, hlayers[l].wk, xb.data(), cfg.dim, kv_dim) ||
                    !run_mm(v_vec.data(), loff[l].wv, hlayers[l].wv, xb.data(), cfg.dim, kv_dim)) return nullptr;
            }
            for (int i = 0; i < cfg.dim; i += 2) {
                int hd = i % head_size;
                float freq = 1.0f / std::pow(cfg.rope_freq_base, float(hd) / float(head_size));
                float fcr = std::cos(float(pos) * freq), fci = std::sin(float(pos) * freq);
                float q0 = q[i], q1 = q[i + 1];
                q[i] = q0 * fcr - q1 * fci; q[i + 1] = q0 * fci + q1 * fcr;
                if (i < kv_dim) {
                    float k0 = k_vec[i], k1 = k_vec[i + 1];
                    k_vec[i] = k0 * fcr - k1 * fci; k_vec[i + 1] = k0 * fci + k1 * fcr;
                }
            }
            size_t loff_kv = size_t(l) * size_t(cfg.seq_len) * size_t(kv_dim);
            std::memcpy(key_cache.data() + loff_kv + pos * kv_dim, k_vec.data(), kv_dim * sizeof(float));
            std::memcpy(value_cache.data() + loff_kv + pos * kv_dim, v_vec.data(), kv_dim * sizeof(float));
            for (int h = 0; h < cfg.n_heads; ++h) {
                float* qh = q.data() + h * head_size;
                float* atth = att.data() + h * cfg.seq_len;
                int kv_h = h / kv_mul;
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = key_cache.data() + loff_kv + t * kv_dim + kv_h * head_size;
                    float score = 0.0f;
                    for (int i = 0; i < head_size; ++i) score += qh[i] * kh[i];
                    atth[t] = score / std::sqrt(float(head_size));
                }
                softmax(atth, pos + 1);
                float* xbh = xb.data() + h * head_size;
                std::memset(xbh, 0, head_size * sizeof(float));
                for (int t = 0; t <= pos; ++t) {
                    const float* vh = value_cache.data() + loff_kv + t * kv_dim + kv_h * head_size;
                    float a = atth[t];
                    for (int i = 0; i < head_size; ++i) xbh[i] += a * vh[i];
                }
            }
            if (!run_mm(xb2.data(), loff[l].wo, hlayers[l].wo, xb.data(), cfg.dim, cfg.dim)) return nullptr;
            for (int i = 0; i < cfg.dim; ++i) x[i] += xb2[i];
            rmsnorm(xb.data(), x.data(), rms_ffn[l].data(), cfg.dim, cfg.rms_eps);
            if (loff[l].w1 != UINT32_MAX && loff[l].w3 != UINT32_MAX) {
                if (!pool.matmul_pair(hb.data(), loff[l].w1, hb2.data(), loff[l].w3, xb.data(), cfg.dim, cfg.hidden_dim)) return nullptr;
            } else {
                if (!run_mm(hb.data(), loff[l].w1, hlayers[l].w1, xb.data(), cfg.dim, cfg.hidden_dim) ||
                    !run_mm(hb2.data(), loff[l].w3, hlayers[l].w3, xb.data(), cfg.dim, cfg.hidden_dim)) return nullptr;
            }
            for (int i = 0; i < cfg.hidden_dim; ++i) hb[i] = (hb[i] / (1.0f + std::exp(-hb[i]))) * hb2[i];
            if (!run_mm(xb.data(), loff[l].w2, hlayers[l].w2, hb.data(), cfg.hidden_dim, cfg.dim)) return nullptr;
            for (int i = 0; i < cfg.dim; ++i) x[i] += xb[i];
        }

        rmsnorm(x.data(), x.data(), rms_final.data(), cfg.dim, cfg.rms_eps);
        if (wclsOnSpu) {
            if (!pool.matmul(logits.data(), wclsOff, x.data(), cfg.dim, cfg.vocab_size)) return nullptr;
        } else {
            const float* wptr = wcls_host.data();
            const float* xptr = x.data();
            const int dim = cfg.dim;
            #pragma omp parallel for schedule(static)
            for (int v = 0; v < cfg.vocab_size; ++v) {
                const float* row = wptr + size_t(v) * dim;
                float s = 0.0f;
                #pragma omp simd reduction(+:s)
                for (int c = 0; c < dim; ++c) s += row[c] * xptr[c];
                logits[v] = s;
            }
        }
        return logits.data();
    };

    std::vector<int> prompt = tok.encode(promptStr, cfg.bos_id);
    if (prompt.empty()) prompt.push_back(std::max(0, cfg.bos_id));
    int endTok = tok.find_tok("<|end|>"), imEndTok = tok.find_tok("<|im_end|>");
    uint64_t rngState = 42ULL;
    std::printf("%s", promptStr.c_str());
    int token = prompt[0], pos = 0, genToks = 0;
    double tStart = now_ms(), tGenStart = 0.0;
    while (pos < steps && pos < cfg.seq_len) {
        float* l = forward(token, pos); if (!l) { std::fprintf(stderr, "\n[error] SPU fault or barrier timeout at pos=%d\n", pos); return 1; }
        int next = 0;
        if (pos + 1 < int(prompt.size())) {
            next = prompt[pos + 1];
        } else if (temp <= 0.0f) {
            next = int(std::max_element(l, l + cfg.vocab_size) - l);
        } else {
            float mx = *std::max_element(l, l + cfg.vocab_size), sum = 0.0f;
            for (int v = 0; v < cfg.vocab_size; ++v) { l[v] = std::exp((l[v] - mx) / temp); sum += l[v]; }
            rngState ^= rngState >> 12; rngState ^= rngState << 25; rngState ^= rngState >> 27;
            float coin = float((rngState * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f, cdf = 0.0f;
            for (int v = 0; v < cfg.vocab_size; ++v) { cdf += l[v] / sum; if (coin <= cdf) { next = v; break; } }
        }
        pos++;
        if (pos >= int(prompt.size())) {
            if (genToks == 0) tGenStart = now_ms();
            ++genToks;
            if (next == cfg.eos_id || (endTok != -1 && next == endTok) || (imEndTok != -1 && next == imEndTok)) break;
            std::printf("%s", tok.decode(next).c_str());
            std::fflush(stdout);
        }
        token = next;
    }
    double nowT = now_ms(), elapsed = std::max(0.001, nowT - tStart);
    double genElapsed = (genToks > 1) ? std::max(0.001, nowT - tGenStart) : elapsed;
    int genNet = (genToks > 1) ? (genToks - 1) : genToks;
    if (canFused5) pool.prof.print(stdout, uint64_t(pos), uint32_t(cfg.n_layers), pxvc::kv_stream_bytes_per_tok(uint32_t(cfg.n_layers), uint32_t(kv_dim), uint32_t(pos)));
    std::printf("\n\n4-SPE SpursEngine (GGUF) gen tok/s: %.2f (%d gen tokens in %.1f ms | total=%d tokens in %.1f ms)\n",
                double(genNet) / (genElapsed / 1000.0), genNet, genElapsed, pos, elapsed);
    return 0;
}



