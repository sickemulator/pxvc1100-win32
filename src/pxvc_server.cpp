#include <chrono>
// ============================================================================
// PART 1: Unified GGUF + .bin Server (Ollama /api/* + OpenAI /v1/*)
// ============================================================================
#define _WINSOCK_DEPRECATED_NO_WARNINGS
#include <winsock2.h>
#include <ws2tcpip.h>
#include "../include/pxvc_transport.hpp"
#include "../include/pxvc_telemetry.hpp"
#include "../include/pxvc_prof.hpp"
#include "../include/pxvc_kquants.hpp"
#include "../include/pxvc_quant_layout.hpp"
#include <algorithm>
#include <omp.h>
#include <immintrin.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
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
        } else bits = sign;
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f; std::memcpy(&f, &bits, 4); return f;
}

static std::string json_escape(const std::string& s) {
    std::string out; out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if      (c == '"')  out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 0x20) out.push_back(char(c));
    }
    return out;
}

static std::string json_get_string(const std::string& body, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t pos = body.rfind(pat);
    if (pos == std::string::npos) return "";
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) return "";
    pos = body.find('"', pos + 1);
    if (pos == std::string::npos) return "";
    std::string val;
    for (size_t i = pos + 1; i < body.size(); ++i) {
        if (body[i] == '\\' && i + 1 < body.size()) {
            char nxt = body[++i];
            if      (nxt == 'n')  val.push_back('\n');
            else if (nxt == 'r')  val.push_back('\r');
            else if (nxt == 't')  val.push_back('\t');
            else                  val.push_back(nxt);
        } else if (body[i] == '"') break;
        else val.push_back(body[i]);
    }
    return val;
}

static float json_get_number(const std::string& body, const std::string& key, float defVal) {
    std::string pat = "\"" + key + "\"";
    size_t pos = body.rfind(pat);
    if (pos == std::string::npos) return defVal;
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) return defVal;
    return float(std::atof(body.c_str() + pos + 1));
}

enum GgufType : uint32_t {
    GGUF_UINT8 = 0, GGUF_INT8 = 1, GGUF_UINT16 = 2, GGUF_INT16 = 3,
    GGUF_UINT32 = 4, GGUF_INT32 = 5, GGUF_FLOAT32 = 6, GGUF_BOOL = 7,
    GGUF_STRING = 8, GGUF_ARRAY = 9, GGUF_UINT64 = 10, GGUF_INT64 = 11, GGUF_FLOAT64 = 12
};
enum GgmlTensorType : uint32_t { GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q8_0 = 8 };

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
};


// ============================================================================
// PART 2A: 4-SPE Matmul Pool & Unified Tensor Packers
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

    static uint32_t pack_f32_matrix(std::vector<uint8_t>& arena, const float* src, uint32_t rows, uint32_t cols, QuantMode mode) {
        uint32_t stride = tensor_row_stride(GGML_Q4_0, cols, mode);
        uint32_t start = uint32_t(arena.size());
        arena.resize(size_t(start) + size_t(rows) * stride, 0);
        for (uint32_t r = 0; r < rows; ++r)
            pack_row_f32(arena.data() + start + size_t(r) * stride, src + size_t(r) * cols, cols, mode);
        return start;
    }

    static uint32_t repack_gguf_tensor(std::ifstream& f, uint64_t dataStart, const GgufTensorInfo& info,
                                       std::vector<uint8_t>& arena, QuantMode mode) {
        uint32_t cols = uint32_t(info.dims[0]), rows = (info.dims.size() > 1) ? uint32_t(info.dims[1]) : 1u;
        uint32_t numBlocks = cols >> 5, scalesBytes = (numBlocks * 4u + 15u) & ~15u;
        uint32_t stride = tensor_row_stride(info.type, cols, mode);
        uint32_t start = uint32_t(arena.size());
        arena.resize(size_t(start) + size_t(rows) * stride, 0);
        f.seekg(std::streamoff(dataStart + info.offset), std::ios::beg);

        if (mode == QuantMode::Q4) {
            if (const auto* fmt = pxvc::find_spurs_quant(info.type, cols)) {
                std::vector<uint8_t> raw(fmt->raw_row_bytes(cols));
                for (uint32_t r = 0; r < rows; ++r) {
                    f.read(reinterpret_cast<char*>(raw.data()), raw.size());
                    pxvc::repack_quant_row(*fmt, raw.data(), arena.data() + start + size_t(r) * stride, cols, fp16_to_fp32);
                }
                return start;
            }
        }
        std::vector<float> rowF32(cols);
        for (uint32_t r = 0; r < rows; ++r) {
            dequant_gguf_stream(info.type, f, rowF32.data(), cols, fp16_to_fp32);
            pack_row_f32(arena.data() + start + size_t(r) * stride, rowF32.data(), cols, mode);
        }
        return start;
    }


// ========================================================================
    // PART 2B: 4-SPE Pool Init, Single-XFER Matmul & Shutdown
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

        if (bigWBytes.empty() || bigWBytes.size() > size_t(UINT32_MAX) || dev.alloc_xdr(uint32_t(bigWBytes.size()), rwAttr, rwMap, xdrW) != 0) return fail();
        telem.set_xdr(bigWBytes.size(), 96ull * 1024ull * 1024ull);
        maxInBytes = (maxInDim * sizeof(float) + 127u) & ~127u;
        if (dev.alloc_xdr(maxInBytes + CTRL_BYTES, rwAttr, rwMap, xdrJob) != 0) return fail();
        if (dev.alloc_xdr(maxOutDim * sizeof(float), rwAttr, rwMap, xdrY) != 0) return fail();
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
    uint64_t dispatches = 0;
    bool dispatch_only(uint32_t wByteOffset, uint32_t xOff, uint32_t yByteOffset, uint32_t n, uint32_t d, bool sendX, uint32_t xBytesAligned) {
        if (wedged) return false;
        ++dispatches;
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
        for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128 + 8) != 0u) { wedged = true; return false; }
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
        ++dispatches;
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
        for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128 + 8) != 0u) { wedged = true; return false; }
        telem.record_dispatch(telem.now_us() - tUs0, 2.0 * double(dim) * double(dim + 2 * hiddenDim + nextRows));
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
// PART 3A: Unified Tokenizer (.bin + GGUF) & Math Helpers
// ============================================================================
struct UnifiedTokenizer {
    std::vector<std::string> vocab;
    std::vector<float> scores;
    std::unordered_map<std::string, int> lookup;
    bool isGguf = false;

    void build_index() {
        lookup.clear(); lookup.reserve(vocab.size());
        for (int i = 0; i < int(vocab.size()); ++i) lookup[vocab[i]] = i;
    }

    bool load_bin(const char* path, int vocab_size) {
        if (!path || vocab_size <= 0 || vocab_size > 2000000) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        int maxLen = 0;
        if (!f.read(reinterpret_cast<char*>(&maxLen), 4) || maxLen <= 0 || maxLen > 65536) return false;
        vocab.resize(size_t(vocab_size)); scores.resize(size_t(vocab_size));
        for (int i = 0; i < vocab_size; ++i) {
            int len = 0;
            if (!f.read(reinterpret_cast<char*>(&scores[i]), 4)) return false;
            if (!f.read(reinterpret_cast<char*>(&len), 4) || len < 0 || len > maxLen) return false;
            vocab[i].resize(size_t(len));
            if (len > 0 && !f.read(&vocab[i][0], len)) return false;
        }
        isGguf = false; build_index(); return true;
    }

    int find_tok(const std::string& s) const {
        auto it = lookup.find(s); return (it != lookup.end()) ? it->second : -1;
    }

 std::vector<int> encode(const std::string& text, int bos_id) const {
        std::vector<int> tokens;
        bool hasChatTags = (text.find("<|") != std::string::npos);
        if (!hasChatTags && bos_id >= 0 && bos_id != 1) tokens.push_back(bos_id);
        if (!isGguf) {
            tokens.push_back(1);
            if (!text.empty()) { int sp = find_tok(" "); if (sp != -1) tokens.push_back(sp); }
            for (char c : text) { int id = find_tok(std::string(1, c)); if (id != -1) tokens.push_back(id); }
            while (tokens.size() >= 2) {
                float best_sc = -1e10f; int best_id = -1, best_idx = -1;
                for (size_t i = 0; i + 1 < tokens.size(); ++i) {
                    int id = find_tok(vocab[tokens[i]] + vocab[tokens[i + 1]]);
                    if (id != -1) {
                        float sc = (id < int(scores.size())) ? scores[id] : -float(id);
                        if (sc > best_sc) { best_sc = sc; best_id = id; best_idx = int(i); }
                    }
                }
                if (best_idx == -1) break;
                tokens[best_idx] = best_id; tokens.erase(tokens.begin() + best_idx + 1);
            }
            return tokens;
        }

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
        if (isGguf) {
            auto rep = [&](const std::string& a, const std::string& b) {
                size_t p = 0; while ((p = s.find(a, p)) != std::string::npos) { s.replace(p, a.size(), b); p += b.size(); }
            };
            rep("\xE2\x96\x81", " "); rep("\xC4\xA0", " "); rep("\xC4\x8A", "\n");
        }
        if (s.size() == 6 && s.rfind("<0x", 0) == 0) {
            unsigned int bv = 0; std::sscanf(s.c_str() + 3, "%02x", &bv); return std::string(1, char(bv));
        }
        return s;
    }
};

static void rmsnorm(float* o, const float* x, const float* w, int n, float eps) {
    float ss = 0.0f; for (int j = 0; j < n; ++j) ss += x[j] * x[j];
    ss = 1.0f / std::sqrt(ss / float(n) + eps);
    for (int j = 0; j < n; ++j) o[j] = w[j] * (ss * x[j]);
}

static void softmax(float* x, int n) {
    float mv = *std::max_element(x, x + n), sum = 0.0f;
    for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mv); sum += x[i]; }
    for (int i = 0; i < n; ++i) x[i] /= sum;
}

// ============================================================================
// PART 3B-1: Unified .gguf + .bin Model Loader (GGUF Section)
// ============================================================================
struct LayerOff { uint32_t wq = 0, wk = 0, wv = 0, wo = 0, w1 = 0, w2 = 0, w3 = 0; };

struct UnifiedModel {
    int dim = 0, hidden_dim = 0, n_layers = 0, n_heads = 0, n_kv_heads = 0, vocab_size = 0, seq_len = 2048;
    int bos_id = 1, eos_id = 2;
    float rope_freq_base = 10000.0f, rms_eps = 1e-5f;
    bool wclsOnSpu = true, forceHostWcls = false;
    uint32_t wclsOff = 0;
    std::string modelName = "pxvc1100-spursengine";
    std::vector<float> tok_emb, wcls_host, rms_final;
    std::vector<std::vector<float>> rms_att, rms_ffn;
    struct HostLayer { std::vector<float> wq, wk, wv, wo, w1, w3, w2; };
std::vector<LayerOff> loff;
    std::vector<HostLayer> hlayers;
    int spuTensors = 0, hostTensors = 0;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> nativeMeta;
    std::vector<TensorOverride> overrides;
UnifiedTokenizer tok;

    bool load(const char* modelPath, const char* tokPath, SpuMatmulPool::QuantMode qmode, std::vector<uint8_t>& bigWBytes) {
        std::string mp = modelPath;
        size_t slash = mp.find_last_of("\\/");
        modelName = (slash != std::string::npos) ? mp.substr(slash + 1) : mp;

        std::ifstream f(modelPath, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.seekg(0, std::ios::beg);

        if (magic == 0x46554747u) {
            auto r_u32 = [&]() { uint32_t v = 0; f.read(reinterpret_cast<char*>(&v), 4); return v; };
            auto r_u64 = [&]() { uint64_t v = 0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
            auto r_f32 = [&]() { float v = 0; f.read(reinterpret_cast<char*>(&v), 4); return v; };
            auto r_str = [&]() {
                uint64_t l = r_u64(); if (!f || l > (16ULL * 1024ULL * 1024ULL)) return std::string{}; std::string s(size_t(l), '\0');
                if (l > 0) f.read(&s[0], std::streamsize(l));
                return s;
            };
            std::function<void(uint32_t)> skip = [&](uint32_t t) {
                if (t == GGUF_UINT8 || t == GGUF_INT8 || t == GGUF_BOOL) f.seekg(1, std::ios::cur);
                else if (t == GGUF_UINT16 || t == GGUF_INT16) f.seekg(2, std::ios::cur);
                else if (t == GGUF_UINT32 || t == GGUF_INT32 || t == GGUF_FLOAT32) f.seekg(4, std::ios::cur);
                else if (t == GGUF_UINT64 || t == GGUF_INT64 || t == GGUF_FLOAT64) f.seekg(8, std::ios::cur);
                else if (t == GGUF_STRING) { uint64_t l = r_u64(); f.seekg(std::streamoff(l), std::ios::cur); }
                else if (t == GGUF_ARRAY) { uint32_t et = r_u32(); uint64_t c = r_u64(); for (uint64_t i = 0; i < c; ++i) skip(et); }
            };

            r_u32(); r_u32();
            uint64_t tensorCount = r_u64(), kvCount = r_u64(); if (!f || tensorCount == 0 || tensorCount > 100000ULL || kvCount > 100000ULL) return false;
            uint32_t align = 32;
            for (uint64_t i = 0; i < kvCount; ++i) {
                std::string k = r_str(); uint32_t vt = r_u32();
                auto ew = [&](const char* s) { size_t l = std::strlen(s); return k.size() >= l && k.compare(k.size() - l, l, s) == 0; };
                if (vt == GGUF_UINT32 || vt == GGUF_INT32) {
                    uint32_t v = r_u32();
                    if      (ew(".embedding_length"))        dim = int(v);
                    else if (ew(".feed_forward_length"))     hidden_dim = int(v);
                    else if (ew(".block_count"))             n_layers = int(v);
                    else if (ew(".attention.head_count"))    n_heads = int(v);
                    else if (ew(".attention.head_count_kv")) n_kv_heads = int(v);
                    else if (ew(".context_length"))          seq_len = int(std::min<uint64_t>(v, 2048ULL));
                    else if (k == "tokenizer.ggml.bos_token_id") bos_id = int(v);
                    else if (k == "tokenizer.ggml.eos_token_id") eos_id = int(v);
                    else if (k == "general.alignment")       align = v;
                } else if (vt == GGUF_FLOAT32) {
                    float v = r_f32();
                    if (ew(".rope.freq_base")) rope_freq_base = v;
                    else if (ew(".attention.layer_norm_rms_epsilon")) rms_eps = v;
                } else if (k == "tokenizer.ggml.tokens" && vt == GGUF_ARRAY) {
                    r_u32(); uint64_t c = r_u64(); if (!f || c == 0 || c > 2000000ULL) return false; vocab_size = int(c); tok.vocab.resize(size_t(c));
                    for (uint64_t j = 0; j < c; ++j) tok.vocab[j] = r_str();
                } else if (k == "tokenizer.ggml.scores" && vt == GGUF_ARRAY) {
                    r_u32(); uint64_t c = r_u64(); if (!f || c > 2000000ULL) return false; tok.scores.resize(size_t(c));
                    for (uint64_t j = 0; j < c; ++j) tok.scores[j] = r_f32();
                } else skip(vt);
            }
            if (n_kv_heads == 0) n_kv_heads = n_heads;
            if (!f || align == 0 || (align & (align - 1u)) != 0u || align > 4096u || dim <= 0 || dim > 16384 || hidden_dim <= 0 || hidden_dim > 65536 || n_layers <= 0 || n_layers > 256 || n_heads <= 0 || n_kv_heads <= 0 || n_kv_heads > n_heads || (n_heads % n_kv_heads) != 0 || (dim % n_heads) != 0 || vocab_size <= 0 || vocab_size > 2000000 || seq_len <= 0) return false;
            if (bos_id < -1 || bos_id >= vocab_size || eos_id < -1 || eos_id >= vocab_size) return false;
            if (bos_id < -1 || bos_id >= vocab_size || eos_id < -1 || eos_id >= vocab_size) return false;
            tok.isGguf = true; tok.build_index();

            std::unordered_map<std::string, GgufTensorInfo> tmap;
            for (uint64_t i = 0; i < tensorCount; ++i) {
                GgufTensorInfo info{}; info.name = r_str(); uint32_t nd = r_u32(); if (!f || nd == 0 || nd > 8u) return false; info.dims.resize(nd);
                for (uint32_t d = 0; d < nd; ++d) info.dims[d] = r_u64();
                info.type = r_u32(); info.offset = r_u64(); tmap[info.name] = info;
            }
            uint64_t dataStart = (uint64_t(f.tellg()) + align - 1) & ~uint64_t(align - 1);
            auto read_f32 = [&](const std::string& name) {
                if (!tmap.count(name)) return std::vector<float>{};
                const auto& info = tmap.at(name); uint64_t cnt = 1; for (uint64_t d : info.dims) { if (d == 0 || cnt > (512ULL * 1024ULL * 1024ULL) / d) return std::vector<float>{}; cnt *= d; }
                std::vector<float> out(static_cast<size_t>(cnt));
                f.seekg(std::streamoff(dataStart + info.offset), std::ios::beg);
                if (!dequant_gguf_stream(info.type, f, out.data(), static_cast<size_t>(cnt), fp16_to_fp32)) return std::vector<float>{};
                return out;
            };
            tok_emb = read_f32("token_embd.weight"); if (tok_emb.size() != size_t(vocab_size) * size_t(dim)) return false;
	    std::printf("token_embd type=%u size=%zu sample=%f\n", tmap.at("token_embd.weight").type, tok_emb.size(), tok_emb.empty() ? 0.0f : tok_emb[0]);
            rms_final = read_f32("output_norm.weight"); if (rms_final.size() != size_t(dim)) return false;
            rms_att.resize(n_layers); rms_ffn.resize(n_layers); loff.resize(n_layers); hlayers.resize(n_layers);
            spuTensors = 0; hostTensors = 0;
            uint32_t dimStride = (qmode == SpuMatmulPool::QuantMode::Q4) ? SpuMatmulPool::q4_row_stride(dim)
                               : (qmode == SpuMatmulPool::QuantMode::Q8) ? SpuMatmulPool::q8_row_stride(dim) : uint32_t(dim) * 4u;
            auto place_weight = [&](const std::string& tname, uint32_t& spuOff, std::vector<float>& hostBuf) {
                const auto& info = tmap.at(tname);
                uint32_t cols = uint32_t(info.dims[0]);
                uint32_t rows = (info.dims.size() > 1) ? uint32_t(info.dims[1]) : 1u;
                uint32_t rStride = SpuMatmulPool::tensor_row_stride(info.type, cols, qmode);
                size_t needBytes = size_t(rows) * rStride;
                int ov = match_tensor_override(tname, overrides);
                bool wantSpu = (ov == 1) || (ov == -1 && (bigWBytes.size() + needBytes <= (96u * 1024u * 1024u)));
                if (wantSpu && (bigWBytes.size() + needBytes <= (96u * 1024u * 1024u))) {
                    spuOff = SpuMatmulPool::repack_gguf_tensor(f, dataStart, info, bigWBytes, qmode);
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
                    hostBuf = read_f32(tname); if (hostBuf.empty()) return false;
                    ++hostTensors;
                }
                return true;
            };
            for (int l = 0; l < n_layers; ++l) {
                std::string p = "blk." + std::to_string(l) + ".";
                rms_att[l] = read_f32(p + "attn_norm.weight");
                rms_ffn[l] = read_f32(p + "ffn_norm.weight");
                if (rms_att[l].empty() || rms_ffn[l].empty()) return false;
                if (!place_weight(p + "attn_q.weight",      loff[l].wq, hlayers[l].wq) ||
                    !place_weight(p + "attn_k.weight",      loff[l].wk, hlayers[l].wk) ||
                    !place_weight(p + "attn_v.weight",      loff[l].wv, hlayers[l].wv) ||
                    !place_weight(p + "attn_output.weight", loff[l].wo, hlayers[l].wo) ||
                    !place_weight(p + "ffn_gate.weight",    loff[l].w1, hlayers[l].w1) ||
                    !place_weight(p + "ffn_up.weight",      loff[l].w3, hlayers[l].w3) ||
                    !place_weight(p + "ffn_down.weight",    loff[l].w2, hlayers[l].w2)) return false;
            }            int wclsOv = match_tensor_override(tmap.count("output.weight") ? "output.weight" : "token_embd.weight", overrides);
            const auto& outInfo = tmap.count("output.weight") ? tmap.at("output.weight") : tmap.at("token_embd.weight");
            uint32_t wclsStride = SpuMatmulPool::tensor_row_stride(outInfo.type, uint32_t(dim), qmode);
            wclsOnSpu = ((wclsOv == 1) || (wclsOv == -1 && !forceHostWcls && (vocab_size <= 16384))) &&
                        ((bigWBytes.size() + size_t(vocab_size) * wclsStride) <= (68u * 1024u * 1024u));
            if (wclsOnSpu) {
                wclsOff = SpuMatmulPool::repack_gguf_tensor(f, dataStart, outInfo, bigWBytes, qmode);
                if (qmode == SpuMatmulPool::QuantMode::Q4) {
                    if (const auto* fmt = pxvc::find_spurs_quant(outInfo.type, uint32_t(dim)); fmt && fmt->qtype != 0u)
                        nativeMeta[wclsOff] = {fmt->geom_word(), wclsStride};
                }
            }
            else if (tmap.count("output.weight")) { wcls_host = read_f32("output.weight"); if (wcls_host.empty()) return false; }
            else wcls_host = tok_emb;
            return true;
        }

        int hdr[7]{};
        if (!f.read(reinterpret_cast<char*>(hdr), 28)) return false;
        dim = hdr[0]; hidden_dim = hdr[1]; n_layers = hdr[2]; n_heads = hdr[3]; n_kv_heads = hdr[4];
        bool shared = hdr[5] > 0; vocab_size = std::abs(hdr[5]); seq_len = hdr[6]; bos_id = -1; eos_id = 1;
        if (dim <= 0 || dim > 16384 || hidden_dim <= 0 || hidden_dim > 65536 || n_layers <= 0 || n_layers > 256 ||
            n_heads <= 0 || n_kv_heads <= 0 || n_kv_heads > n_heads || (n_heads % n_kv_heads) != 0 || (dim % n_heads) != 0 || vocab_size <= 0 || vocab_size > 2000000 ||
            seq_len <= 0 || seq_len > 2048) return false;
        int kv_dim = (dim * n_kv_heads) / n_heads, head_size = dim / n_heads;
        if (kv_dim <= 0 || head_size <= 0) return false;
        tok_emb.resize(size_t(vocab_size) * size_t(dim));
        if (!f.read(reinterpret_cast<char*>(tok_emb.data()), std::streamsize(tok_emb.size() * 4))) return false;
        rms_att.resize(n_layers); rms_ffn.resize(n_layers); loff.resize(n_layers); hlayers.resize(n_layers);
        for (int l = 0; l < n_layers; ++l) {
            rms_att[l].resize(size_t(dim));
            if (!f.read(reinterpret_cast<char*>(rms_att[l].data()), std::streamsize(size_t(dim) * 4))) return false;
        }
        std::vector<float> tWq(size_t(n_layers) * size_t(dim) * size_t(dim)), tWk(size_t(n_layers) * size_t(dim) * size_t(kv_dim));
        std::vector<float> tWv(size_t(n_layers) * size_t(dim) * size_t(kv_dim)), tWo(size_t(n_layers) * size_t(dim) * size_t(dim));
        if (!f.read(reinterpret_cast<char*>(tWq.data()), std::streamsize(tWq.size() * 4)) ||
            !f.read(reinterpret_cast<char*>(tWk.data()), std::streamsize(tWk.size() * 4)) ||
            !f.read(reinterpret_cast<char*>(tWv.data()), std::streamsize(tWv.size() * 4)) ||
            !f.read(reinterpret_cast<char*>(tWo.data()), std::streamsize(tWo.size() * 4))) return false;
        for (int l = 0; l < n_layers; ++l) {
            rms_ffn[l].resize(size_t(dim));
            if (!f.read(reinterpret_cast<char*>(rms_ffn[l].data()), std::streamsize(size_t(dim) * 4))) return false;
        }
        std::vector<float> tW1(size_t(n_layers) * size_t(hidden_dim) * size_t(dim)), tW2(size_t(n_layers) * size_t(dim) * size_t(hidden_dim)), tW3(size_t(n_layers) * size_t(hidden_dim) * size_t(dim));
        if (!f.read(reinterpret_cast<char*>(tW1.data()), std::streamsize(tW1.size() * 4)) ||
            !f.read(reinterpret_cast<char*>(tW2.data()), std::streamsize(tW2.size() * 4)) ||
            !f.read(reinterpret_cast<char*>(tW3.data()), std::streamsize(tW3.size() * 4))) return false;
        rms_final.resize(size_t(dim));
        if (!f.read(reinterpret_cast<char*>(rms_final.data()), std::streamsize(size_t(dim) * 4))) return false;
        f.seekg(std::streamoff(size_t(seq_len) * size_t(head_size) * 4), std::ios::cur);
        std::vector<float> tWcls;
        if (!shared) { tWcls.resize(size_t(vocab_size) * size_t(dim)); if (!f.read(reinterpret_cast<char*>(tWcls.data()), std::streamsize(tWcls.size() * 4))) return false; }

        for (int l = 0; l < n_layers; ++l) {
            loff[l].wq = SpuMatmulPool::pack_f32_matrix(bigWBytes, tWq.data() + size_t(l) * dim * dim, dim, dim, qmode);
            loff[l].wk = SpuMatmulPool::pack_f32_matrix(bigWBytes, tWk.data() + size_t(l) * dim * kv_dim, kv_dim, dim, qmode);
            loff[l].wv = SpuMatmulPool::pack_f32_matrix(bigWBytes, tWv.data() + size_t(l) * dim * kv_dim, kv_dim, dim, qmode);
            loff[l].wo = SpuMatmulPool::pack_f32_matrix(bigWBytes, tWo.data() + size_t(l) * dim * dim, dim, dim, qmode);
            loff[l].w1 = SpuMatmulPool::pack_f32_matrix(bigWBytes, tW1.data() + size_t(l) * hidden_dim * dim, hidden_dim, dim, qmode);
            loff[l].w3 = SpuMatmulPool::pack_f32_matrix(bigWBytes, tW3.data() + size_t(l) * hidden_dim * dim, hidden_dim, dim, qmode);
            loff[l].w2 = SpuMatmulPool::pack_f32_matrix(bigWBytes, tW2.data() + size_t(l) * dim * hidden_dim, dim, hidden_dim, qmode);
        }
        wclsOff = SpuMatmulPool::pack_f32_matrix(bigWBytes, shared ? tok_emb.data() : tWcls.data(), vocab_size, dim, qmode);
        return tok.load_bin(tokPath, vocab_size);
    }
};

// ============================================================================
// PART 4A: Server Startup & Transformer Inference Closure
// ============================================================================
static std::string resolve_spu_elf(const std::string& explicitElf, const char* defaultName) {
    auto exists = [](const std::string& p) -> bool {
        if (p.empty()) return false;
        std::ifstream f(p, std::ios::binary);
        return f.good();
    };
    if (exists(explicitElf)) return explicitElf;
    if (const char* envElf = std::getenv("SPURS_ELF_PATH")) {
        if (exists(envElf)) return envElf;
    }
    char exeBuf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameA(nullptr, exeBuf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        std::string exeDir(exeBuf, len);
        size_t slash = exeDir.find_last_of("\\/");
        if (slash != std::string::npos) {
            exeDir.resize(slash);
            std::string cand1 = exeDir + "\\spu\\" + defaultName;
            if (exists(cand1)) return cand1;
            std::string cand2 = exeDir + "\\" + defaultName;
            if (exists(cand2)) return cand2;
        }
    }
    std::string rel1 = std::string("spu\\") + defaultName;
    if (exists(rel1)) return rel1;
    if (exists(defaultName)) return defaultName;
    return explicitElf.empty() ? rel1 : explicitElf;
}

int main(int argc, char** argv) {
    std::string modelPath;
    std::string tokPath = "tokenizer.bin";
    std::string customElf;
    std::string corsOrigins = "localhost";
    bool logPrompts = (std::getenv("PXVC_LOG_PROMPTS") && std::string(std::getenv("PXVC_LOG_PROMPTS")) == "1");
    int port = 11434; bool noFused5 = false;
    SpuMatmulPool::QuantMode qmode = SpuMatmulPool::QuantMode::Q4;

    UnifiedModel mdl;
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "-h" || flag == "--help") {
            std::printf("Usage: pxvc_server.exe -m <model.gguf> [-p <port>] [--q4|--q8|--fp32] [--elf <path>] [--host-wcls] [--no-fused5] [--cors-origins <localhost|origin|*>] [--log-prompts]\n");
            return 0;
        }
        if (flag == "--fp32")     qmode = SpuMatmulPool::QuantMode::FP32;
        else if (flag == "--q8")  qmode = SpuMatmulPool::QuantMode::Q8;
        else if (flag == "--q4")  qmode = SpuMatmulPool::QuantMode::Q4;
        else if (flag == "--host-wcls") mdl.forceHostWcls = true; else if (flag == "--no-fused5") noFused5 = true; else if (flag == "--log-prompts") logPrompts = true;
        else if ((flag == "--override-tensor" || flag == "-ot") && i + 1 < argc) {
            std::string spec = argv[++i]; auto eq = spec.rfind('=');
            if (eq != std::string::npos) {
                std::string rhs = spec.substr(eq + 1);
                bool spu = (rhs == "SPE" || rhs == "SPU" || rhs == "GPU" || rhs == "1");
                mdl.overrides.push_back({std::regex(spec.substr(0, eq)), spu});
            }
        }
        else if (i + 1 < argc) {
            if      (flag == "-m")     modelPath = argv[++i];
            else if (flag == "-z")     tokPath   = argv[++i];
            else if (flag == "-p")     port      = std::atoi(argv[++i]);
            else if (flag == "--elf")  customElf = argv[++i];
            else if (flag == "--cors-origins") corsOrigins = argv[++i];
        }
    }

    if (modelPath.empty()) {
        std::printf("ERROR: Missing required -m <model.gguf> argument (model weights are not bundled).\n");
        std::printf("Usage: pxvc_server.exe -m <model.gguf> [-p <port>] [--q4|--q8|--fp32] [--elf <path>]\n");
        return 1;
    }

    std::vector<uint8_t> bigWBytes;
    if (!mdl.load(modelPath.c_str(), tokPath.c_str(), qmode, bigWBytes)) {
        std::printf("Failed to load model: %s\n", modelPath.c_str()); return 1;
    }

    const char* defaultElfName = (qmode == SpuMatmulPool::QuantMode::Q4) ? "llama_matmul_q4.elf"
                               : (qmode == SpuMatmulPool::QuantMode::Q8) ? "llama_matmul_q8.elf" : "llama_matmul.elf";
    std::string resolvedElf = resolve_spu_elf(customElf, defaultElfName);
    const char* elfPath = resolvedElf.c_str();

    Device dev;
    if (!dev.open() || !dev.boot_if_needed()) { std::printf("PxVC1100 open/boot failed\n"); return 1; }
    SpursCmd conn{}; conn.op = SP3_SESSION_CONNECT; conn.len = 4;
    if (dev.cmd(conn) != 0) { std::printf("SP3_SESSION_CONNECT failed\n"); return 1; }

    SpuMatmulPool pool(dev);
    pool.qmode = qmode;
    int kv_dim = (mdl.dim * mdl.n_kv_heads) / mdl.n_heads, head_size = mdl.dim / mdl.n_heads;
    uint32_t maxDim = uint32_t(std::max({mdl.dim + 2 * kv_dim, 2 * mdl.hidden_dim, mdl.wclsOnSpu ? mdl.vocab_size : 0}));
    pool.nativeMeta = mdl.nativeMeta;
    if (!pool.init(elfPath, bigWBytes, uint32_t(std::max(mdl.dim, mdl.hidden_dim)), maxDim)) {
        std::printf("Failed to initialize 4-SPE pool\n"); return 1;
    }
    auto qt_of = [&](uint32_t o) { auto it = mdl.nativeMeta.find(o); return it == mdl.nativeMeta.end() ? 0u : (it->second.first & 0xFFu); };
    bool uniform = true;
    for (int l = 0; l < mdl.n_layers; ++l)
        uniform &= (qt_of(mdl.loff[l].wq) == qt_of(mdl.loff[l].wk)) && (qt_of(mdl.loff[l].wk) == qt_of(mdl.loff[l].wv)) && (qt_of(mdl.loff[l].w1) == qt_of(mdl.loff[l].w3));
    bool canFused5 = !noFused5 && uniform && (qmode == SpuMatmulPool::QuantMode::Q4) && (mdl.spuTensors == 7 * mdl.n_layers) &&
                     ((mdl.dim & 15) == 0) && ((mdl.hidden_dim & 15) == 0) && (((mdl.dim + 2 * kv_dim) & 15) == 0) &&
                     (mdl.dim <= 2048) && (mdl.hidden_dim <= 2048) && (!mdl.wclsOnSpu || ((mdl.vocab_size & 15) == 0 && mdl.vocab_size <= 65536));
    if (canFused5) {
        std::vector<float> allNorms;
        allNorms.reserve(size_t(2 * mdl.n_layers + 1) * mdl.dim);
        for (int l = 0; l < mdl.n_layers; ++l) allNorms.insert(allNorms.end(), mdl.rms_ffn[l].begin(), mdl.rms_ffn[l].end());
        for (int l = 0; l < mdl.n_layers; ++l) allNorms.insert(allNorms.end(), mdl.rms_att[l].begin(), mdl.rms_att[l].end());
        allNorms.insert(allNorms.end(), mdl.rms_final.begin(), mdl.rms_final.end());
        if (!pool.setup_fused5(allNorms, uint32_t(mdl.dim))) canFused5 = false;
        else if (!pool.calibrate_ticks()) std::printf("[calib] decrementer calibration unavailable (ELF without cmd 7?); SPE stamps stay raw ticks\n");
    }
    std::printf("Loaded %s (%.2f MB XDR, tensors=%d SPE / %d Host, wcls=%s%s)\n", mdl.modelName.c_str(),
                double(bigWBytes.size()) / (1024.0 * 1024.0), mdl.spuTensors, mdl.hostTensors,
                mdl.wclsOnSpu ? "SPE" : "Host", canFused5 ? ", fused5" : "");
    std::vector<float> x(mdl.dim), xb(mdl.dim), xb2(mdl.dim), q(mdl.dim), k_vec(kv_dim), v_vec(kv_dim);
    std::vector<float> hb(mdl.hidden_dim), hb2(mdl.hidden_dim), att(size_t(mdl.n_heads) * size_t(mdl.seq_len)), logits(mdl.vocab_size);
    std::vector<float> key_cache(size_t(mdl.n_layers) * mdl.seq_len * kv_dim), value_cache(size_t(mdl.n_layers) * mdl.seq_len * kv_dim);
    uint64_t rngState = 42ULL; std::vector<int> kvTokens;

    auto generate_text = [&](const std::string& promptStr, int maxTokens, float temp) -> std::string {
        if (pool.wedged) return "[error: SPU wedged on earlier barrier/fault; restart pxvc_server]";
        pool.dispatches = 0; pool.prof.reset_counters();
        auto reqT0 = std::chrono::steady_clock::now(); auto genT0 = reqT0; bool genStarted = false; int genToks = 0;
        std::vector<int> prompt = mdl.tok.encode(promptStr, mdl.bos_id);
        if (prompt.empty()) prompt.push_back(std::max(0, mdl.bos_id)); if (int(prompt.size()) > mdl.seq_len) return "[error: prompt exceeds max context length]"; maxTokens = std::max(0, std::min(maxTokens, mdl.seq_len));
        size_t keep = 0; while (keep < kvTokens.size() && keep + 1 < prompt.size() && kvTokens[keep] == prompt[keep]) ++keep; kvTokens.resize(keep);
        if (logPrompts) std::printf("[REQ] prompt=\"%s\" (toks=%zu, kv_reused=%zu)\n", promptStr.c_str(), prompt.size(), keep);
        else std::printf("[REQ] prompt=<redacted> (chars=%zu, toks=%zu, kv_reused=%zu)\n", promptStr.size(), prompt.size(), keep); int steps = std::min(mdl.seq_len, int(prompt.size()) + maxTokens);
        int token = prompt[keep], pos = int(keep), kv_mul = (mdl.n_kv_heads > 0) ? (mdl.n_heads / mdl.n_kv_heads) : 0; if (kv_mul <= 0) return {};
        std::string out;

        std::vector<float> qkv_f5(mdl.dim + 2 * kv_dim);
        while (pos < steps) {
            if (token < 0 || token >= mdl.vocab_size || size_t(token + 1) * size_t(mdl.dim) > mdl.tok_emb.size()) return "[error: out-of-range token ID]";
            if (token < 0 || token >= mdl.vocab_size || size_t(token + 1) * size_t(mdl.dim) > mdl.tok_emb.size()) return {};
            std::memcpy(x.data(), mdl.tok_emb.data() + size_t(token) * mdl.dim, mdl.dim * 4);
            if (canFused5) {
                const uint32_t qkvRows = uint32_t(mdl.dim + 2 * kv_dim);
                const uint32_t L = uint32_t(mdl.n_layers), D4 = uint32_t(mdl.dim) * 4u;
                if (!pool.fused5(SpuMatmulPool::F5_NEXT | SpuMatmulPool::F5_COPYRES, x.data(), 0, 0, 0, 0,
                                 L * D4, mdl.loff[0].wq, qkvRows, uint32_t(mdl.dim), uint32_t(mdl.hidden_dim), qkv_f5.data())) return "[error: SPU fused5 fault or timeout]";
                for (int l = 0; l < mdl.n_layers; ++l) {
                    auto pA0 = pxvc::prof_clock::now();
                    float* q_p = qkv_f5.data(), *k_p = qkv_f5.data() + mdl.dim, *v_p = qkv_f5.data() + mdl.dim + kv_dim;
                    for (int i = 0; i < mdl.dim; i += 2) {
                        int hd = i % head_size;
                        float freq = 1.0f / std::pow(mdl.rope_freq_base, float(hd) / float(head_size));
                        float fcr = std::cos(float(pos) * freq), fci = std::sin(float(pos) * freq);
                        float q0 = q_p[i], q1 = q_p[i + 1];
                        q_p[i] = q0 * fcr - q1 * fci; q_p[i + 1] = q0 * fci + q1 * fcr;
                        if (i < kv_dim) { float k0 = k_p[i], k1 = k_p[i + 1]; k_p[i] = k0 * fcr - k1 * fci; k_p[i + 1] = k0 * fci + k1 * fcr; }
                    }
                    size_t cOff = (size_t(l) * mdl.seq_len + pos) * kv_dim;
                    std::memcpy(key_cache.data() + cOff, k_p, kv_dim * 4);
                    std::memcpy(value_cache.data() + cOff, v_p, kv_dim * 4);
                    for (int h = 0; h < mdl.n_heads; ++h) {
                        float* qh = q_p + h * head_size, *atth = att.data() + h * mdl.seq_len;
                        for (int t = 0; t <= pos; ++t) {
                            const float* kh = key_cache.data() + (size_t(l) * mdl.seq_len + t) * kv_dim + (h / kv_mul) * head_size;
                            float sc = 0.0f; for (int i = 0; i < head_size; ++i) sc += qh[i] * kh[i];
                            atth[t] = sc / std::sqrt(float(head_size));
                        }
                        softmax(atth, pos + 1);
                        float* xbh = xb.data() + h * head_size; std::memset(xbh, 0, head_size * 4);
                        for (int t = 0; t <= pos; ++t) {
                            const float* vh = value_cache.data() + (size_t(l) * mdl.seq_len + t) * kv_dim + (h / kv_mul) * head_size;
                            for (int i = 0; i < head_size; ++i) xbh[i] += atth[t] * vh[i];
                        }
                    }
                    pool.prof.host_attn_ms += pxvc::prof_ms(pA0, pxvc::prof_clock::now());
                    const bool last = (l + 1 == mdl.n_layers);
                    if (last && !mdl.wclsOnSpu) {
                        if (!pool.fused5(SpuMatmulPool::F5_LAYER, xb.data(), mdl.loff[l].wo, mdl.loff[l].w1, mdl.loff[l].w2,
                                         uint32_t(l) * D4, 0u, 0u, 0u, uint32_t(mdl.dim), uint32_t(mdl.hidden_dim), nullptr)) return "[error: SPU fused5 fault or timeout]";
                        auto pW0 = pxvc::prof_clock::now();   // last-layer residual readback + host final norm + wcls
                        uint32_t resBytes = (uint32_t(mdl.dim) * sizeof(float) + 127u) & ~127u;
                        if (pool.dev.xfer(pool.xdrRes.mem, 0, pool.dmaY, resBytes, false) != 0) return "[error: SPU DMA read failed]";
                        const auto* rsrc = reinterpret_cast<const uint32_t*>(pool.dmaY);
                        auto* rdst = reinterpret_cast<uint32_t*>(x.data());
                        for (int i = 0; i < mdl.dim; ++i) rdst[i] = _byteswap_ulong(rsrc[i]);
                        rmsnorm(x.data(), x.data(), mdl.rms_final.data(), mdl.dim, mdl.rms_eps);
                        const float* wptr = mdl.wcls_host.empty() ? mdl.tok_emb.data() : mdl.wcls_host.data();
                        host_matmul_f32_omp(logits.data(), wptr, x.data(), mdl.dim, mdl.vocab_size);
                        pool.prof.host_wcls_ms += pxvc::prof_ms(pW0, pxvc::prof_clock::now());
                    } else {
                        if (!pool.fused5(SpuMatmulPool::F5_LAYER | SpuMatmulPool::F5_NEXT, xb.data(),
                                         mdl.loff[l].wo, mdl.loff[l].w1, mdl.loff[l].w2, uint32_t(l) * D4,
                                         last ? 2u * L * D4 : (L + uint32_t(l) + 1u) * D4,
                                         last ? mdl.wclsOff : mdl.loff[l + 1].wq,
                                         last ? uint32_t(mdl.vocab_size) : qkvRows,
                                         uint32_t(mdl.dim), uint32_t(mdl.hidden_dim),
                                         last ? logits.data() : qkv_f5.data())) return "[error: SPU fused5 fault or timeout]";
                    }
                }
            } else
            for (int l = 0; l < mdl.n_layers; ++l) {
                rmsnorm(xb.data(), x.data(), mdl.rms_att[l].data(), mdl.dim, mdl.rms_eps);
                if (mdl.loff[l].wq != UINT32_MAX && mdl.loff[l].wk != UINT32_MAX && mdl.loff[l].wv != UINT32_MAX) { if (!pool.matmul_qkv(q.data(), mdl.loff[l].wq, k_vec.data(), mdl.loff[l].wk, v_vec.data(), mdl.loff[l].wv, xb.data(), mdl.dim, mdl.dim, kv_dim)) return "[error: SPU matmul_qkv fault or timeout]"; } else { if (mdl.loff[l].wq != UINT32_MAX) { if (!pool.matmul(q.data(), mdl.loff[l].wq, xb.data(), mdl.dim, mdl.dim)) return "[error: SPU matmul fault or timeout]"; } else if (!mdl.hlayers[l].wq.empty()) host_matmul_f32_omp(q.data(), mdl.hlayers[l].wq.data(), xb.data(), mdl.dim, mdl.dim); if (mdl.loff[l].wk != UINT32_MAX) { if (!pool.matmul(k_vec.data(), mdl.loff[l].wk, xb.data(), mdl.dim, kv_dim)) return "[error: SPU matmul fault or timeout]"; } else if (!mdl.hlayers[l].wk.empty()) host_matmul_f32_omp(k_vec.data(), mdl.hlayers[l].wk.data(), xb.data(), mdl.dim, kv_dim); if (mdl.loff[l].wv != UINT32_MAX) { if (!pool.matmul(v_vec.data(), mdl.loff[l].wv, xb.data(), mdl.dim, kv_dim)) return "[error: SPU matmul fault or timeout]"; } else if (!mdl.hlayers[l].wv.empty()) host_matmul_f32_omp(v_vec.data(), mdl.hlayers[l].wv.data(), xb.data(), mdl.dim, kv_dim); }
                if (false) {}
                for (int i = 0; i < mdl.dim; i += 2) {
                    int hd = i % head_size;
                    float val = float(pos) / std::pow(mdl.rope_freq_base, float(hd) / float(head_size));
                    float fcr = std::cos(val), fci = std::sin(val);
                    float q0 = q[i], q1 = q[i + 1]; q[i] = q0 * fcr - q1 * fci; q[i + 1] = q0 * fci + q1 * fcr;
                    if (i < kv_dim) { float k0 = k_vec[i], k1 = k_vec[i + 1]; k_vec[i] = k0 * fcr - k1 * fci; k_vec[i + 1] = k0 * fci + k1 * fcr; }
                }
                size_t cOff = (size_t(l) * mdl.seq_len + pos) * kv_dim;
                std::memcpy(key_cache.data() + cOff, k_vec.data(), kv_dim * 4);
                std::memcpy(value_cache.data() + cOff, v_vec.data(), kv_dim * 4);
                for (int h = 0; h < mdl.n_heads; ++h) {
                    float* qh = q.data() + h * head_size, *atth = att.data() + h * mdl.seq_len;
                    for (int t = 0; t <= pos; ++t) {
                        const float* kh = key_cache.data() + (size_t(l) * mdl.seq_len + t) * kv_dim + (h / kv_mul) * head_size;
                        float sc = 0.0f; for (int i = 0; i < head_size; ++i) sc += qh[i] * kh[i];
                        atth[t] = sc / std::sqrt(float(head_size));
                    }
                    softmax(atth, pos + 1);
                    float* xbh = xb.data() + h * head_size; std::memset(xbh, 0, head_size * 4);
                    for (int t = 0; t <= pos; ++t) {
                        const float* vh = value_cache.data() + (size_t(l) * mdl.seq_len + t) * kv_dim + (h / kv_mul) * head_size;
                        for (int i = 0; i < head_size; ++i) xbh[i] += atth[t] * vh[i];
                    }
                }
                if (mdl.loff[l].wo != UINT32_MAX) { if (!pool.matmul(xb2.data(), mdl.loff[l].wo, xb.data(), mdl.dim, mdl.dim)) return "[error: SPU matmul fault or timeout]"; } else host_matmul_f32_omp(xb2.data(), mdl.hlayers[l].wo.data(), xb.data(), mdl.dim, mdl.dim);
                for (int i = 0; i < mdl.dim; ++i) x[i] += xb2[i];
                rmsnorm(xb.data(), x.data(), mdl.rms_ffn[l].data(), mdl.dim, mdl.rms_eps);
                if (mdl.loff[l].w1 != UINT32_MAX && mdl.loff[l].w3 != UINT32_MAX) { if (!pool.matmul_pair(hb.data(), mdl.loff[l].w1, hb2.data(), mdl.loff[l].w3, xb.data(), mdl.dim, mdl.hidden_dim)) return "[error: SPU matmul_pair fault or timeout]"; } else { if (mdl.loff[l].w1 != UINT32_MAX) { if (!pool.matmul(hb.data(), mdl.loff[l].w1, xb.data(), mdl.dim, mdl.hidden_dim)) return "[error: SPU matmul fault or timeout]"; } else if (!mdl.hlayers[l].w1.empty()) host_matmul_f32_omp(hb.data(), mdl.hlayers[l].w1.data(), xb.data(), mdl.dim, mdl.hidden_dim); if (mdl.loff[l].w3 != UINT32_MAX) { if (!pool.matmul(hb2.data(), mdl.loff[l].w3, xb.data(), mdl.dim, mdl.hidden_dim)) return "[error: SPU matmul fault or timeout]"; } else if (!mdl.hlayers[l].w3.empty()) host_matmul_f32_omp(hb2.data(), mdl.hlayers[l].w3.data(), xb.data(), mdl.dim, mdl.hidden_dim); } for (int i = 0; i < mdl.hidden_dim; ++i) hb[i] = (hb[i] / (1.0f + std::exp(-hb[i]))) * hb2[i]; if (mdl.loff[l].w2 != UINT32_MAX) { if (!pool.matmul(xb.data(), mdl.loff[l].w2, hb.data(), mdl.hidden_dim, mdl.dim)) return "[error: SPU matmul fault or timeout]"; } else if (!mdl.hlayers[l].w2.empty()) host_matmul_f32_omp(xb.data(), mdl.hlayers[l].w2.data(), hb.data(), mdl.hidden_dim, mdl.dim);
                if (false) {}
                for (int i = 0; i < mdl.dim; ++i) x[i] += xb[i];
            }
            if (!canFused5) {
            rmsnorm(x.data(), x.data(), mdl.rms_final.data(), mdl.dim, mdl.rms_eps);
            if (mdl.wclsOnSpu) { if (!pool.matmul(logits.data(), mdl.wclsOff, x.data(), mdl.dim, mdl.vocab_size)) return "[error: SPU matmul fault or timeout]"; }
            else {
                const float* wptr = mdl.wcls_host.empty() ? mdl.tok_emb.data() : mdl.wcls_host.data();
                const float* xptr = x.data();
                const int dim = mdl.dim;
                #pragma omp parallel for schedule(static)
                for (int v = 0; v < mdl.vocab_size; ++v) {
                    const float* row = wptr + size_t(v) * dim;
                    float s = 0.0f;
                    #pragma omp simd reduction(+:s)
                    for (int c = 0; c < dim; ++c) s += row[c] * xptr[c];
                    logits[v] = s;
                }
            }
            }
            int next = (pos + 1 < int(prompt.size())) ? prompt[pos + 1] : 0;
            if (pos + 1 >= int(prompt.size())) {
                if (temp <= 0.0f) next = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
                else {
                    for (float& v : logits) v /= temp;
                    softmax(logits.data(), mdl.vocab_size);
                    rngState ^= rngState >> 12; rngState ^= rngState << 25; rngState ^= rngState >> 27;
                    float coin = float((rngState * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f, cdf = 0.0f;
                    for (int i = 0; i < mdl.vocab_size; ++i) { cdf += logits[i]; if (coin < cdf) { next = i; break; } }
                }
            }
         kvTokens.push_back(token); pos++;
         if (pos >= int(prompt.size())) {
             if (!genStarted) { genT0 = std::chrono::steady_clock::now(); genStarted = true; } ++genToks;
             int endTok = mdl.tok.find_tok("<|end|>");
             int imEnd  = mdl.tok.find_tok("<|im_end|>");
             if (next == mdl.eos_id || (endTok != -1 && next == endTok) || (imEnd != -1 && next == imEnd)) break;
             out += mdl.tok.decode(next);
         }
         token = next;
        }
        auto nowT = std::chrono::steady_clock::now(); double totMs = std::max(0.001, std::chrono::duration<double, std::milli>(nowT - reqT0).count()); double genMs = genStarted ? std::max(0.001, std::chrono::duration<double, std::milli>(nowT - genT0).count()) : totMs; std::printf("[profile] mode=%s prompt=%zu gen=%d elapsed=%.2fms gen_speed=%.2f tok/s (total=%.2f tok/s) dispatches=%llu (%.1f/tok)\n", canFused5 ? "fused5" : "per-op", prompt.size(), genToks, totMs, (genToks > 0) ? (double(genToks) * 1000.0 / genMs) : 0.0, (pos > 0) ? (double(pos) * 1000.0 / totMs) : 0.0, static_cast<unsigned long long>(pool.dispatches), (pos > 0) ? (double(pool.dispatches) / double(pos)) : 0.0);
        if (canFused5) pool.prof.print(stdout, uint64_t(pos - int(keep)), uint32_t(mdl.n_layers), pxvc::kv_stream_bytes_per_tok(uint32_t(mdl.n_layers), uint32_t(kv_dim), uint32_t(pos)));
        std::fflush(stdout);
        return out;
    };

    // ========================================================================
    // PART 4B: Dual Ollama (/api/*) & OpenAI (/v1/*) WinSock2 Server Loop
    // ========================================================================
    auto wrap_chat = [&](const std::string& msg) -> std::string {
        if (msg.find("<|") != std::string::npos) return msg;
        if (mdl.tok.find_tok("<|user|>") != -1) return "<|user|>" + msg + "<|end|><|assistant|>";
        if (mdl.tok.find_tok("<|im_start|>") != -1) return "<|im_start|>user\n" + msg + "<|im_end|>\n<|im_start|>assistant\n";
        return msg;
    };
    auto extract_chat_prompt = [&](const std::string& body) -> std::string {
        size_t mPos = body.find("\"messages\"");
        if (mPos == std::string::npos) return wrap_chat(json_get_string(body, "content"));
        size_t arrStart = body.find('[', mPos);
        if (arrStart == std::string::npos) return wrap_chat(json_get_string(body, "content"));
        bool hasPhi = (mdl.tok.find_tok("<|user|>") != -1);
        bool hasChatML = (mdl.tok.find_tok("<|im_start|>") != -1);
        std::string out;
        size_t cur = arrStart + 1;
        while (cur < body.size()) {
            size_t objStart = body.find('{', cur);
            size_t arrEnd = body.find(']', cur);
            if (objStart == std::string::npos || (arrEnd != std::string::npos && arrEnd < objStart)) break;
            int depth = 0; bool inStr = false; size_t objEnd = objStart;
            for (; objEnd < body.size(); ++objEnd) {
                char c = body[objEnd];
                if (c == '\\' && inStr) { ++objEnd; continue; }
                if (c == '"') inStr = !inStr;
                else if (!inStr) {
                    if (c == '{') ++depth;
                    else if (c == '}' && --depth == 0) break;
                }
            }
            if (objEnd >= body.size()) break;
            std::string item = body.substr(objStart, objEnd - objStart + 1);
            std::string role = json_get_string(item, "role");
            std::string content = json_get_string(item, "content");
            if (role.empty()) role = "user";
            if (!content.empty()) {
                if (hasPhi) out += "<|" + role + "|>" + content + "<|end|>";
                else if (hasChatML) out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
                else out += content + "\n";
            }
            cur = objEnd + 1;
        }
        if (out.empty()) return wrap_chat(json_get_string(body, "content"));
        if (hasPhi) out += "<|assistant|>";
        else if (hasChatML) out += "<|im_start|>assistant\n";
        return out;
    };

  static std::atomic<bool> g_running{true};
 static SOCKET g_srv = INVALID_SOCKET;
 SetConsoleCtrlHandler([](DWORD type) -> BOOL {
     if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT || type == CTRL_CLOSE_EVENT) {
         g_running = false;
         if (g_srv != INVALID_SOCKET) { closesocket(g_srv); g_srv = INVALID_SOCKET; }
         return TRUE;
     }
     return FALSE;
 }, TRUE);

 WSADATA wsa{};
 if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { std::printf("ERROR: WSAStartup failed\n"); return 1; }
 SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
 if (srv == INVALID_SOCKET) { std::printf("ERROR: socket() failed\n"); WSACleanup(); return 1; }
 g_srv = srv;
 sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); addr.sin_port = htons(u_short(port));
 if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR || listen(srv, 8) == SOCKET_ERROR) {
     std::printf("ERROR: Failed to bind/listen on 127.0.0.1:%d (err=%d)\n", port, WSAGetLastError());
     closesocket(srv); WSACleanup(); return 1;
 }
 std::printf("PxVC1100 Ollama + OpenAI server listening on http://127.0.0.1:%d (Ctrl+C to unload cleanly)\n", port);

 while (g_running) {
     SOCKET cli = accept(srv, nullptr, nullptr);
     if (cli == INVALID_SOCKET) { if (!g_running) break; Sleep(10); continue; }
     DWORD rcvTimeoutMs = 5000;
     setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcvTimeoutMs), sizeof(rcvTimeoutMs));
        std::string req; char buf[4096];
        int n = recv(cli, buf, sizeof(buf), 0);
        if (n > 0) {
            req.append(buf, n);
            size_t hdrEnd = req.find("\r\n\r\n");
            size_t clPos = req.find("Content-Length:");
            if (clPos == std::string::npos) clPos = req.find("content-length:");
            if (hdrEnd != std::string::npos && hdrEnd <= 65536u && clPos != std::string::npos && clPos < hdrEnd) {
                const char* p = req.c_str() + clPos + 15;
                while (*p == ' ' || *p == '\t') ++p;
                char* endp = nullptr;
                unsigned long long rawCl = (*p >= '0' && *p <= '9') ? std::strtoull(p, &endp, 10) : 0ULL;
                constexpr size_t MAX_BODY_BYTES = 16u * 1024u * 1024u;
                size_t cl = (rawCl > MAX_BODY_BYTES) ? MAX_BODY_BYTES : size_t(rawCl);
                while (req.size() < hdrEnd + 4 + cl) {
                    int m = recv(cli, buf, sizeof(buf), 0);
                    if (m <= 0) break;
                    req.append(buf, m);
                }
            }
        }
        size_t bPos = req.find("\r\n\r\n");
        std::string body = (bPos != std::string::npos) ? req.substr(bPos + 4) : "";
        std::string mEsc = json_escape(mdl.modelName), resp;
        std::string statusLine = "200 OK";
        std::string contentType = "application/json";
        auto check_gen_error = [&](const std::string& r) -> bool {
            if (r.rfind("[error:", 0) == 0) {
                statusLine = pool.wedged ? "503 Service Unavailable" : "500 Internal Server Error";
                resp = "{\"error\":\"" + json_escape(r) + "\"}";
                return true;
            }
            return false;
        };

        auto extract_origin = [&]() -> std::string {
            size_t endH = (bPos != std::string::npos) ? bPos : req.size();
            size_t pos = 0;
            while (pos < endH) {
                size_t eol = req.find("\r\n", pos);
                if (eol == std::string::npos || eol > endH) eol = endH;
                if (eol - pos > 7 && _strnicmp(req.c_str() + pos, "Origin:", 7) == 0) {
                    size_t v = pos + 7;
                    while (v < eol && (req[v] == ' ' || req[v] == '\t')) ++v;
                    std::string o = req.substr(v, eol - v);
                    if (o.find_first_of("\r\n") != std::string::npos) return {};
                    return o;
                }
                pos = eol + 2;
            }
            return {};
        };
        auto is_loopback_origin = [](const std::string& o) -> bool {
            size_t p = (o.rfind("http://", 0) == 0) ? 7 : ((o.rfind("https://", 0) == 0) ? 8 : std::string::npos);
            if (p == std::string::npos) return false;
            for (const char* h : {"localhost", "127.0.0.1", "[::1]"}) {
                size_t hl = std::strlen(h);
                if (o.compare(p, hl, h) == 0) {
                    if (o.size() == p + hl) return true;
                    if (o[p + hl] == ':' && o.size() > p + hl + 1) {
                        bool digits = true;
                        for (size_t k = p + hl + 1; k < o.size(); ++k) if (o[k] < '0' || o[k] > '9') digits = false;
                        if (digits) return true;
                    }
                }
            }
            return false;
        };
        std::string reqOrigin = extract_origin(), corsHdr;
        bool originAllowed = !reqOrigin.empty() && ((corsOrigins == "*") || (corsOrigins == "localhost" && is_loopback_origin(reqOrigin)) || (reqOrigin == corsOrigins));
        if (originAllowed) corsHdr = "Access-Control-Allow-Origin: " + reqOrigin + "\r\nVary: Origin\r\n";

        if (req.rfind("OPTIONS ", 0) == 0) {
            if (originAllowed) {
                statusLine = "204 No Content";
                corsHdr += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";
            } else {
                statusLine = "403 Forbidden";
                resp = "{\"error\":\"origin not allowed\"}";
            }
        } else if (req.rfind("POST ", 0) == 0 && !reqOrigin.empty() && !originAllowed) {
            statusLine = "403 Forbidden";
            resp = "{\"error\":\"origin not allowed\"}";
        } else if (req.rfind("GET /api/tags", 0) == 0) {
            resp = "{\"models\":[{\"name\":\"" + mEsc + "\",\"model\":\"" + mEsc + "\"}]}";
        } else if (req.rfind("GET /api/version", 0) == 0) {
            resp = "{\"version\":\"0.5.0-pxvc1100\"}";
        } else if (req.rfind("POST /api/show", 0) == 0) {
            std::string qLvl = (qmode == SpuMatmulPool::QuantMode::Q8) ? "Q8_0" : (qmode == SpuMatmulPool::QuantMode::FP32) ? "F32" : "Q4_0";
            if (qmode == SpuMatmulPool::QuantMode::Q4 && !mdl.nativeMeta.empty()) {
                uint8_t qt0 = uint8_t(mdl.nativeMeta.begin()->second.first & 0xFFu);
                qLvl = pxvc::find_spurs_quant_by_qtype(qt0)->name;
            }
            resp = "{\"modelfile\":\"FROM " + mEsc + "\",\"details\":{\"family\":\"llama\",\"quantization_level\":\"" + qLvl + "\"}}";
        } else if (req.rfind("POST /api/generate", 0) == 0) {
            std::string reply = generate_text(json_get_string(body, "prompt"), int(json_get_number(body, "num_predict", 96.0f)), json_get_number(body, "temperature", 0.0f));
            if (!check_gen_error(reply)) resp = "{\"model\":\"" + mEsc + "\",\"response\":\"" + json_escape(reply) + "\",\"done\":true}";
        } else if (req.rfind("POST /api/chat", 0) == 0) {
            std::string reply = generate_text(extract_chat_prompt(body), int(json_get_number(body, "num_predict", 96.0f)), json_get_number(body, "temperature", 0.0f));
            if (!check_gen_error(reply)) resp = "{\"model\":\"" + mEsc + "\",\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(reply) + "\"},\"done\":true}";
        } else if (req.rfind("GET /v1/models", 0) == 0) {
            resp = "{\"object\":\"list\",\"data\":[{\"id\":\"" + mEsc + "\",\"object\":\"model\"}]}";
        } else if (req.rfind("POST /v1/chat/completions", 0) == 0 || req.rfind("POST /v1/completions", 0) == 0) {
            bool isChat = (req.rfind("POST /v1/chat/completions", 0) == 0);
            std::string prompt = isChat ? extract_chat_prompt(body) : json_get_string(body, "prompt");
            std::string reply = generate_text(prompt, int(json_get_number(body, "max_tokens", 96.0f)), json_get_number(body, "temperature", 0.0f));
            if (!check_gen_error(reply)) {
                resp = isChat
                    ? ("{\"object\":\"chat.completion\",\"model\":\"" + mEsc + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(reply) + "\"},\"finish_reason\":\"stop\"}]}")
                    : ("{\"object\":\"text_completion\",\"model\":\"" + mEsc + "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(reply) + "\",\"finish_reason\":\"stop\"}]}");
            }
        } else if (req.rfind("GET /", 0) == 0) {
            contentType = "text/plain; charset=utf-8";
            resp = "Ollama is running (WinFast PxVC1100 4x Cell SPE)";
        } else {
            statusLine = "404 Not Found";
            resp = "{\"error\":\"endpoint not found\"}";
        }

        std::string http = "HTTP/1.1 " + statusLine + "\r\nContent-Type: " + contentType + "\r\n" + corsHdr + "Content-Length: "
                         + std::to_string(resp.size()) + "\r\nConnection: close\r\n\r\n" + resp;
        size_t sentTotal = 0;
        while (sentTotal < http.size()) {
            int chunk = int(std::min<size_t>(http.size() - sentTotal, 65536u));
            int n = send(cli, http.data() + sentTotal, chunk, 0);
            if (n <= 0) break;
            sentTotal += size_t(n);
        }
        closesocket(cli);
    }
   WSACleanup();
    std::printf("Unloaded PxVC1100 XDR weights and shut down 4 SPEs cleanly.\n");
    std::fflush(stdout);
    return 0;
}



