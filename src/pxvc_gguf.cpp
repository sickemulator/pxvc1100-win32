// ============================================================================
// PART 1: Native GGUF v2/v3 Parser & FP16/Quantized Tensor Repacker for PxVC1100
// ============================================================================
#include "../include/pxvc_transport.hpp"
#include <algorithm>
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
    XdrBuffer prog{}, xdrW{}, xdrJob{}, xdrY{}, xdrStat{};
    uint32_t threads[NUM_SPE]{};
    uint8_t* dmaJob = nullptr;
    uint8_t* dmaY = nullptr;
    uint8_t* dmaStat = nullptr;
    uint32_t seq = 0, maxInBytes = 0;
    QuantMode qmode = QuantMode::Q4;

    explicit SpuMatmulPool(Device& d) : dev(d) {}
    ~SpuMatmulPool() {
        shutdown();
        if (dmaJob)  _aligned_free(dmaJob);
        if (dmaY)    _aligned_free(dmaY);
        if (dmaStat) _aligned_free(dmaStat);
        dev.free_xdr(xdrStat); dev.free_xdr(xdrY);
        dev.free_xdr(xdrJob);  dev.free_xdr(xdrW); dev.free_xdr(prog);
    }

    static uint32_t q8_row_stride(uint32_t n) { return ((((n >> 5) * 4u + 15u) & ~15u) + n + 127u) & ~127u; }
    static uint32_t q4_row_stride(uint32_t n) { return ((((n >> 5) * 4u + 15u) & ~15u) + (n >> 1) + 127u) & ~127u; }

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
        uint32_t numBlocks = cols >> 5;
        uint32_t scalesBytes = (numBlocks * 4u + 15u) & ~15u;
        uint32_t stride = (targetMode == QuantMode::Q4) ? q4_row_stride(cols)
                        : (targetMode == QuantMode::Q8) ? q8_row_stride(cols)
                                                        : (cols * 4u);
        uint32_t startOffset = uint32_t(arena.size());
        arena.resize(size_t(startOffset) + size_t(rows) * stride, 0);
        f.seekg(std::streamoff(dataStart + info.offset), std::ios::beg);

        if (info.type == GGML_TYPE_Q4_0 && targetMode == QuantMode::Q4) {
            std::vector<uint8_t> rawRow(numBlocks * 18u);
            for (uint32_t r = 0; r < rows; ++r) {
                f.read(reinterpret_cast<char*>(rawRow.data()), rawRow.size());
                uint8_t* dstRow = arena.data() + startOffset + size_t(r) * stride;
                uint8_t* qDst   = dstRow + scalesBytes;
                for (uint32_t b = 0; b < numBlocks; ++b) {
                    const uint8_t* blk = rawRow.data() + b * 18u;
                    put_be32(dstRow + b * 4, f2be(fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8))));
                    int w32[32];
                    for (int j = 0; j < 16; ++j) {
                        w32[j]      = (int(blk[2 + j] & 0x0F) - 8) & 0x0F;
                        w32[16 + j] = (int((blk[2 + j] >> 4) & 0x0F) - 8) & 0x0F;
                    }
                    for (int k = 0; k < 16; ++k) {
                        qDst[b * 16 + k] = uint8_t(w32[2 * k] | (w32[2 * k + 1] << 4));
                    }
                }
            }
            return startOffset;
        }

        if (info.type == GGML_TYPE_Q8_0 && targetMode == QuantMode::Q8) {
            std::vector<uint8_t> rawRow(numBlocks * 34u);
            for (uint32_t r = 0; r < rows; ++r) {
                f.read(reinterpret_cast<char*>(rawRow.data()), rawRow.size());
                uint8_t* dstRow = arena.data() + startOffset + size_t(r) * stride;
                uint8_t* qDst   = dstRow + scalesBytes;
                for (uint32_t b = 0; b < numBlocks; ++b) {
                    const uint8_t* blk = rawRow.data() + b * 34u;
                    put_be32(dstRow + b * 4, f2be(fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8))));
                    std::memcpy(qDst + b * 32, blk + 2, 32);
                }
            }
            return startOffset;
        }

        std::vector<float> rowF32(cols);
        for (uint32_t r = 0; r < rows; ++r) {
            if (info.type == GGML_TYPE_F32) {
                f.read(reinterpret_cast<char*>(rowF32.data()), cols * 4);
            } else if (info.type == GGML_TYPE_F16) {
                std::vector<uint16_t> h(cols);
                f.read(reinterpret_cast<char*>(h.data()), cols * 2);
                for (uint32_t c = 0; c < cols; ++c) rowF32[c] = fp16_to_fp32(h[c]);
            } else if (info.type == GGML_TYPE_Q8_0) {
                std::vector<uint8_t> raw(numBlocks * 34u);
                f.read(reinterpret_cast<char*>(raw.data()), raw.size());
                for (uint32_t b = 0; b < numBlocks; ++b) {
                    const uint8_t* blk = raw.data() + b * 34u;
                    float d = fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
                    for (int k = 0; k < 32; ++k) rowF32[b * 32 + k] = d * float(int8_t(blk[2 + k]));
                }
            } else if (info.type == GGML_TYPE_Q4_0) {
                std::vector<uint8_t> raw(numBlocks * 18u);
                f.read(reinterpret_cast<char*>(raw.data()), raw.size());
                for (uint32_t b = 0; b < numBlocks; ++b) {
                    const uint8_t* blk = raw.data() + b * 18u;
                    float d = fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
                    for (int k = 0; k < 16; ++k) {
                        rowF32[b * 32 + k]      = d * float(int(blk[2 + k] & 0x0F) - 8);
                        rowF32[b * 32 + 16 + k] = d * float(int((blk[2 + k] >> 4) & 0x0F) - 8);
                    }
                }
            }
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
        std::ifstream ef(elfPath, std::ios::binary);
        if (!ef) return false;
        std::vector<uint8_t> elf((std::istreambuf_iterator<char>(ef)), std::istreambuf_iterator<char>());

        if (dev.alloc_xdr(uint32_t(elf.size()), SP3_SPE_MAPPED(SP3_R) | SP3_HOST(SP3_R | SP3_W | SP3_X),
                          SP3_MAP_READ, prog) != 0) return false;
        void* elfDma = _aligned_malloc(prog.size, XFER_ALIGN);
        std::memset(elfDma, 0, prog.size); std::memcpy(elfDma, elf.data(), elf.size());
        int rc = dev.xfer(prog.mem, 0, elfDma, prog.size, true);
        _aligned_free(elfDma);
        if (rc != 0) return false;

        int wRc = dev.alloc_xdr(uint32_t(bigWBytes.size()), rwAttr, rwMap, xdrW);
        if (wRc != 0) {
            std::printf("alloc_xdr(xdrW, %.2f MB) failed: rc=%d\n",
                        double(bigWBytes.size()) / (1024.0 * 1024.0), wRc);
            return false;
        }
        maxInBytes = (maxInDim * sizeof(float) + 127u) & ~127u;
        if (dev.alloc_xdr(maxInBytes + CTRL_BYTES, rwAttr, rwMap, xdrJob) != 0) return false;
        if (dev.alloc_xdr(maxOutDim * sizeof(float), rwAttr, rwMap, xdrY) != 0) return false;
        if (dev.alloc_xdr(NUM_SPE * 128, rwAttr, rwMap, xdrStat) != 0) return false;

        void* dmaW = _aligned_malloc(xdrW.size, XFER_ALIGN);
        std::memset(dmaW, 0, xdrW.size); std::memcpy(dmaW, bigWBytes.data(), bigWBytes.size());
        for (uint32_t off = 0; off < xdrW.size; off += 1048576u) {
            uint32_t len = std::min(1048576u, xdrW.size - off);
            if (dev.xfer(xdrW.mem, off, static_cast<uint8_t*>(dmaW) + off, len, true) != 0) {
                _aligned_free(dmaW); return false;
            }
        }
        _aligned_free(dmaW);

        dmaJob  = static_cast<uint8_t*>(_aligned_malloc(xdrJob.size, XFER_ALIGN));
        dmaY    = static_cast<uint8_t*>(_aligned_malloc(xdrY.size, XFER_ALIGN));
        dmaStat = static_cast<uint8_t*>(_aligned_malloc(xdrStat.size, XFER_ALIGN));
        std::memset(dmaJob, 0, xdrJob.size); std::memset(dmaStat, 0, xdrStat.size);
        dev.xfer(xdrJob.mem, 0, dmaJob, xdrJob.size, true);
        dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, true);

        for (int i = 0; i < NUM_SPE; ++i) {
            SpursCmd tCreate{}; tCreate.op = SP3_THREAD_CREATE; tCreate.len = 0xa0;
            put_be32(tCreate.data + 0x00, SP3_HOST(SP3_R | SP3_W | SP3_X));
            put_be32(tCreate.data + 0x1c, 12); put_be32(tCreate.data + 0x20, prog.ea);
            put_be32(tCreate.data + 0x24, prog.size); put_be32(tCreate.data + 0x28, 0);
            if (dev.cmd(tCreate) != 0) return false;
            threads[i] = be32(tCreate.data);

            SpursCmd tRun{}; tRun.op = SP3_THREAD_RESUME; tRun.len = 0x50;
            put_be32(tRun.data + 0x00, threads[i]); put_be32(tRun.data + 0x04, 0);
            put_be32(tRun.data + 0x08, 0xFFFFFFFFu); put_be32(tRun.data + 0x1c, 0x30);
            put_be32(tRun.data + 0x24, xdrJob.ea + maxInBytes + i * 128);
            put_be32(tRun.data + 0x28, xdrStat.ea + i * 128); put_be32(tRun.data + 0x2c, uint32_t(i));
            if (dev.cmd(tRun) != 0) return false;
        }
        return true;
    }

    void matmul(float* y, uint32_t wByteOffset, const float* x, uint32_t n, uint32_t d) {
        uint32_t xBytes = n * sizeof(float), xBytesAligned = (xBytes + 127u) & ~127u;
        uint32_t yBytes = d * sizeof(float), xOff = maxInBytes - xBytesAligned;
        for (uint32_t i = 0; i < n; ++i) put_be32(dmaJob + xOff + i * 4, f2be(x[i]));
        ++seq;
        uint32_t rowsPerSpe = d / NUM_SPE;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaJob + maxInBytes + i * 128;
            put_be32(slot + 0, seq); put_be32(slot + 4, 1u); put_be32(slot + 8, xdrW.ea + wByteOffset);
            put_be32(slot + 12, xdrJob.ea + xOff); put_be32(slot + 16, xdrY.ea); put_be32(slot + 20, n);
            put_be32(slot + 24, uint32_t(i) * rowsPerSpe); put_be32(slot + 28, rowsPerSpe);
            put_be32(slot + 32, row_stride(n));
        }
        dev.xfer(xdrJob.mem, xOff, dmaJob + xOff, xBytesAligned + CTRL_BYTES, true);
        while (true) {
            dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false);
            bool done = true;
            for (int i = 0; i < NUM_SPE; ++i) if (be32(dmaStat + i * 128) != seq) { done = false; break; }
            if (done) break;
        }
        dev.xfer(xdrY.mem, 0, dmaY, yBytes, false);
        for (uint32_t r = 0; r < d; ++r) y[r] = be2f(dmaY + r * 4);
    }

    void shutdown() {
        if (!threads[0]) return;
        ++seq;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaJob + maxInBytes + i * 128;
            put_be32(slot + 0, seq); put_be32(slot + 4, 2u);
        }
        dev.xfer(xdrJob.mem, maxInBytes, dmaJob + maxInBytes, CTRL_BYTES, true);
        for (int i = 0; i < NUM_SPE; ++i) {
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

int main(int argc, char** argv) {
    const char* ggufPath  = nullptr;
    const char* elfFp32   = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\llama_matmul.elf";
    const char* elfQ8     = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\llama_matmul_q8.elf";
    const char* elfQ4     = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\llama_matmul_q4.elf";
    std::string promptStr = "Once upon a time";
    int steps = 64;
    float temp = 0.0f;
    SpuMatmulPool::QuantMode qmode = SpuMatmulPool::QuantMode::Q4;

    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--fp32")     qmode = SpuMatmulPool::QuantMode::FP32;
        else if (flag == "--q8")  qmode = SpuMatmulPool::QuantMode::Q8;
        else if (flag == "--q4")  qmode = SpuMatmulPool::QuantMode::Q4;
        else if (i + 1 < argc) {
            if      (flag == "-m") ggufPath  = argv[++i];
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
            else if (ends_with(".context_length"))          cfg.seq_len = std::min(int(v), 2048);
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
        const auto& info = tensors.at(name);
        uint64_t count = 1;
        for (uint64_t d : info.dims) count *= d;
        std::vector<float> out(static_cast<size_t>(count));
        gr.f.seekg(std::streamoff(dataStart + info.offset), std::ios::beg);
        if (info.type == GGML_TYPE_F32) {
            gr.f.read(reinterpret_cast<char*>(out.data()), count * 4);
        } else if (info.type == GGML_TYPE_F16) {
            std::vector<uint16_t> h(static_cast<size_t>(count));
            gr.f.read(reinterpret_cast<char*>(h.data()), count * 2);
            for (size_t i = 0; i < count; ++i) out[i] = fp16_to_fp32(h[i]);
        } else if (info.type == GGML_TYPE_Q8_0) {
            uint64_t nb = count >> 5;
            std::vector<uint8_t> raw(static_cast<size_t>(nb) * 34u);
            gr.f.read(reinterpret_cast<char*>(raw.data()), raw.size());
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw.data() + b * 34u;
                float d = fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
                for (int k = 0; k < 32; ++k) out[b * 32 + k] = d * float(int8_t(blk[2 + k]));
            }
        } else if (info.type == GGML_TYPE_Q4_0) {
            uint64_t nb = count >> 5;
            std::vector<uint8_t> raw(static_cast<size_t>(nb) * 18u);
            gr.f.read(reinterpret_cast<char*>(raw.data()), raw.size());
            for (uint64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw.data() + b * 18u;
                float d = fp16_to_fp32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
                for (int k = 0; k < 16; ++k) {
                    out[b * 32 + k]      = d * float(int(blk[2 + k] & 0x0F) - 8);
                    out[b * 32 + 16 + k] = d * float(int((blk[2 + k] >> 4) & 0x0F) - 8);
                }
            }
        }
        return out;
    };

    std::vector<float> tok_emb = read_f32_tensor("token_embd.weight");
    std::vector<float> rms_final = read_f32_tensor("output_norm.weight");
    std::vector<std::vector<float>> rms_att(cfg.n_layers), rms_ffn(cfg.n_layers);
    std::vector<LayerOffsets> loff(cfg.n_layers);
    std::vector<uint8_t> bigWBytes;

    for (int l = 0; l < cfg.n_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        rms_att[l] = read_f32_tensor(p + "attn_norm.weight");
        rms_ffn[l] = read_f32_tensor(p + "ffn_norm.weight");
        loff[l].wq = SpuMatmulPool::repack_gguf_tensor(gr.f, dataStart, tensors.at(p + "attn_q.weight"), bigWBytes, qmode);
        loff[l].wk = SpuMatmulPool::repack_gguf_tensor(gr.f, dataStart, tensors.at(p + "attn_k.weight"), bigWBytes, qmode);
        loff[l].wv = SpuMatmulPool::repack_gguf_tensor(gr.f, dataStart, tensors.at(p + "attn_v.weight"), bigWBytes, qmode);
        loff[l].wo = SpuMatmulPool::repack_gguf_tensor(gr.f, dataStart, tensors.at(p + "attn_output.weight"), bigWBytes, qmode);
        loff[l].w1 = SpuMatmulPool::repack_gguf_tensor(gr.f, dataStart, tensors.at(p + "ffn_gate.weight"), bigWBytes, qmode);
        loff[l].w3 = SpuMatmulPool::repack_gguf_tensor(gr.f, dataStart, tensors.at(p + "ffn_up.weight"), bigWBytes, qmode);
        loff[l].w2 = SpuMatmulPool::repack_gguf_tensor(gr.f, dataStart, tensors.at(p + "ffn_down.weight"), bigWBytes, qmode);
    }

    uint32_t dimStride = (qmode == SpuMatmulPool::QuantMode::Q4) ? SpuMatmulPool::q4_row_stride(cfg.dim)
                       : (qmode == SpuMatmulPool::QuantMode::Q8) ? SpuMatmulPool::q8_row_stride(cfg.dim)
                                                                 : uint32_t(cfg.dim) * 4u;
    bool wclsOnSpu = (bigWBytes.size() + size_t(cfg.vocab_size) * dimStride) <= (72u * 1024u * 1024u);
    const auto& outInfo = tensors.count("output.weight") ? tensors.at("output.weight") : tensors.at("token_embd.weight");
    uint32_t wclsOff = wclsOnSpu ? SpuMatmulPool::repack_gguf_tensor(gr.f, dataStart, outInfo, bigWBytes, qmode) : 0u;

    Device dev;
    if (!dev.open() || !dev.boot_if_needed()) { std::printf("PxVC1100 open/boot failed\n"); return 1; }
    SpursCmd conn{}; conn.op = SP3_SESSION_CONNECT; conn.len = 4;
    if (dev.cmd(conn) != 0) { std::printf("SP3_SESSION_CONNECT failed\n"); return 1; }

    SpuMatmulPool pool(dev);
    pool.qmode = qmode;
    const char* elfPath = (qmode == SpuMatmulPool::QuantMode::Q4) ? elfQ4
                        : (qmode == SpuMatmulPool::QuantMode::Q8) ? elfQ8 : elfFp32;
    int kv_dim = (cfg.dim * cfg.n_kv_heads) / cfg.n_heads;
    int head_size = cfg.dim / cfg.n_heads;
    uint32_t maxDim = uint32_t(std::max({cfg.dim, cfg.hidden_dim, wclsOnSpu ? cfg.vocab_size : 0}));
    if (!pool.init(elfPath, bigWBytes, uint32_t(std::max(cfg.dim, cfg.hidden_dim)), maxDim)) {
        std::printf("Failed to initialize 4-SPE pool\n"); return 1;
    }
    std::printf("Loaded %.2f MB GGUF weights into XDR DRAM across 4 SPEs (wcls=%s).\n",
                double(bigWBytes.size()) / (1024.0 * 1024.0), wclsOnSpu ? "SPE" : "Host");

    std::vector<float> x(cfg.dim), xb(cfg.dim), xb2(cfg.dim);
    std::vector<float> q(cfg.dim), k_vec(kv_dim), v_vec(kv_dim), hb(cfg.hidden_dim), hb2(cfg.hidden_dim);
    std::vector<float> att(cfg.n_heads * cfg.seq_len), logits(cfg.vocab_size);
    std::vector<float> key_cache(size_t(cfg.n_layers) * cfg.seq_len * kv_dim);
    std::vector<float> value_cache(size_t(cfg.n_layers) * cfg.seq_len * kv_dim);

    auto forward = [&](int token, int pos) -> float* {
        std::memcpy(x.data(), tok_emb.data() + size_t(token) * cfg.dim, cfg.dim * 4);
        int kv_mul = cfg.n_heads / cfg.n_kv_heads;
        for (int l = 0; l < cfg.n_layers; ++l) {
            rmsnorm(xb.data(), x.data(), rms_att[l].data(), cfg.dim, cfg.rms_eps);
            pool.matmul(q.data(), loff[l].wq, xb.data(), cfg.dim, cfg.dim);
            pool.matmul(k_vec.data(), loff[l].wk, xb.data(), cfg.dim, kv_dim);
            pool.matmul(v_vec.data(), loff[l].wv, xb.data(), cfg.dim, kv_dim);

            for (int i = 0; i < cfg.dim; i += 2) {
                int hd = i % head_size;
                float freq = 1.0f / std::pow(cfg.rope_freq_base, float(hd) / float(head_size));
                float fcr = std::cos(float(pos) * freq), fci = std::sin(float(pos) * freq);
                float q0 = q[i], q1 = q[i + 1];
                q[i] = q0 * fcr - q1 * fci;
                q[i + 1] = q0 * fci + q1 * fcr;
                if (i < kv_dim) {
                    float k0 = k_vec[i], k1 = k_vec[i + 1];
                    k_vec[i] = k0 * fcr - k1 * fci;
                    k_vec[i + 1] = k0 * fci + k1 * fcr;
                }
            }

            size_t cacheOff = (size_t(l) * cfg.seq_len + pos) * kv_dim;
            std::memcpy(key_cache.data() + cacheOff, k_vec.data(), kv_dim * 4);
            std::memcpy(value_cache.data() + cacheOff, v_vec.data(), kv_dim * 4);

            for (int h = 0; h < cfg.n_heads; ++h) {
                float* qh = q.data() + h * head_size, *atth = att.data() + h * cfg.seq_len;
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = key_cache.data() + (size_t(l) * cfg.seq_len + t) * kv_dim + (h / kv_mul) * head_size;
                    float sc = 0.0f;
                    for (int i = 0; i < head_size; ++i) sc += qh[i] * kh[i];
                    atth[t] = sc / std::sqrt(float(head_size));
                }
                softmax(atth, pos + 1);
                float* xbh = xb.data() + h * head_size; std::memset(xbh, 0, head_size * 4);
                for (int t = 0; t <= pos; ++t) {
                    const float* vh = value_cache.data() + (size_t(l) * cfg.seq_len + t) * kv_dim + (h / kv_mul) * head_size;
                    for (int i = 0; i < head_size; ++i) xbh[i] += atth[t] * vh[i];
                }
            }
            pool.matmul(xb2.data(), loff[l].wo, xb.data(), cfg.dim, cfg.dim);
            for (int i = 0; i < cfg.dim; ++i) x[i] += xb2[i];

            rmsnorm(xb.data(), x.data(), rms_ffn[l].data(), cfg.dim, cfg.rms_eps);
            pool.matmul(hb.data(), loff[l].w1, xb.data(), cfg.dim, cfg.hidden_dim);
            pool.matmul(hb2.data(), loff[l].w3, xb.data(), cfg.dim, cfg.hidden_dim);
            for (int i = 0; i < cfg.hidden_dim; ++i) hb[i] = (hb[i] / (1.0f + std::exp(-hb[i]))) * hb2[i];
            pool.matmul(xb.data(), loff[l].w2, hb.data(), cfg.hidden_dim, cfg.dim);
            for (int i = 0; i < cfg.dim; ++i) x[i] += xb[i];
        }

        rmsnorm(x.data(), x.data(), rms_final.data(), cfg.dim, cfg.rms_eps);
        if (wclsOnSpu) {
            pool.matmul(logits.data(), wclsOff, x.data(), cfg.dim, cfg.vocab_size);
        } else {
            for (int v = 0; v < cfg.vocab_size; ++v) {
                const float* row = tok_emb.data() + size_t(v) * cfg.dim;
                float s = 0.0f;
                for (int c = 0; c < cfg.dim; ++c) s += row[c] * x[c];
                logits[v] = s;
            }
        }
        return logits.data();
    };

    std::vector<int> prompt = tok.encode(promptStr, cfg.bos_id);
    std::printf("%s", promptStr.c_str());
    int token = prompt[0], pos = 0;
    double tStart = now_ms();
    while (pos < steps && pos < cfg.seq_len) {
        float* l = forward(token, pos);
        int next = (pos + 1 < int(prompt.size())) ? prompt[pos + 1]
                 : int(std::max_element(l, l + cfg.vocab_size) - l);
        pos++;
        if (pos >= int(prompt.size())) {
            if (next == cfg.eos_id) break;
            std::printf("%s", tok.decode(next).c_str());
            std::fflush(stdout);
        }
        token = next;
    }
    double elapsed = now_ms() - tStart;
    std::printf("\n\n4-SPE SpursEngine (GGUF) achieved tok/s: %.2f (%d tokens in %.1f ms)\n",
                double(pos - 1) / (elapsed / 1000.0), pos - 1, elapsed);
    return 0;
}
