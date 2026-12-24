// ============================================================================
// PART 1: OpenAI-Compatible HTTP Server for WinFast PxVC1100 (localhost:1236)
// ============================================================================
#define _WINSOCK_DEPRECATED_NO_WARNINGS
#include <winsock2.h>
#include <ws2tcpip.h>
#include "../include/pxvc_transport.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#pragma comment(lib, "ws2_32.lib")

using namespace pxvc;

struct Config {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
};

struct HostWeights {
    std::vector<float> token_embedding_table, rms_att_weight, rms_ffn_weight, rms_final_weight;
};

struct XdrWeightOffsets {
    uint32_t wq, wk, wv, wo, w1, w2, w3, wcls;
};

static inline uint32_t f2be(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float be2f(const void* p) { uint32_t u = be32(p); float f; std::memcpy(&f, &u, 4); return f; }

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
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
        } else if (body[i] == '"') {
            break;
        } else {
            val.push_back(body[i]);
        }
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

// ============================================================================
// PART 2: 4-SPE Matmul Pool (FP32 / Q8 / Q4) & SentencePiece Tokenizer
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
    QuantMode qmode = QuantMode::FP32;

    explicit SpuMatmulPool(Device& d) : dev(d) {}
    ~SpuMatmulPool() {
        shutdown();
        if (dmaJob)  _aligned_free(dmaJob);
        if (dmaY)    _aligned_free(dmaY);
        if (dmaStat) _aligned_free(dmaStat);
        dev.free_xdr(xdrStat); dev.free_xdr(xdrY);
        dev.free_xdr(xdrJob);  dev.free_xdr(xdrW); dev.free_xdr(prog);
    }

    static uint32_t q8_row_stride(uint32_t n) { return (((n >> 5) * 4u + 15u) & ~15u) + n + 127u & ~127u; }
    static uint32_t q4_row_stride(uint32_t n) { return (((n >> 5) * 4u + 15u) & ~15u) + (n >> 1) + 127u & ~127u; }

    uint32_t row_stride(uint32_t n) const {
        if (qmode == QuantMode::Q8) return q8_row_stride(n);
        if (qmode == QuantMode::Q4) return q4_row_stride(n);
        return n * sizeof(float);
    }

    static void quantize_append_q8(std::vector<uint8_t>& arena, const float* src, uint32_t rows, uint32_t cols) {
        uint32_t numBlocks = cols >> 5, scalesBytes = (numBlocks * 4u + 15u) & ~15u, stride = q8_row_stride(cols);
        size_t start = arena.size();
        arena.resize(start + size_t(rows) * stride, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            const float* wRow = src + size_t(r) * cols;
            uint8_t* dstRow = arena.data() + start + size_t(r) * stride;
            int8_t* qDst = reinterpret_cast<int8_t*>(dstRow + scalesBytes);
            for (uint32_t b = 0; b < numBlocks; ++b) {
                const float* blk = wRow + b * 32;
                float amax = 0.0f;
                for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(blk[k]));
                float scale = amax / 127.0f, inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                put_be32(dstRow + b * 4, f2be(scale));
                for (int k = 0; k < 32; ++k)
                    qDst[b * 32 + k] = int8_t(std::clamp(int(std::lrintf(blk[k] * inv)), -127, 127));
            }
        }
    }

    static void quantize_append_q4(std::vector<uint8_t>& arena, const float* src, uint32_t rows, uint32_t cols) {
        uint32_t numBlocks = cols >> 5, scalesBytes = (numBlocks * 4u + 15u) & ~15u, stride = q4_row_stride(cols);
        size_t start = arena.size();
        arena.resize(start + size_t(rows) * stride, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            const float* wRow = src + size_t(r) * cols;
            uint8_t* dstRow = arena.data() + start + size_t(r) * stride;
            uint8_t* qDst = dstRow + scalesBytes;
            for (uint32_t b = 0; b < numBlocks; ++b) {
                const float* blk = wRow + b * 32;
                float amax = 0.0f;
                for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(blk[k]));
                float scale = amax / 7.0f, inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                put_be32(dstRow + b * 4, f2be(scale));
                for (int k = 0; k < 16; ++k) {
                    int lo = std::clamp(int(std::lrintf(blk[2 * k] * inv)), -8, 7) & 0x0F;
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

        if (dev.alloc_xdr(uint32_t(elf.size()), SP3_SPE_MAPPED(SP3_R) | SP3_HOST(SP3_R | SP3_W | SP3_X),
                          SP3_MAP_READ, prog) != 0) return false;
        void* elfDma = _aligned_malloc(prog.size, XFER_ALIGN);
        std::memset(elfDma, 0, prog.size); std::memcpy(elfDma, elf.data(), elf.size());
        int rc = dev.xfer(prog.mem, 0, elfDma, prog.size, true);
        _aligned_free(elfDma);
        if (rc != 0) return false;

        if (dev.alloc_xdr(uint32_t(bigWBytes.size()), rwAttr, rwMap, xdrW) != 0) return false;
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
// PART 3: Tokenizer & Reusable Llama2 Transformer Engine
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
        for (int i = 0; i < int(vocab.size()); ++i) if (vocab[i] == s) return i;
        return -1;
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> tokens = { 1 };
        if (!text.empty()) {
            int dummy = str_lookup(" ");
            if (dummy != -1) tokens.push_back(dummy);
        }
        for (char c : text) {
            int id = str_lookup(std::string(1, c));
            if (id != -1) tokens.push_back(id);
        }
        while (true) {
            float best_score = -1e10f;
            int best_id = -1, best_idx = -1;
            for (size_t i = 0; i + 1 < tokens.size(); ++i) {
                int id = str_lookup(vocab[tokens[i]] + vocab[tokens[i + 1]]);
                if (id != -1 && vocab_scores[id] > best_score) {
                    best_score = vocab_scores[id]; best_id = id; best_idx = int(i);
                }
            }
            if (best_idx == -1) break;
            tokens[best_idx] = best_id;
            tokens.erase(tokens.begin() + best_idx + 1);
        }
        return tokens;
    }
};

static void rmsnorm(float* o, const float* x, const float* weight, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; ++j) ss += x[j] * x[j];
    ss = 1.0f / std::sqrt(ss / float(size) + 1e-5f);
    for (int j = 0; j < size; ++j) o[j] = weight[j] * (ss * x[j]);
}

static void softmax(float* x, int size) {
    float max_val = *std::max_element(x, x + size);
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) { x[i] = std::exp(x[i] - max_val); sum += x[i]; }
    for (int i = 0; i < size; ++i) x[i] /= sum;
}

// ============================================================================
// PART 4A: Model Loading & 4-SPE Pool Initialization
// ============================================================================
int main(int argc, char** argv) {
    const char* modelPath = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\models\\stories15M.bin";
    const char* tokPath   = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\models\\tokenizer.bin";
    const char* elfFp32   = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\llama_matmul.elf";
    const char* elfQ8     = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\llama_matmul_q8.elf";
    const char* elfQ4     = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\llama_matmul_q4.elf";
    int port = 1236;
    SpuMatmulPool::QuantMode qmode = SpuMatmulPool::QuantMode::FP32;

    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--q8") qmode = SpuMatmulPool::QuantMode::Q8;
        else if (flag == "--q4") qmode = SpuMatmulPool::QuantMode::Q4;
        else if (i + 1 < argc) {
            if      (flag == "-m") modelPath = argv[++i];
            else if (flag == "-z") tokPath   = argv[++i];
            else if (flag == "-p") port      = std::atoi(argv[++i]);
        }
    }

    std::ifstream mf(modelPath, std::ios::binary);
    if (!mf) { std::printf("Cannot open %s\n", modelPath); return 1; }

    Config cfg{};
    mf.read(reinterpret_cast<char*>(&cfg), sizeof(cfg));
    bool shared_weights = cfg.vocab_size > 0;
    cfg.vocab_size = std::abs(cfg.vocab_size);
    int kv_dim = (cfg.dim * cfg.n_kv_heads) / cfg.n_heads;
    int head_size = cfg.dim / cfg.n_heads;

    HostWeights hw;
    hw.token_embedding_table.resize(size_t(cfg.vocab_size) * cfg.dim);
    hw.rms_att_weight.resize(size_t(cfg.n_layers) * cfg.dim);
    hw.rms_ffn_weight.resize(size_t(cfg.n_layers) * cfg.dim);
    hw.rms_final_weight.resize(cfg.dim);
    mf.read(reinterpret_cast<char*>(hw.token_embedding_table.data()), hw.token_embedding_table.size() * 4);
    mf.read(reinterpret_cast<char*>(hw.rms_att_weight.data()), hw.rms_att_weight.size() * 4);

    size_t wq_layer = size_t(cfg.dim) * cfg.dim, wk_layer = size_t(cfg.dim) * kv_dim;
    std::vector<float> tmpWq(cfg.n_layers * wq_layer), tmpWk(cfg.n_layers * wk_layer),
                       tmpWv(cfg.n_layers * wk_layer), tmpWo(cfg.n_layers * wq_layer);
    mf.read(reinterpret_cast<char*>(tmpWq.data()), tmpWq.size() * 4);
    mf.read(reinterpret_cast<char*>(tmpWk.data()), tmpWk.size() * 4);
    mf.read(reinterpret_cast<char*>(tmpWv.data()), tmpWv.size() * 4);
    mf.read(reinterpret_cast<char*>(tmpWo.data()), tmpWo.size() * 4);
    mf.read(reinterpret_cast<char*>(hw.rms_ffn_weight.data()), hw.rms_ffn_weight.size() * 4);

    size_t w1_layer = size_t(cfg.hidden_dim) * cfg.dim, w2_layer = size_t(cfg.dim) * cfg.hidden_dim;
    std::vector<float> tmpW1(cfg.n_layers * w1_layer), tmpW2(cfg.n_layers * w2_layer), tmpW3(cfg.n_layers * w1_layer);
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

    std::vector<uint8_t> bigWBytes;
    auto pack_matrix = [&](const float* src, uint32_t rows, uint32_t cols) {
        if (qmode == SpuMatmulPool::QuantMode::Q4) SpuMatmulPool::quantize_append_q4(bigWBytes, src, rows, cols);
        else if (qmode == SpuMatmulPool::QuantMode::Q8) SpuMatmulPool::quantize_append_q8(bigWBytes, src, rows, cols);
        else {
            size_t count = size_t(rows) * cols, start = bigWBytes.size();
            bigWBytes.resize(start + count * 4);
            for (size_t i = 0; i < count; ++i) put_be32(bigWBytes.data() + start + i * 4, f2be(src[i]));
        }
    };

    XdrWeightOffsets off{};
    off.wq = uint32_t(bigWBytes.size());
    for (int l = 0; l < cfg.n_layers; ++l) {
        pack_matrix(tmpWq.data() + l * wq_layer, cfg.dim, cfg.dim);
        pack_matrix(tmpWk.data() + l * wk_layer, kv_dim, cfg.dim);
        pack_matrix(tmpWv.data() + l * wk_layer, kv_dim, cfg.dim);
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
    off.wcls = uint32_t(bigWBytes.size());
    pack_matrix(shared_weights ? hw.token_embedding_table.data() : tmpWcls.data(), cfg.vocab_size, cfg.dim);

    Tokenizer tok;
    if (!tok.load(tokPath, cfg.vocab_size)) { std::printf("Cannot open %s\n", tokPath); return 1; }

    Device dev;
    if (!dev.open() || !dev.boot_if_needed()) { std::printf("PxVC1100 open/boot failed\n"); return 1; }
    SpursCmd conn{}; conn.op = SP3_SESSION_CONNECT; conn.len = 4;
    if (dev.cmd(conn) != 0) { std::printf("SP3_SESSION_CONNECT failed\n"); return 1; }

    SpuMatmulPool pool(dev);
    pool.qmode = qmode;
    const char* elfPath = (qmode == SpuMatmulPool::QuantMode::Q4) ? elfQ4
                        : (qmode == SpuMatmulPool::QuantMode::Q8) ? elfQ8 : elfFp32;
    uint32_t maxDim = uint32_t(std::max({cfg.dim + 2 * kv_dim, 2 * cfg.hidden_dim, cfg.vocab_size}));
    if (!pool.init(elfPath, bigWBytes, uint32_t(std::max(cfg.dim, cfg.hidden_dim)), maxDim)) {
        std::printf("Failed to initialize 4-SPE pool\n"); return 1;
    }

    // ========================================================================
    // PART 4B: Transformer Inference Closure (generate_text)
    // ========================================================================
    std::vector<float> x(cfg.dim), xb(cfg.dim), xb2(cfg.dim);
    std::vector<float> qkv(cfg.dim + 2 * kv_dim), hb13(2 * cfg.hidden_dim);
    std::vector<float> att(cfg.n_heads * cfg.seq_len), logits(cfg.vocab_size);
    std::vector<float> key_cache(size_t(cfg.n_layers) * cfg.seq_len * kv_dim);
    std::vector<float> value_cache(size_t(cfg.n_layers) * cfg.seq_len * kv_dim);
    uint32_t wo_stride_bytes = uint32_t(cfg.dim) * pool.row_stride(cfg.dim);
    uint32_t w2_stride_bytes = uint32_t(cfg.dim) * pool.row_stride(cfg.hidden_dim);
    uint64_t rngState = 42ULL;

    auto generate_text = [&](const std::string& promptStr, int maxTokens, float temp) -> std::string {
        std::vector<int> prompt = tok.encode(promptStr);
        int steps = std::min(cfg.seq_len, int(prompt.size()) + maxTokens);
        int token = prompt[0], pos = 0, kv_mul = cfg.n_heads / cfg.n_kv_heads;
        std::string out;

        while (pos < steps) {
            std::memcpy(x.data(), hw.token_embedding_table.data() + size_t(token) * cfg.dim, cfg.dim * 4);
            for (int l = 0; l < cfg.n_layers; ++l) {
                rmsnorm(xb.data(), x.data(), hw.rms_att_weight.data() + size_t(l) * cfg.dim, cfg.dim);
                uint32_t loff = uint32_t(l) * cfg.seq_len * kv_dim;
                float* k = key_cache.data() + loff + size_t(pos) * kv_dim;
                float* v = value_cache.data() + loff + size_t(pos) * kv_dim;
                pool.matmul(qkv.data(), off.wq + uint32_t(l) * qkv_stride_bytes,
                            xb.data(), cfg.dim, cfg.dim + 2 * kv_dim);
                float* q = qkv.data();
                std::memcpy(k, qkv.data() + cfg.dim, kv_dim * 4);
                std::memcpy(v, qkv.data() + cfg.dim + kv_dim, kv_dim * 4);

                for (int i = 0; i < cfg.dim; i += 2) {
                    int hd = i % head_size;
                    float val = float(pos) / std::pow(10000.0f, float(hd) / float(head_size));
                    float fcr = std::cos(val), fci = std::sin(val);
                    for (int vec = 0; vec < ((i < kv_dim) ? 2 : 1); ++vec) {
                        float* vp = (vec == 0) ? q : k;
                        float v0 = vp[i], v1 = vp[i + 1];
                        vp[i] = v0 * fcr - v1 * fci;
                        vp[i + 1] = v0 * fci + v1 * fcr;
                    }
                }

                for (int h = 0; h < cfg.n_heads; ++h) {
                    float* qh = q + h * head_size;
                    float* atth = att.data() + h * cfg.seq_len;
                    for (int t = 0; t <= pos; ++t) {
                        const float* kh = key_cache.data() + loff + size_t(t) * kv_dim + (h / kv_mul) * head_size;
                        float sc = 0.0f;
                        for (int i = 0; i < head_size; ++i) sc += qh[i] * kh[i];
                        atth[t] = sc / std::sqrt(float(head_size));
                    }
                    softmax(atth, pos + 1);
                    float* xbh = xb.data() + h * head_size;
                    std::memset(xbh, 0, head_size * 4);
                    for (int t = 0; t <= pos; ++t) {
                        const float* vh = value_cache.data() + loff + size_t(t) * kv_dim + (h / kv_mul) * head_size;
                        for (int i = 0; i < head_size; ++i) xbh[i] += atth[t] * vh[i];
                    }
                }

                pool.matmul(xb2.data(), off.wo + uint32_t(l) * wo_stride_bytes, xb.data(), cfg.dim, cfg.dim);
                for (int i = 0; i < cfg.dim; ++i) x[i] += xb2[i];

                rmsnorm(xb.data(), x.data(), hw.rms_ffn_weight.data() + size_t(l) * cfg.dim, cfg.dim);
                pool.matmul(hb13.data(), off.w1 + uint32_t(l) * w13_stride_bytes,
                            xb.data(), cfg.dim, 2 * cfg.hidden_dim);
                float* hb = hb13.data();
                float* hb2 = hb13.data() + cfg.hidden_dim;
                for (int i = 0; i < cfg.hidden_dim; ++i) {
                    float val = hb[i];
                    hb[i] = (val / (1.0f + std::exp(-val))) * hb2[i];
                }

                pool.matmul(xb.data(), off.w2 + uint32_t(l) * w2_stride_bytes, hb, cfg.hidden_dim, cfg.dim);
                for (int i = 0; i < cfg.dim; ++i) x[i] += xb[i];
            }

            rmsnorm(x.data(), x.data(), hw.rms_final_weight.data(), cfg.dim);
            pool.matmul(logits.data(), off.wcls, x.data(), cfg.dim, cfg.vocab_size);

            int next = 0;
            if (pos + 1 < int(prompt.size())) {
                next = prompt[pos + 1];
            } else if (temp <= 0.0f) {
                next = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
            } else {
                for (float& v : logits) v /= temp;
                softmax(logits.data(), cfg.vocab_size);
                rngState ^= rngState >> 12;
                rngState ^= rngState << 25;
                rngState ^= rngState >> 27;
                float coin = float((rngState * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
                float cdf = 0.0f;
                for (int i = 0; i < cfg.vocab_size; ++i) {
                    cdf += logits[i];
                    if (coin < cdf) { next = i; break; }
                }
            }
            pos++;
            if (next == 1) break;
            if (pos >= int(prompt.size())) {
                const std::string& p = tok.vocab[next];
                if (p.size() == 6 && p.rfind("<0x", 0) == 0) {
                    unsigned int bv = 0;
                    std::sscanf(p.c_str() + 3, "%02x", &bv);
                    out.push_back(char(bv));
                } else {
                    out += p;
                }
            }
            token = next;
        }
        return out;
    };


    // ========================================================================
    // PART 4C: WinSock2 HTTP Server Loop (localhost:1236)
    // ========================================================================
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(u_short(port));
    bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    listen(srv, 8);
    std::printf("PxVC1100 OpenAI-compatible server listening on http://127.0.0.1:%d/v1\n", port);

    while (true) {
        SOCKET cli = accept(srv, nullptr, nullptr);
        if (cli == INVALID_SOCKET) continue;
        std::string req;
        char buf[4096];
        int n = recv(cli, buf, sizeof(buf), 0);
        if (n > 0) {
            req.append(buf, n);
            size_t hdrEnd = req.find("\r\n\r\n");
            size_t clPos = req.find("Content-Length:");
            if (hdrEnd != std::string::npos && clPos != std::string::npos) {
                size_t contentLen = size_t(std::atoi(req.c_str() + clPos + 15));
                while (req.size() < hdrEnd + 4 + contentLen) {
                    int m = recv(cli, buf, sizeof(buf), 0);
                    if (m <= 0) break;
                    req.append(buf, m);
                }
            }
        }

        std::string respJson;
        if (req.rfind("GET /v1/models", 0) == 0) {
            respJson = "{\"object\":\"list\",\"data\":[{\"id\":\"pxvc1100-spursengine\",\"object\":\"model\"}]}";
        } else if (req.rfind("POST /v1/chat/completions", 0) == 0 || req.rfind("POST /v1/completions", 0) == 0) {
            bool isChat = (req.rfind("POST /v1/chat/completions", 0) == 0);
            size_t bodyPos = req.find("\r\n\r\n");
            std::string body = (bodyPos != std::string::npos) ? req.substr(bodyPos + 4) : "";
            std::string prompt = json_get_string(body, isChat ? "content" : "prompt");
            int maxTok = int(json_get_number(body, "max_tokens", 64.0f));
            float temp = json_get_number(body, "temperature", 0.0f);
            std::string reply = generate_text(prompt, maxTok, temp);
            if (isChat) {
                respJson = "{\"object\":\"chat.completion\",\"model\":\"pxvc1100-spursengine\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                         + json_escape(reply) + "\"},\"finish_reason\":\"stop\"}]}";
            } else {
                respJson = "{\"object\":\"text_completion\",\"model\":\"pxvc1100-spursengine\",\"choices\":[{\"index\":0,\"text\":\""
                         + json_escape(reply) + "\"},\"finish_reason\":\"stop\"}]}";
            }
        } else {
            respJson = "{\"status\":\"ok\",\"device\":\"WinFast PxVC1100 (4x Cell SPE)\"}";
        }

        std::string http = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: "
                         + std::to_string(respJson.size()) + "\r\nConnection: close\r\n\r\n" + respJson;
        send(cli, http.data(), int(http.size()), 0);
        closesocket(cli);
    }
    return 0;
}


