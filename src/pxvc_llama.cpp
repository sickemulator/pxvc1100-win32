// ============================================================================
// PART 1: Headers, Config Structs & Endian/Timer Helpers
// ============================================================================
#include "../include/pxvc_transport.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
// PART 2: Persistent 4-SPE Matrix-Vector Multiplication Pool (XDR DRAM)
// ============================================================================
class SpuMatmulPool {
public:
    static constexpr int NUM_SPE = 4;
    Device& dev;
    XdrBuffer prog{}, xdrW{}, xdrX{}, xdrY{}, xdrCtrl{}, xdrStat{};
    uint32_t threads[NUM_SPE]{};
    uint8_t* dmaX    = nullptr;
    uint8_t* dmaY    = nullptr;
    uint8_t* dmaCtrl = nullptr;
    uint8_t* dmaStat = nullptr;
    uint32_t seq     = 0;

    explicit SpuMatmulPool(Device& d) : dev(d) {}

    ~SpuMatmulPool() {
        shutdown();
        if (dmaX)    _aligned_free(dmaX);
        if (dmaY)    _aligned_free(dmaY);
        if (dmaCtrl) _aligned_free(dmaCtrl);
        if (dmaStat) _aligned_free(dmaStat);
        dev.free_xdr(xdrStat);
        dev.free_xdr(xdrCtrl);
        dev.free_xdr(xdrY);
        dev.free_xdr(xdrX);
        dev.free_xdr(xdrW);
        dev.free_xdr(prog);
    }

    bool init(const char* elfPath, const std::vector<float>& bigW, uint32_t maxInDim, uint32_t maxOutDim) {
        constexpr uint32_t rwAttr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
        constexpr uint32_t rwMap  = SP3_MAP_READ | SP3_MAP_WRITE;

        std::ifstream ef(elfPath, std::ios::binary);
        if (!ef) {
            std::printf("Cannot open ELF: %s\n", elfPath);
            return false;
        }
        std::vector<uint8_t> elf((std::istreambuf_iterator<char>(ef)), std::istreambuf_iterator<char>());

        int rc = dev.alloc_xdr(uint32_t(elf.size()),
                               SP3_SPE_MAPPED(SP3_R) | SP3_HOST(SP3_R | SP3_W | SP3_X),
                               SP3_MAP_READ, prog);
        if (rc != 0) {
            std::printf("alloc_xdr(prog) failed -> rc=%d\n", rc);
            return false;
        }

        void* elfDma = _aligned_malloc(prog.size, XFER_ALIGN);
        std::memset(elfDma, 0, prog.size);
        std::memcpy(elfDma, elf.data(), elf.size());
        rc = dev.xfer(prog.mem, 0, elfDma, prog.size, true);
        _aligned_free(elfDma);
        if (rc != 0) {
            std::printf("xfer(prog) failed -> rc=%d\n", rc);
            return false;
        }

        rc = dev.alloc_xdr(uint32_t(bigW.size() * sizeof(float)), rwAttr, rwMap, xdrW);
        if (rc != 0) {
            std::printf("alloc_xdr(bigW=%zu bytes) failed -> rc=%d\n", bigW.size() * 4, rc);
            return false;
        }
        if (dev.alloc_xdr(maxInDim * sizeof(float),  rwAttr, rwMap, xdrX) != 0) return false;
        if (dev.alloc_xdr(maxOutDim * sizeof(float), rwAttr, rwMap, xdrY) != 0) return false;
        if (dev.alloc_xdr(NUM_SPE * 128,             rwAttr, rwMap, xdrCtrl) != 0) return false;
        if (dev.alloc_xdr(NUM_SPE * 128,             rwAttr, rwMap, xdrStat) != 0) return false;

        // Upload byte-swapped weights to XDR DRAM in 1 MB chunks
        void* dmaW = _aligned_malloc(xdrW.size, XFER_ALIGN);
        std::memset(dmaW, 0, xdrW.size);
        for (size_t i = 0; i < bigW.size(); ++i) {
            put_be32(static_cast<uint8_t*>(dmaW) + i * 4, f2be(bigW[i]));
        }
        constexpr uint32_t CHUNK = 1024u * 1024u;
        for (uint32_t off = 0; off < xdrW.size; off += CHUNK) {
            uint32_t len = std::min(CHUNK, xdrW.size - off);
            rc = dev.xfer(xdrW.mem, off, static_cast<uint8_t*>(dmaW) + off, len, true);
            if (rc != 0) {
                std::printf("xfer(bigW off=%u, len=%u) failed -> rc=%d\n", off, len, rc);
                _aligned_free(dmaW);
                return false;
            }
        }
        _aligned_free(dmaW);

        dmaX    = static_cast<uint8_t*>(_aligned_malloc(xdrX.size, XFER_ALIGN));
        dmaY    = static_cast<uint8_t*>(_aligned_malloc(xdrY.size, XFER_ALIGN));
        dmaCtrl = static_cast<uint8_t*>(_aligned_malloc(xdrCtrl.size, XFER_ALIGN));
        dmaStat = static_cast<uint8_t*>(_aligned_malloc(xdrStat.size, XFER_ALIGN));
        std::memset(dmaCtrl, 0, xdrCtrl.size);
        std::memset(dmaStat, 0, xdrStat.size);
        dev.xfer(xdrCtrl.mem, 0, dmaCtrl, xdrCtrl.size, true);
        dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, true);

        // Launch 4 persistent SPE worker threads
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
            put_be32(tRun.data + 0x24, xdrCtrl.ea + i * 128);
            put_be32(tRun.data + 0x28, xdrStat.ea + i * 128);
            put_be32(tRun.data + 0x2c, uint32_t(i));
            if (dev.cmd(tRun) != 0) return false;
        }
        return true;
    }

    void matmul(float* y, uint32_t wByteOffset, const float* x, uint32_t n, uint32_t d) {
        uint32_t xBytes = n * sizeof(float);
        uint32_t yBytes = d * sizeof(float);

        for (uint32_t i = 0; i < n; ++i) put_be32(dmaX + i * 4, f2be(x[i]));
        dev.xfer(xdrX.mem, 0, dmaX, xBytes, true);

        ++seq;
        uint32_t rowsPerSpe = d / NUM_SPE;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaCtrl + i * 128;
            put_be32(slot + 0,  seq);
            put_be32(slot + 4,  1u);
            put_be32(slot + 8,  xdrW.ea + wByteOffset);
            put_be32(slot + 12, xdrX.ea);
            put_be32(slot + 16, xdrY.ea);
            put_be32(slot + 20, n);
            put_be32(slot + 24, uint32_t(i) * rowsPerSpe);
            put_be32(slot + 28, rowsPerSpe);
        }
        dev.xfer(xdrCtrl.mem, 0, dmaCtrl, xdrCtrl.size, true);

        while (true) {
            dev.xfer(xdrStat.mem, 0, dmaStat, xdrStat.size, false);
            bool done = true;
            for (int i = 0; i < NUM_SPE; ++i) {
                if (be32(dmaStat + i * 128) != seq) {
                    done = false;
                    break;
                }
            }
            if (done) break;
        }

        dev.xfer(xdrY.mem, 0, dmaY, yBytes, false);
        for (uint32_t r = 0; r < d; ++r) y[r] = be2f(dmaY + r * 4);
    }

    void shutdown() {
        if (!threads[0]) return;
        ++seq;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = dmaCtrl + i * 128;
            put_be32(slot + 0, seq);
            put_be32(slot + 4, 2u);
        }
        dev.xfer(xdrCtrl.mem, 0, dmaCtrl, xdrCtrl.size, true);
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
        std::vector<int> tokens;
        tokens.push_back(1);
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
// PART 4: Model Loading, Fused Transformer Forward Loop & Generation
// ============================================================================
int main(int argc, char** argv) {
    const char* modelPath = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\models\\stories15M.bin";
    const char* tokPath   = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\models\\tokenizer.bin";
    const char* elfPath   = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\llama_matmul.elf";
    std::string promptStr = "Once upon a time";
    int steps = 64;
    float temp = 0.0f;
    uint64_t rngState = 42ULL;

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string flag = argv[i];
        if      (flag == "-m") modelPath = argv[i + 1];
        else if (flag == "-z") tokPath   = argv[i + 1];
        else if (flag == "-i") promptStr = argv[i + 1];
        else if (flag == "-n") steps     = std::atoi(argv[i + 1]);
        else if (flag == "-t") temp      = float(std::atof(argv[i + 1]));
        else if (flag == "-s") rngState  = uint64_t(std::atoll(argv[i + 1]));
    }

    std::ifstream mf(modelPath, std::ios::binary);
    if (!mf) {
        std::printf("Cannot open %s\n", modelPath);
        return 1;
    }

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
    mf.read(reinterpret_cast<char*>(hw.rms_att_weight.data()),        hw.rms_att_weight.size() * 4);

    // Read attention weights and interleave [wq_l, wk_l, wv_l] per layer for 1-shot QKV matmul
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

    // Read FFN weights and interleave [w1_l, w3_l] per layer for 1-shot SwiGLU matmul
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

    std::vector<float> bigW;
    XdrWeightOffsets off{};

    off.wq = uint32_t(bigW.size() * sizeof(float));
    for (int l = 0; l < cfg.n_layers; ++l) {
        bigW.insert(bigW.end(), tmpWq.begin() + l * wq_layer, tmpWq.begin() + (l + 1) * wq_layer);
        bigW.insert(bigW.end(), tmpWk.begin() + l * wk_layer, tmpWk.begin() + (l + 1) * wk_layer);
        bigW.insert(bigW.end(), tmpWv.begin() + l * wk_layer, tmpWv.begin() + (l + 1) * wk_layer);
    }
    off.wo = uint32_t(bigW.size() * sizeof(float));
    bigW.insert(bigW.end(), tmpWo.begin(), tmpWo.end());

    off.w1 = uint32_t(bigW.size() * sizeof(float));
    for (int l = 0; l < cfg.n_layers; ++l) {
        bigW.insert(bigW.end(), tmpW1.begin() + l * w1_layer, tmpW1.begin() + (l + 1) * w1_layer);
        bigW.insert(bigW.end(), tmpW3.begin() + l * w1_layer, tmpW3.begin() + (l + 1) * w1_layer);
    }
    off.w2 = uint32_t(bigW.size() * sizeof(float));
    bigW.insert(bigW.end(), tmpW2.begin(), tmpW2.end());

    if (shared_weights) {
        off.wcls = uint32_t(bigW.size() * sizeof(float));
        bigW.insert(bigW.end(), hw.token_embedding_table.begin(), hw.token_embedding_table.end());
    } else {
        off.wcls = uint32_t(bigW.size() * sizeof(float));
        size_t start = bigW.size();
        bigW.resize(start + size_t(cfg.vocab_size) * cfg.dim);
        mf.read(reinterpret_cast<char*>(bigW.data() + start), size_t(cfg.vocab_size) * cfg.dim * 4);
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
    uint32_t maxDim = uint32_t(std::max({cfg.dim + 2 * kv_dim, 2 * cfg.hidden_dim, cfg.vocab_size}));
    if (!pool.init(elfPath, bigW, uint32_t(std::max(cfg.dim, cfg.hidden_dim)), maxDim)) {
        std::printf("Failed to initialize 4-SPE matmul pool\n");
        return 1;
    }
    std::printf("Loaded %.2f MB weights into XDR DRAM across 4 SPEs (fused QKV + FFN).\n",
                double(bigW.size() * 4) / (1024.0 * 1024.0));

    std::vector<float> x(cfg.dim), xb(cfg.dim), xb2(cfg.dim);
    std::vector<float> qkv(cfg.dim + 2 * kv_dim), hb13(2 * cfg.hidden_dim);
    std::vector<float> att(cfg.n_heads * cfg.seq_len), logits(cfg.vocab_size);
    std::vector<float> key_cache(size_t(cfg.n_layers) * cfg.seq_len * kv_dim);
    std::vector<float> value_cache(size_t(cfg.n_layers) * cfg.seq_len * kv_dim);

    uint32_t qkv_stride_bytes = uint32_t((wq_layer + 2 * wk_layer) * sizeof(float));
    uint32_t w13_stride_bytes = uint32_t((2 * w1_layer) * sizeof(float));

    auto forward = [&](int token, int pos) -> float* {
        std::memcpy(x.data(), hw.token_embedding_table.data() + size_t(token) * cfg.dim, cfg.dim * sizeof(float));
        int kv_mul = cfg.n_heads / cfg.n_kv_heads;

        for (int l = 0; l < cfg.n_layers; ++l) {
            rmsnorm(xb.data(), x.data(), hw.rms_att_weight.data() + size_t(l) * cfg.dim, cfg.dim);

            uint32_t loff = uint32_t(l) * cfg.seq_len * kv_dim;
            float* k = key_cache.data() + loff + size_t(pos) * kv_dim;
            float* v = value_cache.data() + loff + size_t(pos) * kv_dim;

            // 1 fused matmul for Q, K, and V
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

            pool.matmul(xb2.data(), off.wo + uint32_t(l) * cfg.dim * cfg.dim * 4, xb.data(), cfg.dim, cfg.dim);
            for (int i = 0; i < cfg.dim; ++i) x[i] += xb2[i];

            // 1 fused matmul for W1 and W3 (SwiGLU gate & up projections)
            rmsnorm(xb.data(), x.data(), hw.rms_ffn_weight.data() + size_t(l) * cfg.dim, cfg.dim);
            pool.matmul(hb13.data(), off.w1 + uint32_t(l) * w13_stride_bytes,
                        xb.data(), cfg.dim, 2 * cfg.hidden_dim);

            float* hb  = hb13.data();
            float* hb2 = hb13.data() + cfg.hidden_dim;
            for (int i = 0; i < cfg.hidden_dim; ++i) {
                float val = hb[i];
                val *= (1.0f / (1.0f + std::exp(-val)));
                hb[i] = val * hb2[i];
            }

            pool.matmul(xb.data(), off.w2 + uint32_t(l) * cfg.dim * cfg.hidden_dim * 4, hb, cfg.hidden_dim, cfg.dim);
            for (int i = 0; i < cfg.dim; ++i) x[i] += xb[i];
        }

        rmsnorm(x.data(), x.data(), hw.rms_final_weight.data(), cfg.dim);
        pool.matmul(logits.data(), off.wcls, x.data(), cfg.dim, cfg.vocab_size);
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

    double tStart = now_ms();
    while (pos < steps) {
        float* l = forward(token, pos);
        int next = (pos + 1 < int(prompt.size()))
            ? prompt[pos + 1]
            : sample_topp(l, cfg.vocab_size);
        pos++;
    int token = prompt[0];
    int pos = 0;

    double tStart = now_ms();
    while (pos < steps) {
        float* l = forward(token, pos);
        int next = (pos + 1 < int(prompt.size()))
            ? prompt[pos + 1]
            : int(std::max_element(l, l + cfg.vocab_size) - l);
        pos++;
        if (next == 1) break;
        const std::string& piece = tok.vocab[next];
        if (piece.size() == 6 && piece.rfind("<0x", 0) == 0) {
            unsigned int byteVal = 0;
            std::sscanf(piece.c_str() + 3, "%02x", &byteVal);
            std::putchar(int(byteVal));
        } else {
            std::printf("%s", piece.c_str());
        }
        std::fflush(stdout);
        token = next;
    }
    double elapsed = now_ms() - tStart;
    std::printf("\n\n4-SPE SpursEngine achieved tok/s: %.2f (%d tokens in %.1f ms)\n",
                double(pos - 1) / (elapsed / 1000.0), pos - 1, elapsed);
    return 0;
}
}



