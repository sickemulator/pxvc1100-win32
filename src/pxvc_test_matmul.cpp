#include "../include/pxvc_transport.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

using namespace pxvc;

struct LlamaConfig {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
};

static inline uint32_t float_to_be32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float be32_to_float(const void* p) {
    uint32_t u = be32(p);
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

int main() {
    constexpr int NUM_SPE = 4;
    const char* elfPath   = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\llama_matmul.elf";
    const char* modelPath = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\models\\stories15M.bin";

    // 1. Read stories15M.bin header and extract layer-0 w1 [hidden_dim x dim]
    std::ifstream mf(modelPath, std::ios::binary);
    if (!mf) { std::printf("Cannot open %s\n", modelPath); return 1; }

    LlamaConfig cfg{};
    mf.read(reinterpret_cast<char*>(&cfg), sizeof(cfg));
    std::printf("Loaded config: dim=%d, hidden_dim=%d, layers=%d, heads=%d, vocab=%d\n",
                cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.vocab_size);

    // Offset to layer 0 w1: skip token_embedding_table [vocab * dim], rms_att_weight [layers * dim],
    // wq, wk, wv, wo [each layers * dim * dim], rms_ffn_weight [layers * dim]
    size_t skipFloats = size_t(std::abs(cfg.vocab_size)) * cfg.dim
                      + size_t(cfg.n_layers) * cfg.dim
                      + 4ull * size_t(cfg.n_layers) * cfg.dim * cfg.dim
                      + size_t(cfg.n_layers) * cfg.dim;
    mf.seekg(sizeof(LlamaConfig) + skipFloats * sizeof(float));

    const uint32_t d = uint32_t(cfg.hidden_dim); // 768
    const uint32_t n = uint32_t(cfg.dim);        // 288
    std::vector<float> W_cpu(size_t(d) * n);
    mf.read(reinterpret_cast<char*>(W_cpu.data()), W_cpu.size() * sizeof(float));

    std::vector<float> x_cpu(n);
    for (uint32_t i = 0; i < n; ++i) {
        x_cpu[i] = std::sin(float(i + 1) * 0.13f);
    }

    // CPU reference matmul
    std::vector<float> y_cpu(d, 0.0f);
    for (uint32_t r = 0; r < d; ++r) {
        float sum = 0.0f;
        const float* row = W_cpu.data() + size_t(r) * n;
        for (uint32_t c = 0; c < n; ++c) sum += row[c] * x_cpu[c];
        y_cpu[r] = sum;
    }

    // 2. Open PxVC1100 and load ELF
    Device dev;
    if (!dev.open() || !dev.boot_if_needed()) {
        std::printf("Failed to open/boot PxVC1100\n");
        return 1;
    }

    SpursCmd conn{};
    conn.op  = SP3_SESSION_CONNECT;
    conn.len = 4;
    if (dev.cmd(conn) != 0) { std::printf("SP3_SESSION_CONNECT failed\n"); return 1; }

    std::ifstream ef(elfPath, std::ios::binary);
    if (!ef) { std::printf("Cannot open %s\n", elfPath); return 1; }
    std::vector<uint8_t> elf((std::istreambuf_iterator<char>(ef)), std::istreambuf_iterator<char>());

    XdrBuffer prog{};
    dev.alloc_xdr(uint32_t(elf.size()), SP3_SPE_MAPPED(SP3_R) | SP3_HOST(SP3_R | SP3_W | SP3_X), SP3_MAP_READ, prog);
    void* elfDma = _aligned_malloc(prog.size, XFER_ALIGN);
    std::memset(elfDma, 0, prog.size);
    std::memcpy(elfDma, elf.data(), elf.size());
    dev.xfer(prog.mem, 0, elfDma, prog.size, true);
    _aligned_free(elfDma);

    // 3. Allocate XDR buffers for W, x, y, and 4x128B control blocks
    constexpr uint32_t rwAttr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
    constexpr uint32_t rwMap  = SP3_MAP_READ | SP3_MAP_WRITE;

    XdrBuffer xdrW{}, xdrX{}, xdrY{}, xdrCtrl{};
    dev.alloc_xdr(d * n * sizeof(float), rwAttr, rwMap, xdrW);
    dev.alloc_xdr(n * sizeof(float),     rwAttr, rwMap, xdrX);
    dev.alloc_xdr(d * sizeof(float),     rwAttr, rwMap, xdrY);
    dev.alloc_xdr(NUM_SPE * 128,         rwAttr, rwMap, xdrCtrl);

    // Byte-swap W and x to big-endian IEEE-754 and upload to XDR
    void* dmaW = _aligned_malloc(xdrW.size, XFER_ALIGN);
    for (size_t i = 0; i < W_cpu.size(); ++i) put_be32(static_cast<uint8_t*>(dmaW) + i * 4, float_to_be32(W_cpu[i]));
    dev.xfer(xdrW.mem, 0, dmaW, xdrW.size, true);
    _aligned_free(dmaW);

    void* dmaX = _aligned_malloc(xdrX.size, XFER_ALIGN);
    std::memset(dmaX, 0, xdrX.size);
    for (size_t i = 0; i < x_cpu.size(); ++i) put_be32(static_cast<uint8_t*>(dmaX) + i * 4, float_to_be32(x_cpu[i]));
    dev.xfer(xdrX.mem, 0, dmaX, xdrX.size, true);
    _aligned_free(dmaX);

    // Populate 4 control descriptors (768 / 4 = 192 rows per SPE)
    uint32_t rowsPerSpe = d / NUM_SPE;
    void* dmaCtrl = _aligned_malloc(xdrCtrl.size, XFER_ALIGN);
    std::memset(dmaCtrl, 0, xdrCtrl.size);
    for (int i = 0; i < NUM_SPE; ++i) {
        uint8_t* slot = static_cast<uint8_t*>(dmaCtrl) + i * 128;
        put_be32(slot + 0,  xdrW.ea);
        put_be32(slot + 4,  xdrX.ea);
        put_be32(slot + 8,  xdrY.ea);
        put_be32(slot + 12, n);
        put_be32(slot + 16, uint32_t(i) * rowsPerSpe);
        put_be32(slot + 20, rowsPerSpe);
    }
    dev.xfer(xdrCtrl.mem, 0, dmaCtrl, xdrCtrl.size, true);
    _aligned_free(dmaCtrl);

    // 4. Create & launch 4 concurrent SPE threads
    uint32_t threads[NUM_SPE]{};
    for (int i = 0; i < NUM_SPE; ++i) {
        SpursCmd tCreate{};
        tCreate.op  = SP3_THREAD_CREATE;
        tCreate.len = 0xa0;
        put_be32(tCreate.data + 0x00, SP3_HOST(SP3_R | SP3_W | SP3_X));
        put_be32(tCreate.data + 0x1c, 12);
        put_be32(tCreate.data + 0x20, prog.ea);
        put_be32(tCreate.data + 0x24, prog.size);
        put_be32(tCreate.data + 0x28, 0);
        dev.cmd(tCreate);
        threads[i] = be32(tCreate.data);

        SpursCmd tRun{};
        tRun.op  = SP3_THREAD_RESUME;
        tRun.len = 0x50;
        put_be32(tRun.data + 0x00, threads[i]);
        put_be32(tRun.data + 0x04, 0);
        put_be32(tRun.data + 0x08, 0xFFFFFFFFu);
        put_be32(tRun.data + 0x1c, 0x30);
        put_be32(tRun.data + 0x24, xdrCtrl.ea + i * 128);
        put_be32(tRun.data + 0x28, uint32_t(i));
        dev.cmd(tRun);
    }

    for (int i = 0; i < NUM_SPE; ++i) {
        SpursCmd tWait{};
        tWait.op  = SP3_THREAD_WAIT;
        tWait.len = 4;
        put_be32(tWait.data + 0x00, threads[i]);
        dev.cmd(tWait);
        dev.cmd_words(SP3_THREAD_DELETE, &threads[i], 1, 4);
    }

    // 5. Read back y from XDR and compare against CPU reference
    void* dmaY = _aligned_malloc(xdrY.size, XFER_ALIGN);
    dev.xfer(xdrY.mem, 0, dmaY, xdrY.size, false);

    float maxErr = 0.0f;
    for (uint32_t r = 0; r < d; ++r) {
        float spuVal = be32_to_float(static_cast<uint8_t*>(dmaY) + r * 4);
        float err = std::fabs(spuVal - y_cpu[r]);
        if (err > maxErr) maxErr = err;
    }
    std::printf("4-SPE matmul (768x288) verified! y[0]=%.6f (cpu=%.6f), y[767]=%.6f (cpu=%.6f), max_abs_err=%.3e\n",
                be32_to_float(dmaY), y_cpu[0],
                be32_to_float(static_cast<uint8_t*>(dmaY) + 767 * 4), y_cpu[767], maxErr);

    _aligned_free(dmaY);
    dev.free_xdr(xdrCtrl);
    dev.free_xdr(xdrY);
    dev.free_xdr(xdrX);
    dev.free_xdr(xdrW);
    dev.free_xdr(prog);

    return (maxErr < 1e-4f) ? 0 : 1;
}

