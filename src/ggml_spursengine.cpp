#include "../include/ggml_spursengine.h"
#include "../include/pxvc_transport.hpp"
#include "../include/pxvc_kquants.hpp"
#include "../include/pxvc_telemetry.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace pxvc;

namespace {
constexpr int      NUM_SPE    = 4;
constexpr uint32_t CTRL_BYTES = NUM_SPE * 128;
constexpr uint32_t MAX_DIM    = 2048;
constexpr uint32_t MAX_OUT    = 16384;
constexpr uint32_t MAX_M      = 32;

inline uint32_t f2be(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline uint32_t kquant_row_stride(uint32_t n, uint32_t blkBytes) { return (((n >> 8) * blkBytes) + 15u) & ~15u; }
inline uint32_t q4_row_stride(uint32_t n) {
    uint32_t sb = ((n >> 5) * 4u + 15u) & ~15u;
    return (sb + (n >> 1) + 127u) & ~127u;
}
} // namespace

struct ManagedBuffer {
    uint32_t    id = 0;
    std::string tag;
    XdrBuffer   xdr{};
    size_t      requestedBytes = 0;
};

struct ggml_backend_spurs_context {
    Device   dev;
    XdrBuffer prog{}, xdrJob{}, xdrY{}, xdrStat{};
    uint32_t threads[NUM_SPE]{};
    uint8_t* dmaJob  = nullptr;
    uint8_t* dmaY    = nullptr;
    uint8_t* dmaStat = nullptr;
    uint8_t* staging = nullptr; // single reusable 1 MB aligned staging slab

    uint32_t seq          = 0;
    uint32_t xStrideBytes = (MAX_DIM * 4u + 127u) & ~127u;
    uint32_t yStrideBytes = (MAX_OUT * 4u + 127u) & ~127u;
    uint32_t jobInBytes   = MAX_M * xStrideBytes;

    size_t   usedWeightBytes = 0;
    TelemetryWriter telem;
    uint32_t nextBufId       = 1;
    std::unordered_map<uint32_t, ManagedBuffer> buffers;
    std::unordered_set<uint64_t> iq4nlOffsets;
    std::unordered_set<uint64_t> q4kOffsets;
    std::unordered_set<uint64_t> q6kOffsets;
    std::unordered_set<uint64_t> iq4xsOffsets;
    std::unordered_set<uint64_t> q5kOffsets;
};

extern "C" {

ggml_backend_spurs_t ggml_backend_spurs_init(const char* elf_path) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    auto* ctx = new ggml_backend_spurs_context();
    if (!ctx->dev.open() || !ctx->dev.boot_if_needed()) {
        std::printf("[ggml-spurs] ERROR: PxVC1100 open/boot failed\n");
        delete ctx; return nullptr;
    }
    SpursCmd conn{}; conn.op = SP3_SESSION_CONNECT; conn.len = 4;
    if (ctx->dev.cmd(conn) != 0) { delete ctx; return nullptr; }

    constexpr uint32_t rwAttr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
    constexpr uint32_t rwMap  = SP3_MAP_READ | SP3_MAP_WRITE;

    std::ifstream ef(elf_path, std::ios::binary);
    if (!ef) { delete ctx; return nullptr; }
    std::vector<uint8_t> elf((std::istreambuf_iterator<char>(ef)), std::istreambuf_iterator<char>());

    if (ctx->dev.alloc_xdr(uint32_t(elf.size()), SP3_SPE_MAPPED(SP3_R) | SP3_HOST(SP3_R | SP3_W | SP3_X),
                           SP3_MAP_READ, ctx->prog) != 0) { delete ctx; return nullptr; }
    void* pDma = _aligned_malloc(ctx->prog.size, XFER_ALIGN);
    std::memset(pDma, 0, ctx->prog.size); std::memcpy(pDma, elf.data(), elf.size());
    int rc = ctx->dev.xfer(ctx->prog.mem, 0, pDma, ctx->prog.size, true);
    _aligned_free(pDma);
    if (rc != 0) { ggml_backend_spurs_free(ctx); return nullptr; }

    if (ctx->dev.alloc_xdr(ctx->jobInBytes + CTRL_BYTES, rwAttr, rwMap, ctx->xdrJob) != 0 ||
        ctx->dev.alloc_xdr(MAX_M * ctx->yStrideBytes,    rwAttr, rwMap, ctx->xdrY)   != 0 ||
        ctx->dev.alloc_xdr(CTRL_BYTES,                   rwAttr, rwMap, ctx->xdrStat)!= 0) {
        ggml_backend_spurs_free(ctx); return nullptr;
    }

    ctx->dmaJob  = static_cast<uint8_t*>(_aligned_malloc(ctx->xdrJob.size, XFER_ALIGN));
    ctx->dmaY    = static_cast<uint8_t*>(_aligned_malloc(ctx->xdrY.size, XFER_ALIGN));
    ctx->dmaStat = static_cast<uint8_t*>(_aligned_malloc(ctx->xdrStat.size, XFER_ALIGN));
    ctx->staging = static_cast<uint8_t*>(_aligned_malloc(SPURS_STAGING_CHUNK_BYTES, XFER_ALIGN));
    std::memset(ctx->dmaJob, 0, ctx->xdrJob.size); std::memset(ctx->dmaStat, 0, ctx->xdrStat.size);
    ctx->dev.xfer(ctx->xdrJob.mem, 0, ctx->dmaJob, ctx->xdrJob.size, true);
    ctx->dev.xfer(ctx->xdrStat.mem, 0, ctx->dmaStat, ctx->xdrStat.size, true);

    for (int i = 0; i < NUM_SPE; ++i) {
        SpursCmd tc{}; tc.op = SP3_THREAD_CREATE; tc.len = 0xa0;
        put_be32(tc.data + 0x00, SP3_HOST(SP3_R | SP3_W | SP3_X));
        put_be32(tc.data + 0x1c, 12); put_be32(tc.data + 0x20, ctx->prog.ea);
        put_be32(tc.data + 0x24, ctx->prog.size);
        if (ctx->dev.cmd(tc) != 0) { ggml_backend_spurs_free(ctx); return nullptr; }
        ctx->threads[i] = be32(tc.data);

        SpursCmd tr{}; tr.op = SP3_THREAD_RESUME; tr.len = 0x50;
        put_be32(tr.data + 0x00, ctx->threads[i]);
        put_be32(tr.data + 0x08, 0xFFFFFFFFu); put_be32(tr.data + 0x1c, 0x30);
        put_be32(tr.data + 0x24, ctx->xdrJob.ea + ctx->jobInBytes + i * 128);
        put_be32(tr.data + 0x28, ctx->xdrStat.ea + i * 128); put_be32(tr.data + 0x2c, uint32_t(i));
        if (ctx->dev.cmd(tr) != 0) { ggml_backend_spurs_free(ctx); return nullptr; }
    }

    std::printf("[ggml-spurs] Initialized 4-SPE backend (budget: %.2f MB, reserve: %.2f MB, staging: %.2f MB)\n",
                double(SPURS_XDR_WEIGHT_BUDGET) / (1024.0 * 1024.0),
                double(SPURS_XDR_RUNTIME_RESERVE) / (1024.0 * 1024.0),
                double(SPURS_STAGING_CHUNK_BYTES) / (1024.0 * 1024.0));
    return ctx;
}

void ggml_backend_spurs_free(ggml_backend_spurs_t ctx) {
    if (!ctx) return;
    bool anyWedged = false;
    if (ctx->threads[0]) {
        ++ctx->seq;
        for (int i = 0; i < NUM_SPE; ++i) {
            uint8_t* slot = ctx->dmaJob + ctx->jobInBytes + i * 128;
            put_be32(slot + 0, ctx->seq); put_be32(slot + 4, 2u);
        }
        bool xok = (ctx->dev.xfer(ctx->xdrJob.mem, ctx->jobInBytes, ctx->dmaJob + ctx->jobInBytes, CTRL_BYTES, true) == 0);
        ULONGLONG t0 = GetTickCount64();
        while (xok && (GetTickCount64() - t0) <= 500ULL) {
            if (ctx->dev.xfer(ctx->xdrStat.mem, 0, ctx->dmaStat, ctx->xdrStat.size, false) != 0) break;
            bool allAck = true;
            for (int i = 0; i < NUM_SPE; ++i) if (be32(ctx->dmaStat + i * 128) != ctx->seq) { allAck = false; break; }
            if (allAck) break;
            for (int p = 0; p < 1500; ++p) _mm_pause();
        }
        for (int i = 0; i < NUM_SPE; ++i) {
            bool ack = xok && (be32(ctx->dmaStat + i * 128) == ctx->seq);
            if (!ack) {
                anyWedged = true;
                std::fprintf(stderr, "[ggml-spurs] WARN: SPE %d wedged at shutdown; skipping thread delete & XDR free\n", i);
                continue;
            }
            SpursCmd tw{}; tw.op = SP3_THREAD_WAIT; tw.len = 4; put_be32(tw.data, ctx->threads[i]); ctx->dev.cmd(tw);
            ctx->dev.cmd_words(SP3_THREAD_DELETE, &ctx->threads[i], 1, 4);
        }
    }
    if (!anyWedged) {
        for (auto& kv : ctx->buffers) ctx->dev.free_xdr(kv.second.xdr);
        ctx->dev.free_xdr(ctx->xdrStat); ctx->dev.free_xdr(ctx->xdrY);
        ctx->dev.free_xdr(ctx->xdrJob);  ctx->dev.free_xdr(ctx->prog);
    }
    ctx->buffers.clear();
    if (ctx->staging) _aligned_free(ctx->staging);
    if (ctx->dmaJob)  _aligned_free(ctx->dmaJob);
    if (ctx->dmaY)    _aligned_free(ctx->dmaY);
    if (ctx->dmaStat) _aligned_free(ctx->dmaStat);
    delete ctx;
}

void ggml_backend_spurs_get_memory(ggml_backend_spurs_t ctx, size_t* free_bytes, size_t* total_bytes) {
    if (total_bytes) *total_bytes = SPURS_XDR_WEIGHT_BUDGET;
    if (free_bytes)  *free_bytes  = (ctx && ctx->usedWeightBytes <= SPURS_XDR_WEIGHT_BUDGET)
                                  ? (SPURS_XDR_WEIGHT_BUDGET - ctx->usedWeightBytes) : 0u;
}

uint32_t ggml_backend_spurs_alloc_buffer(ggml_backend_spurs_t ctx, size_t size_bytes, const char* tag) {
    if (!ctx || size_bytes == 0) return 0;
    size_t aligned = (size_bytes + 127u) & ~size_t(127u);
    if (ctx->usedWeightBytes + aligned > SPURS_XDR_WEIGHT_BUDGET) {
        std::printf("[ggml-spurs] REJECT '%s' (%.2f MB): exceeds %.2f MB budget (used %.2f MB)\n",
                    tag ? tag : "unnamed", double(aligned) / (1024.0 * 1024.0),
                    double(SPURS_XDR_WEIGHT_BUDGET) / (1024.0 * 1024.0),
                    double(ctx->usedWeightBytes) / (1024.0 * 1024.0));
        return 0;
    }
    constexpr uint32_t rwAttr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
    ManagedBuffer mb{ctx->nextBufId++, tag ? tag : "ggml_buffer", {}, aligned};
    if (ctx->dev.alloc_xdr(uint32_t(aligned), rwAttr, SP3_MAP_READ | SP3_MAP_WRITE, mb.xdr) != 0) return 0;
    ctx->usedWeightBytes += aligned;
    ctx->telem.set_xdr(ctx->usedWeightBytes, SPURS_XDR_WEIGHT_BUDGET);
    ctx->buffers.emplace(mb.id, mb);
    std::printf("[ggml-spurs] alloc id=%u '%s' +%.2f MB (used %.2f / %.2f MB, free %.2f MB)\n",
                mb.id, mb.tag.c_str(), double(aligned) / (1024.0 * 1024.0),
                double(ctx->usedWeightBytes) / (1024.0 * 1024.0),
                double(SPURS_XDR_WEIGHT_BUDGET) / (1024.0 * 1024.0),
                double(SPURS_XDR_WEIGHT_BUDGET - ctx->usedWeightBytes) / (1024.0 * 1024.0));
    return mb.id;
}

void ggml_backend_spurs_free_buffer(ggml_backend_spurs_t ctx, uint32_t buffer_id) {
    if (!ctx) return;
    auto it = ctx->buffers.find(buffer_id);
    if (it == ctx->buffers.end()) return;
    ctx->dev.free_xdr(it->second.xdr);
    ctx->usedWeightBytes -= it->second.requestedBytes;
    ctx->telem.set_xdr(ctx->usedWeightBytes, SPURS_XDR_WEIGHT_BUDGET);
    std::printf("[ggml-spurs] free  id=%u '%s' -%.2f MB (used %.2f / %.2f MB)\n",
                it->second.id, it->second.tag.c_str(),
                double(it->second.requestedBytes) / (1024.0 * 1024.0),
                double(ctx->usedWeightBytes) / (1024.0 * 1024.0),
                double(SPURS_XDR_WEIGHT_BUDGET) / (1024.0 * 1024.0));
    ctx->buffers.erase(it);
}

inline float fp16_to_fp32_spurs(uint16_t h) {
    uint32_t s = (uint32_t(h & 0x8000u)) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x03FFu, f;
    if (e == 0) { if (m == 0) f = s; else { e = 1; while ((m & 0x0400u) == 0) { m <<= 1; --e; } m &= 0x03FFu; f = s | ((e + 112u) << 23) | (m << 13); } }
    else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out; std::memcpy(&out, &f, 4); return out;
}

bool ggml_backend_spurs_set_tensor_q4_blocks(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset,
                                             const void* src_q4_0, uint32_t rows, uint32_t cols) {
    if (!ctx || !src_q4_0 || (cols & 31u) != 0u) return false;
    auto it = ctx->buffers.find(buffer_id);
    if (it == ctx->buffers.end()) return false;
    uint32_t nb = cols >> 5, sb = (nb * 4u + 15u) & ~15u, stride = q4_row_stride(cols);
    if (offset + size_t(rows) * stride > it->second.requestedBytes) return false;
    const auto* srcBytes = static_cast<const uint8_t*>(src_q4_0);
    uint32_t rowsPerChunk = std::max(1u, uint32_t(SPURS_STAGING_CHUNK_BYTES / stride));
    for (uint32_t r0 = 0; r0 < rows; r0 += rowsPerChunk) {
        uint32_t chunkRows = std::min(rowsPerChunk, rows - r0), chunkBytes = chunkRows * stride;
        std::memset(ctx->staging, 0, chunkBytes);
        for (uint32_t r = 0; r < chunkRows; ++r) {
            const uint8_t* sRow = srcBytes + size_t(r0 + r) * (nb * 18u);
            uint8_t* dRow = ctx->staging + size_t(r) * stride;
            for (uint32_t b = 0; b < nb; ++b) {
                uint16_t d16 = uint16_t(sRow[b * 18]) | (uint16_t(sRow[b * 18 + 1]) << 8);
                put_be32(dRow + b * 4, f2be(fp16_to_fp32_spurs(d16)));
                std::memcpy(dRow + sb + b * 16, sRow + b * 18 + 2, 16);
            }
        }
        if (ctx->dev.xfer(it->second.xdr.mem, uint32_t(offset + size_t(r0) * stride), ctx->staging, chunkBytes, true) != 0) return false;
    }
    return true;
}
bool ggml_backend_spurs_set_tensor_iq4nl_blocks(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, const void* src_iq4_nl, uint32_t rows, uint32_t cols) {
    if (!ggml_backend_spurs_set_tensor_q4_blocks(ctx, buffer_id, offset, src_iq4_nl, rows, cols)) return false;
    ctx->iq4nlOffsets.insert((uint64_t(buffer_id) << 32) | uint32_t(offset));
    return true;
}
bool ggml_backend_spurs_set_tensor_q4(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset,
                                      const float* src_f32, uint32_t rows, uint32_t cols) {
    if (!ctx || !src_f32 || (cols & 31u) != 0u) return false;
    auto it = ctx->buffers.find(buffer_id);
    if (it == ctx->buffers.end()) return false;

    uint32_t numBlocks   = cols >> 5;
    uint32_t scalesBytes = (numBlocks * 4u + 15u) & ~15u;
    uint32_t stride      = q4_row_stride(cols);
    if (offset + size_t(rows) * stride > it->second.requestedBytes) return false;

    uint32_t rowsPerChunk = std::max(1u, uint32_t(SPURS_STAGING_CHUNK_BYTES / stride));
    for (uint32_t r0 = 0; r0 < rows; r0 += rowsPerChunk) {
        uint32_t chunkRows  = std::min(rowsPerChunk, rows - r0);
        uint32_t chunkBytes = chunkRows * stride;
        std::memset(ctx->staging, 0, chunkBytes);
        for (uint32_t r = 0; r < chunkRows; ++r) {
            const float* wRow = src_f32 + size_t(r0 + r) * cols;
            uint8_t* dstRow   = ctx->staging + size_t(r) * stride;
            uint8_t* qDst     = dstRow + scalesBytes;
            for (uint32_t b = 0; b < numBlocks; ++b) {
                const float* blk = wRow + b * 32;
                float amax = 0.0f;
                for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(blk[k]));
                float scale = amax / 7.0f, inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                put_be32(dstRow + b * 4, f2be(scale));
                for (int k = 0; k < 16; ++k) {
                    int lo = std::clamp(int(std::lrintf(blk[2 * k]     * inv)), -8, 7) & 0x0F;
                    int hi = std::clamp(int(std::lrintf(blk[2 * k + 1] * inv)), -8, 7) & 0x0F;
                    qDst[b * 16 + k] = uint8_t(lo | (hi << 4));
                }
            }
        }
        if (ctx->dev.xfer(it->second.xdr.mem, uint32_t(offset + size_t(r0) * stride),
                          ctx->staging, chunkBytes, true) != 0) return false;
    }
    return true;
}

bool ggml_backend_spurs_set_tensor_kquant(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, uint32_t ggml_type, const void* src_kquant, uint32_t rows, uint32_t cols) {
    if (!ctx || !src_kquant || (cols & 255u) != 0u) return false;
    auto it = ctx->buffers.find(buffer_id);
    if (it == ctx->buffers.end()) return false;
    size_t srcRowBytes = (ggml_type == 12u) ? ((size_t(cols) >> 8) * 144u) : ((ggml_type == 13u) ? ((size_t(cols) >> 8) * 176u) : ((ggml_type == 14u) ? ((size_t(cols) >> 8) * 210u) : ((ggml_type == 23u) ? ((size_t(cols) >> 8) * 136u) : 0u)));
    if (srcRowBytes == 0u) return false;

    uint32_t dstStride = kquant_row_stride(cols, (ggml_type == 12u) ? 144u : ((ggml_type == 13u) ? 176u : ((ggml_type == 14u) ? 210u : 136u)));
    if (offset + size_t(rows) * dstStride > it->second.requestedBytes) return false;

    const auto* srcBase = static_cast<const uint8_t*>(src_kquant);
    uint32_t rowsPerChunk = std::max(1u, uint32_t(SPURS_STAGING_CHUNK_BYTES / dstStride));
    for (uint32_t r0 = 0; r0 < rows; r0 += rowsPerChunk) {
        uint32_t chunkRows = std::min(rowsPerChunk, rows - r0), chunkBytes = chunkRows * dstStride;
        std::memset(ctx->staging, 0, chunkBytes);
        for (uint32_t r = 0; r < chunkRows; ++r) {
            std::memcpy(ctx->staging + size_t(r) * dstStride, srcBase + size_t(r0 + r) * srcRowBytes, srcRowBytes);
        }
        if (ctx->dev.xfer(it->second.xdr.mem, uint32_t(offset + size_t(r0) * dstStride), ctx->staging, chunkBytes, true) != 0) return false;
    }
    uint64_t key = (uint64_t(buffer_id) << 32) | uint32_t(offset);
    if (ggml_type == 12u) ctx->q4kOffsets.insert(key); else if (ggml_type == 13u) ctx->q5kOffsets.insert(key); else if (ggml_type == 14u) ctx->q6kOffsets.insert(key); else ctx->iq4xsOffsets.insert(key);
    return true;
}

struct SpursQuantDesc { uint8_t qtype; uint16_t blockElems; uint16_t blockBytes; uint32_t stride; uint32_t geomWord; };
static inline SpursQuantDesc resolve_quant_desc(const ggml_backend_spurs_context* ctx, uint64_t key, uint32_t cols) {
    uint8_t qt = 0u; uint16_t be = 32u, bb = 18u; uint32_t st = q4_row_stride(cols);
    if (ctx->iq4nlOffsets.count(key) > 0)      { qt = 1u; }
    else if (ctx->q4kOffsets.count(key) > 0)   { qt = 2u; be = 256u; bb = 144u; st = kquant_row_stride(cols, 144u); }
    else if (ctx->q6kOffsets.count(key) > 0)   { qt = 3u; be = 256u; bb = 210u; st = kquant_row_stride(cols, 210u); }
    else if (ctx->iq4xsOffsets.count(key) > 0) { qt = 4u; be = 256u; bb = 136u; st = kquant_row_stride(cols, 136u); }
    else if (ctx->q5kOffsets.count(key) > 0)   { qt = 5u; be = 256u; bb = 176u; st = kquant_row_stride(cols, 176u); }
    uint32_t gw = uint32_t(qt) | (uint32_t(be) << 8) | (uint32_t(bb) << 20);
    return { qt, be, bb, st, gw };
}

bool ggml_backend_spurs_mul_mat_batch(ggml_backend_spurs_t ctx, const float* src_x, uint32_t cols, uint32_t n_tokens, const spurs_batch_op* ops, uint32_t n_ops) {
    if (!ctx || !src_x || !ops || n_ops < 2u || n_ops > 4u) return false;
    if (n_tokens == 0u || n_tokens > MAX_M || cols > MAX_DIM || (cols & 31u) != 0u) return false;

    // Single PCIe upload of shared input activations X into xdrJob
    for (uint32_t t = 0; t < n_tokens; ++t) {
        auto* dst = reinterpret_cast<uint32_t*>(ctx->dmaJob + t * ctx->xStrideBytes);
        const auto* src = reinterpret_cast<const uint32_t*>(src_x + size_t(t) * cols);
        for (uint32_t c = 0; c < cols; ++c) dst[c] = _byteswap_ulong(src[c]);
    }
    if (ctx->dev.xfer(ctx->xdrJob.mem, 0, ctx->dmaJob, n_tokens * ctx->xStrideBytes, true) != 0) return false;

    for (uint32_t k = 0; k < n_ops; ++k) {
        uint32_t rows = ops[k].rows;
        if (!ops[k].dst_y || rows == 0u || rows > MAX_OUT || (rows & 3u) != 0u) return false;
        auto it = ctx->buffers.find(ops[k].buffer_id);
        if (it == ctx->buffers.end()) return false;

        uint64_t tStartUs   = ctx->telem.now_us();
        uint64_t kOp = (uint64_t(ops[k].buffer_id) << 32) | uint32_t(ops[k].offset);
        SpursQuantDesc qd   = resolve_quant_desc(ctx, kOp, cols);
        uint32_t stride     = qd.stride;
        uint32_t rowsPerSpe = rows / NUM_SPE;
        uint32_t wEa        = it->second.xdr.ea + uint32_t(ops[k].offset);

        bool isSingleOnly = (qd.qtype != 0u);
        uint32_t step = isSingleOnly ? 1u : 4u;
        uint32_t op1 = isSingleOnly ? 20u : 1u;
        for (uint32_t t0 = 0; t0 < n_tokens; t0 += step) {
            uint32_t curM = std::min(step, n_tokens - t0);
            ++ctx->seq;
            for (int i = 0; i < NUM_SPE; ++i) {
                uint8_t* slot = ctx->dmaJob + ctx->jobInBytes + i * 128;
                put_be32(slot + 0,  ctx->seq);
                put_be32(slot + 4,  (curM == 1u) ? op1 : 6u);
                put_be32(slot + 8,  wEa);
                put_be32(slot + 12, ctx->xdrJob.ea + t0 * ctx->xStrideBytes);
                put_be32(slot + 16, ctx->xdrY.ea   + t0 * ctx->yStrideBytes);
                put_be32(slot + 20, cols);
                put_be32(slot + 24, uint32_t(i) * rowsPerSpe);
                put_be32(slot + 28, rowsPerSpe);
                put_be32(slot + 32, stride);
                put_be32(slot + 36, isSingleOnly ? qd.geomWord : curM);
                put_be32(slot + 40, ctx->yStrideBytes);
            }
            if (ctx->dev.xfer(ctx->xdrJob.mem, ctx->jobInBytes, ctx->dmaJob + ctx->jobInBytes, CTRL_BYTES, true) != 0) return false;
            for (int p = 0; p < 3000; ++p) _mm_pause();
            while (true) {
                if (ctx->dev.xfer(ctx->xdrStat.mem, 0, ctx->dmaStat, ctx->xdrStat.size, false) != 0) return false;
                bool done = true;
                for (int i = 0; i < NUM_SPE; ++i) if (be32(ctx->dmaStat + i * 128) != ctx->seq) { done = false; break; }
                if (done) break;
                for (int p = 0; p < 1500; ++p) _mm_pause();
            }
        }

        if (ctx->dev.xfer(ctx->xdrY.mem, 0, ctx->dmaY, n_tokens * ctx->yStrideBytes, false) != 0) return false;
        ctx->telem.record_dispatch(ctx->telem.now_us() - tStartUs, 2.0 * double(cols) * double(rows) * double(n_tokens));
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const auto* src = reinterpret_cast<const uint32_t*>(ctx->dmaY + t * ctx->yStrideBytes);
            auto* dst = reinterpret_cast<uint32_t*>(ops[k].dst_y + size_t(t) * rows);
            for (uint32_t r = 0; r < rows; ++r) dst[r] = _byteswap_ulong(src[r]);
        }
    }
    return true;
}

bool ggml_backend_spurs_swiglu_q4(ggml_backend_spurs_t ctx, uint32_t gate_buf_id, size_t gate_offset,
                                  uint32_t up_buf_id, size_t up_offset, const float* x, float* y,
                                  uint32_t cols, uint32_t rows) {
    if (!ctx || !x || !y || cols == 0u || cols > MAX_DIM || rows == 0u || rows > MAX_OUT) return false;
    if ((cols & 31u) != 0u || (rows & 3u) != 0u) return false;
    auto itG = ctx->buffers.find(gate_buf_id);
    auto itU = ctx->buffers.find(up_buf_id);
    if (itG == ctx->buffers.end() || itU == ctx->buffers.end()) return false;

    uint64_t tStartUs   = ctx->telem.now_us();
    uint64_t kSwi = (uint64_t(gate_buf_id) << 32) | uint32_t(gate_offset);
    bool isQ4K = ctx->q4kOffsets.count(kSwi) > 0, isQ5K = ctx->q5kOffsets.count(kSwi) > 0, isIQ4XS = ctx->iq4xsOffsets.count(kSwi) > 0;
    uint32_t stride     = isQ4K ? kquant_row_stride(cols, 144u) : (isIQ4XS ? kquant_row_stride(cols, 136u) : q4_row_stride(cols));
    uint32_t rowsPerSpe = rows / NUM_SPE;
    uint32_t wGateEa    = itG->second.xdr.ea + uint32_t(gate_offset);
    uint32_t wUpEa      = itU->second.xdr.ea + uint32_t(up_offset);

    auto* dstX = reinterpret_cast<uint32_t*>(ctx->dmaJob);
    const auto* srcX = reinterpret_cast<const uint32_t*>(x);
    for (uint32_t c = 0; c < cols; ++c) dstX[c] = _byteswap_ulong(srcX[c]);
    if (ctx->dev.xfer(ctx->xdrJob.mem, 0, ctx->dmaJob, ctx->xStrideBytes, true) != 0) return false;

    ++ctx->seq;
    for (int i = 0; i < NUM_SPE; ++i) {
        uint8_t* slot = ctx->dmaJob + ctx->jobInBytes + i * 128;
        put_be32(slot + 0,  ctx->seq);
        bool isIq = ctx->iq4nlOffsets.count(kSwi) > 0;
        put_be32(slot + 4,  isQ4K ? 13u : (isQ5K ? 18u : (isIQ4XS ? 16u : (isIq ? 10u : 8u))));
        put_be32(slot + 8,  wGateEa);
        put_be32(slot + 12, wUpEa);
        put_be32(slot + 16, ctx->xdrJob.ea);
        put_be32(slot + 20, ctx->xdrY.ea);
        put_be32(slot + 24, cols);
        put_be32(slot + 28, uint32_t(i) * rowsPerSpe);
        put_be32(slot + 32, rowsPerSpe);
        put_be32(slot + 36, stride);
        put_be32(slot + 40, qd.geomWord);
    }
    if (ctx->dev.xfer(ctx->xdrJob.mem, ctx->jobInBytes, ctx->dmaJob + ctx->jobInBytes, CTRL_BYTES, true) != 0) return false;
    for (int p = 0; p < 3000; ++p) _mm_pause();
    while (true) {
        if (ctx->dev.xfer(ctx->xdrStat.mem, 0, ctx->dmaStat, ctx->xdrStat.size, false) != 0) return false;
        bool done = true;
        for (int i = 0; i < NUM_SPE; ++i) if (be32(ctx->dmaStat + i * 128) != ctx->seq) { done = false; break; }
        if (done) break;
        for (int p = 0; p < 1500; ++p) _mm_pause();
    }

    if (ctx->dev.xfer(ctx->xdrY.mem, 0, ctx->dmaY, ctx->yStrideBytes, false) != 0) return false;
    ctx->telem.record_dispatch(ctx->telem.now_us() - tStartUs, 4.0 * double(cols) * double(rows));
    const auto* srcY = reinterpret_cast<const uint32_t*>(ctx->dmaY);
    auto* dstY = reinterpret_cast<uint32_t*>(y);
    for (uint32_t r = 0; r < rows; ++r) dstY[r] = _byteswap_ulong(srcY[r]);
    return true;
}
bool ggml_backend_spurs_mul_mat(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset,
                                const float* x, float* y, uint32_t cols, uint32_t rows, uint32_t n_tokens) {
    if (!ctx || !x || !y || n_tokens == 0 || n_tokens > MAX_M || cols > MAX_DIM || rows == 0u || rows > 262144u) return false;
    if ((cols & 31u) != 0u || (rows & 3u) != 0u) return false;
    auto it = ctx->buffers.find(buffer_id);
    if (it == ctx->buffers.end()) return false;

    uint64_t tStartUs = ctx->telem.now_us();
    uint64_t kMat = (uint64_t(buffer_id) << 32) | uint32_t(offset);
    SpursQuantDesc qd = resolve_quant_desc(ctx, kMat, cols);
    uint32_t stride = qd.stride;
    uint32_t baseEa = it->second.xdr.ea + uint32_t(offset);

    for (uint32_t t = 0; t < n_tokens; ++t) {
        auto* dst = reinterpret_cast<uint32_t*>(ctx->dmaJob + t * ctx->xStrideBytes);
        const auto* src = reinterpret_cast<const uint32_t*>(x + size_t(t) * cols);
        for (uint32_t c = 0; c < cols; ++c) dst[c] = _byteswap_ulong(src[c]);
    }
    if (ctx->dev.xfer(ctx->xdrJob.mem, 0, ctx->dmaJob, n_tokens * ctx->xStrideBytes, true) != 0) return false;

    for (uint32_t r0 = 0; r0 < rows; r0 += MAX_OUT) {
        uint32_t tileRows   = std::min(MAX_OUT, rows - r0);
        uint32_t rowsPerSpe = tileRows / NUM_SPE;
        uint32_t wEa        = baseEa + r0 * stride;

        bool isSingleOnly = (qd.qtype != 0u);
        uint32_t step = isSingleOnly ? 1u : 4u;
        uint32_t op1 = isSingleOnly ? 20u : 1u;
        for (uint32_t t0 = 0; t0 < n_tokens; t0 += step) {
            uint32_t curM = std::min(step, n_tokens - t0);
            ++ctx->seq;
            for (int i = 0; i < NUM_SPE; ++i) {
                uint8_t* slot = ctx->dmaJob + ctx->jobInBytes + i * 128;
                put_be32(slot + 0,  ctx->seq);
                put_be32(slot + 4,  (curM == 1u) ? op1 : 6u);
                put_be32(slot + 8,  wEa);
                put_be32(slot + 12, ctx->xdrJob.ea + t0 * ctx->xStrideBytes);
                put_be32(slot + 16, ctx->xdrY.ea   + t0 * ctx->yStrideBytes);
                put_be32(slot + 20, cols);
                put_be32(slot + 24, uint32_t(i) * rowsPerSpe);
                put_be32(slot + 28, rowsPerSpe);
                put_be32(slot + 32, stride);
                put_be32(slot + 36, isSingleOnly ? qd.geomWord : curM);
                put_be32(slot + 40, ctx->yStrideBytes);
            }
            if (ctx->dev.xfer(ctx->xdrJob.mem, ctx->jobInBytes, ctx->dmaJob + ctx->jobInBytes, CTRL_BYTES, true) != 0) return false;
            for (int p = 0; p < 3000; ++p) _mm_pause();
            while (true) {
                if (ctx->dev.xfer(ctx->xdrStat.mem, 0, ctx->dmaStat, ctx->xdrStat.size, false) != 0) return false;
                bool done = true;
                for (int i = 0; i < NUM_SPE; ++i) if (be32(ctx->dmaStat + i * 128) != ctx->seq) { done = false; break; }
                if (done) break;
                for (int p = 0; p < 1500; ++p) _mm_pause();
            }
        }

        if (ctx->dev.xfer(ctx->xdrY.mem, 0, ctx->dmaY, n_tokens * ctx->yStrideBytes, false) != 0) return false;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const auto* src = reinterpret_cast<const uint32_t*>(ctx->dmaY + t * ctx->yStrideBytes);
            auto* dst = reinterpret_cast<uint32_t*>(y + size_t(t) * rows + r0);
            for (uint32_t r = 0; r < tileRows; ++r) dst[r] = _byteswap_ulong(src[r]);
        }
    }

    ctx->telem.record_dispatch(ctx->telem.now_us() - tStartUs, 2.0 * double(cols) * double(rows) * double(n_tokens));
    return true;
}

} // extern "C"
