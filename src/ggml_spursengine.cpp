#include "../include/ggml_spursengine.h"
#include "../include/pxvc_transport.hpp"
#include "../include/pxvc_kquants.hpp"
#include "../include/pxvc_telemetry.hpp"
#include "../include/pxvc_quant_layout.hpp"
#include "../include/pxvc_xdr_addr.hpp"
#include "../spu/f5_plan.h"
#include <functional>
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

inline uint32_t kquant_row_stride(uint32_t n, uint32_t blkBytes) { return (((n >> 8) * blkBytes) + 15u) & ~15u; }
inline uint32_t q4_row_stride(uint32_t n) {
    uint32_t sb = ((n >> 5) * 4u + 15u) & ~15u;
    return (sb + (n >> 1) + 127u) & ~127u;
}
} // namespace

using pxvc::TensorKey;
using pxvc::TensorKeyHash;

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
    bool     fused5_latched_off = false;
    bool     wedged             = false;
    std::function<int(uint32_t, uint32_t, void*, uint32_t, bool)> xferFn;
    std::unordered_map<uint32_t, ManagedBuffer> buffers;
    std::unordered_map<TensorKey, const pxvc::SpursQuantFormat*, TensorKeyHash> tensorFormats;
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

    if (elf.empty() || elf.size() > size_t(UINT32_MAX) || ctx->dev.alloc_xdr(uint32_t(elf.size()), SP3_SPE_MAPPED(SP3_R) | SP3_HOST(SP3_R | SP3_W | SP3_X),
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
    if (!ctx || size_bytes == 0 || size_bytes > size_t(UINT32_MAX) - 127u) return 0;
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

static inline bool resolve_xdr_ea(const ManagedBuffer& mb, size_t offset, size_t spanBytes, uint32_t& outEa) {
    return pxvc::resolve_xdr_ea(mb.requestedBytes, mb.xdr.ea, offset, spanBytes, outEa);
}
static inline int spurs_do_xfer(ggml_backend_spurs_context* ctx, uint32_t mem, uint32_t off, void* host, uint32_t bytes, bool toDev) {
    return ctx->xferFn ? ctx->xferFn(mem, off, host, bytes, toDev) : ctx->dev.xfer(mem, off, host, bytes, toDev);
}

static bool upload_spurs_quant_blocks(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, uint32_t ggml_type, const void* src_blocks, uint32_t rows, uint32_t cols) {
    if (!ctx || ctx->wedged) return false;
    ctx->tensorFormats.erase(TensorKey{buffer_id, offset});
    if (!src_blocks) return false;
    const auto* fmt = pxvc::find_spurs_quant(ggml_type, cols);
    if (!fmt) return false;
    auto it = ctx->buffers.find(buffer_id);
    if (it == ctx->buffers.end()) return false;
    uint32_t stride = fmt->row_stride(cols);
    if (stride > SPURS_STAGING_CHUNK_BYTES) return false;
    size_t srcRowBytes = fmt->raw_row_bytes(cols);
    uint32_t baseEa = 0u; if (!resolve_xdr_ea(it->second, offset, size_t(rows) * stride, baseEa)) return false;
    const auto* srcBase = static_cast<const uint8_t*>(src_blocks);
    uint32_t rowsPerChunk = std::max(1u, uint32_t(SPURS_STAGING_CHUNK_BYTES / stride));
    for (uint32_t r0 = 0; r0 < rows; r0 += rowsPerChunk) {
        uint32_t chunkRows = std::min(rowsPerChunk, rows - r0), chunkBytes = chunkRows * stride;
        for (uint32_t r = 0; r < chunkRows; ++r) {
            pxvc::repack_quant_row(*fmt, srcBase + size_t(r0 + r) * srcRowBytes, ctx->staging + size_t(r) * stride, cols, fp16_to_fp32_spurs);
        }
        if (spurs_do_xfer(ctx, it->second.xdr.mem, uint32_t(offset + size_t(r0) * stride), ctx->staging, chunkBytes, true) != 0) return false;
    }
    ctx->tensorFormats[TensorKey{buffer_id, offset}] = fmt;
    return true;
}
bool ggml_backend_spurs_set_tensor_q4_blocks(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, const void* src_q4_0, uint32_t rows, uint32_t cols) {
    return upload_spurs_quant_blocks(ctx, buffer_id, offset, 2u, src_q4_0, rows, cols);
}
bool ggml_backend_spurs_set_tensor_iq4nl_blocks(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, const void* src_iq4_nl, uint32_t rows, uint32_t cols) {
    return upload_spurs_quant_blocks(ctx, buffer_id, offset, 20u, src_iq4_nl, rows, cols);
}
bool ggml_backend_spurs_set_tensor_q4(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset,
                                      const float* src_f32, uint32_t rows, uint32_t cols) {
    if (!ctx || ctx->wedged) return false;
    ctx->tensorFormats.erase(TensorKey{buffer_id, offset});
    if (!src_f32 || (cols & 31u) != 0u) return false;
    auto it = ctx->buffers.find(buffer_id);
    if (it == ctx->buffers.end()) return false;

    uint32_t numBlocks   = cols >> 5;
    uint32_t scalesBytes = (numBlocks * 4u + 15u) & ~15u;
    uint32_t stride      = q4_row_stride(cols);
    uint32_t baseEa = 0u; if (!resolve_xdr_ea(it->second, offset, size_t(rows) * stride, baseEa)) return false;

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
                pxvc::pack_q4_0_from_f32(blk, dstRow + b * 4, qDst + b * 16);
            }
        }
        if (spurs_do_xfer(ctx, it->second.xdr.mem, uint32_t(offset + size_t(r0) * stride), ctx->staging, chunkBytes, true) != 0) return false;
    }
    return true;
}

bool ggml_backend_spurs_set_tensor_kquant(ggml_backend_spurs_t ctx, uint32_t buffer_id, size_t offset, uint32_t ggml_type, const void* src_kquant, uint32_t rows, uint32_t cols) {
    return upload_spurs_quant_blocks(ctx, buffer_id, offset, ggml_type, src_kquant, rows, cols);
}

struct SpursQuantDesc { uint8_t qtype; uint16_t blockElems; uint16_t blockBytes; uint32_t stride; uint32_t geomWord; uint32_t matmulCmd; uint32_t swigluCmd; };
static inline SpursQuantDesc resolve_quant_desc(const ggml_backend_spurs_context* ctx, TensorKey key, uint32_t cols) {
    auto it = ctx->tensorFormats.find(key);
    const auto* fmt = (it != ctx->tensorFormats.end() && it->second != nullptr) ? it->second : &pxvc::kSpursQuantFormats[0];
    return { fmt->qtype, fmt->blockElems, fmt->blockBytes, fmt->row_stride(cols), fmt->geom_word(), fmt->matmulCmd, fmt->swigluCmd };
}

bool ggml_backend_spurs_mul_mat_batch(ggml_backend_spurs_t ctx, const float* src_x, uint32_t cols, uint32_t n_tokens, const spurs_batch_op* ops, uint32_t n_ops) {
    if (!ctx || ctx->wedged || !src_x || !ops || n_ops < 2u || n_ops > 4u) return false;
    const uint32_t tokStride = std::max(ctx->xStrideBytes, (cols * 4u + 127u) & ~127u); const bool wideCols = (cols > MAX_DIM); if (n_tokens == 0u || n_tokens > MAX_M || cols > MAX_DIM || (cols & 31u) != 0u) return false;

    if (n_tokens == 1u && n_ops >= 2u && n_ops <= 4u && cols * sizeof(float) <= 16384u &&
        ctx->jobInBytes >= 16384u + 128u && ctx->xdrJob.size >= ctx->jobInBytes + CTRL_BYTES &&
        size_t(n_ops) * ctx->yStrideBytes <= ctx->xdrY.size) {
        bool all16 = true;
        for (uint32_t k = 0; k < n_ops; ++k) { if ((ops[k].rows & 15u) != 0u) { all16 = false; break; } }
        if (all16) {
            uint64_t tStartUs = ctx->telem.now_us();
            auto* dstX = reinterpret_cast<uint32_t*>(ctx->dmaJob);
            const auto* srcX = reinterpret_cast<const uint32_t*>(src_x);
            for (uint32_t c = 0; c < cols; ++c) dstX[c] = _byteswap_ulong(srcX[c]);
            std::memset(ctx->dmaJob + 16384u, 0, 128u);
            double totalFlops = 0.0;
            for (uint32_t k = 0; k < n_ops; ++k) {
                uint32_t rows = ops[k].rows;
                if (!ops[k].dst_y || rows == 0u || rows > MAX_OUT || size_t(rows) * sizeof(float) > ctx->yStrideBytes) return false;
                auto it = ctx->buffers.find(ops[k].buffer_id);
                if (it == ctx->buffers.end() || ops[k].offset > it->second.requestedBytes) return false;
                TensorKey kOp{ops[k].buffer_id, ops[k].offset};
                SpursQuantDesc qd = resolve_quant_desc(ctx, kOp, cols);
                uint32_t wEa = 0u;
                if (!resolve_xdr_ea(it->second, ops[k].offset, size_t(rows) * qd.stride, wEa)) return false;
                uint8_t* desc = ctx->dmaJob + 16384u + k * 32u;
                put_be32(desc + 0,  wEa);
                put_be32(desc + 4,  rows);
                put_be32(desc + 8,  qd.stride);
                put_be32(desc + 12, qd.qtype);
                put_be32(desc + 16, k * ctx->yStrideBytes);
                totalFlops += 2.0 * double(cols) * double(rows);
            }
            if (ctx->dev.xfer(ctx->xdrJob.mem, 0, ctx->dmaJob, 16384u + 128u, true) != 0) return false;
            ++ctx->seq;
            for (int i = 0; i < NUM_SPE; ++i) {
                uint8_t* slot = ctx->dmaJob + ctx->jobInBytes + i * 128;
                std::memset(slot, 0, 128);
                put_be32(slot + 0,  ctx->seq);
                put_be32(slot + 4,  11u);
                put_be32(slot + 8,  ctx->xdrJob.ea + 16384u);
                put_be32(slot + 12, ctx->xdrJob.ea);
                put_be32(slot + 16, ctx->xdrY.ea);
                put_be32(slot + 20, cols);
                put_be32(slot + 24, n_ops);
                put_be32(slot + 28, uint32_t(i));
            }
            if (ctx->dev.xfer(ctx->xdrJob.mem, ctx->jobInBytes, ctx->dmaJob + ctx->jobInBytes, CTRL_BYTES, true) != 0) return false;
            for (int p = 0; p < 3000; ++p) _mm_pause();
            uint64_t tPoll0 = GetTickCount64();
            while (true) {
                if (GetTickCount64() - tPoll0 > 3000ull) { ctx->wedged = true; std::fprintf(stderr, "[ggml-spurs] SPU status poll timeout (>3000 ms); latching device wedged\n"); return false; }
                if (ctx->dev.xfer(ctx->xdrStat.mem, 0, ctx->dmaStat, ctx->xdrStat.size, false) != 0) return false;
                bool done = true;
                for (int i = 0; i < NUM_SPE; ++i) if (be32(ctx->dmaStat + i * 128) != ctx->seq) { done = false; break; }
                if (done) break;
                for (int p = 0; p < 1500; ++p) _mm_pause();
            }
            for (int i = 0; i < NUM_SPE; ++i) {
                if (be32(ctx->dmaStat + i * 128 + 8) != 0u) return false;
            }
            if (ctx->dev.xfer(ctx->xdrY.mem, 0, ctx->dmaY, n_ops * ctx->yStrideBytes, false) != 0) return false;
            for (uint32_t k = 0; k < n_ops; ++k) {
                const auto* src = reinterpret_cast<const uint32_t*>(ctx->dmaY + k * ctx->yStrideBytes);
                auto* dst = reinterpret_cast<uint32_t*>(ops[k].dst_y);
                uint32_t rows = ops[k].rows;
                for (uint32_t r = 0; r < rows; ++r) dst[r] = _byteswap_ulong(src[r]);
            }
            ctx->telem.record_dispatch(ctx->telem.now_us() - tStartUs, totalFlops, 1u);
            return true;
        }
    }
    // Single PCIe upload of shared input activations X into xdrJob (packed densely per 4-token tile for cmd 6)
    for (uint32_t t0 = 0; t0 < n_tokens; t0 += 4u) {
        uint32_t curM = std::min(4u, n_tokens - t0);
        for (uint32_t m = 0; m < curM; ++m) {
            auto* dst = reinterpret_cast<uint32_t*>(ctx->dmaJob + (wideCols ? ((t0 + m) * tokStride) : (t0 * ctx->xStrideBytes + m * cols * 4u)));
            const auto* src = reinterpret_cast<const uint32_t*>(src_x + size_t(t0 + m) * cols);
            for (uint32_t c = 0; c < cols; ++c) dst[c] = _byteswap_ulong(src[c]);
        }
    }
    if (ctx->dev.xfer(ctx->xdrJob.mem, 0, ctx->dmaJob, n_tokens * tokStride, true) != 0) return false;

    for (uint32_t k = 0; k < n_ops; ++k) {
        uint32_t rows = ops[k].rows;
        if (!ops[k].dst_y || rows == 0u || rows > MAX_OUT || (rows & 3u) != 0u) return false;
        auto it = ctx->buffers.find(ops[k].buffer_id);
        if (it == ctx->buffers.end()) return false;

        uint64_t tStartUs   = ctx->telem.now_us();
        if (ops[k].offset > it->second.requestedBytes) return false;
        TensorKey kOp{ops[k].buffer_id, ops[k].offset};
        SpursQuantDesc qd   = resolve_quant_desc(ctx, kOp, cols);
        uint32_t stride     = qd.stride;
        uint32_t rowsPerSpe = rows / NUM_SPE;
        uint32_t wEa        = 0u; if (!resolve_xdr_ea(it->second, ops[k].offset, size_t(rows) * stride, wEa)) return false;

        bool isSingleOnly = (qd.qtype != 0u) || wideCols;
        uint32_t step = isSingleOnly ? 1u : 4u;
        uint32_t op1 = qd.matmulCmd;
        for (uint32_t t0 = 0; t0 < n_tokens; t0 += step) {
            uint32_t curM = std::min(step, n_tokens - t0);
            ++ctx->seq;
            for (int i = 0; i < NUM_SPE; ++i) {
                uint8_t* slot = ctx->dmaJob + ctx->jobInBytes + i * 128;
                put_be32(slot + 0,  ctx->seq);
                put_be32(slot + 4,  (curM == 1u) ? op1 : 6u);
                put_be32(slot + 8,  wEa);
                put_be32(slot + 12, ctx->xdrJob.ea + (wideCols ? (t0 * tokStride) : ((t0 & ~3u) * ctx->xStrideBytes + (t0 & 3u) * cols * 4u)));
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
            uint64_t tPoll0 = GetTickCount64();
            while (true) {
                if (GetTickCount64() - tPoll0 > 3000ull) { ctx->wedged = true; std::fprintf(stderr, "[ggml-spurs] SPU status poll timeout (>3000 ms); latching device wedged\n"); return false; }
                if (ctx->dev.xfer(ctx->xdrStat.mem, 0, ctx->dmaStat, ctx->xdrStat.size, false) != 0) return false;
                bool done = true;
                for (int i = 0; i < NUM_SPE; ++i) if (be32(ctx->dmaStat + i * 128) != ctx->seq) { done = false; break; }
                if (done) break;
                for (int p = 0; p < 1500; ++p) _mm_pause();
            }
        }

        if (ctx->dev.xfer(ctx->xdrY.mem, 0, ctx->dmaY, n_tokens * ctx->yStrideBytes, false) != 0) return false;
        ctx->telem.record_dispatch(ctx->telem.now_us() - tStartUs, 2.0 * double(cols) * double(rows) * double(n_tokens));
        for (uint32_t t0 = 0; t0 < n_tokens; t0 += step) {
            uint32_t curM = std::min(step, n_tokens - t0);
            for (uint32_t m = 0; m < curM; ++m) {
                const auto* src = reinterpret_cast<const uint32_t*>(ctx->dmaY + t0 * ctx->yStrideBytes + m * rows * 4u);
                auto* dst = reinterpret_cast<uint32_t*>(ops[k].dst_y + size_t(t0 + m) * rows);
                for (uint32_t r = 0; r < rows; ++r) dst[r] = _byteswap_ulong(src[r]);
            }
        }
    }
    return true;
}

bool ggml_backend_spurs_swiglu_q4(ggml_backend_spurs_t ctx, uint32_t gate_buf_id, size_t gate_offset,
                                  uint32_t up_buf_id, size_t up_offset, const float* x, float* y,
                                  uint32_t cols, uint32_t rows) {
    if (!ctx || ctx->wedged || !x || !y || cols == 0u || cols > MAX_DIM || rows == 0u || rows > MAX_OUT) return false;
    if ((cols & 31u) != 0u || (rows & 3u) != 0u) return false;
    auto itG = ctx->buffers.find(gate_buf_id);
    auto itU = ctx->buffers.find(up_buf_id);
    if (itG == ctx->buffers.end() || itU == ctx->buffers.end()) return false;

    uint64_t tStartUs   = ctx->telem.now_us();
    if (gate_offset > itG->second.requestedBytes || up_offset > itU->second.requestedBytes) return false;
    TensorKey kSwi{gate_buf_id, gate_offset};
    SpursQuantDesc qd   = resolve_quant_desc(ctx, kSwi, cols);
    uint32_t stride     = qd.stride;
    uint32_t rowsPerSpe = rows / NUM_SPE;
    uint32_t wGateEa = 0u, wUpEa = 0u;
    if (!resolve_xdr_ea(itG->second, gate_offset, size_t(rows) * stride, wGateEa) || !resolve_xdr_ea(itU->second, up_offset, size_t(rows) * stride, wUpEa)) return false;

    auto* dstX = reinterpret_cast<uint32_t*>(ctx->dmaJob);
    const auto* srcX = reinterpret_cast<const uint32_t*>(x);
    for (uint32_t c = 0; c < cols; ++c) dstX[c] = _byteswap_ulong(srcX[c]);
    if (ctx->dev.xfer(ctx->xdrJob.mem, 0, ctx->dmaJob, ctx->xStrideBytes, true) != 0) return false;

    ++ctx->seq;
    for (int i = 0; i < NUM_SPE; ++i) {
        uint8_t* slot = ctx->dmaJob + ctx->jobInBytes + i * 128;
        put_be32(slot + 0,  ctx->seq);
        put_be32(slot + 4,  qd.swigluCmd);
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
    uint64_t tPoll0 = GetTickCount64();
    while (true) {
        if (GetTickCount64() - tPoll0 > 3000ull) { ctx->wedged = true; std::fprintf(stderr, "[ggml-spurs] SPU status poll timeout (>3000 ms); latching device wedged\n"); return false; }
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
    const char* no4864 = std::getenv("PXVC_SPURS_NO_FFN_4864");
    const uint32_t maxCols = (no4864 && no4864[0] == '1') ? MAX_DIM : 4864u;
    const uint32_t tokStride = std::max(ctx ? ctx->xStrideBytes : 8192u, (cols * 4u + 127u) & ~127u);
    const bool wideCols = (cols > MAX_DIM);
    if (!ctx || ctx->wedged || !x || !y || n_tokens == 0 || n_tokens > MAX_M || cols == 0u || cols > maxCols || rows == 0u || rows > 262144u) return false;
    if ((cols & 31u) != 0u || (rows & 3u) != 0u) return false;
    auto it = ctx->buffers.find(buffer_id);
    if (it == ctx->buffers.end()) return false;

    uint64_t tStartUs = ctx->telem.now_us();
    if (offset > it->second.requestedBytes) return false;
    TensorKey kMat{buffer_id, offset};
    SpursQuantDesc qd = resolve_quant_desc(ctx, kMat, cols);
    uint32_t stride = qd.stride;
    uint32_t baseEa = 0u; if (!resolve_xdr_ea(it->second, offset, size_t(rows) * stride, baseEa)) return false;

    const uint32_t maxToks = wideCols ? std::max(1u, ctx->jobInBytes / tokStride) : n_tokens;
    for (uint32_t tBase = 0; tBase < n_tokens; tBase += maxToks) {
        uint32_t chunkToks = std::min(maxToks, n_tokens - tBase);
        if (wideCols) {
            for (uint32_t t = 0; t < chunkToks; ++t) {
                auto* dst = reinterpret_cast<uint32_t*>(ctx->dmaJob + t * tokStride);
                const auto* src = reinterpret_cast<const uint32_t*>(x + size_t(tBase + t) * cols);
                for (uint32_t c = 0; c < cols; ++c) dst[c] = _byteswap_ulong(src[c]);
            }
        } else {
            for (uint32_t t0 = 0; t0 < chunkToks; t0 += 4u) {
                uint32_t curM = std::min(4u, chunkToks - t0);
                for (uint32_t m = 0; m < curM; ++m) {
                    auto* dst = reinterpret_cast<uint32_t*>(ctx->dmaJob + t0 * ctx->xStrideBytes + m * cols * 4u);
                    const auto* src = reinterpret_cast<const uint32_t*>(x + size_t(t0 + m) * cols);
                    for (uint32_t c = 0; c < cols; ++c) dst[c] = _byteswap_ulong(src[c]);
                }
            }
        }
        if (ctx->dev.xfer(ctx->xdrJob.mem, 0, ctx->dmaJob, chunkToks * tokStride, true) != 0) return false;
        for (uint32_t r0 = 0; r0 < rows; r0 += MAX_OUT) {
            uint32_t tileRows = std::min(MAX_OUT, rows - r0), rowsPerSpe = tileRows / NUM_SPE, wEa = baseEa + r0 * stride;
            bool isSingleOnly = (qd.qtype != 0u) || wideCols;
            uint32_t step = isSingleOnly ? 1u : 4u, op1 = qd.matmulCmd;
            for (uint32_t t0 = 0; t0 < chunkToks; t0 += step) {
                uint32_t curM = std::min(step, chunkToks - t0);
                ++ctx->seq;
                for (int i = 0; i < NUM_SPE; ++i) {
                    uint8_t* slot = ctx->dmaJob + ctx->jobInBytes + i * 128;
                    put_be32(slot + 0, ctx->seq); put_be32(slot + 4, (curM == 1u) ? op1 : 6u); put_be32(slot + 8, wEa);
                    put_be32(slot + 12, ctx->xdrJob.ea + (wideCols ? (t0 * tokStride) : ((t0 & ~3u) * ctx->xStrideBytes + (t0 & 3u) * cols * 4u)));
                    put_be32(slot + 16, ctx->xdrY.ea + t0 * ctx->yStrideBytes);
                    put_be32(slot + 20, cols); put_be32(slot + 24, uint32_t(i) * rowsPerSpe);
                    put_be32(slot + 28, rowsPerSpe); put_be32(slot + 32, stride);
                    put_be32(slot + 36, isSingleOnly ? qd.geomWord : curM); put_be32(slot + 40, ctx->yStrideBytes);
                }
                if (ctx->dev.xfer(ctx->xdrJob.mem, ctx->jobInBytes, ctx->dmaJob + ctx->jobInBytes, CTRL_BYTES, true) != 0) return false;
                for (int p = 0; p < 3000; ++p) _mm_pause();
                uint64_t tPoll0 = GetTickCount64();
                while (true) {
                    if (GetTickCount64() - tPoll0 > 3000ull) { ctx->wedged = true; std::fprintf(stderr, "[ggml-spurs] SPU status poll timeout (>3000 ms); latching device wedged\n"); return false; }
                    if (ctx->dev.xfer(ctx->xdrStat.mem, 0, ctx->dmaStat, ctx->xdrStat.size, false) != 0) return false;
                    bool done = true;
                    for (int i = 0; i < NUM_SPE; ++i) if (be32(ctx->dmaStat + i * 128) != ctx->seq) { done = false; break; }
                    if (done) break;
                    for (int p = 0; p < 1500; ++p) _mm_pause();
                }
            }
            if (ctx->dev.xfer(ctx->xdrY.mem, 0, ctx->dmaY, chunkToks * ctx->yStrideBytes, false) != 0) return false;
            for (uint32_t t0 = 0; t0 < chunkToks; ++t0) {
                const uint32_t yOff = isSingleOnly ? (t0 * ctx->yStrideBytes) : ((t0 & ~3u) * ctx->yStrideBytes + (t0 & 3u) * tileRows * 4u);
                const auto* src = reinterpret_cast<const uint32_t*>(ctx->dmaY + yOff);
                auto* dst = reinterpret_cast<uint32_t*>(y + size_t(tBase + t0) * rows + r0);
                for (uint32_t r = 0; r < tileRows; ++r) dst[r] = _byteswap_ulong(src[r]);
            }
        }
    }
    ctx->telem.record_dispatch(ctx->telem.now_us() - tStartUs, 2.0 * double(n_tokens) * double(cols) * double(rows), n_tokens);
    return true;
}


} // extern "C"

bool ggml_backend_spurs_fused5_enabled(ggml_backend_spurs_t ctx) {
    if (ctx && ctx->fused5_latched_off) return false;
    const char* v = std::getenv("PXVC_SPURS_NO_FUSED5");
    return !(v && v[0] == '1');
}
bool ggml_backend_spurs_layer_fused(ggml_backend_spurs_t ctx, uint32_t wo_buf_id, size_t wo_offset,
                                    uint32_t gate_buf_id, size_t gate_offset, uint32_t up_buf_id, size_t up_offset,
                                    uint32_t down_buf_id, size_t down_offset, const float* norm_w,
                                    const float* x_attn, const float* x_res, float* y_out, uint32_t cols, uint32_t inter) {
    if (!ctx || ctx->wedged || !norm_w || !x_attn || !x_res || !y_out || !ggml_backend_spurs_fused5_enabled(ctx)) return false;
    auto itWo = ctx->buffers.find(wo_buf_id);
    auto itG  = ctx->buffers.find(gate_buf_id);
    auto itU  = ctx->buffers.find(up_buf_id);
    auto itD  = ctx->buffers.find(down_buf_id);
    if (itWo == ctx->buffers.end() || itG == ctx->buffers.end() || itU == ctx->buffers.end() || itD == ctx->buffers.end()) return false;
    if (cols < 32u || cols > 2048u || (cols & 31u) != 0u || inter < 32u || inter > 2048u || (inter & 31u) != 0u) return false;
    if (cols * sizeof(float) > 8192u || inter * sizeof(float) > 8192u || ctx->xdrJob.size < 57344u + CTRL_BYTES || ctx->yStrideBytes < cols * 4u) return false;
    SpursQuantDesc qdWo = resolve_quant_desc(ctx, TensorKey{wo_buf_id, wo_offset},     cols);
    SpursQuantDesc qdG  = resolve_quant_desc(ctx, TensorKey{gate_buf_id, gate_offset}, cols);
    SpursQuantDesc qdU  = resolve_quant_desc(ctx, TensorKey{up_buf_id, up_offset},     cols);
    SpursQuantDesc qdD  = resolve_quant_desc(ctx, TensorKey{down_buf_id, down_offset}, inter);
    if (qdG.qtype != qdU.qtype || qdG.stride != qdU.stride) return false;
    uint32_t wWoEa = 0u, wGateEa = 0u, wUpEa = 0u, wDownEa = 0u;
    if (!resolve_xdr_ea(itWo->second, wo_offset,   size_t(cols)  * qdWo.stride, wWoEa) ||
        !resolve_xdr_ea(itG->second,  gate_offset, size_t(inter) * qdG.stride,  wGateEa) ||
        !resolve_xdr_ea(itU->second,  up_offset,   size_t(inter) * qdU.stride,  wUpEa) ||
        !resolve_xdr_ea(itD->second,  down_offset, size_t(cols)  * qdD.stride,  wDownEa)) return false;
    const uint32_t pmode = F5_LAYER | (uint32_t(qdWo.qtype & 15u) << 8) | (uint32_t(qdG.qtype & 15u) << 12) | (uint32_t(qdD.qtype & 15u) << 16);
    if (!f5_mode_ok(pmode & 0xFFu)) return false;

    uint64_t tStartUs = ctx->telem.now_us();
    auto* dstAttn = reinterpret_cast<uint32_t*>(ctx->dmaJob);
    auto* dstRes  = reinterpret_cast<uint32_t*>(ctx->dmaJob + 8192u);
    auto* dstNorm = reinterpret_cast<uint32_t*>(ctx->dmaJob + 49152u);
    const auto* srcAttn = reinterpret_cast<const uint32_t*>(x_attn);
    const auto* srcRes  = reinterpret_cast<const uint32_t*>(x_res);
    const auto* srcNorm = reinterpret_cast<const uint32_t*>(norm_w);
    for (uint32_t c = 0; c < cols; ++c) {
        dstAttn[c] = _byteswap_ulong(srcAttn[c]);
        dstRes[c]  = _byteswap_ulong(srcRes[c]);
        dstNorm[c] = _byteswap_ulong(srcNorm[c]);
    }
    std::memset(ctx->dmaJob + 16384u, 0, 32768u);
    if (ctx->dev.xfer(ctx->xdrJob.mem, 0, ctx->dmaJob, 57344u, true) != 0) return false;

    ++ctx->seq;
    const uint32_t resEa     = ctx->xdrJob.ea + 8192u;
    const uint32_t scratchEa = ctx->xdrJob.ea + 16384u;
    const uint32_t normEa    = ctx->xdrJob.ea + 49152u;
    for (int i = 0; i < NUM_SPE; ++i) {
        uint8_t* slot = ctx->dmaJob + ctx->jobInBytes + i * 128;
        std::memset(slot, 0, 128);
        put_be32(slot + 0,  ctx->seq);
        put_be32(slot + 4,  5u);
        put_be32(slot + 8,  wWoEa);
        put_be32(slot + 12, ctx->xdrJob.ea);
        put_be32(slot + 16, resEa);
        put_be32(slot + 20, ctx->xdrY.ea);
        put_be32(slot + 24, cols);
        put_be32(slot + 28, inter);
        put_be32(slot + 32, wGateEa);
        put_be32(slot + 36, wDownEa);
        put_be32(slot + 40, normEa);
        put_be32(slot + 44, qdWo.stride);
        put_be32(slot + 48, qdD.stride);
        put_be32(slot + 52, scratchEa);
        put_be32(slot + 60, uint32_t(i));
        put_be32(slot + 64, pmode);
        put_be32(slot + 80, ctx->xdrY.ea);
        put_be32(slot + 84, qdG.stride);
        put_be32(slot + 92, wUpEa);
    }
    if (ctx->dev.xfer(ctx->xdrJob.mem, ctx->jobInBytes, ctx->dmaJob + ctx->jobInBytes, CTRL_BYTES, true) != 0) return false;
    for (int p = 0; p < 3000; ++p) _mm_pause();
    uint64_t tPoll0 = GetTickCount64();
    while (true) {
        if (GetTickCount64() - tPoll0 > 3000ull) { ctx->wedged = true; std::fprintf(stderr, "[ggml-spurs] SPU status poll timeout (>3000 ms); latching device wedged\n"); return false; }
        if (ctx->dev.xfer(ctx->xdrStat.mem, 0, ctx->dmaStat, ctx->xdrStat.size, false) != 0) return false;
        bool done = true;
        for (int i = 0; i < NUM_SPE; ++i) if (be32(ctx->dmaStat + i * 128) != ctx->seq) { done = false; break; }
        if (done) break;
        for (int p = 0; p < 1500; ++p) _mm_pause();
    }
    for (int i = 0; i < NUM_SPE; ++i) {
        uint32_t st2 = be32(ctx->dmaStat + i * 128 + 8);
        if (st2 != 0u) {
            if (!ctx->fused5_latched_off) {
                ctx->fused5_latched_off = true;
                std::fprintf(stderr, "[ggml-spurs] fused5 barrier/kernel fault SPE%d stat[2]=0x%08x; latching fused5 off for session\n", i, st2);
            }
            return false;
        }
    }
    if (ctx->dev.xfer(ctx->xdrY.mem, 0, ctx->dmaY, cols * 4u, false) != 0) return false;
    const auto* srcY = reinterpret_cast<const uint32_t*>(ctx->dmaY);
    auto* dstY = reinterpret_cast<uint32_t*>(y_out);
    for (uint32_t c = 0; c < cols; ++c) dstY[c] = _byteswap_ulong(srcY[c]);

    ctx->telem.record_dispatch(ctx->telem.now_us() - tStartUs, 2.0 * double(cols) * double(cols) + 6.0 * double(cols) * double(inter), 2u);
    return true;
}

bool ggml_backend_spurs_ffn_fused(ggml_backend_spurs_t ctx, uint32_t gate_buf_id, size_t gate_offset,
                                  uint32_t up_buf_id, size_t up_offset, uint32_t down_buf_id, size_t down_offset,
                                  const float* norm_w, float eps, const float* x, float* y, uint32_t cols, uint32_t inter) {
    if (!ctx || ctx->wedged || !x || !y) return false;
    std::vector<float> normed(cols);
    const float* x_in = x;
    if (norm_w) {
        double ss = 0.0; for (uint32_t j = 0; j < cols; ++j) ss += double(x[j]) * double(x[j]);
        float inv = 1.0f / std::sqrt(float(ss / double(cols)) + eps);
        for (uint32_t j = 0; j < cols; ++j) normed[j] = norm_w[j] * (inv * x[j]);
        x_in = normed.data();
    }

    auto itG = ctx->buffers.find(gate_buf_id);
    auto itU = ctx->buffers.find(up_buf_id);
    auto itD = ctx->buffers.find(down_buf_id);
    const char* no4864 = std::getenv("PXVC_SPURS_NO_FFN_4864");
    const uint32_t maxInter = (no4864 && no4864[0] == '1') ? 2048u : 4864u;
    if (!ctx->fused5_latched_off && itG != ctx->buffers.end() && itU != ctx->buffers.end() && itD != ctx->buffers.end() &&
        cols >= 32u && cols <= 2048u && (cols & 31u) == 0u &&
        inter >= 32u && inter <= maxInter && (inter & 31u) == 0u &&
        cols * sizeof(float) <= 16384u && inter * sizeof(float) <= 24576u && ctx->xdrJob.size >= 49152u + CTRL_BYTES && ctx->yStrideBytes >= cols * 4u) {
        SpursQuantDesc qdG = resolve_quant_desc(ctx, TensorKey{gate_buf_id, gate_offset}, cols);
        SpursQuantDesc qdU = resolve_quant_desc(ctx, TensorKey{up_buf_id, up_offset},   cols);
        SpursQuantDesc qdD = resolve_quant_desc(ctx, TensorKey{down_buf_id, down_offset}, inter);
        uint32_t wGateEa = 0u, wUpEa = 0u, wDownEa = 0u;
        if (qdG.qtype == qdU.qtype && qdG.stride == qdU.stride &&
            resolve_xdr_ea(itG->second, gate_offset, size_t(inter) * qdG.stride, wGateEa) &&
            resolve_xdr_ea(itU->second, up_offset,   size_t(inter) * qdU.stride, wUpEa) &&
            resolve_xdr_ea(itD->second, down_offset, size_t(cols)  * qdD.stride, wDownEa)) {
            uint64_t tStartUs = ctx->telem.now_us();
            auto* dstX = reinterpret_cast<uint32_t*>(ctx->dmaJob);
            const auto* srcX = reinterpret_cast<const uint32_t*>(x_in);
            for (uint32_t c = 0; c < cols; ++c) dstX[c] = _byteswap_ulong(srcX[c]);
            std::memset(ctx->dmaJob + 16384u, 0, 32768u);
            if (ctx->dev.xfer(ctx->xdrJob.mem, 0, ctx->dmaJob, 49152u, true) != 0) return false;

            ++ctx->seq;
            const uint32_t scratchEa = ctx->xdrJob.ea + 16384u;
            const uint32_t pmode = (F5_LAYER | F5_SKIPWO | F5_RAWFFN) | (uint32_t(qdG.qtype & 15u) << 12) | (uint32_t(qdD.qtype & 15u) << 16);
            for (int i = 0; i < NUM_SPE; ++i) {
                uint8_t* slot = ctx->dmaJob + ctx->jobInBytes + i * 128;
                std::memset(slot, 0, 128);
                put_be32(slot + 0,  ctx->seq);
                put_be32(slot + 4,  5u);
                put_be32(slot + 16, ctx->xdrJob.ea);
                put_be32(slot + 24, cols);
                put_be32(slot + 28, inter);
                put_be32(slot + 32, wGateEa);
                put_be32(slot + 36, wDownEa);
                put_be32(slot + 48, qdD.stride);
                put_be32(slot + 52, scratchEa);
                put_be32(slot + 60, uint32_t(i));
                put_be32(slot + 64, pmode);
                put_be32(slot + 80, ctx->xdrY.ea);
                put_be32(slot + 84, qdG.stride);
                put_be32(slot + 92, wUpEa);
            }
            if (ctx->dev.xfer(ctx->xdrJob.mem, ctx->jobInBytes, ctx->dmaJob + ctx->jobInBytes, CTRL_BYTES, true) != 0) return false;
            for (int p = 0; p < 3000; ++p) _mm_pause();
            uint64_t tPoll0 = GetTickCount64();
            while (true) {
                if (GetTickCount64() - tPoll0 > 3000ull) { ctx->wedged = true; std::fprintf(stderr, "[ggml-spurs] SPU status poll timeout (>3000 ms); latching device wedged\n"); return false; }
                if (ctx->dev.xfer(ctx->xdrStat.mem, 0, ctx->dmaStat, ctx->xdrStat.size, false) != 0) return false;
                bool done = true;
                for (int i = 0; i < NUM_SPE; ++i) if (be32(ctx->dmaStat + i * 128) != ctx->seq) { done = false; break; }
                if (done) break;
                for (int p = 0; p < 1500; ++p) _mm_pause();
            }
            for (int i = 0; i < NUM_SPE; ++i) {
                uint32_t st2 = be32(ctx->dmaStat + i * 128 + 8);
                if (st2 != 0u) {
                    if (!ctx->fused5_latched_off) {
                        ctx->fused5_latched_off = true;
                        std::fprintf(stderr, "[ggml-spurs] ffn_fused fault SPE%d stat[2]=0x%08x; latching fused5 off for session\n", i, st2);
                    }
                    return false;
                }
            }
            if (ctx->dev.xfer(ctx->xdrY.mem, 0, ctx->dmaY, cols * 4u, false) != 0) return false;
            const auto* srcY = reinterpret_cast<const uint32_t*>(ctx->dmaY);
            auto* dstY = reinterpret_cast<uint32_t*>(y);
            for (uint32_t c = 0; c < cols; ++c) dstY[c] = _byteswap_ulong(srcY[c]);

            ctx->telem.record_dispatch(ctx->telem.now_us() - tStartUs, 6.0 * double(cols) * double(inter), 1u);
            return true;
        }
    }

    std::vector<float> hidden(inter);
    if (!ggml_backend_spurs_swiglu_q4(ctx, gate_buf_id, gate_offset, up_buf_id, up_offset, x_in, hidden.data(), cols, inter)) return false;
    return ggml_backend_spurs_mul_mat(ctx, down_buf_id, down_offset, hidden.data(), y, inter, cols, 1u);
}
