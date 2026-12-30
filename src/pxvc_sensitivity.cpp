#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>
#include "pxvc_kquants.hpp"

namespace {
enum : uint32_t { GGUF_UINT8=0,GGUF_INT8=1,GGUF_UINT16=2,GGUF_INT16=3,GGUF_UINT32=4,GGUF_INT32=5,GGUF_FLOAT32=6,GGUF_BOOL=7,GGUF_STRING=8,GGUF_ARRAY=9,GGUF_UINT64=10,GGUF_INT64=11,GGUF_FLOAT64=12 };
struct TensorMeta { std::string name; std::vector<uint64_t> dims; uint32_t type = 0; uint64_t offset = 0; };
struct WeightTensor { std::string name; uint32_t type = 0, cols = 0, rows = 0; size_t xdrBytes = 0; std::vector<float> orig, q4; };
struct SensitivityResult { std::string name; uint32_t type = 0, cols = 0, rows = 0; size_t xdrBytes = 0; double klDiv = 0, logitRmse = 0, klPerMb = 0; int top1Flips = 0; };

static const char* ggml_type_name(uint32_t t) { switch (t) { case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0"; case 3: return "Q4_1"; case 6: return "Q5_0"; case 7: return "Q5_1"; case 8: return "Q8_0"; case 12: return "Q4_K"; case 13: return "Q5_K"; case 14: return "Q6_K"; default: return "UNK"; } }
static inline uint32_t q4_row_stride(uint32_t cols) { return (((((cols >> 5) * 4u + 15u) & ~15u) + (cols >> 1) + 127u) & ~127u); }
static bool dequant_q5k_stream(std::ifstream& f, float* out, size_t count) {
    if ((count & 255u) != 0u) return false;
    size_t nb = count >> 8; std::vector<uint8_t> raw(nb * 176u);
    if (!f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()))) return false;
    for (size_t b = 0; b < nb; ++b) if (!pxvc::dequant_kquant_row(13u, raw.data() + b * 176u, out + b * 256u, 256u)) return false;
    return true;
}
static void simulate_q4_repack(const std::vector<float>& src, std::vector<float>& dst, uint32_t cols, uint32_t rows) {
    dst.resize(src.size());
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < int(rows); ++r) {
        const float* srow = src.data() + size_t(r) * cols; float* drow = dst.data() + size_t(r) * cols;
        for (uint32_t c0 = 0; c0 < cols; c0 += 32u) {
            uint32_t blk = std::min(32u, cols - c0); float amax = 0.0f;
            for (uint32_t k = 0; k < blk; ++k) amax = std::max(amax, std::fabs(srow[c0 + k]));
            float d = amax / 8.0f, invD = (d > 0.0f) ? (1.0f / d) : 0.0f;
            for (uint32_t k = 0; k < blk; ++k) drow[c0 + k] = float((d > 0.0f) ? std::max(-8, std::min(7, int(std::lrintf(srow[c0 + k] * invD)))) : 0) * d;
        }
    }
}
static void rmsnorm(float* o, const float* x, const float* w, int n, float eps) {
    float ss = 0.0f; for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    ss = 1.0f / std::sqrt(ss / float(n) + eps);
    for (int i = 0; i < n; ++i) o[i] = w[i] * (ss * x[i]);
}
static void softmax_vec(std::vector<float>& p, const float* logits, int n) {
    p.resize(n); float mx = *std::max_element(logits, logits + n); double sum = 0.0;
    for (int i = 0; i < n; ++i) { p[i] = std::exp(logits[i] - mx); sum += p[i]; }
    float inv = float(1.0 / sum); for (int i = 0; i < n; ++i) p[i] *= inv;
}
} // namespace
int main(int argc, char** argv) {
    if (argc < 2) { std::printf("Usage: pxvc_sensitivity.exe <model.gguf> [--budget-mb 94] [--top 20] [--layer-only]\n"); return 1; }
    const char* path = argv[1]; double budgetMb = 94.0; int topN = 20; bool layerOnly = false; std::string calPrompt = "Direct memory access (DMA) allows hardware subsystems to read and write system memory independently of the central processor.";
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--budget-mb") == 0 && i + 1 < argc) budgetMb = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--top") == 0 && i + 1 < argc) topN = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--layer-only") == 0) layerOnly = true; else if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) calPrompt = argv[++i];
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::printf("Cannot open %s\n", path); return 1; }
    const uint64_t fileSize = uint64_t(f.tellg());
    f.seekg(0, std::ios::beg);
    uint32_t magic = 0, ver = 0; uint64_t tensorCount = 0, kvCount = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    if (magic != 0x46554747u) { std::printf("Error: input must be a GGUF file\n"); return 1; }
    f.read(reinterpret_cast<char*>(&ver), 4); f.read(reinterpret_cast<char*>(&tensorCount), 8); f.read(reinterpret_cast<char*>(&kvCount), 8);
    if (!f || ver < 2u || ver > 3u || tensorCount == 0 || tensorCount > 65536ULL || kvCount > 65536ULL) { std::printf("Error: invalid GGUF header counts\n"); return 1; }
    auto r_u32 = [&]() { uint32_t v = 0; f.read(reinterpret_cast<char*>(&v), 4); return v; };
    auto r_u64 = [&]() { uint64_t v = 0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
    auto r_f32 = [&]() { float v = 0; f.read(reinterpret_cast<char*>(&v), 4); return v; };
    auto r_str = [&]() { uint64_t l = r_u64(); std::string s(size_t(std::min<uint64_t>(l, 16ULL << 20)), '\0'); if (!s.empty()) f.read(&s[0], std::streamsize(s.size())); return s; };
    std::function<void(uint32_t)> skip = [&](uint32_t t) {
        if (t == GGUF_UINT8 || t == GGUF_INT8 || t == GGUF_BOOL) f.seekg(1, std::ios::cur);
        else if (t == GGUF_UINT16 || t == GGUF_INT16) f.seekg(2, std::ios::cur);
        else if (t == GGUF_UINT32 || t == GGUF_INT32 || t == GGUF_FLOAT32) f.seekg(4, std::ios::cur);
        else if (t == GGUF_UINT64 || t == GGUF_INT64 || t == GGUF_FLOAT64) f.seekg(8, std::ios::cur);
        else if (t == GGUF_STRING) { uint64_t l = r_u64(); f.seekg(std::streamoff(l), std::ios::cur); }
        else if (t == GGUF_ARRAY) { uint32_t et = r_u32(); uint64_t c = r_u64(); for (uint64_t i = 0; i < c; ++i) skip(et); }
    };
    int dim = 0, hidden_dim = 0, n_layers = 0, n_heads = 0, n_kv_heads = 0, vocab_size = 0, bos_id = 1; std::vector<std::string> vocab;
    float rope_freq_base = 10000.0f, rms_eps = 1e-5f; uint32_t align = 32;
    for (uint64_t i = 0; i < kvCount; ++i) {
        std::string k = r_str(); uint32_t vt = r_u32();
        auto ew = [&](const char* s) { size_t l = std::strlen(s); return k.size() >= l && k.compare(k.size() - l, l, s) == 0; };
        if (vt == GGUF_UINT32 || vt == GGUF_INT32) {
            uint32_t v = r_u32();
            if (ew(".embedding_length")) dim = int(v); else if (ew(".feed_forward_length")) hidden_dim = int(v);
            else if (ew(".block_count")) n_layers = int(v); else if (ew(".attention.head_count")) n_heads = int(v);
            else if (ew(".attention.head_count_kv")) n_kv_heads = int(v); else if (k == "tokenizer.ggml.bos_token_id") bos_id = int(v);
            else if (k == "general.alignment") align = v;
        } else if (vt == GGUF_FLOAT32) {
            float v = r_f32(); if (ew(".rope.freq_base")) rope_freq_base = v; else if (ew(".attention.layer_norm_rms_epsilon")) rms_eps = v;
        } else if (k == "tokenizer.ggml.tokens" && vt == GGUF_ARRAY) {
            r_u32(); uint64_t c = r_u64(); if (!f || c == 0 || c > 2000000ULL) return 1; vocab_size = int(c); vocab.resize(size_t(c)); for (uint64_t j = 0; j < c; ++j) vocab[j] = r_str();
        } else skip(vt);
    }
    if (n_kv_heads == 0) n_kv_heads = n_heads;
    if (!f || align == 0 || (align & (align - 1u)) != 0u || align > 4096u || dim <= 0 || dim > 16384 || hidden_dim <= 0 || hidden_dim > 65536 || n_layers <= 0 || n_layers > 256 || n_heads <= 0 || n_kv_heads <= 0 || n_kv_heads > n_heads || (n_heads % n_kv_heads) != 0 || (dim % n_heads) != 0 || vocab_size <= 0 || vocab_size > 2000000 || bos_id < -1 || bos_id >= vocab_size) return 1;
    std::unordered_map<std::string, TensorMeta> tmap;
    for (uint64_t i = 0; i < tensorCount; ++i) {
        TensorMeta tm{}; tm.name = r_str(); uint32_t nd = r_u32(); if (!f || nd == 0 || nd > 8u) return 1; tm.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) tm.dims[d] = r_u64();
        tm.type = r_u32(); tm.offset = r_u64(); tmap[tm.name] = tm;
    }
    uint64_t dataStart = (uint64_t(f.tellg()) + align - 1) & ~uint64_t(align - 1);
    if (!f || dataStart > fileSize) return 1;
    auto load_f32 = [&](const std::string& name, std::vector<float>& out, size_t expectedElems) -> bool {
        auto it = tmap.find(name); if (it == tmap.end()) return false;
        uint64_t cnt = 1; for (uint64_t d : it->second.dims) { if (d == 0 || cnt > (512ULL * 1024ULL * 1024ULL) / d) return false; cnt *= d; }
        if (cnt != expectedElems || it->second.offset > fileSize - dataStart) return false;
        out.resize(size_t(cnt)); f.seekg(std::streamoff(dataStart + it->second.offset), std::ios::beg);
        return (it->second.type == 13u) ? dequant_q5k_stream(f, out.data(), size_t(cnt)) : pxvc::dequant_gguf_stream(it->second.type, f, out.data(), size_t(cnt), pxvc::kq_fp16_to_fp32);
    };
    const size_t embElems = size_t(vocab_size) * size_t(dim);
    std::vector<float> tok_emb, rms_final, wcls;
    if (!load_f32("token_embd.weight", tok_emb, embElems) || !load_f32("output_norm.weight", rms_final, size_t(dim))) return 1;
    if (tmap.count("output.weight")) { if (!load_f32("output.weight", wcls, embElems)) return 1; } else wcls = tok_emb;
    struct Layer { std::vector<float> rms_att, rms_ffn; WeightTensor w[7]; };
    const char* suffixes[7] = { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight" };
    const uint32_t kvDimU = uint32_t((dim * n_kv_heads) / n_heads);
    const uint32_t expCols[7] = { uint32_t(dim), uint32_t(dim), uint32_t(dim), uint32_t(dim), uint32_t(dim), uint32_t(dim), uint32_t(hidden_dim) };
    const uint32_t expRows[7] = { uint32_t(dim), kvDimU, kvDimU, uint32_t(dim), uint32_t(hidden_dim), uint32_t(hidden_dim), uint32_t(dim) };
    std::vector<Layer> layers(n_layers); size_t totalXdrBytes = 0;
    for (int l = 0; l < n_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        if (!load_f32(p + "attn_norm.weight", layers[l].rms_att, size_t(dim)) || !load_f32(p + "ffn_norm.weight", layers[l].rms_ffn, size_t(dim))) return 1;
        for (int k = 0; k < 7; ++k) {
            std::string tname = p + suffixes[k]; auto it = tmap.find(tname);
            if (it == tmap.end() || it->second.dims.size() != 2u || it->second.dims[0] != expCols[k] || it->second.dims[1] != expRows[k]) return 1;
            const auto& tm = it->second; auto& wt = layers[l].w[k];
            wt.name = tname; wt.type = tm.type; wt.cols = expCols[k]; wt.rows = expRows[k];
            wt.xdrBytes = size_t(wt.rows) * q4_row_stride(wt.cols); totalXdrBytes += wt.xdrBytes;
            if (!load_f32(tname, wt.orig, size_t(wt.cols) * size_t(wt.rows))) return 1;
            if (wt.type != 2u) simulate_q4_repack(wt.orig, wt.q4, wt.cols, wt.rows);
        }
    }
    std::unordered_map<std::string, int> tokMap; tokMap.reserve(vocab.size()); for (int i = 0; i < vocab_size; ++i) tokMap[vocab[i]] = i; std::vector<int> calToks; if (bos_id >= 0 && bos_id < vocab_size) calToks.push_back(bos_id); std::string normP; for (size_t i = 0; i < calPrompt.size(); ++i) { if (calPrompt[i] == ' ') normP += "\xC4\xA0"; else if (calPrompt[i] == '\n') normP += "\xC4\x8A"; else normP += calPrompt[i]; } for (size_t i = 0; i < normP.size(); ) { int bestId = -1; size_t bestLen = 0; for (size_t len = std::min<size_t>(24, normP.size() - i); len >= 1; --len) { auto it = tokMap.find(normP.substr(i, len)); if (it != tokMap.end()) { bestId = it->second; bestLen = len; break; } } if (bestId != -1) { calToks.push_back(bestId); i += bestLen; } else ++i; } if (calToks.size() < 4) calToks = { std::max(0, bos_id), 100 % vocab_size, 512 % vocab_size, 1024 % vocab_size };
    const int T = int(calToks.size()), kv_dim = (dim * n_kv_heads) / n_heads, head_size = dim / n_heads, kv_mul = n_heads / n_kv_heads;
    auto run_forward = [&](int ablateLayer, int ablateIdx, std::vector<std::vector<float>>& outLogits) {
        outLogits.assign(T, std::vector<float>(vocab_size));
        std::vector<float> x(dim), xb(dim), xb2(dim), q(dim), k_vec(kv_dim), v_vec(kv_dim), hb(hidden_dim), hb2(hidden_dim);
        std::vector<float> key_cache(size_t(n_layers) * T * kv_dim), value_cache(size_t(n_layers) * T * kv_dim), att(n_heads * T);
        for (int pos = 0; pos < T; ++pos) {
            std::memcpy(x.data(), tok_emb.data() + size_t(calToks[pos]) * dim, dim * 4);
            for (int l = 0; l < n_layers; ++l) {
                auto get_w = [&](int idx) -> const float* {
                    const auto& wt = layers[l].w[idx];
                    return ((wt.type != 2u) && (l == ablateLayer) && (ablateIdx == -1 || ablateIdx == idx)) ? wt.q4.data() : wt.orig.data();
                };
                rmsnorm(xb.data(), x.data(), layers[l].rms_att.data(), dim, rms_eps);
                pxvc::host_matmul_f32_omp(q.data(), get_w(0), xb.data(), dim, dim);
                pxvc::host_matmul_f32_omp(k_vec.data(), get_w(1), xb.data(), dim, kv_dim);
                pxvc::host_matmul_f32_omp(v_vec.data(), get_w(2), xb.data(), dim, kv_dim);
                for (int i = 0; i < dim; i += 2) {
                    int hd = i % head_size; float val = float(pos) / std::pow(rope_freq_base, float(hd) / float(head_size));
                    float fcr = std::cos(val), fci = std::sin(val), q0 = q[i], q1 = q[i + 1];
                    q[i] = q0 * fcr - q1 * fci; q[i + 1] = q0 * fci + q1 * fcr;
                    if (i < kv_dim) { float k0 = k_vec[i], k1 = k_vec[i + 1]; k_vec[i] = k0 * fcr - k1 * fci; k_vec[i + 1] = k0 * fci + k1 * fcr; }
                }
                size_t cOff = (size_t(l) * T + pos) * kv_dim;
                std::memcpy(key_cache.data() + cOff, k_vec.data(), kv_dim * 4); std::memcpy(value_cache.data() + cOff, v_vec.data(), kv_dim * 4);
                for (int h = 0; h < n_heads; ++h) {
                    float* qh = q.data() + h * head_size; float* atth = att.data() + h * T;
                    for (int t = 0; t <= pos; ++t) { const float* kh = key_cache.data() + (size_t(l) * T + t) * kv_dim + (h / kv_mul) * head_size; float sc = 0.0f; for (int i = 0; i < head_size; ++i) sc += qh[i] * kh[i]; atth[t] = sc / std::sqrt(float(head_size)); }
                    float mx = *std::max_element(atth, atth + pos + 1), sum = 0.0f; for (int t = 0; t <= pos; ++t) { atth[t] = std::exp(atth[t] - mx); sum += atth[t]; } for (int t = 0; t <= pos; ++t) atth[t] /= sum;
                    float* xbh = xb.data() + h * head_size; std::memset(xbh, 0, head_size * 4);
                    for (int t = 0; t <= pos; ++t) { const float* vh = value_cache.data() + (size_t(l) * T + t) * kv_dim + (h / kv_mul) * head_size; for (int i = 0; i < head_size; ++i) xbh[i] += atth[t] * vh[i]; }
                }
                pxvc::host_matmul_f32_omp(xb2.data(), get_w(3), xb.data(), dim, dim); for (int i = 0; i < dim; ++i) x[i] += xb2[i];
                rmsnorm(xb.data(), x.data(), layers[l].rms_ffn.data(), dim, rms_eps);
                pxvc::host_matmul_f32_omp(hb.data(), get_w(4), xb.data(), dim, hidden_dim); pxvc::host_matmul_f32_omp(hb2.data(), get_w(5), xb.data(), dim, hidden_dim);
                for (int i = 0; i < hidden_dim; ++i) hb[i] = (hb[i] / (1.0f + std::exp(-hb[i]))) * hb2[i];
                pxvc::host_matmul_f32_omp(xb.data(), get_w(6), hb.data(), hidden_dim, dim); for (int i = 0; i < dim; ++i) x[i] += xb[i];
            }
            rmsnorm(x.data(), x.data(), rms_final.data(), dim, rms_eps);
            pxvc::host_matmul_f32_omp(outLogits[pos].data(), wcls.data(), x.data(), dim, vocab_size);
        }
    };
    std::vector<std::vector<float>> refLogits, candLogits, refProbs(T); std::vector<int> refTop1(T);
    run_forward(-2, -2, refLogits);
    for (int t = 0; t < T; ++t) { softmax_vec(refProbs[t], refLogits[t].data(), vocab_size); refTop1[t] = int(std::distance(refLogits[t].begin(), std::max_element(refLogits[t].begin(), refLogits[t].end()))); }
    auto score_cand = [&](SensitivityResult& sr) {
        double klSum = 0.0, sqErr = 0.0; int flips = 0; std::vector<float> candProbs;
        for (int t = 0; t < T; ++t) {
            softmax_vec(candProbs, candLogits[t].data(), vocab_size);
            if (int(std::distance(candLogits[t].begin(), std::max_element(candLogits[t].begin(), candLogits[t].end()))) != refTop1[t]) ++flips;
            for (int v = 0; v < vocab_size; ++v) { double p = std::max(1e-12, double(refProbs[t][v])), q = std::max(1e-12, double(candProbs[v])), d = double(refLogits[t][v]) - double(candLogits[t][v]); klSum += p * std::log(p / q); sqErr += d * d; }
        }
        sr.klDiv = klSum / double(T); sr.logitRmse = std::sqrt(sqErr / (double(T) * double(vocab_size))); sr.top1Flips = flips;
        double mb = double(sr.xdrBytes) / (1024.0 * 1024.0); sr.klPerMb = (mb > 0.0) ? (sr.klDiv / mb) : 0.0;
    };
    std::vector<SensitivityResult> results;
    for (int l = 0; l < n_layers; ++l) {
        if (layerOnly) {
            SensitivityResult sr{}; sr.name = "blk." + std::to_string(l) + ".*"; sr.type = layers[l].w[0].type; bool anyNonQ4 = false;
            for (int k = 0; k < 7; ++k) { sr.xdrBytes += layers[l].w[k].xdrBytes; if (layers[l].w[k].type != 2u) anyNonQ4 = true; }
            if (anyNonQ4) { run_forward(l, -1, candLogits); score_cand(sr); }
            results.push_back(std::move(sr));
        } else {
            for (int k = 0; k < 7; ++k) { const auto& wt = layers[l].w[k]; SensitivityResult sr{}; sr.name = wt.name; sr.type = wt.type; sr.cols = wt.cols; sr.rows = wt.rows; sr.xdrBytes = wt.xdrBytes; if (wt.type != 2u) { run_forward(l, k, candLogits); score_cand(sr); } results.push_back(std::move(sr)); }
        }
    }
    std::sort(results.begin(), results.end(), [](const SensitivityResult& a, const SensitivityResult& b) { return a.klPerMb > b.klPerMb; });
    std::printf("GGUF Forward-Pass Logit-KL Sensitivity Analysis: %s\nMode: %s | Calibration tokens: %d | Total Q4_0 XDR Footprint: %.2f MB (Budget: %.2f MB)\n\n", path, layerOnly ? "Layer-level" : "Per-tensor", T, double(totalXdrBytes) / (1024.0 * 1024.0), budgetMb);
    size_t wclsBytes = size_t(vocab_size) * q4_row_stride(uint32_t(dim)); bool wclsOnSpu = (vocab_size <= 16384) && ((totalXdrBytes + wclsBytes) <= (68u * 1024u * 1024u)); if (wclsOnSpu) totalXdrBytes += wclsBytes; std::printf("Effective XDR w/ wcls (%s): %.2f MB\n\n", wclsOnSpu ? "SPE" : "Host", double(totalXdrBytes) / (1024.0 * 1024.0)); std::printf("%-4s %-34s %6s %11s %11s %11s %6s %9s\n", "Rank", "Target", "Type", "MeanKL", "KL/MB", "LogitRMSE", "Flips", "XDR(MB)");
    std::printf("---------------------------------------------------------------------------------------------------------\n");
    for (int i = 0; i < std::min(topN, int(results.size())); ++i) { const auto& r = results[i]; std::printf("%-4d %-34s %6s %11.6f %11.6f %11.6f %4d/%d %9.2f\n", i + 1, r.name.c_str(), ggml_type_name(r.type), r.klDiv, r.klPerMb, r.logitRmse, r.top1Flips, T, double(r.xdrBytes) / (1024.0 * 1024.0)); }
    size_t budgetBytes = size_t(budgetMb * 1024.0 * 1024.0);
    if (totalXdrBytes <= budgetBytes) {
        std::printf("\nFITS IN XDR BUDGET: All %d layer tensors (%.2f MB <= %.2f MB) fit on SPEs -> fused5 (cmd 5) eligible!\n",
                    7 * n_layers, double(totalXdrBytes) / (1024.0 * 1024.0), budgetMb);
    } else {
        size_t needSpill = totalXdrBytes - budgetBytes, spilled = 0;
        double klSaved = 0.0;
        std::vector<SensitivityResult> byEfficiency = results;
        std::sort(byEfficiency.begin(), byEfficiency.end(), [](const SensitivityResult& a, const SensitivityResult& b) { return a.klPerMb > b.klPerMb; });
        std::printf("\nWARNING: Model exceeds %.2f MB XDR budget by %.2f MB (all %d layer tensors = %.2f MB).\n",
                    budgetMb, double(needSpill) / (1024.0 * 1024.0), 7 * n_layers, double(totalXdrBytes) / (1024.0 * 1024.0));
        std::printf("  * Performance note: pxvc_server enables fused5 (cmd 5, ~14 tok/s) ONLY when all %d layer tensors\n", 7 * n_layers);
        std::printf("    reside on SPEs. Spilling even 1 tensor to CPU falls back to per-op (~5.4 tok/s, ~2.6x slower).\n");
        std::printf("  * Best option: Use a model whose 7*L tensors fit within %.2f MB XDR (with --host-wcls) to keep fused5.\n", budgetMb);
        std::printf("  * If partial CPU spill is required, spill highest KL/MB targets first (-ot \"<pattern>=CPU\"):\n");
        for (const auto& r : byEfficiency) {
            if (spilled >= needSpill) break;
            std::printf("    -ot \"%s=CPU\"  (KL/MB=%.6f, MeanKL=%.6f, saves %.2f MB XDR)\n",
                        r.name.c_str(), r.klPerMb, r.klDiv, double(r.xdrBytes) / (1024.0 * 1024.0));
            spilled += r.xdrBytes;
            klSaved += r.klDiv;
        }
        std::printf("  -> Partial spill frees %.2f MB XDR and avoids %.6f cumulative MeanKL (per-op fallback active).\n",
                    double(spilled) / (1024.0 * 1024.0), klSaved);
    }
    return 0;
}
