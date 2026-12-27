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
#include "pxvc_kquants.hpp"

namespace {
enum : uint32_t {
    GGUF_UINT8 = 0, GGUF_INT8 = 1, GGUF_UINT16 = 2, GGUF_INT16 = 3,
    GGUF_UINT32 = 4, GGUF_INT32 = 5, GGUF_FLOAT32 = 6, GGUF_BOOL = 7,
    GGUF_STRING = 8, GGUF_ARRAY = 9, GGUF_UINT64 = 10, GGUF_INT64 = 11, GGUF_FLOAT64 = 12
};

struct TensorMeta {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
};

struct TensorStats {
    std::string name;
    uint32_t type = 0;
    uint32_t cols = 0;
    uint32_t rows = 0;
    size_t xdrBytes = 0;
    double rmse = 0.0;
    double sqnrDb = 0.0;
    double cosSim = 1.0;
    double maxErr = 0.0;
};

static inline uint32_t q4_row_stride(uint32_t cols) {
    uint32_t sb = ((cols >> 5) * 4u + 15u) & ~15u;
    return (sb + (cols >> 1) + 127u) & ~127u;
}

static bool dequant_q5k_stream(std::ifstream& f, float* out, size_t count) {
    if ((count & 255u) != 0u) return false;
    size_t nb = count >> 8;
    std::vector<uint8_t> raw(nb * 176u);
    if (!f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()))) return false;
    for (size_t b = 0; b < nb; ++b) {
        if (!pxvc::dequant_kquant_row(13u, raw.data() + b * 176u, out + b * 256u, 256u)) return false;
    }
    return true;
}

static void eval_q4_sensitivity(const std::vector<float>& w, uint32_t cols, uint32_t rows, TensorStats& st) {
    // Evaluate both element-wise Q4_0 repack error and matrix-vector output cosine similarity
    std::vector<float> x(cols);
    for (uint32_t c = 0; c < cols; ++c) x[c] = std::sin(float(c + 1) * 0.173f) * 0.5f + std::cos(float(c + 3) * 0.071f) * 0.5f;

    double sigSq = 0.0, errSq = 0.0, maxE = 0.0;
    double dotRef = 0.0, dotQ4 = 0.0, dotCross = 0.0;

    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = w.data() + size_t(r) * cols;
        double yRef = 0.0, yQ4 = 0.0;
        for (uint32_t c0 = 0; c0 < cols; c0 += 32u) {
            uint32_t blk = std::min(32u, cols - c0);
            float amax = 0.0f;
            for (uint32_t k = 0; k < blk; ++k) amax = std::max(amax, std::fabs(row[c0 + k]));
            float d = amax / 8.0f;
            float invD = (d > 0.0f) ? (1.0f / d) : 0.0f;
            for (uint32_t k = 0; k < blk; ++k) {
                float orig = row[c0 + k];
                int q = (d > 0.0f) ? std::max(-8, std::min(7, int(std::lround(orig * invD)))) : 0;
                float rec = float(q) * d;
                double diff = double(orig) - double(rec);
                sigSq += double(orig) * double(orig);
                errSq += diff * diff;
                maxE = std::max(maxE, std::fabs(diff));
                yRef += double(orig) * double(x[c0 + k]);
                yQ4  += double(rec)  * double(x[c0 + k]);
            }
        }
        dotRef   += yRef * yRef;
        dotQ4    += yQ4  * yQ4;
        dotCross += yRef * yQ4;
    }

    st.rmse   = std::sqrt(errSq / std::max<size_t>(1, w.size()));
    st.sqnrDb = (errSq > 0.0 && sigSq > 0.0) ? (10.0 * std::log10(sigSq / errSq)) : 99.99;
    st.maxErr = maxE;
    double denom = std::sqrt(dotRef * dotQ4);
    st.cosSim = (denom > 0.0) ? (dotCross / denom) : 1.0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("Usage: pxvc_sensitivity.exe <model.gguf> [--budget-mb 94] [--top 25]\n");
        return 1;
    }
    const char* path = argv[1];
    double budgetMb = 94.0;
    int topN = 25;
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--budget-mb") == 0) budgetMb = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--top") == 0) topN = std::atoi(argv[++i]);
    }

    std::ifstream f(path, std::ios::binary);
    if (!f) { std::printf("Cannot open %s\n", path); return 1; }
    uint32_t magic = 0, ver = 0;
    uint64_t tensorCount = 0, kvCount = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    if (magic != 0x46554747u) { std::printf("Error: input must be a GGUF v2/v3 file (got magic=0x%08X)\n", magic); return 1; }
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&tensorCount), 8);
    f.read(reinterpret_cast<char*>(&kvCount), 8);

    auto r_u32 = [&]() { uint32_t v = 0; f.read(reinterpret_cast<char*>(&v), 4); return v; };
    auto r_u64 = [&]() { uint64_t v = 0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
    auto r_str = [&]() {
        uint64_t l = r_u64();
        std::string s(size_t(std::min<uint64_t>(l, 16ULL * 1024ULL * 1024ULL)), '\0');
        if (!s.empty()) f.read(&s[0], std::streamsize(s.size()));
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

    uint32_t align = 32;
    for (uint64_t i = 0; i < kvCount; ++i) {
        std::string k = r_str();
        uint32_t vt = r_u32();
        if (k == "general.alignment" && (vt == GGUF_UINT32 || vt == GGUF_INT32)) align = r_u32();
        else skip(vt);
    }

    std::vector<TensorMeta> tensors;
    tensors.reserve(size_t(tensorCount));
    for (uint64_t i = 0; i < tensorCount; ++i) {
        TensorMeta tm{};
        tm.name = r_str();
        uint32_t nd = r_u32();
        tm.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) tm.dims[d] = r_u64();
        tm.type = r_u32();
        tm.offset = r_u64();
        tensors.push_back(std::move(tm));
    }
    uint64_t dataStart = (uint64_t(f.tellg()) + align - 1) & ~uint64_t(align - 1);

    std::vector<TensorStats> stats;
    size_t totalXdrBytes = 0;
    for (const auto& tm : tensors) {
        if (tm.dims.size() != 2) continue;
        if (tm.name == "token_embd.weight") continue;
        uint32_t cols = uint32_t(tm.dims[0]);
        uint32_t rows = uint32_t(tm.dims[1]);
        TensorStats st{};
        st.name = tm.name;
        st.type = tm.type;
        st.cols = cols;
        st.rows = rows;
        st.xdrBytes = size_t(rows) * q4_row_stride(cols);
        totalXdrBytes += st.xdrBytes;
        if (tm.type == 2u) {
            st.rmse = 0.0; st.sqnrDb = 99.99; st.cosSim = 1.0; st.maxErr = 0.0;
        } else {
            size_t cnt = size_t(cols) * size_t(rows);
            std::vector<float> w(cnt);
            f.seekg(std::streamoff(dataStart + tm.offset), std::ios::beg);
            bool ok = (tm.type == 13u)
                ? dequant_q5k_stream(f, w.data(), cnt)
                : pxvc::dequant_gguf_stream(tm.type, f, w.data(), cnt, pxvc::kq_fp16_to_fp32);
            if (!ok) continue;
            eval_q4_sensitivity(w, cols, rows, st);
        }
        stats.push_back(std::move(st));
    }

    // Sort most sensitive first (lowest SQNR dB -> highest sensitivity to Q4_0 repack)
    std::sort(stats.begin(), stats.end(), [](const TensorStats& a, const TensorStats& b) {
        return a.sqnrDb < b.sqnrDb;
    });

    std::printf("GGUF Q4_0 Repack Sensitivity Analysis: %s\n", path);
    std::printf("Analyzed 2D weight tensors: %zu | Total Q4_0 XDR Footprint: %.2f MB (Budget: %.2f MB)\n\n",
                stats.size(), double(totalXdrBytes) / (1024.0 * 1024.0), budgetMb);
    std::printf("%-4s %-34s %6s %10s %9s %9s %10s %9s\n",
                "Rank", "Tensor", "Type", "Shape", "SQNR(dB)", "CosSim", "RMSE", "XDR(MB)");
    std::printf("-----------------------------------------------------------------------------------------------------\n");

    int shown = std::min<int>(topN, int(stats.size()));
    for (int i = 0; i < shown; ++i) {
        const auto& s = stats[i];
        char shape[32];
        std::snprintf(shape, sizeof(shape), "%ux%u", s.cols, s.rows);
        std::printf("%-4d %-34s %6u %10s %9.2f %9.6f %10.6f %9.2f\n",
                    i + 1, s.name.c_str(), s.type, shape, s.sqnrDb, s.cosSim, s.rmse,
                    double(s.xdrBytes) / (1024.0 * 1024.0));
    }

    size_t budgetBytes = size_t(budgetMb * 1024.0 * 1024.0);
    if (totalXdrBytes > budgetBytes) {
        size_t needSpill = totalXdrBytes - budgetBytes;
        size_t spilled = 0;
        std::printf("\nModel exceeds %.2f MB XDR budget by %.2f MB.\n", budgetMb, double(needSpill) / (1024.0 * 1024.0));
        std::printf("Recommended highest-sensitivity tensors to keep on Host CPU (-ot \"<pattern>=CPU\"):\n");
        for (const auto& s : stats) {
            if (spilled >= needSpill) break;
            std::printf("  -ot \"%s=CPU\"  (SQNR=%.2f dB, saves %.2f MB XDR)\n",
                        s.name.c_str(), s.sqnrDb, double(s.xdrBytes) / (1024.0 * 1024.0));
            spilled += s.xdrBytes;
        }
    }
    return 0;
}