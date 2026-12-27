#include <algorithm>
#include <cmath>
#include <cstdint>
#i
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
    std::sort(results.begin(), results.end(), [](const SensitivityResult& a, const SensitivityResult& b) { return a.klDiv > b.klDiv; });
    std::printf("GGUF Forward-Pass Logit-KL Sensitivity Analysis: %s\nMode: %s | Calibration tokens: %d | Total Q4_0 XDR Footprint: %.2f MB (Budget: %.2f MB)\n\n", path, layerOnly ? "Layer-level" : "Per-tensor", T, double(totalXdrBytes) / (1024.0 * 1024.0), budgetMb);
    std::printf("%-4s %-34s %6s %11s %11s %11s %6s %9s\n", "Rank", "Target", "Type", "MeanKL", "KL/MB", "LogitRMSE", "Flips", "XDR(MB)");
    std::printf("---------------------------------------------------------------------------------------------------------\n");
    for (int i = 0; i < std::min(topN, int(results.size())); ++i) { const auto& r = results[i]; std::printf("%-4d %-34s %6u %11.6f %11.6f %11.6f %4d/%d %9.2f\n", i + 1, r.name.c_str(), r.type, r.klDiv, r.klPerMb, r.logitRmse, r.top1Flips, T, double(r.xdrBytes) / (1024.0 * 1024.0)); }
    size_t budgetBytes = size_t(budgetMb * 1024.0 * 1024.0);
    if (totalXdrBytes > budgetBytes) {
        size_t needSpill = totalXdrBytes - budgetBytes, spilled = 0;
        std::printf("\nModel exceeds %.2f MB XDR budget by %.2f MB.\nRecommended highest-KL-damage targets to keep on Host CPU (-ot \"<pattern>=CPU\"):\n", budgetMb, double(needSpill) / (1024.0 * 1024.0));
        for (const auto& r : results) { if (spilled >= needSpill) break; std::printf("  -ot \"%s=CPU\"  (MeanKL=%.6f, KL/MB=%.6f, saves %.2f MB XDR)\n", r.name.c_str(), r.klDiv, r.klPerMb, double(r.xdrBytes) / (1024.0 * 1024.0)); spilled += r.xdrBytes; }
    }
    return 0;
}