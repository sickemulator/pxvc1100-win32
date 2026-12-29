#pragma once
// Host-side fused5 profiling: wall-clock timers (steady_clock), SPE decrementer stamps, and a
// decision report. Portable C++ (no Win32), unit-tested by tests/test_prof.cpp.
//
// Units: byte totals are binary (KiB/MiB). Decimal MB is shown only where noted.
// SPE stamps: the SPU decrementer is a free-running 32-bit DOWN counter. An interval is
// (prev - now) modulo 2^32, which is correct across one wrap; any interval >= 2^31 ticks is
// treated as a reload/garbage, counted in bad_stamps and ignored.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>

namespace pxvc {

using prof_clock = std::chrono::steady_clock;
inline double prof_ms(prof_clock::time_point a, prof_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline uint32_t prof_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
inline uint32_t dec_delta(uint32_t prev, uint32_t now) { return prev - now; }          // down counter
inline bool     dec_delta_sane(uint32_t d)             { return d < 0x80000000u; }

// Stat-word layout written by the SPU kernel for cmd 5 (words of each SPE's 128-byte stat slot):
//   [4..10] ticks per phase, [11] total ticks, [12] flags (bit0 = insane interval, bit1 = barrier timeout)
// Phases: 0 Wo compute | 1 barrier1 wait | 2 norm+W1/W3 compute | 3 barrier2 wait |
//         4 W2 compute | 5 barrier3 wait | 6 NEXT (norm + next matmul + store)
constexpr int kStampPhases = 7;
constexpr int kStampWord0 = 4, kStampTotalWord = 11, kStampFlagsWord = 12, kStampDmaWord = 13, kStampStkWord = 14;
inline const char* stamp_phase_name(int k) {
    static const char* n[kStampPhases] = {"wo", "bar1", "w13", "bar2", "w2", "bar3", "next"};
    return n[k];
}
inline bool stamp_phase_is_wait(int k) { return (k & 1) == 1 && k <= 5; }

struct ProfPolicy {                 // adjustable thresholds
    double polls_per_call_tune = 4.0;     // >= this: tune polling first
    double spe_compute_ms_layer = 1.0;    // > this: nibble-layout ALU diet next
    double roundtrip_share = 0.40;        // SPE attention needs this much transport overhead ...
    double attn_vs_kv_floor = 2.0;        // ... AND host attention > this x the KV streaming floor
    double xdr_peak_bytes_per_s = 12.8e9; // decimal bytes/s, the measured/assumed XDR peak
};

struct F5Prof {
    uint64_t calls = 0, polls = 0, ioctls = 0, bytes_up = 0, bytes_dn = 0, tokens_hint = 0;
    double total_ms = 0, xfer_up_ms = 0, poll_wait_ms = 0, xfer_dn_ms = 0, host_attn_ms = 0, host_wcls_ms = 0;
    uint64_t spe_ticks[kStampPhases] = {}, spe_total_ticks = 0, spe_dma_ticks = 0, stamp_calls = 0, bad_stamps = 0, barrier_timeouts = 0; uint32_t max_stk_bytes = 0;
    double tick_hz = 0.0;            // survives reset_counters(); set by calibration

    void reset_counters() { double hz = tick_hz; *this = F5Prof{}; tick_hz = hz; }

    // stat = the 4 x 128-byte stat slots just read back from XDR (big-endian words)
    void add_stamps(const uint8_t* stat, int nspe) {
        uint64_t mx[kStampPhases] = {}, mxTot = 0, mxDma = 0; bool any = false;
        for (int i = 0; i < nspe; ++i) {
            const uint8_t* s = stat + size_t(i) * 128;
            uint32_t fl = prof_be32(s + 4 * kStampFlagsWord);
            if (fl & 1u) ++bad_stamps;
            if (fl & 2u) ++barrier_timeouts;
            uint32_t tot = prof_be32(s + 4 * kStampTotalWord);
            if (tot == 0u) continue;             // kernel without stamps, or phase never ran
            any = true;
            for (int k = 0; k < kStampPhases; ++k) mx[k] = std::max<uint64_t>(mx[k], prof_be32(s + 4 * (kStampWord0 + k)));
            mxTot = std::max<uint64_t>(mxTot, tot); mxDma = std::max<uint64_t>(mxDma, prof_be32(s + 4 * kStampDmaWord)); max_stk_bytes = std::max(max_stk_bytes, prof_be32(s + 4 * kStampStkWord));
        }
        if (!any) return;
        for (int k = 0; k < kStampPhases; ++k) spe_ticks[k] += mx[k];
        spe_total_ticks += mxTot; spe_dma_ticks += mxDma; ++stamp_calls;
    }

    // ticks -> ms using the calibrated decrementer rate (0 if uncalibrated)
    double ticks_ms(uint64_t t) const { return (tick_hz > 0.0) ? double(t) * 1e3 / tick_hz : 0.0; }

    struct Verdict { const char* action; const char* why; bool tunePolling, aluDiet, speAttention; };

    // kv_bytes_per_tok = fp16 K+V bytes that SPE attention would stream per token (all layers, average position)
    Verdict decide(const ProfPolicy& pol, double kv_bytes_per_tok, uint64_t tokens) const {
        Verdict v{"collect more data", "", false, false, false};
        if (calls == 0) return v;
        double pollsPerCall = double(polls) / double(calls);
        if (stamp_calls > 0 && tick_hz > 0.0) {
            double active = 0; for (int k = 0; k < kStampPhases; ++k) if (!stamp_phase_is_wait(k)) active += ticks_ms(spe_ticks[k]);
            double alu = std::max(0.0, active - ticks_ms(spe_dma_ticks));
            if (alu / double(stamp_calls) > pol.spe_compute_ms_layer) { v = {"ALU DIET FIRST", "SPE compute per call over threshold", false, true, false}; return v; }
            if (pollsPerCall >= pol.polls_per_call_tune) { v = {"TUNE POLLING FIRST", "polls/call >= threshold", true, false, false}; return v; }
            double wire = xfer_up_ms + poll_wait_ms + xfer_dn_ms, spe = ticks_ms(spe_total_ticks);
            double overhead = std::max(0.0, wire - spe) / std::max(1e-9, total_ms);
            double attnPerTok = host_attn_ms / double(std::max<uint64_t>(1, tokens));
            double floorMs = kv_bytes_per_tok / pol.xdr_peak_bytes_per_s * 1e3;
            if (overhead >= pol.roundtrip_share && attnPerTok > pol.attn_vs_kv_floor * floorMs) {
                v = {"SPE ATTENTION CANDIDATE", "transport share high AND host attention well above KV streaming floor", false, false, true}; return v;
            }
            v = {"NO STRUCTURAL CHANGE JUSTIFIED", "gates not met", false, false, false}; return v;
        }
        v = {"CALIBRATE/STAMP FIRST", "cannot separate transport from SPE time without stamps and tick_hz", false, false, false};
        return v;
    }

    void print(std::FILE* f, uint64_t tokens, uint32_t layers, double kv_bytes_per_tok, const ProfPolicy& pol = ProfPolicy{}) const {
        if (calls == 0) return;
        const double MiB = 1024.0 * 1024.0, c = double(calls), t = double(std::max<uint64_t>(1, tokens));
        double other = total_ms - xfer_up_ms - poll_wait_ms - xfer_dn_ms;   // inside fused5(): packing, byteswap, delays
        std::fprintf(f, "[f5prof] tokens=%llu calls=%llu (%.1f/tok, layers=%u) ioctls=%llu (%.1f/call) polls=%llu (%.2f/call)\n",
                     (unsigned long long)tokens, (unsigned long long)calls, c / t, layers,
                     (unsigned long long)ioctls, double(ioctls) / c, (unsigned long long)polls, double(polls) / c);
        std::fprintf(f, "[f5prof] fused5() total=%.2f ms (%.3f ms/call, %.2f ms/tok): up=%.2f poll_wait=%.2f dn=%.2f other=%.2f ms\n",
                     total_ms, total_ms / c, total_ms / t, xfer_up_ms, poll_wait_ms, xfer_dn_ms, other);
        std::fprintf(f, "[f5prof] host outside fused5(): attn=%.2f ms (%.2f ms/tok)  wcls=%.2f ms (%.2f ms/tok)\n",
                     host_attn_ms, host_attn_ms / t, host_wcls_ms, host_wcls_ms / t);
        std::fprintf(f, "[f5prof] bytes up=%.3f MiB (%.2f KiB/call) dn=%.3f MiB (%.2f KiB/call)  [decimal: up=%.3f MB dn=%.3f MB]\n",
                     double(bytes_up) / MiB, double(bytes_up) / 1024.0 / c, double(bytes_dn) / MiB, double(bytes_dn) / 1024.0 / c,
                     double(bytes_up) / 1e6, double(bytes_dn) / 1e6);
        if (stamp_calls > 0) {
            double sc = double(stamp_calls);
            if (tick_hz > 0.0) {
                std::fprintf(f, "[f5prof] SPE stamps (%.3f MHz, slowest SPE per phase, ms/call):", tick_hz / 1e6);
                for (int k = 0; k < kStampPhases; ++k) std::fprintf(f, " %s=%.3f", stamp_phase_name(k), ticks_ms(spe_ticks[k]) / sc);
                double active = 0, wait = 0, dma = ticks_ms(spe_dma_ticks);
                for (int k = 0; k < kStampPhases; ++k) (stamp_phase_is_wait(k) ? wait : active) += ticks_ms(spe_ticks[k]);
                double alu = std::max(0.0, active - dma);
                std::fprintf(f, " | alu=%.3f dma_wait=%.3f bar_wait=%.3f total=%.3f (stk_hwm=%u B)\n", alu / sc, dma / sc, wait / sc, ticks_ms(spe_total_ticks) / sc, max_stk_bytes);
                double wire = xfer_up_ms + poll_wait_ms + xfer_dn_ms, spe = ticks_ms(spe_total_ticks);
                std::fprintf(f, "[f5prof] transport overhead = wire(up+poll+dn) - SPE total = %.2f ms (%.1f%% of fused5 total)\n",
                             wire - spe, 100.0 * std::max(0.0, wire - spe) / std::max(1e-9, total_ms));
            } else {
                std::fprintf(f, "[f5prof] SPE stamps (raw ticks/call, uncalibrated):");
                for (int k = 0; k < kStampPhases; ++k) std::fprintf(f, " %s=%.0f", stamp_phase_name(k), double(spe_ticks[k]) / sc);
                std::fprintf(f, "\n");
            }
            if (bad_stamps || barrier_timeouts)
                std::fprintf(f, "[f5prof] WARNING bad_stamps=%llu barrier_timeouts=%llu\n", (unsigned long long)bad_stamps, (unsigned long long)barrier_timeouts);
        } else {
            std::fprintf(f, "[f5prof] no SPE stamps (ELF without stamps?)\n");
        }
        double floorMs = kv_bytes_per_tok / pol.xdr_peak_bytes_per_s * 1e3;
        Verdict v = decide(pol, kv_bytes_per_tok, tokens);
        std::fprintf(f, "[f5prof] KV stream floor if on SPEs: %.3f MiB/tok -> %.3f ms/tok at %.1f GB/s peak (decimal)\n",
                     kv_bytes_per_tok / MiB, floorMs, pol.xdr_peak_bytes_per_s / 1e9);
        std::fprintf(f, "[f5prof] VERDICT: %s (%s)\n", v.action, v.why);
    }
};

// fp16 K+V bytes streamed per token by SPE attention: 2 (K,V) * kv_dim * 2 B * positions, summed over layers,
// averaged over positions 1..pos_end.
inline double kv_stream_bytes_per_tok(uint32_t layers, uint32_t kv_dim, uint32_t pos_end) {
    return 2.0 * double(kv_dim) * 2.0 * double(layers) * (double(pos_end) + 1.0) / 2.0;
}

} // namespace pxvc
