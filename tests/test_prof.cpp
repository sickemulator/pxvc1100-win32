// Host-only unit test for include/pxvc_prof.hpp (no card needed).
// Build: g++ -std=c++17 -Iinclude tests/test_prof.cpp -o test_prof && ./test_prof
#include "../include/pxvc_prof.hpp"
#include <cmath>
#include <cstring>
#include <vector>
using namespace pxvc;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static void put_be(uint8_t* p, uint32_t v) { p[0] = uint8_t(v >> 24); p[1] = uint8_t(v >> 16); p[2] = uint8_t(v >> 8); p[3] = uint8_t(v); }

int main() {
    // down-counter deltas, incl. wrap through 0 and reload detection
    CHECK(dec_delta(1000u, 400u) == 600u);
    CHECK(dec_delta(5u, 0xFFFFFFFBu) == 10u);                       // wrapped once
    CHECK(dec_delta_sane(dec_delta(5u, 0xFFFFFFFBu)));
    CHECK(!dec_delta_sane(dec_delta(100u, 200u)));                  // counter went UP (reload) -> huge delta -> insane
    // KV budget numbers (binary units): SmolLM-135M, 30 layers, kv_dim 192, fp16
    const double perPos = 2.0 * 192 * 2 * 30;                        // 23040 B
    CHECK(perPos == 23040.0);
    CHECK(std::fabs(perPos * 512 / 1048576.0 - 11.25) < 1e-9);
    CHECK(std::fabs(perPos * 1024 / 1048576.0 - 22.5) < 1e-9);
    CHECK(std::fabs(perPos * 2048 / 1048576.0 - 45.0) < 1e-9);
    CHECK(std::fabs(kv_stream_bytes_per_tok(30, 192, 1023) - perPos * 512.0) < 1e-6);

    // stamps: 4 SPEs, max per phase, flags
    std::vector<uint8_t> stat(4 * 128, 0);
    for (int i = 0; i < 4; ++i) {
        uint8_t* s = stat.data() + i * 128;
        uint32_t tot = 0;
        for (int k = 0; k < kStampPhases; ++k) { uint32_t v = 1000u * (k + 1) + 10u * i; put_be(s + 4 * (kStampWord0 + k), v); tot += v; }
        put_be(s + 4 * kStampTotalWord, tot);
    }
    put_be(stat.data() + 2 * 128 + 4 * kStampFlagsWord, 1u);
    put_be(stat.data() + 3 * 128 + 4 * kStampFlagsWord, 2u);
    F5Prof p; p.add_stamps(stat.data(), 4);
    CHECK(p.stamp_calls == 1 && p.bad_stamps == 1 && p.barrier_timeouts == 1);
    CHECK(p.spe_ticks[0] == 1030u && p.spe_ticks[6] == 7030u);        // max over SPEs (i = 3)
    uint32_t s3 = 0; for (int k = 0; k < kStampPhases; ++k) s3 += 1000u * (k + 1) + 30u;
    CHECK(p.spe_total_ticks == s3);
    std::vector<uint8_t> none(4 * 128, 0); F5Prof q; q.add_stamps(none.data(), 4); CHECK(q.stamp_calls == 0);

    // verdict chain
    ProfPolicy pol;
    F5Prof v; v.calls = 100; v.polls = 450; v.tokens_hint = 3; v.total_ms = 100; v.tick_hz = 1e6; v.stamp_calls = 100;
    CHECK(v.decide(pol, 1e6, 3).tunePolling);                         // 4.5 polls/call
    v.polls = 200; v.tick_hz = 1e6; v.stamp_calls = 100; v.spe_ticks[0] = 100u * 1500u; v.spe_total_ticks = 100u * 1500u;  // 1.5 ms compute/call
    CHECK(v.decide(pol, 1e6, 3).aluDiet);
    v.spe_ticks[0] = 100u * 200u; v.spe_total_ticks = 100u * 200u;    // 0.2 ms/call
    v.xfer_up_ms = 20; v.poll_wait_ms = 60; v.xfer_dn_ms = 10; v.host_attn_ms = 30;   // wire 90, spe 20 -> 70% overhead
    CHECK(v.decide(pol, 1e6, 3).speAttention);                        // 10 ms/tok attn >> 2 x 0.078 ms floor
    v.host_attn_ms = 0.1;                                             // overhead high but attention trivial -> no
    CHECK(!v.decide(pol, 1e6, 3).speAttention);
    F5Prof u; u.calls = 10; u.polls = 20;                             // no stamps -> must not trigger anything
    CHECK(!u.decide(pol, 1e6, 3).speAttention && !u.decide(pol, 1e6, 3).aluDiet);
    v.host_attn_ms = 30; v.print(stdout, 3, 30, perPos * 512);
    std::printf(fails ? "test_prof: %d FAILED\n" : "test_prof: all passed\n", fails);
    return fails ? 1 : 0;
}
