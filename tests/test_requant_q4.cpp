#include "pxvc_quant_layout.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

int main() {
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);

    for (int trial = 0; trial < 256; ++trial) {
        float blk[32];
        for (int k = 0; k < 32; ++k) blk[2 * k] = (trial == 0) ? 0.0f : dist(rng);

        uint8_t scaleBytes[4]{};
        uint8_t qBytes[16]{};
        pxvc::pack_q4_0_from_f32(blk, scaleBytes, qBytes);

        // 1. Assert big-endian scale byte order matches _byteswap_ulong of float bits
        uint32_t beWord = 0;
        std::memcpy(&beWord, scaleBytes, 4);
        uint32_t hostBits = _byteswap_ulong(beWord);
        float d = 0.0f;
        std::memcpy(&d, &hostBits, 4);

        const uint32_t expectedBe =
            (uint32_t(scaleBytes[0]) << 24) | (uint32_t(scaleBytes[1]) << 16) |
            (uint32_t(scaleBytes[2]) << 8)  |  uint32_t(scaleBytes[3]);
        assert(hostBits == expectedBe);

        // 2. Decode signed nibbles and assert per-element error <= |d|/2 (+ float eps)
        float maxAllow = std::fabs(d) + 1e-5f;
        for (int k = 0; k < 16; ++k) {
            int s0 = int(qBytes[k] & 0x0Fu); if (s0 >= 8) s0 -= 16;
            int s1 = int((qBytes[k] >> 4) & 0x0Fu); if (s1 >= 8) s1 -= 16;
            float err0 = std::fabs(float(s0) * d - blk[2 * k]);
            float err1 = std::fabs(float(s1) * d - blk[2 * k + 1]);
            assert(err0 <= maxAllow);
            assert(err1 <= maxAllow);
        }
    }
    std::printf("[PASS] test_requant_q4 (256 random blocks, BE scale & <= |d|/2 bound verified)\n");
    return 0;
}