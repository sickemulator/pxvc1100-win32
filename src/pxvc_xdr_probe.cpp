#include "../include/pxvc_transport.hpp"
#include <cstdio>

using namespace pxvc;

int main() {
    Device dev;
    if (!dev.open() || !dev.boot_if_needed()) {
        std::printf("PxVC1100 open/boot failed\n");
        return 1;
    }
    SpursCmd conn{}; conn.op = SP3_SESSION_CONNECT; conn.len = 4;
    if (dev.cmd(conn) != 0) {
        std::printf("SP3_SESSION_CONNECT failed\n");
        return 1;
    }

    constexpr uint32_t wAttr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
    uint32_t maxOkMB = 0;
    uint32_t maxOkBytes = 0;

    std::printf("Probing contiguous XDR DRAM limit on WinFast PxVC1100...\n");
    for (uint32_t mb = 64; mb <= 96; ++mb) {
        uint32_t sz = mb * 1024u * 1024u;
        XdrBuffer buf{};
        int rc = dev.alloc_xdr(sz, wAttr, SP3_MAP_READ | SP3_MAP_WRITE, buf);
        if (rc == 0) {
            std::printf("  %2u MB (%9u bytes) -> OK (ea=0x%08X)\n", mb, sz, buf.ea);
            maxOkMB = mb;
            maxOkBytes = sz;
            dev.free_xdr(buf);
        } else {
            std::printf("  %2u MB (%9u bytes) -> LIMIT REACHED (rc=%d)\n", mb, sz, rc);
            break;
        }
    }

    // Fine-grain 256 KB step above maxOkMB
    if (maxOkMB > 0) {
        for (uint32_t kb = 256; kb <= 1024; kb += 256) {
            uint32_t sz = maxOkBytes + kb * 1024u;
            XdrBuffer buf{};
            int rc = dev.alloc_xdr(sz, wAttr, SP3_MAP_READ | SP3_MAP_WRITE, buf);
            if (rc == 0) {
                std::printf("  %.2f MB (%9u bytes) -> OK\n", double(sz) / (1024.0 * 1024.0), sz);
                maxOkBytes = sz;
                dev.free_xdr(buf);
            } else {
                std::printf("  %.2f MB (%9u bytes) -> LIMIT REACHED (rc=%d)\n", double(sz) / (1024.0 * 1024.0), sz, rc);
                break;
            }
        }
    }

    std::printf("\nExact maximum contiguous XDR allocation: %.2f MB (%u bytes)\n",
                double(maxOkBytes) / (1024.0 * 1024.0), maxOkBytes);
    std::printf("Recommended safe weight arena cap (-0.50 MB pool overhead): %.2f MB\n",
                double(maxOkBytes - 512u * 1024u) / (1024.0 * 1024.0));
    SpursCmd disc{}; disc.op = SP3_SESSION_DISCONNECT; disc.len = 4; dev.cmd(disc);
    return 0;
}
