#include "../include/pxvc_transport.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

using namespace pxvc;

static double now_ms() {
    static LARGE_INTEGER freq = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double(t.QuadPart) * 1000.0) / double(freq.QuadPart);
}

int main() {
    constexpr int NUM_SPE = 4;
    constexpr uint32_t LOOPS = 50000000u; // 50M iterations per SPE
    const char* elfPath = "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\multi_spe.elf";

    Device dev;
    if (!dev.open()) {
        std::printf("Failed to open PxVC1100 device (Win32 err=%lu)\n", GetLastError());
        return 1;
    }
    if (!dev.boot_if_needed()) {
        std::printf("Failed to boot SP3 runtime\n");
        return 1;
    }

    SpursCmd conn{};
    conn.op  = SP3_SESSION_CONNECT;
    conn.len = 4;
    int rc = dev.cmd(conn);
    std::printf("SP3_SESSION_CONNECT -> rc=%d (ver %u.%u.%u.%u)\n", rc,
                be32(conn.data), be32(conn.data + 4), be32(conn.data + 8), be32(conn.data + 12));
    if (rc != 0) return 1;

    // Load multi_spe.elf into XDR DRAM
    std::ifstream f(elfPath, std::ios::binary);
    if (!f) {
        std::printf("Cannot open ELF: %s\n", elfPath);
        return 1;
    }
    std::vector<uint8_t> elf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    XdrBuffer prog{};
    rc = dev.alloc_xdr(uint32_t(elf.size()),
                       SP3_SPE_MAPPED(SP3_R) | SP3_HOST(SP3_R | SP3_W | SP3_X),
                       SP3_MAP_READ, prog);
    if (rc != 0) {
        std::printf("ELF alloc_xdr failed -> rc=%d\n", rc);
        return 1;
    }

    void* elfDma = _aligned_malloc(prog.size, XFER_ALIGN);
    std::memset(elfDma, 0, prog.size);
    std::memcpy(elfDma, elf.data(), elf.size());
    rc = dev.xfer(prog.mem, 0, elfDma, prog.size, true);
    _aligned_free(elfDma);
    if (rc != 0) { dev.free_xdr(prog); return 1; }

    // Allocate 4096-byte XDR buffer (4 x 128-byte worker slots)
    constexpr uint32_t ioSize = 4096;
    XdrBuffer io{};
    rc = dev.alloc_xdr(ioSize,
                       SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X),
                       SP3_MAP_READ | SP3_MAP_WRITE, io);
    if (rc != 0) { dev.free_xdr(prog); return 1; }

    void* ioDma = _aligned_malloc(ioSize, XFER_ALIGN);
    std::memset(ioDma, 0, ioSize);
    dev.xfer(io.mem, 0, ioDma, ioSize, true);

    // Create 4 SP3 threads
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
        rc = dev.cmd(tCreate);
        threads[i] = be32(tCreate.data);
        std::printf("Created worker %d -> rc=%d, thread=0x%x\n", i, rc, threads[i]);
        if (rc != 0) return 1;
    }

    // Launch all 4 threads NON-BLOCKING (blocking = 0)
    double t0 = now_ms();
    for (int i = 0; i < NUM_SPE; ++i) {
        SpursCmd tRun{};
        tRun.op  = SP3_THREAD_RESUME;
        tRun.len = 0x50;
        put_be32(tRun.data + 0x00, threads[i]);
        put_be32(tRun.data + 0x04, 0);               // non-blocking!
        put_be32(tRun.data + 0x08, 0xFFFFFFFFu);
        put_be32(tRun.data + 0x1c, 0x30);
        put_be32(tRun.data + 0x24, io.ea + i * 128); // r3 word 1: slot EA low
        put_be32(tRun.data + 0x28, uint32_t(i));     // r3 word 2: worker_id
        put_be32(tRun.data + 0x2c, LOOPS);           // r3 word 3: loop count
        rc = dev.cmd(tRun);
        if (rc != 0) {
            std::printf("Failed to resume thread %d -> rc=%d\n", i, rc);
            return 1;
        }
    }
    double tLaunch = now_ms() - t0;

    // Wait for all 4 threads via SP3_THREAD_WAIT (0x25)
    bool allOk = true;
    for (int i = 0; i < NUM_SPE; ++i) {
        SpursCmd tWait{};
        tWait.op  = SP3_THREAD_WAIT;
        tWait.len = 4;
        put_be32(tWait.data + 0x00, threads[i]);
        rc = dev.cmd(tWait);
        uint32_t stopCode = be32(tWait.data + 0x10) >> 16;
        uint32_t reason   = be32(tWait.data + 0x18);
        std::printf("Worker %d finished -> rc=%d, reason=%u, stop_code=0x%04x\n",
                    i, rc, reason, stopCode);
        if (rc != 0 || stopCode != 0x2042) allOk = false;
    }
    double tTotal = now_ms() - t0;
    std::printf("All 4 SPEs completed in %.2f ms (dispatch overhead: %.2f ms)\n", tTotal, tLaunch);

    // Read back all 4 worker slots from XDR DRAM
    std::memset(ioDma, 0, ioSize);
    dev.xfer(io.mem, 0, ioDma, ioSize, false);
    for (int i = 0; i < NUM_SPE; ++i) {
        const uint8_t* slot = static_cast<const uint8_t*>(ioDma) + i * 128;
        uint32_t magic   = be32(slot + 0);
        uint32_t id      = be32(slot + 4);
        uint32_t decTick = be32(slot + 8);
        uint32_t acc0    = be32(slot + 12);
        std::printf("  Slot %d: magic=0x%08x, id=%u, dec_ticks=%u, acc0=%u (expected %u)\n",
                    i, magic, id, decTick, acc0, uint32_t(i) + LOOPS);
        if (magic != (0xCAFE0000u | uint32_t(i)) || acc0 != (uint32_t(i) + LOOPS)) allOk = false;
    }

    // Cleanup
    for (int i = 0; i < NUM_SPE; ++i) {
        dev.cmd_words(SP3_THREAD_DELETE, &threads[i], 1, 4);
    }
    dev.free_xdr(io);
    dev.free_xdr(prog);
    _aligned_free(ioDma);

    return allOk ? 0 : 1;
}
