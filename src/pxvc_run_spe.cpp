#include "../include/pxvc_transport.hpp"

int main(int argc, char** argv) {
    const char* elfPath = (argc > 1)
        ? argv[1]
        : "C:\\SpursEngine\\Projects\\pxvc1100-win32\\spu\\hello_spe.elf";

    std::ifstream f(elfPath, std::ios::binary);
    if (!f) {
        std::printf("Cannot open SPU ELF: %s\n", elfPath);
        return 1;
    }
    std::vector<uint8_t> elf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    pxvc::Device dev;
    if (!dev.open()) {
        std::printf("Failed to open PxVC1100 device (err=%lu)\n", GetLastError());
        return 1;
    }

    if (!dev.boot_if_needed()) {
        std::printf("Failed to boot SP3 firmware\n");
        return 1;
    }

    // 1. Connect SP3 session
    pxvc::SpursCmd conn{};
    conn.op  = pxvc::SP3_SESSION_CONNECT;
    conn.len = 4;
    int rc = dev.cmd(conn);
    std::printf("SP3_SESSION_CONNECT -> rc=%d (ver %u.%u.%u.%u)\n", rc,
                pxvc::be32(conn.data), pxvc::be32(conn.data + 4),
                pxvc::be32(conn.data + 8), pxvc::be32(conn.data + 12));
    if (rc != 0) return 1;

    // 2. Load SPU ELF into XDR DRAM (0x800E = SPE_MAPPED(R) | HOST(R|W|X))
    pxvc::XdrBuffer prog{};
    rc = dev.alloc_xdr(uint32_t(elf.size()), 0x800E, pxvc::SP3_MAP_READ, prog);
    if (rc != 0) {
        std::printf("ELF alloc_xdr failed: rc=%d\n", rc);
        return 1;
    }

    void* elf_dma = _aligned_malloc(prog.size, pxvc::XFER_ALIGN);
    std::memset(elf_dma, 0, prog.size);
    std::memcpy(elf_dma, elf.data(), elf.size());
    rc = dev.xfer(prog.mem, 0, elf_dma, prog.size, true);
    _aligned_free(elf_dma);
    std::printf("ELF loaded -> rc=%d, mem=0x%x, ea=0x%x (%u bytes)\n", rc, prog.mem, prog.ea, prog.size);
    if (rc != 0) { dev.free_xdr(prog); return 1; }

    // 3. Allocate 4096-byte XDR I/O buffer (0xC00E = SPE_MAPPED(R|W) | HOST(R|W|X))
    pxvc::XdrBuffer io{};
    rc = dev.alloc_xdr(4096, 0xC00E, pxvc::SP3_MAP_READ | pxvc::SP3_MAP_WRITE, io);
    if (rc != 0) {
        std::printf("IO alloc_xdr failed: rc=%d\n", rc);
        dev.free_xdr(prog);
        return 1;
    }

    void* io_dma = _aligned_malloc(io.size, pxvc::XFER_ALIGN);
    std::memset(io_dma, 0, io.size);
    pxvc::put_be32(static_cast<uint8_t*>(io_dma) + 0,  0x00000001u);
    pxvc::put_be32(static_cast<uint8_t*>(io_dma) + 4,  10u);
    pxvc::put_be32(static_cast<uint8_t*>(io_dma) + 8,  20u);
    pxvc::put_be32(static_cast<uint8_t*>(io_dma) + 12, 30u);
    rc = dev.xfer(io.mem, 0, io_dma, io.size, true);
    std::printf("Seed DMA -> rc=%d, mem=0x%x, ea=0x%x\n", rc, io.mem, io.ea);

    // 4. Create SP3 thread & execute blocking on SPE
    pxvc::SpursCmd tCreate{};
    tCreate.op  = pxvc::SP3_THREAD_CREATE;
    tCreate.len = 0xa0;
    pxvc::put_be32(tCreate.data + 0x00, 0x0E); // SP3_HOST(R|W|X)
    pxvc::put_be32(tCreate.data + 0x1c, 12);
    pxvc::put_be32(tCreate.data + 0x20, prog.ea);
    pxvc::put_be32(tCreate.data + 0x24, prog.size);
    pxvc::put_be32(tCreate.data + 0x28, 0);
    rc = dev.cmd(tCreate);
    uint32_t thread = pxvc::be32(tCreate.data);
    std::printf("Thread create -> rc=%d, thread=0x%x\n", rc, thread);

    pxvc::SpursCmd tRun{};
    tRun.op  = pxvc::SP3_THREAD_RESUME;
    tRun.len = 0x20 + 0x30;
    pxvc::put_be32(tRun.data + 0x00, thread);
    pxvc::put_be32(tRun.data + 0x04, 1);           // blocking
    pxvc::put_be32(tRun.data + 0x08, 0xFFFFFFFFu);
    pxvc::put_be32(tRun.data + 0x1c, 0x30);
    pxvc::put_be32(tRun.data + 0x24, io.ea);       // r3 word 1: EA low
    pxvc::put_be32(tRun.data + 0x28, io.size);     // r3 word 2: buffer size
    rc = dev.cmd(tRun);

    uint32_t spu_status = pxvc::be32(tRun.data + 0x10);
    uint32_t stop_code  = spu_status >> 16;
    std::printf("Thread stopped -> rc=%d, reason=%u, stop_code=0x%04x, npc=0x%x\n",
                rc, pxvc::be32(tRun.data + 0x18), stop_code, pxvc::be32(tRun.data + 0x14));

    // 5. Read back result vector
    std::memset(io_dma, 0, io.size);
    dev.xfer(io.mem, 0, io_dma, io.size, false);
    uint32_t r0 = pxvc::be32(static_cast<uint8_t*>(io_dma) + 0);
    uint32_t r1 = pxvc::be32(static_cast<uint8_t*>(io_dma) + 4);
    uint32_t r2 = pxvc::be32(static_cast<uint8_t*>(io_dma) + 8);
    uint32_t r3 = pxvc::be32(static_cast<uint8_t*>(io_dma) + 12);
    std::printf("Result vector: { 0x%08x, %u, %u, %u }\n", r0, r1, r2, r3);

    // 6. Clean up all SP3 resources
    dev.cmd_words(pxvc::SP3_THREAD_DELETE, &thread, 1, 4);
    dev.free_xdr(io);
    dev.free_xdr(prog);
    _aligned_free(io_dma);

    return (r0 == 0x13370001u && r1 == 11 && r2 == 22 && r3 == 33 && stop_code == 0x2042) ? 0 : 1;
}
