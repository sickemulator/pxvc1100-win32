#include "pxvc_transport.hpp"
#include <cstdint>
#include <cstdio>

namespace {

constexpr DWORD IOCTL_SPURS_BOOT_CODE       = 0x00222008;
constexpr DWORD IOCTL_SPURS_STATE_CODE      = 0x00222010;
constexpr DWORD IOCTL_SPURS_LOAD_CACHE_CODE = 0x00222020;

void dump_ioctl(pxvc::Device& dev, DWORD code, DWORD expectedBytes) {
    alignas(16) uint32_t outBuf[16]{};
    DWORD bytesRet = 0;

    std::lock_guard<std::mutex> lk(dev.ioMutex);
    const BOOL ok = DeviceIoControl(
        dev.h, code, nullptr, 0,
        outBuf, sizeof(outBuf), &bytesRet, nullptr);
    const DWORD err = ok ? ERROR_SUCCESS : GetLastError();

    std::printf("IOCTL 0x%08lX: ok=%d err=%lu bytesRet=%lu (expected<=%lu)\n",
                code, ok ? 1 : 0, err, bytesRet, expectedBytes);
    if (!ok) {
        return;
    }

    const DWORD words = bytesRet / sizeof(uint32_t);
    for (DWORD i = 0; i < words; ++i) {
        std::printf("  out[%lu] = 0x%08X\n", i, outBuf[i]);
    }
    if (bytesRet % sizeof(uint32_t) != 0) {
        std::printf("  (trailing %lu unaligned bytes)\n", bytesRet % sizeof(uint32_t));
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* fwPath = (argc > 1)
        ? argv[1]
        : "C:\\SpursEngine\\libexec\\leadtek\\spurs_engine.img";

    pxvc::Device dev;
    if (!dev.open(0)) {
        std::printf("Failed to open PXVC1100 device (err=%lu)\n", GetLastError());
        return 1;
    }

    dump_ioctl(dev, IOCTL_SPURS_STATE_CODE, 24);
    if (!dev.boot_if_needed(fwPath)) {
        std::printf("boot_if_needed failed for %s (err=%lu)\n", fwPath, GetLastError());
        return 1;
    }

    std::printf("SP3 runtime ready.\n");
    dump_ioctl(dev, IOCTL_SPURS_STATE_CODE, 24);
    dump_ioctl(dev, IOCTL_SPURS_BOOT_CODE, 32);
    return 0;
}
