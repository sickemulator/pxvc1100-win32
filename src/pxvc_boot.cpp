#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <fstream>

#define IOCTL_SPURS_BOOT  0x00222008
#define IOCTL_SPURS_STATE 0x00222010
#define IOCTL_SPURS_CACHE 0x00222020

#pragma pack(push, 1)
struct SpursCacheIn {
    uint64_t fwPtr;
    uint32_t fwSize;
    uint32_t flags;
};
#pragma pack(pop)

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::ifstream file("C:\\SpursEngine\\libexec\\leadtek\\spurs_engine.img", std::ios::binary | std::ios::ate);
    if (!file) { printf("Failed to open spurs_engine.img!\n"); return 1; }
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<uint8_t> fwBuf(size);
    file.read(reinterpret_cast<char*>(fwBuf.data()), size);

    const char* devPath = "\\\\?\\pci#ven_102f&dev_01ba&subsys_6688107d&rev_01#6&970b1e8&0&0020020b#{5c637fdc-8f9a-4e7a-9c1e-cb272fc1d2a0}";
    HANDLE hDev = CreateFileA(devPath, GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hDev == INVALID_HANDLE_VALUE) { printf("CreateFile failed: %lu\n", GetLastError()); return 1; }

    // Strip the 64-byte (0x40) header so SCP executes real firmware instructions!
    const size_t hdrSize = 0x40;
    SpursCacheIn cacheIn = {
        reinterpret_cast<uint64_t>(fwBuf.data() + hdrSize),
        static_cast<uint32_t>(fwBuf.size() - hdrSize),
        0x3
    };
    uint16_t cacheOut = 0xFFFF;
    DWORD bytesRet = 0;

    if (!DeviceIoControl(hDev, IOCTL_SPURS_CACHE, &cacheIn, sizeof(cacheIn), &cacheOut, sizeof(cacheOut), &bytesRet, nullptr)) {
        printf("CACHE IOCTL failed: %lu\n", GetLastError());
        CloseHandle(hDev);
        return 1;
    }
    printf("1. CACHE IOCTL (stripped 0x40 header + MSI) OK! cacheOut=0x%04X\n", cacheOut);

    uint32_t bootIn = 0;
    uint32_t bootOut[8] = {0};
    bytesRet = 0;
    printf("2. Calling BOOT IOCTL (0x00222008)...\n");

    BOOL ok = DeviceIoControl(hDev, IOCTL_SPURS_BOOT, &bootIn, sizeof(bootIn), bootOut, sizeof(bootOut), &bytesRet, nullptr);
    if (!ok) {
        printf("BOOT IOCTL failed: %lu (bytesRet=%lu)\n", GetLastError(), bytesRet);
    } else {
        printf("SUCCESS! PxVC1100 BOOTED! bytesRet=%lu\n", bytesRet);
        for (DWORD i = 0; i < bytesRet / 4; i++) {
            printf("  bootOut[%lu] = 0x%08X\n", i, bootOut[i]);
        }
    }

    uint32_t stateOut[6] = {0};
    if (DeviceIoControl(hDev, IOCTL_SPURS_STATE, nullptr, 0, stateOut, sizeof(stateOut), &bytesRet, nullptr)) {
        printf("3. LIVE STATE: state=%u, temp/clk=0x%X, d3_delay=%u, xdr=%u\n",
               stateOut[0], stateOut[1], stateOut[3], stateOut[4]);
    }

    CloseHandle(hDev);
    return 0;
}
