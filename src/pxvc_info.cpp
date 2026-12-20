#include <windows.h>
#include <cstdint>
#include <cstdio>

int main() {
    const char* devPath = "\\\\?\\pci#ven_102f&dev_01ba&subsys_6688107d&rev_01#6&970b1e8&0&0020020b#{5c637fdc-8f9a-4e7a-9c1e-cb272fc1d2a0}";
    HANDLE hDev = CreateFileA(devPath, GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hDev == INVALID_HANDLE_VALUE) {
        printf("CreateFile failed: %lu\n", GetLastError());
        return 1;
    }

    uint32_t outBuf[16] = {0};
    DWORD bytesRet = 0;

    // Test 0x00222010 (24-byte output buffer)
    BOOL ok = DeviceIoControl(hDev, 0x00222010, nullptr, 0, outBuf, 64, &bytesRet, nullptr);
    printf("IOCTL 0x00222010: ok=%d err=%lu bytesRet=%lu\n", ok, ok ? 0 : GetLastError(), bytesRet);
    for (DWORD i = 0; i < bytesRet / 4; i++) {
        printf("  out[%lu] = 0x%08X\n", i, outBuf[i]);
    }

    // Also test 0x00222000 (first IOCTL in switch table)
    bytesRet = 0;
    ok = DeviceIoControl(hDev, 0x00222000, nullptr, 0, outBuf, 64, &bytesRet, nullptr);
    printf("IOCTL 0x00222000: ok=%d err=%lu bytesRet=%lu\n", ok, ok ? 0 : GetLastError(), bytesRet);
    for (DWORD i = 0; i < bytesRet / 4; i++) {
        printf("  out[%lu] = 0x%08X\n", i, outBuf[i]);
    }

    CloseHandle(hDev);
    return 0;
}
