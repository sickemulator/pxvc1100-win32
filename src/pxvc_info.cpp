#include <windows.h>
#include <setupapi.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

// {5c637fdc-8f9a-4e7a-9c1e-cb272fc1d2a0}
constexpr GUID GUID_PXVC1100_IFACE = {
    0x5c637fdc, 0x8f9a, 0x4e7a,
    {0x9c, 0x1e, 0xcb, 0x27, 0x2f, 0xc1, 0xd2, 0xa0}
};

constexpr DWORD IOCTL_PXVC_SWITCH_0   = 0x00222000;
constexpr DWORD IOCTL_PXVC_INFO_24    = 0x00222010;

HANDLE open_first_pxvc_device() {
    HDEVINFO set = SetupDiGetClassDevsA(
        &GUID_PXVC1100_IFACE, nullptr, nullptr,
        DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
    if (set == INVALID_HANDLE_VALUE) {
        std::printf("SetupDiGetClassDevs failed: %lu\n", GetLastError());
        return INVALID_HANDLE_VALUE;
    }

    SP_DEVICE_INTERFACE_DATA ifData{};
    ifData.cbSize = sizeof(ifData);

    HANDLE hDev = INVALID_HANDLE_VALUE;
    if (SetupDiEnumDeviceInterfaces(set, nullptr, &GUID_PXVC1100_IFACE, 0, &ifData)) {
        DWORD reqSize = 0;
        SetupDiGetDeviceInterfaceDetailA(set, &ifData, nullptr, 0, &reqSize, nullptr);
        if (reqSize > 0) {
            auto* detail = static_cast<PSP_DEVICE_INTERFACE_DETAIL_DATA_A>(std::malloc(reqSize));
            if (detail) {
                detail->cbSize = sizeof(*detail);
                if (SetupDiGetDeviceInterfaceDetailA(set, &ifData, detail, reqSize, nullptr, nullptr)) {
                    std::printf("Opening: %s\n", detail->DevicePath);
                    hDev = CreateFileA(
                        detail->DevicePath,
                        GENERIC_READ | GENERIC_WRITE,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                        nullptr,
                        OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL,
                        nullptr);
                    if (hDev == INVALID_HANDLE_VALUE) {
                        std::printf("CreateFile failed: %lu\n", GetLastError());
                    }
                }
                std::free(detail);
            }
        }
    } else {
        std::printf("No PXVC1100 interface found: %lu\n", GetLastError());
    }

    SetupDiDestroyDeviceInfoList(set);
    return hDev;
}

void probe_ioctl(HANDLE hDev, DWORD code, DWORD expectedBytes) {
    alignas(16) uint32_t outBuf[16]{};
    DWORD bytesRet = 0;

    const BOOL ok = DeviceIoControl(
        hDev, code, nullptr, 0,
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

int main() {
    HANDLE hDev = open_first_pxvc_device();
    if (hDev == INVALID_HANDLE_VALUE) {
        return 1;
    }

    probe_ioctl(hDev, IOCTL_PXVC_INFO_24, 24);
    probe_ioctl(hDev, IOCTL_PXVC_SWITCH_0, sizeof(uint32_t) * 16);

    CloseHandle(hDev);
    return 0;
}