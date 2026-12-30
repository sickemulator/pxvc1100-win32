#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <setupapi.h>
#include <initguid.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

DEFINE_GUID(GUID_DEVINTERFACE_PXVC1100,
    0x5c637fdc, 0x8f9a, 0x4e7a, 0x9c, 0x1e, 0xcb, 0x27, 0x2f, 0xc1, 0xd2, 0xa0);

namespace pxvc {

// Verified PxVC1100.sys IOCTLs
constexpr DWORD IOCTL_SPURS_OPEN       = 0x00222000;
constexpr DWORD IOCTL_SPURS_CLOSE      = 0x00222004;
constexpr DWORD IOCTL_SPURS_BOOT       = 0x00222008;
constexpr DWORD IOCTL_SPURS_INFO       = 0x0022200C;
constexpr DWORD IOCTL_SPURS_STATE      = 0x00222010;
constexpr DWORD IOCTL_SPURS_CMD        = 0x00222014; // EvtIoInCallerContext (0x3A8 bytes)
constexpr DWORD IOCTL_SPURS_GET_CACHE  = 0x0022201C;
constexpr DWORD IOCTL_SPURS_LOAD_CACHE = 0x00222020;
constexpr DWORD IOCTL_SPURS_XFER       = 0x00222034; // EvtIoInCallerContext (0x3B8 bytes)

constexpr size_t   SPURS_CMD_DATA_SIZE = 0x380;
constexpr uint32_t XFER_ALIGN          = 128u;
constexpr uint32_t XDR_TOTAL_BYTES     = 128u * 1024u * 1024u;
constexpr uint32_t XDR_RUNTIME_RESERVE = 4u * 1024u * 1024u;
constexpr uint32_t XDR_BUDGET_BYTES    = 94u * 1024u * 1024u;
constexpr uint32_t XDR_STAGING_BYTES   = 1u * 1024u * 1024u;

enum Sp3Op : uint16_t {
    SP3_SESSION_CONNECT = 0x00,
    SP3_SESSION_DISCONNECT = 0x01, // verify against spursengine-linux
    SP3_VERSION         = 0x07,
    SP3_OBJECT_DELETE   = 0x0b,
    SP3_DATA_TRANSFER_R = 0x0f,
    SP3_MEMORY_CREATE   = 0x10,
    SP3_MEMORY_MAP      = 0x15,
    SP3_MEMORY_UNMAP    = 0x16,
    SP3_THREAD_CREATE   = 0x20,
    SP3_THREAD_DELETE   = 0x23,
    SP3_THREAD_RESUME   = 0x24,
    SP3_THREAD_WAIT     = 0x25,
};

constexpr uint32_t SP3_R = 8, SP3_W = 4, SP3_X = 2;
constexpr uint32_t SP3_HOST(uint32_t a)       { return a; }
constexpr uint32_t SP3_SPE_MAPPED(uint32_t a) { return a << 12; }
constexpr uint32_t SP3_MAP_READ  = 0x10;
constexpr uint32_t SP3_MAP_WRITE = 0x20;

#pragma pack(push, 1)
struct SpursCmd {
    uint16_t spd_status;
    uint16_t op;
    uint16_t status;
    uint16_t len;
    uint32_t sdata[8];
    uint8_t  data[SPURS_CMD_DATA_SIZE];
};
static_assert(sizeof(SpursCmd) == 0x3A8, "SpursCmd must be 0x3A8 bytes");

struct SpursXfer {
    uint64_t addr;
    uint32_t size;
    uint32_t dir;
    SpursCmd cmd;
};
static_assert(sizeof(SpursXfer) == 0x3B8, "SpursXfer must be 0x3B8 bytes");
#pragma pack(pop)

inline uint32_t be32(const void* p) {
    const auto* b = static_cast<const uint8_t*>(p);
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
}

inline void put_be32(void* p, uint32_t v) {
    auto* b = static_cast<uint8_t*>(p);
    b[0] = uint8_t(v >> 24);
    b[1] = uint8_t(v >> 16);
    b[2] = uint8_t(v >> 8);
    b[3] = uint8_t(v);
}

struct XdrBuffer {
    uint32_t mem  = 0;
    uint32_t ea   = 0;
    uint32_t size = 0;
};

inline std::string resolve_firmware(const std::string& explicitPath = "");

class Device {
public:
    HANDLE h = INVALID_HANDLE_VALUE;
    HANDLE sessionMutex = nullptr;
    bool claimSession = true;
    bool ownsMutex = false;
    mutable std::mutex ioMutex;
    uint32_t xdrAllocatedBytes = 0;

    ~Device() { close(); }

    bool open(DWORD deviceIndex = 0) {
        std::lock_guard<std::mutex> lk(ioMutex);
        if (claimSession && !ownsMutex) {
            if (!sessionMutex) sessionMutex = CreateMutexA(nullptr, FALSE, "Local\\PxVC1100_ActiveSession");
            if (!sessionMutex) return false;
            DWORD wr = WaitForSingleObject(sessionMutex, 0);
            if (wr != WAIT_OBJECT_0 && wr != WAIT_ABANDONED) {
                CloseHandle(sessionMutex); sessionMutex = nullptr;
                return false;
            }
            ownsMutex = true;
        }
        // 1. Optional environment variable override for custom setups
        DWORD envLen = GetEnvironmentVariableA("PXVC_DEVICE_PATH", nullptr, 0);
        if (envLen > 1) {
            std::string envPath(envLen, '\0');
            if (GetEnvironmentVariableA("PXVC_DEVICE_PATH", envPath.data(), envLen) == envLen - 1) {
                h = CreateFileA(envPath.c_str(), GENERIC_READ | GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (h != INVALID_HANDLE_VALUE) return true;
            }
        }

        // 2. Dynamic PnP enumeration via GUID_DEVINTERFACE_PXVC1100
        HDEVINFO devInfo = SetupDiGetClassDevsA(
            &GUID_DEVINTERFACE_PXVC1100, nullptr, nullptr,
            DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
        if (devInfo == INVALID_HANDLE_VALUE) return false;

        SP_DEVICE_INTERFACE_DATA ifData{};
        ifData.cbSize = sizeof(ifData);
        if (!SetupDiEnumDeviceInterfaces(devInfo, nullptr, &GUID_DEVINTERFACE_PXVC1100, deviceIndex, &ifData)) {
            SetupDiDestroyDeviceInfoList(devInfo);
            return false;
        }

        DWORD reqSize = 0;
        SetupDiGetDeviceInterfaceDetailA(devInfo, &ifData, nullptr, 0, &reqSize, nullptr);
        if (reqSize == 0) {
            SetupDiDestroyDeviceInfoList(devInfo);
            return false;
        }

        std::vector<uint8_t> detailBuf(reqSize);
        auto* detail = reinterpret_cast<SP_DEVICE_INTERFACE_DETAIL_DATA_A*>(detailBuf.data());
        detail->cbSize = sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_A);

        if (SetupDiGetDeviceInterfaceDetailA(devInfo, &ifData, detail, reqSize, nullptr, nullptr)) {
            h = CreateFileA(detail->DevicePath, GENERIC_READ | GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        }
        SetupDiDestroyDeviceInfoList(devInfo);
        if (h == INVALID_HANDLE_VALUE) {
            if (sessionMutex && ownsMutex) { ReleaseMutex(sessionMutex); ownsMutex = false; }
            return false;
        }
        return true;
    }


    void close() {
        std::lock_guard<std::mutex> lk(ioMutex);
        if (h != INVALID_HANDLE_VALUE) {
            DWORD bytes = 0;
            DeviceIoControl(h, IOCTL_SPURS_CLOSE, nullptr, 0, nullptr, 0, &bytes, nullptr);
            CloseHandle(h);
            h = INVALID_HANDLE_VALUE;
        }
        if (sessionMutex) {
            if (ownsMutex) { ReleaseMutex(sessionMutex); ownsMutex = false; }
            CloseHandle(sessionMutex);
            sessionMutex = nullptr;
        }
        xdrAllocatedBytes = 0;
    }

    int cmd(SpursCmd& c) {
        std::lock_guard<std::mutex> lk(ioMutex);
        DWORD bytes = 0;
        if (!DeviceIoControl(h, IOCTL_SPURS_CMD, &c, sizeof(c), &c, sizeof(c), &bytes, nullptr)) {
            return -int(GetLastError());
        }
        return c.status & 0xFF;
    }

    int cmd_words(uint16_t op, const uint32_t* w, size_t n, uint16_t len, uint32_t* out = nullptr) {
        if (n * 4u > SPURS_CMD_DATA_SIZE) return -ERROR_INSUFFICIENT_BUFFER;
        SpursCmd c{};
        c.op  = op;
        c.len = len;
        for (size_t i = 0; i < n; ++i) put_be32(c.data + 4 * i, w[i]);
        int rc = cmd(c);
        if (rc == 0 && out) *out = be32(c.data);
        return rc;
    }

    int xfer(uint32_t mem, uint32_t offset, void* aligned_buf, uint32_t size, bool to_card) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(aligned_buf);
        if (!aligned_buf || (addr % XFER_ALIGN) != 0 || (offset % XFER_ALIGN) != 0 || (size % XFER_ALIGN) != 0) return -ERROR_INVALID_PARAMETER;
        SpursXfer x{};
        x.addr    = addr;
        x.size    = size;
        x.dir     = to_card ? 1u : 0u;
        x.cmd.op  = SP3_DATA_TRANSFER_R;
        x.cmd.len = 0x24;
        const uint32_t w[9] = { to_card ? 1u : 2u, mem, offset, 0, 0, 0, size, 0, 0 };
        for (int i = 0; i < 9; ++i) put_be32(x.cmd.data + 4 * i, w[i]);
        std::lock_guard<std::mutex> lk(ioMutex);

        DWORD bytes = 0;
        if (!DeviceIoControl(h, IOCTL_SPURS_XFER, &x, sizeof(x), &x, sizeof(x), &bytes, nullptr)) {
            return -int(GetLastError());
        }
        return x.cmd.status & 0xFF;
    }

    bool boot_if_needed(const char* fw_path = nullptr) {
        // Test if SP3 runtime is already alive before re-uploading firmware
        SpursCmd probe{};
        probe.op  = SP3_VERSION;
        probe.len = 4;
        if (cmd(probe) == 0 && be32(probe.data) != 0) {
            return true;
        }

        std::string resolvedFw = (fw_path && fw_path[0] != '\0') ? std::string(fw_path) : resolve_firmware();
        std::ifstream fw(resolvedFw, std::ios::binary | std::ios::ate);
        if (!fw) return false;
        std::streamsize sz = fw.tellg();
        if (sz <= 0x40) return false;
        fw.seekg(0);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        fw.read(reinterpret_cast<char*>(buf.data()), sz);

        #pragma pack(push, 1)
        struct { uint64_t ptr; uint32_t size; uint32_t flags; } cacheIn = {
            reinterpret_cast<uint64_t>(buf.data() + 0x40),
            static_cast<uint32_t>(buf.size() - 0x40u),
            0x3
        };
        #pragma pack(pop)

        uint16_t cacheOut = 0xFFFF;
        DWORD bytes = 0;
        std::lock_guard<std::mutex> lk(ioMutex);
        if (!DeviceIoControl(h, IOCTL_SPURS_LOAD_CACHE, &cacheIn, sizeof(cacheIn),
                             &cacheOut, sizeof(cacheOut), &bytes, nullptr)) {
            return false;
        }

        uint32_t bootIn = 0, bootOut[8]{};
        return DeviceIoControl(h, IOCTL_SPURS_BOOT, &bootIn, sizeof(bootIn),
                               bootOut, sizeof(bootOut), &bytes, nullptr) != FALSE;
    }

    int alloc_xdr(uint32_t size, uint32_t attr, uint32_t map_flags, XdrBuffer& out) {
        if (size == 0u || size > UINT32_MAX - (XFER_ALIGN - 1u)) return -ERROR_INVALID_PARAMETER;
        uint32_t aligned = (size + XFER_ALIGN - 1u) & ~(XFER_ALIGN - 1u);
        if (aligned > XDR_BUDGET_BYTES || xdrAllocatedBytes > XDR_BUDGET_BYTES - aligned) return -ERROR_OUTOFMEMORY;
        uint32_t create_w[5] = { attr, 0, 0, aligned, 0 };
        int rc = cmd_words(SP3_MEMORY_CREATE, create_w, 5, 0x14, &out.mem);
        if (rc != 0) return rc;

        uint32_t map_w[6] = { out.mem, 0, aligned, 0, 0, map_flags };
        rc = cmd_words(SP3_MEMORY_MAP, map_w, 6, 0x18, &out.ea);
        if (rc != 0) {
            cmd_words(SP3_OBJECT_DELETE, &out.mem, 1, 4);
            out.mem = 0;
            return rc;
        }
        out.size = aligned;
        xdrAllocatedBytes += aligned;
        return 0;
    }

    void free_xdr(XdrBuffer& buf) {
        if (buf.ea) {
            uint32_t unmap_w[2] = { buf.ea, 0 };
            cmd_words(SP3_MEMORY_UNMAP, unmap_w, 2, 8);
            buf.ea = 0;
        }
        if (buf.mem) {
            cmd_words(SP3_OBJECT_DELETE, &buf.mem, 1, 4);
            buf.mem = 0;
        }
        if (buf.size <= xdrAllocatedBytes) xdrAllocatedBytes -= buf.size; else xdrAllocatedBytes = 0;
        buf.size = 0;
    }
};

inline std::string resolve_asset(const std::string& explicitPath, const char* envVar, const char* subDir, const char* fileName) {
    auto exists = [](const std::string& p) -> bool {
        if (p.empty()) return false;
        std::ifstream f(p, std::ios::binary);
        return f.good();
    };
    if (exists(explicitPath)) return explicitPath;
    if (envVar) {
        if (const char* ev = std::getenv(envVar)) {
            if (exists(ev)) return ev;
        }
    }
    char exeBuf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameA(nullptr, exeBuf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        std::string exeDir(exeBuf, len);
        size_t slash = exeDir.find_last_of("\\/");
        if (slash != std::string::npos) {
            exeDir.resize(slash);
            if (subDir && subDir[0] != '\0') {
                std::string candSub = exeDir + "\\" + subDir + "\\" + fileName;
                if (exists(candSub)) return candSub;
            }
            std::string candFlat = exeDir + "\\" + fileName;
            if (exists(candFlat)) return candFlat;
        }
    }
    if (subDir && subDir[0] != '\0') {
        std::string relSub = std::string(subDir) + "\\" + fileName;
        if (exists(relSub)) return relSub;
        return relSub;
    }
    return fileName;
}

inline std::string resolve_firmware(const std::string& explicitPath = "") {
    std::string found = resolve_asset(explicitPath, "SPURS_FW_PATH", "firmware", "spurs_engine.img");
    std::ifstream f(found, std::ios::binary);
    if (f.good()) return found;
    const char* sysDrive = std::getenv("SystemDrive");
    std::string root = (sysDrive && sysDrive[0] != '\0') ? std::string(sysDrive) : std::string("C:");
    return root + "\\SpursEngine\\libexec\\leadtek\\spurs_engine.img";
}
} // namespace pxvc
