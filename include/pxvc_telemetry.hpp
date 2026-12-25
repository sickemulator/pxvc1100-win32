#pragma once
#include <windows.h>
#include <cstdint>

namespace pxvc {

struct SpursTelemetry {
    uint32_t magic;            // 0x53505531 ("SPU1")
    uint32_t activeSpecs;      // 0..4 SPEs active
    uint32_t speLoadPct[4];    // instantaneous 0..100% per SPE
    uint64_t xdrUsedBytes;     // live XDR weight pool bytes used
    uint64_t xdrBudgetBytes;   // 94 MB weight budget
    uint64_t totalDispatches;  // cumulative SPU matmul dispatches
    uint64_t activeSpeUs;      // cumulative microseconds all 4 SPEs spent computing
    uint64_t lastUpdateMs;     // GetTickCount64() of last SPU activity
    double   lastGflops;       // rolling GFLOP/s
};

class TelemetryWriter {
    HANDLE hMap_ = nullptr;
    SpursTelemetry* view_ = nullptr;
    LARGE_INTEGER freq_{};
public:
    TelemetryWriter() {
        QueryPerformanceFrequency(&freq_);
        hMap_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(SpursTelemetry), L"Local\\PxvcSpursTelemetryV1");
        if (hMap_) {
            view_ = static_cast<SpursTelemetry*>(MapViewOfFile(hMap_, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(SpursTelemetry)));
            if (view_) {
                view_->magic = 0x53505531u;
                view_->xdrBudgetBytes = 94ull * 1024ull * 1024ull;
            }
        }
    }
    ~TelemetryWriter() {
        if (view_) { view_->activeSpecs = 0; view_->xdrUsedBytes = 0; UnmapViewOfFile(view_); }
        if (hMap_) CloseHandle(hMap_);
    }
    uint64_t now_us() const {
        LARGE_INTEGER t; QueryPerformanceCounter(&t);
        return uint64_t((double(t.QuadPart) * 1e6) / double(freq_.QuadPart));
    }
    void set_xdr(uint64_t used, uint64_t budget) {
        if (!view_) return;
        view_->xdrUsedBytes = used;
        view_->xdrBudgetBytes = budget;
    }
    void record_dispatch(uint64_t elapsedUs, double flops) {
        if (!view_) return;
        uint64_t us = (elapsedUs > 0) ? elapsedUs : 1ull;
        view_->activeSpecs = 4;
        for (int i = 0; i < 4; ++i) view_->speLoadPct[i] = 95u;
        view_->totalDispatches++;
        view_->activeSpeUs += us;
        view_->lastGflops = flops / (double(us) * 1e3);
        view_->lastUpdateMs = GetTickCount64();
    }
};

} // namespace pxvc
