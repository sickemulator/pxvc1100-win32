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
    uint64_t seq;              // seqlock: odd = writing, even = committed snapshot
    uint64_t fused5Hits;       // cumulative op=5 FFN dispatches
    uint64_t layer5Hits;       // cumulative F5_LAYER dispatches
};

class TelemetryWriter {
    HANDLE hMap_ = nullptr;
    SpursTelemetry* view_ = nullptr;
    LARGE_INTEGER freq_{};
    uint64_t winStartUs_ = 0;
    uint64_t winBusyUs_  = 0;

    void begin_write() { if (view_) InterlockedIncrement64(reinterpret_cast<volatile LONG64*>(&view_->seq)); }
    void end_write()   { if (view_) InterlockedIncrement64(reinterpret_cast<volatile LONG64*>(&view_->seq)); }
public:
    TelemetryWriter() {
        QueryPerformanceFrequency(&freq_);
        hMap_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(SpursTelemetry), L"Local\\PxvcSpursTelemetryV1");
        if (hMap_) {
            view_ = static_cast<SpursTelemetry*>(MapViewOfFile(hMap_, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(SpursTelemetry)));
            if (view_) {
                begin_write();
                view_->magic = 0x53505531u;
                view_->xdrBudgetBytes = 94ull * 1024ull * 1024ull;
                end_write();
            }
        }
    }
    ~TelemetryWriter() {
        if (view_) {
            begin_write();
            view_->activeSpecs = 0; view_->xdrUsedBytes = 0;
            for (int i = 0; i < 4; ++i) view_->speLoadPct[i] = 0u;
            end_write();
            UnmapViewOfFile(view_);
        }
        if (hMap_) CloseHandle(hMap_);
    }
    uint64_t now_us() const {
        LARGE_INTEGER t; QueryPerformanceCounter(&t);
        return uint64_t((double(t.QuadPart) * 1e6) / double(freq_.QuadPart));
    }
    void set_xdr(uint64_t used, uint64_t budget) {
        if (!view_) return;
        begin_write();
        view_->xdrUsedBytes = used;
        view_->xdrBudgetBytes = budget;
        end_write();
    }
    void record_dispatch(uint64_t elapsedUs, double flops, uint32_t fusionMode = 0) {
        if (!view_) return;
        uint64_t now = now_us();
        uint64_t us  = (elapsedUs > 0) ? elapsedUs : 1ull;
        if (winStartUs_ == 0ull || now < winStartUs_) {
            winStartUs_ = (now >= us) ? (now - us) : 0ull;
            winBusyUs_  = 0ull;
        }
        winBusyUs_ += us;
        uint64_t span = now - winStartUs_;
        if (span < us) span = us;
        uint64_t pct = (winBusyUs_ * 100ull) / span;
        if (pct > 100ull) pct = 100ull;

        begin_write();
        view_->activeSpecs = 4;
        for (int i = 0; i < 4; ++i) view_->speLoadPct[i] = uint32_t(pct);
        if (span >= 250000ull) {
            winStartUs_ = now;
            winBusyUs_  = 0ull;
        }
        view_->totalDispatches++;
        if (fusionMode == 1u) view_->fused5Hits++;
        else if (fusionMode == 2u) view_->layer5Hits++;
        view_->activeSpeUs += us;
        view_->lastGflops = flops / (double(us) * 1e3);
        view_->lastUpdateMs = GetTickCount64();
        end_write();
    }
};

} // namespace pxvc
