// src/pxvc_ioctl_bench.cpp
// g++ -O2 -std=c++20 -Iinclude src/pxvc_ioctl_bench.cpp -o pxvc_ioctl_bench.exe -lsetupapi
#include "../include/pxvc_transport.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
using namespace pxvc;

static double now_us() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return double(t.QuadPart) * 1e6 / double(f.QuadPart);
}

struct Res { double mean, mn; };

template <class F> static bool timeit(int n, F&& fn, Res& out) {
    if (fn() != 0) return false;                 // warm-up, fn returns the rc
    double sum = 0, mn = 1e30;
    for (int i = 0; i < n; ++i) {
        double t = now_us();
        int rc = fn();
        double d = now_us() - t;
        if (rc != 0) { std::printf("IOCTL rc=%d at iter %d, stopping\n", rc, i); return false; }
        if (d > 5000.0) { std::printf("slow call %.0f us at iter %d, stopping\n", d, i); return false; }
        sum += d; mn = std::min(mn, d);
        Sleep(1);                                 // pace well below engine rates
    }
    out = { sum / n, mn };
    return true;
}

int main() {
    Device dev;
    if (!dev.open() || !dev.boot_if_needed()) { std::printf("open/boot failed\n"); return 1; }
    SpursCmd conn{}; conn.op = SP3_SESSION_CONNECT; conn.len = 4;
    if (dev.cmd(conn) != 0) { std::printf("connect failed\n"); return 1; }

    constexpr uint32_t attr = SP3_SPE_MAPPED(SP3_R | SP3_W) | SP3_HOST(SP3_R | SP3_W | SP3_X);
    XdrBuffer buf;
    if (dev.alloc_xdr(1u << 20, attr, SP3_MAP_READ | SP3_MAP_WRITE, buf) != 0) {
        std::printf("alloc_xdr failed (is pxvc_server still running?)\n");
        return 1;
    }
    void* dma = _aligned_malloc(buf.size, XFER_ALIGN);
    std::memset(dma, 0, buf.size);

    const int N = 50;
    const uint32_t sizes[] = { 128, 512, 4096, 65536, 131072 };
    double rd[5]{}, wr[5]{};
    std::printf("%9s | %-22s | %-22s\n", "bytes", "write mean/min (us)", "read mean/min (us)");
    for (int i = 0; i < 5; ++i) {
        uint32_t sz = sizes[i];
        Res w{}, r{};
        if (!timeit(N, [&] { return dev.xfer(buf.mem, 0, dma, sz, true); }, w) ||
            !timeit(N, [&] { return dev.xfer(buf.mem, 0, dma, sz, false); }, r)) {
            break;
        }
        wr[i] = w.mean; rd[i] = r.mean;
        std::printf("%9u | %9.1f / %9.1f | %9.1f / %9.1f\n", sz, w.mean, w.mn, r.mean, r.mn);
    }

    if (wr[4] > wr[2] && rd[4] > rd[2]) {
        std::printf("fit bandwidth (4 KB -> 128 KB): write %.1f MB/s, read %.1f MB/s\n",
                    (sizes[4] - sizes[2]) / (wr[4] - wr[2]),
                    (sizes[4] - sizes[2]) / (rd[4] - rd[2]));
    }
    std::printf("fixed cost (128 B): write %.1f us, read %.1f us\n", wr[0], rd[0]);

    dev.free_xdr(buf);
    _aligned_free(dma);
    return 0;
}
