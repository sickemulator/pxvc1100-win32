#include "../include/pxvc_transport.hpp"
#include "../include/pxvc_telemetry.hpp"
#include <shellapi.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <string>
#include <vector>
#include <thread>

using namespace pxvc;

namespace {

constexpr UINT WM_PROBE_DONE = WM_APP + 3;
constexpr UINT WM_TRAYICON     = WM_APP + 1;
constexpr UINT WM_WAKE_DONE    = WM_APP + 2;
constexpr UINT ID_TIMER_POLL   = 1001;
constexpr UINT IDM_WAKE        = 2001;
constexpr UINT IDM_TELEMETRY   = 2002;
constexpr UINT IDM_COPY_SNAP   = 2003;
constexpr UINT IDM_PAUSE_POLL  = 2004;
constexpr UINT IDM_EXIT        = 2005;

constexpr uint32_t kTelemetryMagic = 0x53505531u;
constexpr uint64_t kStaleMs        = 500ull;
constexpr uint64_t kNoticeTtlMs    = 3000ull;

enum class CardState { Offline, Standby, Alive, Busy };

struct TelemetrySnapshot {
    bool     mapped          = false;
    bool     fresh           = false;
    uint64_t ageMs           = 0;
    uint32_t activeSpecs     = 0;
    uint32_t speLoad[4]{};
    uint32_t avgLoadPct      = 0;
    double   xdrMb           = 0.0;
    double   budgetMb        = double(XDR_BUDGET_BYTES) / (1024.0 * 1024.0);
    uint64_t totalDispatches = 0;
    uint64_t fused5Hits      = 0;
    uint64_t layer5Hits      = 0;
    uint64_t activeSpeUs     = 0;
    double   gflops          = 0.0;
};

struct HudGdiCache {
    UINT     dpi        = 96;
    HFONT    hFontTitle = nullptr;
    HFONT    hFontBody  = nullptr;
    HFONT    hFontMono  = nullptr;
    HBRUSH   hBg        = nullptr;
    HBRUSH   hTrack     = nullptr;
    HBRUSH   hBorder    = nullptr;
    HBRUSH   hSpeFill   = nullptr;
    HBRUSH   hXdrFill   = nullptr;

    void destroy() {
        if (hFontTitle) { DeleteObject(hFontTitle); hFontTitle = nullptr; }
        if (hFontBody)  { DeleteObject(hFontBody);  hFontBody  = nullptr; }
        if (hFontMono)  { DeleteObject(hFontMono);  hFontMono  = nullptr; }
        if (hBg)        { DeleteObject(hBg);        hBg        = nullptr; }
        if (hTrack)     { DeleteObject(hTrack);     hTrack     = nullptr; }
        if (hBorder)    { DeleteObject(hBorder);    hBorder    = nullptr; }
        if (hSpeFill)   { DeleteObject(hSpeFill);   hSpeFill   = nullptr; }
        if (hXdrFill)   { DeleteObject(hXdrFill);   hXdrFill   = nullptr; }
        dpi = 0;
    }

    void ensure(HWND hw) {
        UINT curDpi = 96;
        if (HMODULE user32 = GetModuleHandleW(L"user32.dll")) {
            using GetDpiFn = UINT(WINAPI*)(HWND);
            auto fn = reinterpret_cast<GetDpiFn>(GetProcAddress(user32, "GetDpiForWindow"));
            if (fn) curDpi = fn(hw);
        }
        if (curDpi == 0) curDpi = 96;
        if (dpi == curDpi && hFontTitle) return;
        destroy();
        dpi = curDpi;

        auto scaled = [&](int px) { return MulDiv(px, int(dpi), 96); };
        hFontTitle = CreateFontW(-scaled(14), 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
        hFontBody  = CreateFontW(-scaled(12), 0, 0, 0, FW_NORMAL,   0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
        hFontMono  = CreateFontW(-scaled(12), 0, 0, 0, FW_MEDIUM,   0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Consolas");
        hBg        = CreateSolidBrush(RGB(17, 21, 27));
        hTrack     = CreateSolidBrush(RGB(38, 46, 58));
        hBorder    = CreateSolidBrush(RGB(56, 68, 86));
        hSpeFill   = CreateSolidBrush(RGB(40, 180, 240));
        hXdrFill   = CreateSolidBrush(RGB(235, 175, 45));
    }
};

NOTIFYICONDATAW    g_nid{};
HICON              g_icoGreen = nullptr, g_icoCyan = nullptr, g_icoAmber = nullptr, g_icoRed = nullptr;
UINT               g_wmTaskbarCreated = 0;
CardState          g_lastState = CardState::Offline;
TelemetrySnapshot  g_lastSnap{};
HWND               g_hudWnd = nullptr;
HudGdiCache        g_hudGdi{};
bool               g_pollPaused = false;
std::atomic<bool>  g_wakeInFlight{false};
std::atomic<bool>  g_probeInFlight{false};
std::atomic<int>   g_probedState{int(CardState::Standby)};
std::atomic<bool>  g_closing{false};
std::wstring       g_wakeNotice;
uint64_t           g_wakeNoticeUntilMs = 0;

void set_notice(const wchar_t* msg) {
    g_wakeNotice = msg;
    g_wakeNoticeUntilMs = GetTickCount64() + kNoticeTtlMs;
}
COLORREF state_accent(CardState st) {
    switch (st) {
    case CardState::Alive:   return RGB(40, 210, 90);
    case CardState::Busy:    return RGB(40, 180, 240);
    case CardState::Standby: return RGB(240, 180, 30);
    default:                 return RGB(220, 50, 50);
    }
}

HICON state_icon(CardState st, bool freshTelemetry) {
    switch (st) {
    case CardState::Alive:   return g_icoGreen;
    case CardState::Busy:    return freshTelemetry ? g_icoCyan : g_icoAmber;
    case CardState::Standby: return g_icoAmber;
    default:                 return g_icoRed;
    }
}

HICON make_spurs_chip_icon(COLORREF coreFill, int sizePx = 16) {
    sizePx = std::clamp(sizePx, 16, 32);
    HDC hdc = GetDC(nullptr);
    BITMAPV5HEADER bi{};
    bi.bV5Size = sizeof(bi); bi.bV5Width = sizePx; bi.bV5Height = -sizePx; bi.bV5Planes = 1; bi.bV5BitCount = 32;
    bi.bV5Compression = BI_BITFIELDS; bi.bV5RedMask = 0x00FF0000; bi.bV5GreenMask = 0x0000FF00; bi.bV5BlueMask = 0x000000FF; bi.bV5AlphaMask = 0xFF000000;
    uint32_t* px = nullptr;
    HBITMAP hColor = CreateDIBSection(hdc, reinterpret_cast<BITMAPINFO*>(&bi), DIB_RGB_COLORS, reinterpret_cast<void**>(&px), nullptr, 0);
    HBITMAP hMask  = CreateBitmap(sizePx, sizePx, 1, 1, nullptr);
    ReleaseDC(nullptr, hdc);
    if (!hColor || !hMask || !px) { if (hColor) DeleteObject(hColor); if (hMask) DeleteObject(hMask); return nullptr; }

    const uint32_t cCore = 0xFF000000u | (uint32_t(GetRValue(coreFill)) << 16) | (uint32_t(GetGValue(coreFill)) << 8) | uint32_t(GetBValue(coreFill));
    const uint32_t cBody = 0xFF1C2026u, cBorder = 0xFF5A6577u, cPin = 0xFFD4AF37u;
    const int margin = std::max(2, sizePx / 8), chipMin = margin, chipMax = sizePx - 1 - margin, span = std::max(1, chipMax - chipMin - 1);
    const int coreA0 = chipMin + 1 + span / 5, coreA1 = chipMin + 1 + (span * 2) / 5, coreB0 = chipMin + 1 + (span * 3) / 5, coreB1 = chipMin + 1 + (span * 4) / 5;

    for (int y = 0; y < sizePx; ++y) {
        for (int x = 0; x < sizePx; ++x) {
            uint32_t col = 0x00000000u;
            bool inChip = (x >= chipMin && x <= chipMax && y >= chipMin && y <= chipMax);
            if (!inChip) {
                bool pinX = (x == chipMin + span / 4 || x == chipMin + span / 2 || x == chipMax - span / 4);
                bool pinY = (y == chipMin + span / 4 || y == chipMin + span / 2 || y == chipMax - span / 4);
                if (((y == margin - 1 || y == chipMax + 1) && pinX) || ((x == margin - 1 || x == chipMax + 1) && pinY)) col = cPin;
            } else if (x == chipMin || x == chipMax || y == chipMin || y == chipMax) {
                col = cBorder;
            } else {
                bool speX = (x >= coreA0 && x <= coreA1) || (x >= coreB0 && x <= coreB1);
                bool speY = (y >= coreA0 && y <= coreA1) || (y >= coreB0 && y <= coreB1);
                col = (speX && speY) ? cCore : cBody;
            }
            px[y * sizePx + x] = col;
        }
    }
    ICONINFO ii{ TRUE, 0, 0, hMask, hColor };
    HICON ico = CreateIconIndirect(&ii);
    DeleteObject(hColor); DeleteObject(hMask);
    return ico;
}

TelemetrySnapshot read_live_telemetry() {
    TelemetrySnapshot out{};
    out.budgetMb = double(XDR_BUDGET_BYTES) / (1024.0 * 1024.0);
    HANDLE h = OpenFileMappingW(FILE_MAP_READ, FALSE, L"Local\\PxvcSpursTelemetryV1");
    if (!h) return out;

    const auto* v = static_cast<const volatile SpursTelemetry*>(MapViewOfFile(h, FILE_MAP_READ, 0, 0, sizeof(SpursTelemetry)));
    if (!v) { CloseHandle(h); return out; }

    SpursTelemetry s{};
    for (int attempt = 0; attempt < 5; ++attempt) {
        uint64_t seq0 = v->seq;
        MemoryBarrier();
        if (seq0 & 1ull) continue;
        std::memcpy(&s, const_cast<const SpursTelemetry*>(v), sizeof(s));
        MemoryBarrier();
        if (seq0 == v->seq && s.magic == kTelemetryMagic) { out.mapped = true; break; }
    }
    UnmapViewOfFile(const_cast<const SpursTelemetry*>(v));
    CloseHandle(h);
    if (!out.mapped) return out;

    out.activeSpecs     = s.activeSpecs;
    out.xdrMb           = double(s.xdrUsedBytes) / (1024.0 * 1024.0);
    out.budgetMb        = (s.xdrBudgetBytes > 0) ? (double(s.xdrBudgetBytes) / (1024.0 * 1024.0)) : out.budgetMb;
    out.totalDispatches = s.totalDispatches;
    out.fused5Hits      = s.fused5Hits;
    out.layer5Hits      = s.layer5Hits;
    out.activeSpeUs     = s.activeSpeUs;

    const uint64_t nowMs = GetTickCount64();
    if (s.lastUpdateMs != 0 && nowMs >= s.lastUpdateMs) {
        out.ageMs = nowMs - s.lastUpdateMs;
        out.fresh = (out.ageMs <= kStaleMs);
    }
    if (out.fresh) {
        uint64_t sum = 0;
        for (int i = 0; i < 4; ++i) {
            uint32_t p = std::min<uint32_t>(100u, s.speLoadPct[i]);
            out.speLoad[i] = p; sum += p;
        }
        out.avgLoadPct = uint32_t(sum / 4u);
        out.gflops     = s.lastGflops;
    }
    return out;
}

HICON load_or_tint_tray_icon(HINSTANCE hInst, COLORREF tintFill) {
    const int cx = std::max(16, GetSystemMetrics(SM_CXSMICON));
    const int cy = std::max(16, GetSystemMetrics(SM_CYSMICON));
    HICON base = static_cast<HICON>(LoadImageW(hInst, MAKEINTRESOURCEW(101), IMAGE_ICON, cx, cy, LR_DEFAULTCOLOR));
    if (!base) return make_spurs_chip_icon(tintFill, cx);

    ICONINFO ii{};
    if (!GetIconInfo(base, &ii)) { DestroyIcon(base); return make_spurs_chip_icon(tintFill, cx); }
    BITMAP bm{};
    GetObjectW(ii.hbmColor, sizeof(bm), &bm);
    const int w = bm.bmWidth, h = bm.bmHeight;
    if (w <= 0 || h <= 0) {
        if (ii.hbmColor) DeleteObject(ii.hbmColor);
        if (ii.hbmMask)  DeleteObject(ii.hbmMask);
        DestroyIcon(base);
        return make_spurs_chip_icon(tintFill, cx);
    }

    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = w; bi.bmiHeader.biHeight = -h;
    bi.bmiHeader.biPlanes = 1; bi.bmiHeader.biBitCount = 32; bi.bmiHeader.biCompression = BI_RGB;
    std::vector<uint32_t> px(size_t(w) * size_t(h), 0);
    HDC hdc = GetDC(nullptr);
    GetDIBits(hdc, ii.hbmColor, 0, UINT(h), px.data(), &bi, DIB_RGB_COLORS);
    ReleaseDC(nullptr, hdc);

    // Subtle status badge dot in bottom-right quadrant while preserving pxvc_tray.ico artwork
    const int rBadge = std::max(2, w / 5);
    const int bx0 = w - rBadge * 2 - 1, by0 = h - rBadge * 2 - 1;
    const uint32_t cDot = 0xFF000000u | (uint32_t(GetRValue(tintFill)) << 16) | (uint32_t(GetGValue(tintFill)) << 8) | uint32_t(GetBValue(tintFill));
    const uint32_t cRim = 0xFF10141Au;
    for (int y = by0 - 1; y < h; ++y) {
        for (int x = bx0 - 1; x < w; ++x) {
            if (x < 0 || y < 0) continue;
            bool rim = (x == bx0 - 1 || x == w - 1 || y == by0 - 1 || y == h - 1);
            px[size_t(y) * size_t(w) + size_t(x)] = rim ? cRim : cDot;
        }
    }

    SetDIBits(nullptr, ii.hbmColor, 0, UINT(h), px.data(), &bi, DIB_RGB_COLORS);
    HICON out = CreateIconIndirect(&ii);
    if (ii.hbmColor) DeleteObject(ii.hbmColor);
    if (ii.hbmMask)  DeleteObject(ii.hbmMask);
    DestroyIcon(base);
    return out ? out : make_spurs_chip_icon(tintFill, cx);
}

CardState probe_card() {
    Device dev;
    dev.claimSession = false;
    if (!dev.open()) return (GetLastError() == ERROR_SHARING_VIOLATION) ? CardState::Busy : CardState::Offline;
    SpursCmd probe{}; probe.op = SP3_VERSION; probe.len = 4;
    return (dev.cmd(probe) == 0 && be32(probe.data) != 0) ? CardState::Alive : CardState::Standby;
}
std::wstring format_snapshot_text(CardState st, const TelemetrySnapshot& snap) {
    const wchar_t* stName = (st == CardState::Alive) ? L"Alive" : (st == CardState::Busy) ? L"Busy" : (st == CardState::Standby) ? L"Standby" : L"Offline";
    wchar_t buf[420];
    swprintf_s(buf, L"PxVC1100 state=%s spes=%u spe=[%u,%u,%u,%u] avg=%u%% xdr=%.1f/%.0fMB disp=%llu f5=%llu l5=%llu spe_us=%llu gflops=%.1f fresh=%s age_ms=%llu",
               stName, snap.activeSpecs, snap.speLoad[0], snap.speLoad[1], snap.speLoad[2], snap.speLoad[3], snap.avgLoadPct,
               snap.xdrMb, snap.budgetMb, static_cast<unsigned long long>(snap.totalDispatches),
               static_cast<unsigned long long>(snap.fused5Hits), static_cast<unsigned long long>(snap.layer5Hits),
               static_cast<unsigned long long>(snap.activeSpeUs), snap.gflops, snap.fresh ? L"yes" : L"stale", static_cast<unsigned long long>(snap.ageMs));
    return buf;
}

void copy_to_clipboard(HWND hwnd, const std::wstring& text) {
    if (!OpenClipboard(hwnd)) return;
    EmptyClipboard();
    const size_t bytes = (text.size() + 1) * sizeof(wchar_t);
    if (HGLOBAL hMem = GlobalAlloc(GMEM_MOVEABLE, bytes)) {
        if (void* dst = GlobalLock(hMem)) { std::memcpy(dst, text.c_str(), bytes); GlobalUnlock(hMem); SetClipboardData(CF_UNICODETEXT, hMem); }
        else GlobalFree(hMem);
    }
    CloseClipboard();
}

void trigger_async_probe(HWND hwnd) {
    if (g_closing.load() || g_probeInFlight.exchange(true)) return;
    std::thread([hwnd]() {
        CardState st = probe_card();
        g_probedState.store(int(st));
        g_probeInFlight.store(false);
        if (!g_closing.load() && IsWindow(hwnd)) PostMessageW(hwnd, WM_PROBE_DONE, 0, 0);
    }).detach();
}

void update_tray(HWND hwnd, bool reAdd = false, bool scheduleProbe = true) {
    if (!g_wakeNotice.empty() && GetTickCount64() >= g_wakeNoticeUntilMs) g_wakeNotice.clear();
    if (scheduleProbe) trigger_async_probe(hwnd);
    TelemetrySnapshot snap = read_live_telemetry();
    CardState st = static_cast<CardState>(g_probedState.load());
    if (snap.mapped && snap.fresh && st != CardState::Busy) st = CardState::Busy;
    g_lastState = st; g_lastSnap = snap;

    g_nid.cbSize = sizeof(g_nid); g_nid.hWnd = hwnd; g_nid.uID = 1;
    g_nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP; g_nid.uCallbackMessage = WM_TRAYICON;
    g_nid.hIcon  = state_icon(st, snap.fresh);

    if (st == CardState::Alive) {
        if (snap.mapped) swprintf_s(g_nid.szTip, L"PxVC1100: Ready | XDR %.1f/%.0f MB | D:%llu%s", snap.xdrMb, snap.budgetMb, static_cast<unsigned long long>(snap.totalDispatches), snap.fresh ? L"" : L" (stale)");
        else wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Alive (4 SPEs @ 1.5 GHz, Ready)");
    } else if (st == CardState::Busy) {
        if (snap.mapped && snap.fresh) swprintf_s(g_nid.szTip, L"PxVC1100: Active | SPE %u%% | XDR %.1f/%.0f MB | %.1f GF/s", snap.avgLoadPct, snap.xdrMb, snap.budgetMb, snap.gflops);
        else if (snap.mapped) swprintf_s(g_nid.szTip, L"PxVC1100: Busy (stale %.1fs) | XDR %.1f/%.0f MB", double(snap.ageMs) / 1000.0, snap.xdrMb, snap.budgetMb);
        else wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Active (Inference Session Running)");
    } else if (st == CardState::Standby) {
        wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Standby (Firmware Unbooted)");
    } else {
        wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Offline / Not Detected");
    }
    Shell_NotifyIconW(reAdd ? NIM_ADD : NIM_MODIFY, &g_nid);
}

void draw_bar(HDC hdc, const RECT& r, int pct, HBRUSH fillBrush, HBRUSH trackBrush, HBRUSH borderBrush) {
    FillRect(hdc, &r, trackBrush);
    pct = std::clamp(pct, 0, 100);
    if (pct > 0) { RECT fill = r; fill.right = r.left + ((r.right - r.left) * pct) / 100; FillRect(hdc, &fill, fillBrush); }
    FrameRect(hdc, &r, borderBrush);
}

LRESULT CALLBACK HudProc(HWND hw, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CLOSE: case WM_RBUTTONUP: ShowWindow(hw, SW_HIDE); return 0;
    case WM_SETCURSOR: if (LOWORD(lp) == HTCLIENT) { SetCursor(LoadCursorW(nullptr, MAKEINTRESOURCEW(32512))); return TRUE; } break;
    case WM_DPICHANGED: {
        const RECT* nr = reinterpret_cast<const RECT*>(lp);
        SetWindowPos(hw, nullptr, nr->left, nr->top, nr->right - nr->left, nr->bottom - nr->top, SWP_NOZORDER | SWP_NOACTIVATE);
        InvalidateRect(hw, nullptr, FALSE);
        return 0;
    }
    case WM_LBUTTONDOWN: {
        g_hudGdi.ensure(hw);
        RECT rc{}; GetClientRect(hw, &rc);
        const int x = LOWORD(lp), y = HIWORD(lp), closeW = MulDiv(24, int(g_hudGdi.dpi), 96);
        if (x >= rc.right - closeW - MulDiv(6, int(g_hudGdi.dpi), 96) && y <= closeW + MulDiv(8, int(g_hudGdi.dpi), 96)) { ShowWindow(hw, SW_HIDE); return 0; }
        SendMessageW(hw, WM_NCLBUTTONDOWN, HTCAPTION, 0);
        return 0;
    }
    case WM_PAINT: {
        g_hudGdi.ensure(hw);
        const int dpi = int(g_hudGdi.dpi);
        auto S = [&](int px) { return MulDiv(px, dpi, 96); };
        PAINTSTRUCT ps{}; HDC screenDc = BeginPaint(hw, &ps);
        RECT rc{}; GetClientRect(hw, &rc);
        HDC hdc = CreateCompatibleDC(screenDc);
        HBITMAP hBmp = CreateCompatibleBitmap(screenDc, std::max<LONG>(1, rc.right), std::max<LONG>(1, rc.bottom));
        HGDIOBJ oldBmp = SelectObject(hdc, hBmp);

        FillRect(hdc, &rc, g_hudGdi.hBg);
        HBRUSH accent = CreateSolidBrush(state_accent(g_lastState));
        RECT stripe{0, 0, rc.right, S(3)}; FillRect(hdc, &stripe, accent); DeleteObject(accent);
        FrameRect(hdc, &rc, g_hudGdi.hBorder);

        SetBkMode(hdc, TRANSPARENT);
        HGDIOBJ oldFont = SelectObject(hdc, g_hudGdi.hFontTitle);
        SetTextColor(hdc, RGB(235, 240, 248));
        const TelemetrySnapshot& snap = g_lastSnap;
        wchar_t hdr[144];
        if (snap.fresh) swprintf_s(hdr, L"PxVC1100 | %.1f GF/s | D:%llu F5:%llu L5:%llu", snap.gflops, static_cast<unsigned long long>(snap.totalDispatches), static_cast<unsigned long long>(snap.fused5Hits), static_cast<unsigned long long>(snap.layer5Hits));
        else if (snap.mapped) swprintf_s(hdr, L"PxVC1100 | STALE %.1fs | D:%llu", double(snap.ageMs) / 1000.0, static_cast<unsigned long long>(snap.totalDispatches));
        else wcscpy_s(hdr, L"PxVC1100 | NO TELEMETRY");
        TextOutW(hdc, S(12), S(10), hdr, int(wcslen(hdr)));
        SetTextColor(hdc, RGB(175, 186, 202));
        TextOutW(hdc, rc.right - S(22), S(10), L"X", 1);

        SelectObject(hdc, g_hudGdi.hFontMono);
        for (int i = 0; i < 4; ++i) {
            const int y = S(36 + i * 24);
            wchar_t lbl[32]; swprintf_s(lbl, L"SPE %d  %3u%%", i, snap.speLoad[i]);
            SetTextColor(hdc, RGB(215, 224, 236)); TextOutW(hdc, S(12), y, lbl, int(wcslen(lbl)));
            RECT bar{S(104), y + S(2), rc.right - S(12), y + S(16)};
            draw_bar(hdc, bar, int(snap.speLoad[i]), g_hudGdi.hSpeFill, g_hudGdi.hTrack, g_hudGdi.hBorder);
        }
        const int yx = S(136);
        wchar_t xlbl[64]; swprintf_s(xlbl, L"XDR %.1f/%.0f MB", snap.xdrMb, snap.budgetMb);
        SetTextColor(hdc, RGB(230, 210, 165)); TextOutW(hdc, S(12), yx, xlbl, int(wcslen(xlbl)));
        const int xPct = (snap.budgetMb > 0.0) ? int(std::min(100.0, (snap.xdrMb * 100.0) / snap.budgetMb)) : 0;
        RECT xbar{S(136), yx + S(2), rc.right - S(12), yx + S(16)};
        draw_bar(hdc, xbar, xPct, g_hudGdi.hXdrFill, g_hudGdi.hTrack, g_hudGdi.hBorder);

        SelectObject(hdc, g_hudGdi.hFontBody);
        SetTextColor(hdc, RGB(145, 158, 176));
        const wchar_t* foot = g_wakeInFlight.load() ? L"Waking firmware..." : (!g_wakeNotice.empty() ? g_wakeNotice.c_str() : (g_pollPaused ? L"Polling paused (RMB menu)" : L"DBL-CLK: HUD | RMB: menu"));
        TextOutW(hdc, S(12), rc.bottom - S(22), foot, int(wcslen(foot)));

        BitBlt(screenDc, 0, 0, rc.right, rc.bottom, hdc, 0, 0, SRCCOPY);
        SelectObject(hdc, oldFont); SelectObject(hdc, oldBmp);
        DeleteObject(hBmp); DeleteDC(hdc);
        EndPaint(hw, &ps);
        return 0;
    }
    case WM_DESTROY: g_hudGdi.destroy(); return 0;
    }
    return DefWindowProcW(hw, msg, wp, lp);
}
void show_context_menu(HWND hwnd) {
    POINT pt{}; GetCursorPos(&pt);
    HMENU hMenu = CreatePopupMenu();
    const wchar_t* hdr = (g_lastState == CardState::Alive) ? L"Status: Alive (4x SPE @ 1.5 GHz, Ready)" : (g_lastState == CardState::Busy) ? L"Status: Active (Inference Session)" : (g_lastState == CardState::Standby) ? L"Status: Standby (Firmware Unbooted)" : L"Status: Offline";
    AppendMenuW(hMenu, MF_STRING | MF_DISABLED, 0, hdr);
    AppendMenuW(hMenu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(hMenu, MF_STRING | (g_wakeInFlight.load() ? MF_GRAYED : 0), IDM_WAKE, g_wakeInFlight.load() ? L"Waking Firmware..." : L"Wake / Boot Firmware Now");

    wchar_t tbuf[200];
    if (g_lastSnap.mapped) swprintf_s(tbuf, L"HUD: SPE [%u,%u,%u,%u]%% | XDR %.1f/%.0f MB | F5:%llu L5:%llu%s", g_lastSnap.speLoad[0], g_lastSnap.speLoad[1], g_lastSnap.speLoad[2], g_lastSnap.speLoad[3], g_lastSnap.xdrMb, g_lastSnap.budgetMb, static_cast<unsigned long long>(g_lastSnap.fused5Hits), static_cast<unsigned long long>(g_lastSnap.layer5Hits), g_lastSnap.fresh ? L"" : L" [STALE]");
    else wcscpy_s(tbuf, L"HUD: No Active Telemetry");
    AppendMenuW(hMenu, MF_STRING, IDM_TELEMETRY, tbuf);
    AppendMenuW(hMenu, MF_STRING, IDM_COPY_SNAP, L"Copy Snapshot to Clipboard");
    AppendMenuW(hMenu, MF_STRING | (g_pollPaused ? MF_CHECKED : 0), IDM_PAUSE_POLL, L"Pause Polling");
    AppendMenuW(hMenu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(hMenu, MF_STRING, IDM_EXIT, L"Exit Tray Monitor");

    SetForegroundWindow(hwnd);
    TrackPopupMenu(hMenu, TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, nullptr);
    DestroyMenu(hMenu);
}

void ensure_hud_window(HWND parent) {
    if (g_hudWnd && IsWindow(g_hudWnd)) return;
    WNDCLASSW hc{}; hc.lpfnWndProc = HudProc; hc.hInstance = GetModuleHandleW(nullptr); hc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512)); hc.lpszClassName = L"PxvcHudClass";
    RegisterClassW(&hc);
    UINT sysDpi = 96;
    if (HDC sdc = GetDC(nullptr)) { sysDpi = UINT(GetDeviceCaps(sdc, LOGPIXELSX)); ReleaseDC(nullptr, sdc); }
    if (sysDpi == 0) sysDpi = 96;
    RECT wa{}; SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    const int w = MulDiv(360, int(sysDpi), 96), h = MulDiv(186, int(sysDpi), 96);
    g_hudWnd = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, hc.lpszClassName, L"PxVC1100 SPE & XDR Monitor", WS_POPUP, wa.right - w - 12, wa.bottom - h - 12, w, h, parent, nullptr, hc.hInstance, nullptr);
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (msg == g_wmTaskbarCreated && g_wmTaskbarCreated != 0) { update_tray(hwnd, true); return 0; }
    switch (msg) {
    case WM_CREATE: {
        g_wmTaskbarCreated = RegisterWindowMessageW(L"TaskbarCreated");
        HINSTANCE hi = GetModuleHandleW(nullptr); g_icoGreen = load_or_tint_tray_icon(hi, RGB(40, 210, 90)); g_icoCyan = load_or_tint_tray_icon(hi, RGB(40, 180, 240));
        g_icoAmber = load_or_tint_tray_icon(hi, RGB(240, 180, 30)); g_icoRed  = load_or_tint_tray_icon(hi, RGB(220, 50, 50));
        g_nid.cbSize = sizeof(g_nid); g_nid.hWnd = hwnd; g_nid.uID = 1; g_nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP; g_nid.uCallbackMessage = WM_TRAYICON;
        g_nid.hIcon = g_icoAmber ? g_icoAmber : LoadIconW(nullptr, MAKEINTRESOURCEW(32512));
        wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Probing...");
        Shell_NotifyIconW(NIM_ADD, &g_nid);
        update_tray(hwnd, false);
        SetTimer(hwnd, ID_TIMER_POLL, 500, nullptr);
        return 0;
    }
    case WM_TIMER:
        if (wParam == ID_TIMER_POLL && !g_pollPaused) { update_tray(hwnd, false); if (g_hudWnd && IsWindowVisible(g_hudWnd)) InvalidateRect(g_hudWnd, nullptr, FALSE); }
        return 0;
    case WM_TRAYICON:
        if (lParam == WM_RBUTTONUP || lParam == WM_CONTEXTMENU) show_context_menu(hwnd);
        else if (lParam == WM_LBUTTONDBLCLK) SendMessageW(hwnd, WM_COMMAND, IDM_TELEMETRY, 0);
        return 0;
    case WM_PROBE_DONE:
        update_tray(hwnd, false, false);
        if (g_hudWnd && IsWindowVisible(g_hudWnd)) InvalidateRect(g_hudWnd, nullptr, FALSE);
        return 0;
    case WM_WAKE_DONE:
        g_wakeInFlight.store(false);
        set_notice((wParam != 0) ? L"Wake succeeded" : L"Wake failed or busy");
        update_tray(hwnd, false);
        if (g_hudWnd && IsWindowVisible(g_hudWnd)) InvalidateRect(g_hudWnd, nullptr, FALSE);
        return 0;
    case WM_COMMAND:
        switch (LOWORD(wParam)) {
        case IDM_WAKE:
            if (g_wakeInFlight.exchange(true)) break;
            set_notice(L"Waking firmware...");
            std::thread([hwnd]() {
                bool ok = false; Device dev;
                if (dev.open()) ok = dev.boot_if_needed();
                if (!g_closing.load() && IsWindow(hwnd)) PostMessageW(hwnd, WM_WAKE_DONE, ok ? 1 : 0, 0);
            }).detach();
            break;
        case IDM_TELEMETRY:
            ensure_hud_window(hwnd);
            if (g_hudWnd) { const bool show = !IsWindowVisible(g_hudWnd); ShowWindow(g_hudWnd, show ? SW_SHOWNOACTIVATE : SW_HIDE); if (show) InvalidateRect(g_hudWnd, nullptr, FALSE); }
            break;
        case IDM_COPY_SNAP:
            copy_to_clipboard(hwnd, format_snapshot_text(g_lastState, g_lastSnap));
            set_notice(L"Snapshot copied");
            if (g_hudWnd && IsWindowVisible(g_hudWnd)) InvalidateRect(g_hudWnd, nullptr, FALSE);
            break;
        case IDM_PAUSE_POLL:
            g_pollPaused = !g_pollPaused;
            if (!g_pollPaused) update_tray(hwnd, false);
            break;
        case IDM_EXIT:
            DestroyWindow(hwnd);
            break;
        }
        return 0;
    case WM_DESTROY:
        g_closing.store(true);
        KillTimer(hwnd, ID_TIMER_POLL);
        if (g_hudWnd && IsWindow(g_hudWnd)) DestroyWindow(g_hudWnd);
        g_hudGdi.destroy();
        Shell_NotifyIconW(NIM_DELETE, &g_nid);
        if (g_icoGreen) DestroyIcon(g_icoGreen); if (g_icoCyan) DestroyIcon(g_icoCyan); if (g_icoAmber) DestroyIcon(g_icoAmber); if (g_icoRed) DestroyIcon(g_icoRed);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}
} // namespace

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE, LPSTR, int) {
    HANDLE hMutex = CreateMutexW(nullptr, TRUE, L"Local\\PxvcTrayMonitorMutex");
    if (hMutex && GetLastError() == ERROR_ALREADY_EXISTS) { CloseHandle(hMutex); return 0; }
    WNDCLASSW wc{}; wc.lpfnWndProc = WndProc; wc.hInstance = hInst; wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512)); wc.hIcon = static_cast<HICON>(LoadImageW(hInst, MAKEINTRESOURCEW(101), IMAGE_ICON, 32, 32, LR_DEFAULTCOLOR)); wc.lpszClassName = L"PxvcTrayMonitorClass";
    RegisterClassW(&wc);
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"PxVC1100 Tray Monitor", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, hInst, nullptr);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) { TranslateMessage(&msg); DispatchMessageW(&msg); }
    if (hMutex) CloseHandle(hMutex);
    return 0;
}
