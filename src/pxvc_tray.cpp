#include "../include/pxvc_transport.hpp"
#include <shellapi.h>
#include <cstdio>
#include <algorithm>

using namespace pxvc;

namespace {

constexpr UINT WM_TRAYICON   = WM_APP + 1;
constexpr UINT ID_TIMER_POLL = 1001;
constexpr UINT IDM_WAKE      = 2001;
constexpr UINT IDM_TELEMETRY = 2002;
constexpr UINT IDM_EXIT      = 2003;

enum class CardState { Offline, Standby, Alive, Busy };

NOTIFYICONDATAW g_nid{};
HICON g_icoGreen = nullptr, g_icoCyan = nullptr, g_icoAmber = nullptr, g_icoRed = nullptr;
CardState g_lastState = CardState::Offline;

HICON make_spurs_chip_icon(COLORREF coreFill) {
    HDC hdc = GetDC(nullptr);
    BITMAPV5HEADER bi{};
    bi.bV5Size        = sizeof(bi);
    bi.bV5Width       = 16;
    bi.bV5Height      = -16;
    bi.bV5Planes      = 1;
    bi.bV5BitCount    = 32;
    bi.bV5Compression = BI_BITFIELDS;
    bi.bV5RedMask     = 0x00FF0000;
    bi.bV5GreenMask   = 0x0000FF00;
    bi.bV5BlueMask    = 0x000000FF;
    bi.bV5AlphaMask   = 0xFF000000;
    uint32_t* px = nullptr;
    HBITMAP hColor = CreateDIBSection(hdc, reinterpret_cast<BITMAPINFO*>(&bi), DIB_RGB_COLORS, reinterpret_cast<void**>(&px), nullptr, 0);
    HBITMAP hMask  = CreateBitmap(16, 16, 1, 1, nullptr);
    ReleaseDC(nullptr, hdc);

    uint32_t cr = GetRValue(coreFill), cg = GetGValue(coreFill), cb = GetBValue(coreFill);
    uint32_t cCore   = 0xFF000000u | (cr << 16) | (cg << 8) | cb;
    uint32_t cBody   = 0xFF1C2026u;
    uint32_t cBorder = 0xFF5A6577u;
    uint32_t cPin    = 0xFFD4AF37u;

    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            uint32_t col = 0x00000000u;
            bool inChip = (x >= 2 && x <= 13 && y >= 2 && y <= 13);
            if (!inChip) {
                if (((y == 1 || y == 14) && (x == 4 || x == 7 || x == 10)) ||
                    ((x == 1 || x == 14) && (y == 4 || y == 7 || y == 10))) {
                    col = cPin;
                }
            } else if (x == 2 || x == 13 || y == 2 || y == 13) {
                col = cBorder;
            } else {
                bool speX = (x >= 4 && x <= 6) || (x >= 9 && x <= 11);
                bool speY = (y >= 4 && y <= 6) || (y >= 9 && y <= 11);
                col = (speX && speY) ? cCore : cBody;
            }
            px[y * 16 + x] = col;
        }
    }
    ICONINFO ii{ TRUE, 0, 0, hMask, hColor };
    HICON ico = CreateIconIndirect(&ii);
    DeleteObject(hColor);
    DeleteObject(hMask);
    return ico;
}

#include "../include/pxvc_telemetry.hpp"
static bool read_live_telemetry(uint32_t& loadPct, double& xdrMb, double& budgetMb, double& gflops) {
    loadPct = 0u; xdrMb = 0.0; budgetMb = 94.0; gflops = 0.0;
    HANDLE h = OpenFileMappingW(FILE_MAP_READ, FALSE, L"Local\\PxvcSpursTelemetryV1");
    if (!h) return false;
    const auto* v = static_cast<const pxvc::SpursTelemetry*>(MapViewOfFile(h, FILE_MAP_READ, 0, 0, sizeof(pxvc::SpursTelemetry)));
    if (!v || v->magic != 0x53505531u) { if (v) UnmapViewOfFile(v); CloseHandle(h); return false; }
    pxvc::SpursTelemetry s = *v; UnmapViewOfFile(v); CloseHandle(h);
    xdrMb = double(s.xdrUsedBytes) / (1024.0 * 1024.0);
    budgetMb = (s.xdrBudgetBytes > 0) ? (double(s.xdrBudgetBytes) / (1024.0 * 1024.0)) : 94.0;
    uint64_t nowMs = GetTickCount64();
    if (s.lastUpdateMs != 0 && nowMs >= s.lastUpdateMs && (nowMs - s.lastUpdateMs) <= 500ull) {
        uint64_t sum = 0; for (int i = 0; i < 4; ++i) sum += (s.speLoadPct[i] > 100u ? 100u : s.speLoadPct[i]);
        loadPct = uint32_t(sum / 4u); gflops = s.lastGflops;
    }
    return true;
}
HWND g_hudWnd = nullptr;
LRESULT CALLBACK HudProc(HWND hw, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_CLOSE) { ShowWindow(hw, SW_HIDE); return 0; }
    if (msg == WM_LBUTTONDOWN) { int x = LOWORD(lp), y = HIWORD(lp); if (x >= 312 && x <= 334 && y >= 6 && y <= 26) { ShowWindow(hw, SW_HIDE); return 0; } SendMessageW(hw, WM_NCLBUTTONDOWN, HTCAPTION, 0); return 0; }
    if (msg == WM_PAINT) {
        PAINTSTRUCT ps; HDC hdc = BeginPaint(hw, &ps); RECT rc; GetClientRect(hw, &rc);
        HBRUSH bg = CreateSolidBrush(RGB(22, 26, 32)), trk = CreateSolidBrush(RGB(38, 44, 54));
        HBRUSH cSpe = CreateSolidBrush(RGB(40, 180, 240)), cXdr = CreateSolidBrush(RGB(235, 175, 45));
        FillRect(hdc, &rc, bg); SetBkMode(hdc, TRANSPARENT); SetTextColor(hdc, RGB(230, 235, 242));
        HFONT hf = CreateFontW(15, 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI"); HGDIOBJ oldF = SelectObject(hdc, hf);
        uint32_t lpPct = 0; double xMb = 0, bMb = 94, gf = 0; read_live_telemetry(lpPct, xMb, bMb, gf);
        wchar_t hdr[96]; swprintf_s(hdr, L"PxVC1100 Telemetry  |  %.1f GFLOP/s", gf); TextOutW(hdc, 12, 8, hdr, int(wcslen(hdr)));
        SetTextColor(hdc, RGB(180, 190, 205)); TextOutW(hdc, 319, 7, L"X", 1); SetTextColor(hdc, RGB(230, 235, 242));
        for (int i = 0; i < 4; ++i) {
            int y = 38 + i * 24; wchar_t lbl[32]; swprintf_s(lbl, L"SPE %d: %3u%%", i, lpPct); TextOutW(hdc, 12, y, lbl, int(wcslen(lbl)));
            RECT rT{102, y + 3, 326, y + 16}; FillRect(hdc, &rT, trk);
            RECT rF{102, y + 3, 102 + int((224 * lpPct) / 100), y + 16}; if (lpPct > 0) FillRect(hdc, &rF, cSpe);
        }
        int yx = 142; wchar_t xlbl[48]; swprintf_s(xlbl, L"XDR: %.1f/%.0fMB", xMb, bMb); TextOutW(hdc, 12, yx, xlbl, int(wcslen(xlbl)));
        int xPct = (bMb > 0) ? int(std::min(100.0, (xMb * 100.0) / bMb)) : 0;
        RECT rXT{128, yx + 3, 326, yx + 16}; FillRect(hdc, &rXT, trk);
        RECT rXF{128, yx + 3, 128 + (198 * xPct) / 100, yx + 16}; if (xPct > 0) FillRect(hdc, &rXF, cXdr);
        SelectObject(hdc, oldF); DeleteObject(hf); DeleteObject(bg); DeleteObject(trk); DeleteObject(cSpe); DeleteObject(cXdr); EndPaint(hw, &ps); return 0;
    }
    return DefWindowProcW(hw, msg, wp, lp);
}
CardState probe_card() {
    Device dev;
    dev.claimSession = false;
    if (!dev.open()) {
        return (GetLastError() == ERROR_SHARING_VIOLATION) ? CardState::Busy : CardState::Offline;
    }
    SpursCmd probe{};
    probe.op  = SP3_VERSION;
    probe.len = 4;
    if (dev.cmd(probe) == 0 && be32(probe.data) != 0) {
        return CardState::Alive;
    }
    return CardState::Standby;
}

void update_tray(HWND hwnd) {
    CardState st = probe_card();
    g_lastState = st;
    g_nid.cbSize = sizeof(g_nid);
    g_nid.hWnd   = hwnd;
    g_nid.uID    = 1;
    g_nid.uFlags = NIF_ICON | NIF_TIP;

    switch (st) {
    case CardState::Alive:
        g_nid.hIcon = g_icoGreen;
        wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Alive (4 SPEs @ 1.5 GHz, Ready)");
        break;
    case CardState::Busy:
        { uint32_t lp = 0; double xm = 0, bm = 94, gf = 0; if (read_live_telemetry(lp, xm, bm, gf)) swprintf_s(g_nid.szTip, L"PxVC1100: Active | SPE Load: %u%% | XDR: %.1f/%.0f MB | %.1f GFLOP/s", lp, xm, bm, gf); else wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Active (Inference Session Running)"); }
        wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Active (Inference Session Running)");
        break;
    case CardState::Standby:
        g_nid.hIcon = g_icoAmber;
        wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Standby (Firmware Unbooted)");
        break;
    default:
        g_nid.hIcon = g_icoRed;
        wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Offline / Not Detected");
        break;
    }
    Shell_NotifyIconW(NIM_MODIFY, &g_nid);
}

void show_context_menu(HWND hwnd) {
    POINT pt;
    GetCursorPos(&pt);
    HMENU hMenu = CreatePopupMenu();

    const wchar_t* hdr = L"Status: Offline";
    if (g_lastState == CardState::Alive)   hdr = L"Status: Alive (4x SPE @ 1.5 GHz, 94 MB XDR)";
    if (g_lastState == CardState::Busy)    hdr = L"Status: Active (In Use by Inference Session)";
    if (g_lastState == CardState::Standby) hdr = L"Status: Standby (Firmware Unbooted)";

    AppendMenuW(hMenu, MF_STRING | MF_DISABLED, 0, hdr);
    AppendMenuW(hMenu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(hMenu, MF_STRING, IDM_WAKE, L"Wake / Boot Firmware Now");
    { uint32_t lp = 0; double xm = 0, bm = 94, gf = 0; wchar_t tbuf[128]; if (read_live_telemetry(lp, xm, bm, gf)) swprintf_s(tbuf, L"SPE Load: %u%% (4x SPE) | XDR: %.1f / %.0f MB | %.1f GFLOP/s", lp, xm, bm, gf); else wcscpy_s(tbuf, L"SPE Telemetry: Idle (No Active Session)"); AppendMenuW(hMenu, MF_STRING, IDM_TELEMETRY, tbuf); }
    AppendMenuW(hMenu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(hMenu, MF_STRING, IDM_EXIT, L"Exit Tray Monitor");

    SetForegroundWindow(hwnd);
    TrackPopupMenu(hMenu, TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, nullptr);
    DestroyMenu(hMenu);
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_CREATE:
        g_icoGreen = make_spurs_chip_icon(RGB(40, 210, 90));
        g_icoCyan  = make_spurs_chip_icon(RGB(40, 180, 240));
        g_icoAmber = make_spurs_chip_icon(RGB(240, 180, 30));
        g_icoRed   = make_spurs_chip_icon(RGB(220, 50, 50));

        g_nid.cbSize           = sizeof(g_nid);
        g_nid.hWnd             = hwnd;
        g_nid.uID              = 1;
        g_nid.uFlags           = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        g_nid.uCallbackMessage = WM_TRAYICON;
        g_nid.hIcon            = g_icoAmber;
        wcscpy_s(g_nid.szTip, L"SpursEngine PxVC1100: Probing...");
        Shell_NotifyIconW(NIM_ADD, &g_nid);

        SetTimer(hwnd, ID_TIMER_POLL, 500, nullptr);
        SetTimer(hwnd, ID_TIMER_POLL, 2000, nullptr);
        return 0;

    case WM_TIMER:
        if (wParam == ID_TIMER_POLL) { update_tray(hwnd); if (g_hudWnd && IsWindowVisible(g_hudWnd)) InvalidateRect(g_hudWnd, nullptr, FALSE); }
        return 0;

    case WM_TRAYICON:
        if (lParam == WM_RBUTTONUP || lParam == WM_CONTEXTMENU) show_context_menu(hwnd);
        else if (lParam == WM_LBUTTONDBLCLK) SendMessageW(hwnd, WM_COMMAND, IDM_TELEMETRY, 0);
        return 0;

    case WM_COMMAND:
        switch (LOWORD(wParam)) {
        case IDM_WAKE: {
            Device dev;
            if (dev.open()) dev.boot_if_needed();
            update_tray(hwnd);
            break;
        }
        case IDM_TELEMETRY: { if (!g_hudWnd) { WNDCLASSW hc{}; hc.lpfnWndProc = HudProc; hc.hInstance = GetModuleHandleW(nullptr); hc.lpszClassName = L"PxvcHudClass"; RegisterClassW(&hc); RECT wa{}; SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0); g_hudWnd = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW, hc.lpszClassName, L"PxVC1100 SPE & XDR Monitor", WS_POPUP | WS_BORDER, wa.right - 352, wa.bottom - 186, 340, 174, nullptr, nullptr, hc.hInstance, nullptr); } ShowWindow(g_hudWnd, IsWindowVisible(g_hudWnd) ? SW_HIDE : SW_SHOW); InvalidateRect(g_hudWnd, nullptr, FALSE); break; }
        case IDM_EXIT:
            DestroyWindow(hwnd);
            break;
        }
        return 0;

    case WM_DESTROY:
        KillTimer(hwnd, ID_TIMER_POLL);
        Shell_NotifyIconW(NIM_DELETE, &g_nid);
        if (g_icoGreen) DestroyIcon(g_icoGreen);
        if (g_icoCyan)  DestroyIcon(g_icoCyan);
        if (g_icoAmber) DestroyIcon(g_icoAmber);
        if (g_icoRed)   DestroyIcon(g_icoRed);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

} // namespace

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE, LPSTR, int) {
    WNDCLASSW wc{};
    wc.lpfnWndProc   = WndProc;
    wc.hInstance     = hInst;
    wc.hCursor       = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.lpszClassName = L"PxvcTrayMonitorClass";
    RegisterClassW(&wc);

    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"PxVC1100 Tray Monitor",
                                0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, hInst, nullptr);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return 0;
}
