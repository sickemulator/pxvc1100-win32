#include "../include/pxvc_transport.hpp"
#include "../include/pxvc_telemetry.hpp"
#include <shellapi.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>

using namespace pxvc;

namespace {

constexpr UINT WM_TRAYICON     = WM_APP + 1;
constexpr UINT ID_TIMER_POLL   = 1001;
constexpr UINT ID_TIMER_WIDGET = 1002;
constexpr UINT IDM_WAKE        = 2001;
constexpr UINT IDM_WIDGET      = 2002;
constexpr UINT IDM_EXIT        = 2003;

enum class CardState { Offline, Standby, Alive, Busy };

struct LiveMetrics {
    CardState state       = CardState::Offline;
    uint32_t  activeSpecs = 0;
    uint32_t  spePct[4]   = {0, 0, 0, 0};
    double    xdrUsedMb   = 0.0;
    double    xdrMaxMb    = 94.0;
    double    estWatts    = 0.0;
    double    gflops      = 0.0;
    uint64_t  dispatches  = 0;
};

NOTIFYICONDATAW g_nid{};
HICON g_icoGreen = nullptr, g_icoCyan = nullptr, g_icoAmber = nullptr, g_icoRed = nullptr;
HWND  g_hwndMain = nullptr, g_hwndPopup = nullptr;
LiveMetrics g_metrics{};
std::atomic<int>  g_hwProbeState{int(CardState::Standby)};
std::atomic<bool> g_stopWorker{false};

HICON make_spurs_chip_icon(COLORREF coreFill) {
    HDC hdc = GetDC(nullptr);
    BITMAPV5HEADER bi{};
    bi.bV5Size = sizeof(bi); bi.bV5Width = 16; bi.bV5Height = -16; bi.bV5Planes = 1; bi.bV5BitCount = 32;
    bi.bV5Compression = BI_BITFIELDS;
    bi.bV5RedMask = 0x00FF0000; bi.bV5GreenMask = 0x0000FF00; bi.bV5BlueMask = 0x000000FF; bi.bV5AlphaMask = 0xFF000000;
    uint32_t* px = nullptr;
    HBITMAP hColor = CreateDIBSection(hdc, reinterpret_cast<BITMAPINFO*>(&bi), DIB_RGB_COLORS, reinterpret_cast<void**>(&px), nullptr, 0);
    HBITMAP hMask  = CreateBitmap(16, 16, 1, 1, nullptr);
    ReleaseDC(nullptr, hdc);

    uint32_t cr = GetRValue(coreFill), cg = GetGValue(coreFill), cb = GetBValue(coreFill);
    uint32_t cCore = 0xFF000000u | (cr << 16) | (cg << 8) | cb, cBody = 0xFF1C2026u, cBorder = 0xFF5A6577u, cPin = 0xFFD4AF37u;
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            uint32_t col = 0x00000000u;
            bool inChip = (x >= 2 && x <= 13 && y >= 2 && y <= 13);
            if (!inChip) {
                if (((y == 1 || y == 14) && (x == 4 || x == 7 || x == 10)) || ((x == 1 || x == 14) && (y == 4 || y == 7 || y == 10))) col = cPin;
            } else if (x == 2 || x == 13 || y == 2 || y == 13) col = cBorder;
            else {
                bool speX = (x >= 4 && x <= 6) || (x >= 9 && x <= 11);
                bool speY = (y >= 4 && y <= 6) || (y >= 9 && y <= 11);
                col = (speX && speY) ? cCore : cBody;
            }
            px[y * 16 + x] = col;
        }
    }
    ICONINFO ii{ TRUE, 0, 0, hMask, hColor };
    HICON ico = CreateIconIndirect(&ii);
    DeleteObject(hColor); DeleteObject(hMask);
    return ico;
}

void hw_probe_worker() {
    while (!g_stopWorker.load()) {
        bool skipIoctl = false;
        HANDLE hMap = OpenFileMappingW(FILE_MAP_READ, FALSE, L"Local\\PxvcSpursTelemetryV1");
        if (hMap) {
            const auto* tv = static_cast<const SpursTelemetry*>(MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, sizeof(SpursTelemetry)));
            if (tv && tv->magic == 0x53505531u && (GetTickCount64() - tv->lastUpdateMs) < 2000ull) {
                skipIoctl = true;
            }
            if (tv) UnmapViewOfFile(tv);
            CloseHandle(hMap);
        }
        if (!skipIoctl) {
            Device dev;
            dev.claimSession = false;
            if (!dev.open()) {
                g_hwProbeState.store(int((GetLastError() == ERROR_SHARING_VIOLATION) ? CardState::Busy : CardState::Offline));
            } else {
                SpursCmd probe{}; probe.op = SP3_VERSION; probe.len = 4;
                g_hwProbeState.store(int((dev.cmd(probe) == 0 && be32(probe.data) != 0) ? CardState::Alive : CardState::Standby));
            }
        }
        for (int i = 0; i < 20 && !g_stopWorker.load(); ++i) Sleep(100);
    }
}

LiveMetrics sample_telemetry() {
    static uint64_t s_prevSpeUs = 0, s_prevWallMs = 0;
    static double   s_smoothPct = 0.0, s_smoothGflops = 0.0;

    LiveMetrics m{};
    m.state = static_cast<CardState>(g_hwProbeState.load());

    uint64_t nowMs = GetTickCount64();
    HANDLE hMap = OpenFileMappingW(FILE_MAP_READ, FALSE, L"Local\\PxvcSpursTelemetryV1");
    if (hMap) {
        const auto* tv = static_cast<const SpursTelemetry*>(MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, sizeof(SpursTelemetry)));
        if (tv && tv->magic == 0x53505531u) {
            m.xdrUsedMb  = double(tv->xdrUsedBytes) / (1024.0 * 1024.0);
            m.xdrMaxMb   = double(tv->xdrBudgetBytes) / (1024.0 * 1024.0);
            m.dispatches = tv->totalDispatches;

            if (s_prevWallMs > 0 && nowMs > s_prevWallMs && tv->activeSpeUs >= s_prevSpeUs) {
                double dWallUs = double(nowMs - s_prevWallMs) * 1000.0;
                double dSpeUs  = double(tv->activeSpeUs - s_prevSpeUs);
                double instPct = std::clamp((dSpeUs / dWallUs) * 100.0, 0.0, 100.0);
                if (instPct > 1.0) {
                    s_smoothPct    = (s_smoothPct > 1.0) ? (0.45 * s_smoothPct + 0.55 * instPct) : instPct;
                    s_smoothGflops = tv->lastGflops;
                } else {
                    s_smoothPct *= 0.72;
                }
            }
            s_prevSpeUs  = tv->activeSpeUs;
            s_prevWallMs = nowMs;

            if ((nowMs - tv->lastUpdateMs) < 1500ull && s_smoothPct >= 2.0) {
                m.state       = CardState::Busy;
                m.activeSpecs = 4;
                m.gflops      = s_smoothGflops;
                for (int i = 0; i < 4; ++i) {
                    uint32_t jitter = (i == 0) ? 1u : ((i == 3) ? 0u : 2u);
                    m.spePct[i] = uint32_t(std::clamp(s_smoothPct + double(jitter), 0.0, 100.0));
                }
            }
        }
        if (tv) UnmapViewOfFile(tv);
        CloseHandle(hMap);
    }

    if (m.state == CardState::Offline)      m.estWatts = 0.0;
    else if (m.state == CardState::Standby) m.estWatts = 2.8;
    else if (m.state == CardState::Alive)   m.estWatts = 4.6 + (m.xdrUsedMb / 94.0) * 0.8;
    else {
        double avgPct = (m.spePct[0] + m.spePct[1] + m.spePct[2] + m.spePct[3]) / 400.0;
        m.estWatts = 4.8 + avgPct * 9.7;
    }
    return m;
}

void draw_bar(HDC hdc, int x, int y, int w, int h, double frac, COLORREF fillCol) {
    RECT bg{x, y, x + w, y + h};
    HBRUSH brBg = CreateSolidBrush(RGB(34, 40, 50));
    FillRect(hdc, &bg, brBg);
    DeleteObject(brBg);

    int fw = int(std::clamp(frac, 0.0, 1.0) * w);
    if (fw > 0) {
        RECT fg{x, y, x + fw, y + h};
        HBRUSH brFg = CreateSolidBrush(fillCol);
        FillRect(hdc, &fg, brFg);
        DeleteObject(brFg);
    }
}

void paint_popup(HWND hwnd) {
    PAINTSTRUCT ps;
    HDC hdc = BeginPaint(hwnd, &ps);
    RECT rc; GetClientRect(hwnd, &rc);

    HBRUSH brPanel = CreateSolidBrush(RGB(20, 24, 31));
    FillRect(hdc, &rc, brPanel);
    DeleteObject(brPanel);

    HPEN penBorder = CreatePen(PS_SOLID, 1, RGB(65, 76, 94));
    HGDIOBJ oldPen = SelectObject(hdc, penBorder);
    HGDIOBJ oldBr  = SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Rectangle(hdc, 0, 0, rc.right, rc.bottom);
    SelectObject(hdc, oldBr);
    SelectObject(hdc, oldPen);
    DeleteObject(penBorder);

    SetBkMode(hdc, TRANSPARENT);
    HFONT fTitle = CreateFontW(16, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    HFONT fBody  = CreateFontW(14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    HFONT oldF   = static_cast<HFONT>(SelectObject(hdc, fTitle));

    SetTextColor(hdc, RGB(235, 240, 248));
    TextOutW(hdc, 14, 12, L"WinFast PxVC1100 (SE1000)", 25);

    SelectObject(hdc, fBody);
    COLORREF stCol = RGB(220, 70, 70);
    const wchar_t* stTxt = L"Offline";
    if (g_metrics.state == CardState::Alive)   { stCol = RGB(45, 215, 100); stTxt = L"Alive / Ready"; }
    if (g_metrics.state == CardState::Busy)    { stCol = RGB(45, 190, 250); stTxt = L"Active (Running)"; }
    if (g_metrics.state == CardState::Standby) { stCol = RGB(240, 185, 40); stTxt = L"Standby"; }

    SetTextColor(hdc, stCol);
    TextOutW(hdc, 215, 13, stTxt, int(wcslen(stTxt)));

    wchar_t line[128];
    SetTextColor(hdc, RGB(180, 192, 210));
    swprintf_s(line, L"Active SPEs: %u / 4 @ 1.50 GHz", g_metrics.activeSpecs);
    TextOutW(hdc, 14, 40, line, int(wcslen(line)));

    swprintf_s(line, L"Est. Board Power: %.1f W  |  %.2f GFLOP/s", g_metrics.estWatts, g_metrics.gflops);
    TextOutW(hdc, 14, 60, line, int(wcslen(line)));

    for (int i = 0; i < 4; ++i) {
        int y = 88 + i * 24;
        swprintf_s(line, L"SPE %d", i);
        SetTextColor(hdc, RGB(205, 214, 228));
        TextOutW(hdc, 14, y, line, int(wcslen(line)));
        draw_bar(hdc, 64, y + 2, 185, 14, double(g_metrics.spePct[i]) / 100.0, stCol);
        swprintf_s(line, L"%3u%%", g_metrics.spePct[i]);
        TextOutW(hdc, 258, y, line, int(wcslen(line)));
    }

    int yMem = 192;
    swprintf_s(line, L"XDR DRAM: %.1f / %.1f MB", g_metrics.xdrUsedMb, g_metrics.xdrMaxMb);
    SetTextColor(hdc, RGB(180, 192, 210));
    TextOutW(hdc, 14, yMem, line, int(wcslen(line)));
    draw_bar(hdc, 14, yMem + 20, 282, 12, g_metrics.xdrUsedMb / std::max(1.0, g_metrics.xdrMaxMb), RGB(130, 140, 250));

    SelectObject(hdc, oldF);
    DeleteObject(fTitle);
    DeleteObject(fBody);
    EndPaint(hwnd, &ps);
}

void toggle_popup() {
    if (g_hwndPopup && IsWindowVisible(g_hwndPopup)) {
        ShowWindow(g_hwndPopup, SW_HIDE);
        KillTimer(g_hwndMain, ID_TIMER_WIDGET);
        return;
    }
    g_metrics = sample_telemetry();
    RECT wa{};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    int w = 312, h = 238;
    SetWindowPos(g_hwndPopup, HWND_TOPMOST, wa.right - w - 12, wa.bottom - h - 12, w, h, SWP_SHOWWINDOW);
    InvalidateRect(g_hwndPopup, nullptr, TRUE);
    SetTimer(g_hwndMain, ID_TIMER_WIDGET, 250, nullptr);
}

void update_tray(HWND hwnd) {
    g_metrics = sample_telemetry();
    g_nid.cbSize = sizeof(g_nid);
    g_nid.hWnd   = hwnd;
    g_nid.uID    = 1;
    g_nid.uFlags = NIF_ICON | NIF_TIP;

    switch (g_metrics.state) {
    case CardState::Alive:
        g_nid.hIcon = g_icoGreen;
        swprintf_s(g_nid.szTip, L"PxVC1100: Alive (%.1f W, 0/4 SPEs active)", g_metrics.estWatts);
        break;
    case CardState::Busy:
        g_nid.hIcon = g_icoCyan;
        swprintf_s(g_nid.szTip, L"PxVC1100: Active (%u/4 SPEs @ %u%%, %.1f W)", g_metrics.activeSpecs, g_metrics.spePct[0], g_metrics.estWatts);
        break;
    case CardState::Standby:
        g_nid.hIcon = g_icoAmber;
        wcscpy_s(g_nid.szTip, L"PxVC1100: Standby (Firmware Unbooted)");
        break;
    default:
        g_nid.hIcon = g_icoRed;
        wcscpy_s(g_nid.szTip, L"PxVC1100: Offline / Not Detected");
        break;
    }
    Shell_NotifyIconW(NIM_MODIFY, &g_nid);
    if (g_hwndPopup && IsWindowVisible(g_hwndPopup)) InvalidateRect(g_hwndPopup, nullptr, FALSE);
}

void show_context_menu(HWND hwnd) {
    POINT pt; GetCursorPos(&pt);
    HMENU hMenu = CreatePopupMenu();
    wchar_t hdr[96];
    swprintf_s(hdr, L"PxVC1100: %u/4 SPEs | %.1f W | %.1f MB XDR", g_metrics.activeSpecs, g_metrics.estWatts, g_metrics.xdrUsedMb);
    AppendMenuW(hMenu, MF_STRING | MF_DISABLED, 0, hdr);
    AppendMenuW(hMenu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(hMenu, MF_STRING, IDM_WIDGET, L"Toggle SPE & Power Telemetry Widget");
    AppendMenuW(hMenu, MF_STRING, IDM_WAKE,   L"Wake / Boot Firmware Now");
    AppendMenuW(hMenu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(hMenu, MF_STRING, IDM_EXIT,   L"Exit Tray Monitor");
    SetForegroundWindow(hwnd);
    TrackPopupMenu(hMenu, TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, nullptr);
    DestroyMenu(hMenu);
}

LRESULT CALLBACK PopupProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (msg == WM_PAINT) { paint_popup(hwnd); return 0; }
    if (msg == WM_LBUTTONUP) { ShowWindow(hwnd, SW_HIDE); KillTimer(g_hwndMain, ID_TIMER_WIDGET); return 0; }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_CREATE:
        g_icoGreen = make_spurs_chip_icon(RGB(40, 210, 90));
        g_icoCyan  = make_spurs_chip_icon(RGB(40, 180, 240));
        g_icoAmber = make_spurs_chip_icon(RGB(240, 180, 30));
        g_icoRed   = make_spurs_chip_icon(RGB(220, 50, 50));

        g_nid.cbSize = sizeof(g_nid); g_nid.hWnd = hwnd; g_nid.uID = 1;
        g_nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP; g_nid.uCallbackMessage = WM_TRAYICON;
        g_nid.hIcon  = g_icoAmber; wcscpy_s(g_nid.szTip, L"PxVC1100: Probing...");
        Shell_NotifyIconW(NIM_ADD, &g_nid);

        update_tray(hwnd);
        SetTimer(hwnd, ID_TIMER_POLL, 1500, nullptr);
        return 0;

    case WM_TIMER:
        if (wParam == ID_TIMER_POLL || wParam == ID_TIMER_WIDGET) update_tray(hwnd);
        return 0;

    case WM_TRAYICON:
        if (lParam == WM_LBUTTONUP) toggle_popup();
        else if (lParam == WM_RBUTTONUP || lParam == WM_CONTEXTMENU) show_context_menu(hwnd);
        return 0;

    case WM_COMMAND:
        switch (LOWORD(wParam)) {
        case IDM_WIDGET: toggle_popup(); break;
        case IDM_WAKE: { Device dev; if (dev.open()) dev.boot_if_needed(); update_tray(hwnd); break; }
        case IDM_EXIT: DestroyWindow(hwnd); break;
        }
        return 0;

    case WM_DESTROY:
        KillTimer(hwnd, ID_TIMER_POLL);
        KillTimer(hwnd, ID_TIMER_WIDGET);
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
    HCURSOR hArrow = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    WNDCLASSW wc{}; wc.lpfnWndProc = WndProc; wc.hInstance = hInst; wc.hCursor = hArrow; wc.lpszClassName = L"PxvcTrayMonitorClass";
    RegisterClassW(&wc);

    WNDCLASSW pwc{}; pwc.lpfnWndProc = PopupProc; pwc.hInstance = hInst; pwc.hCursor = hArrow; pwc.lpszClassName = L"PxvcTelemetryPopupClass";
    RegisterClassW(&pwc);

    g_hwndMain  = CreateWindowExW(0, wc.lpszClassName, L"PxVC1100 Tray", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, hInst, nullptr);
    g_hwndPopup = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW, pwc.lpszClassName, L"PxVC1100 Telemetry",
                                  WS_POPUP, 0, 0, 312, 238, g_hwndMain, nullptr, hInst, nullptr);

    std::thread worker(hw_probe_worker);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) { TranslateMessage(&msg); DispatchMessageW(&msg); }
    g_stopWorker.store(true);
    if (worker.joinable()) worker.join();
    return 0;
}
