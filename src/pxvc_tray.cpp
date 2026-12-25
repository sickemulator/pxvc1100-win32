#include "../include/pxvc_transport.hpp"
#include <shellapi.h>
#include <cstdio>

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
        g_nid.hIcon = g_icoCyan;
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
    AppendMenuW(hMenu, MF_STRING | MF_DISABLED, IDM_TELEMETRY, L"SPE Core Load & Power Widget (Planned)");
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

        update_tray(hwnd);
        SetTimer(hwnd, ID_TIMER_POLL, 2000, nullptr);
        return 0;

    case WM_TIMER:
        if (wParam == ID_TIMER_POLL) update_tray(hwnd);
        return 0;

    case WM_TRAYICON:
        if (lParam == WM_RBUTTONUP || lParam == WM_CONTEXTMENU) show_context_menu(hwnd);
        else if (lParam == WM_LBUTTONDBLCLK) update_tray(hwnd);
        return 0;

    case WM_COMMAND:
        switch (LOWORD(wParam)) {
        case IDM_WAKE: {
            Device dev;
            if (dev.open()) dev.boot_if_needed();
            update_tray(hwnd);
            break;
        }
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
