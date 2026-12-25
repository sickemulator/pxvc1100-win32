#include "../include/pxvc_transport.hpp"
#include <shellapi.h>
#include <cstdio>

using namespace pxvc;

static constexpr UINT WM_TRAYICON   = WM_APP + 1;
static constexpr UINT ID_TRAY       = 1001;
static constexpr UINT IDM_PING      = 2001;
static constexpr UINT IDM_STARTUP   = 2002;
static constexpr UINT IDM_EXIT      = 2003;
static constexpr UINT IDT_KEEPALIVE = 3001;

static NOTIFYICONDATAA g_nid{};
static HICON g_icoOk = nullptr, g_icoBusy = nullptr, g_icoWarn = nullptr;

static HICON make_spurs_icon(COLORREF badgeRgb) {
    constexpr int W = 32, H = 32;
    HDC hdc = GetDC(nullptr);
    HDC mem = CreateCompatibleDC(hdc);
    HBITMAP colorBmp = CreateCompatibleBitmap(hdc, W, H);
    HBITMAP maskBmp  = CreateBitmap(W, H, 1, 1, nullptr);
    HGDIOBJ oldBmp   = SelectObject(mem, colorBmp);

    // Dark navy background + outer ring
    HBRUSH bg = CreateSolidBrush(RGB(12, 20, 34));
    RECT rc{0, 0, W, H};
    FillRect(mem, &rc, bg);
    DeleteObject(bg);

    HPEN ringPen = CreatePen(PS_SOLID, 2, RGB(36, 62, 96));
    HBRUSH nullBr = (HBRUSH)GetStockObject(NULL_BRUSH);
    SelectObject(mem, ringPen); SelectObject(mem, nullBr);
    Ellipse(mem, 4, 4, 28, 28);
    DeleteObject(ringPen);

    // 4 diagonal spokes
    HPEN spokePen = CreatePen(PS_SOLID, 3, RGB(175, 205, 235));
    SelectObject(mem, spokePen);
    MoveToEx(mem, 6, 6, nullptr);  LineTo(mem, 26, 26);
    MoveToEx(mem, 26, 6, nullptr); LineTo(mem, 6, 26);
    DeleteObject(spokePen);

    // 4 corner SPE nodes
    HBRUSH nodeBr = CreateSolidBrush(RGB(220, 234, 248));
    HPEN nodePen  = CreatePen(PS_SOLID, 1, RGB(120, 155, 195));
    SelectObject(mem, nodeBr); SelectObject(mem, nodePen);
    Ellipse(mem, 2, 2, 10, 10);
    Ellipse(mem, 22, 2, 30, 10);
    Ellipse(mem, 2, 22, 10, 30);
    Ellipse(mem, 22, 22, 30, 30);
    DeleteObject(nodeBr); DeleteObject(nodePen);

    // Central hub sphere
    HBRUSH hubBr = CreateSolidBrush(RGB(245, 250, 255));
    HPEN hubPen  = CreatePen(PS_SOLID, 1, RGB(150, 190, 230));
    SelectObject(mem, hubBr); SelectObject(mem, hubPen);
    Ellipse(mem, 10, 10, 22, 22);
    DeleteObject(hubBr); DeleteObject(hubPen);

    // Bottom-right colored status badge dot
    HBRUSH dotBr = CreateSolidBrush(badgeRgb);
    HPEN dotPen  = CreatePen(PS_SOLID, 2, RGB(10, 16, 26));
    SelectObject(mem, dotBr); SelectObject(mem, dotPen);
    Ellipse(mem, 19, 19, 31, 31);
    DeleteObject(dotBr); DeleteObject(dotPen);

    SelectObject(mem, maskBmp);
    PatBlt(mem, 0, 0, W, H, BLACKNESS);
    SelectObject(mem, oldBmp);
    DeleteDC(mem); ReleaseDC(nullptr, hdc);

    ICONINFO ii{}; ii.fIcon = TRUE; ii.hbmMask = maskBmp; ii.hbmColor = colorBmp;
    HICON hIcon = CreateIconIndirect(&ii);
    DeleteObject(colorBmp); DeleteObject(maskBmp);
    return hIcon;
}

static void update_tray(HICON icon, const char* tip) {
    g_nid.hIcon = icon;
    std::snprintf(g_nid.szTip, sizeof(g_nid.szTip), "%s", tip);
    Shell_NotifyIconA(NIM_MODIFY, &g_nid);
}

static bool is_startup_enabled() {
    HKEY hKey = nullptr;
    if (RegOpenKeyExA(HKEY_CURRENT_USER, "Software\\Microsoft\\Windows\\CurrentVersion\\Run", 0, KEY_READ, &hKey) != ERROR_SUCCESS)
        return false;
    bool exists = (RegQueryValueExA(hKey, "PxVC1100Idler", nullptr, nullptr, nullptr, nullptr) == ERROR_SUCCESS);
    RegCloseKey(hKey);
    return exists;
}

static void toggle_startup() {
    HKEY hKey = nullptr;
    if (RegOpenKeyExA(HKEY_CURRENT_USER, "Software\\Microsoft\\Windows\\CurrentVersion\\Run", 0, KEY_WRITE, &hKey) != ERROR_SUCCESS)
        return;
    if (is_startup_enabled()) {
        RegDeleteValueA(hKey, "PxVC1100Idler");
    } else {
        char exePath[MAX_PATH]{};
        GetModuleFileNameA(nullptr, exePath, MAX_PATH);
        RegSetValueExA(hKey, "PxVC1100Idler", 0, REG_SZ, reinterpret_cast<const BYTE*>(exePath), DWORD(std::strlen(exePath) + 1));
    }
    RegCloseKey(hKey);
}

static void keepalive_tick() {
    HANDLE active = OpenMutexA(SYNCHRONIZE, FALSE, "Local\\PxVC1100_ActiveSession");
    if (active) {
        CloseHandle(active);
        update_tray(g_icoBusy, "PxVC1100 Idler: Yielded (Inference Active)");
        return;
    }
    Device dev;
    dev.claimSession = false;
    if (dev.open()) {
        if (dev.boot_if_needed()) {
            SpursCmd conn{}; conn.op = SP3_SESSION_CONNECT; conn.len = 4;
            dev.cmd(conn);
        }
        update_tray(g_icoOk, "PxVC1100 Idler: Awake (30s Heartbeat OK)");
        return;
    }
    update_tray(g_icoWarn, "PxVC1100 Idler: Device Offline / Not Found");
}

static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_TRAYICON && (lp == WM_RBUTTONUP || lp == WM_CONTEXTMENU)) {
        POINT pt{}; GetCursorPos(&pt);
        HMENU menu = CreatePopupMenu();
        AppendMenuA(menu, MF_STRING, IDM_PING, "Ping PxVC1100 Now");
        AppendMenuA(menu, MF_STRING | (is_startup_enabled() ? MF_CHECKED : 0), IDM_STARTUP, "Start with Windows");
        AppendMenuA(menu, MF_SEPARATOR, 0, nullptr);
        AppendMenuA(menu, MF_STRING, IDM_EXIT, "Exit");
        SetForegroundWindow(hwnd);
        TrackPopupMenu(menu, TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, nullptr);
        DestroyMenu(menu);
        return 0;
    }
    if (msg == WM_COMMAND) {
        if (LOWORD(wp) == IDM_PING)    keepalive_tick();
        if (LOWORD(wp) == IDM_STARTUP) toggle_startup();
        if (LOWORD(wp) == IDM_EXIT)    DestroyWindow(hwnd);
        return 0;
    }
    if (msg == WM_TIMER && wp == IDT_KEEPALIVE) { keepalive_tick(); return 0; }
    if (msg == WM_DESTROY) {
        KillTimer(hwnd, IDT_KEEPALIVE);
        Shell_NotifyIconA(NIM_DELETE, &g_nid);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE, LPSTR, int) {
    HANDLE single = CreateMutexA(nullptr, TRUE, "Local\\PxVC1100_IdlerSingleton");
    if (GetLastError() == ERROR_ALREADY_EXISTS) return 0;

    g_icoOk   = make_spurs_icon(RGB(40, 210, 95));   // Green badge: awake
    g_icoBusy = make_spurs_icon(RGB(60, 155, 255));  // Blue badge: yielded
    g_icoWarn = make_spurs_icon(RGB(235, 65, 55));   // Red badge: offline

    WNDCLASSA wc{}; wc.lpfnWndProc = wnd_proc; wc.hInstance = hInst; wc.lpszClassName = "PxVCIdlerTray";
    RegisterClassA(&wc);
    HWND hwnd = CreateWindowExA(0, wc.lpszClassName, "PxVC1100 Idler", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, hInst, nullptr);

    g_nid.cbSize = sizeof(g_nid); g_nid.hWnd = hwnd; g_nid.uID = ID_TRAY;
    g_nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
    g_nid.uCallbackMessage = WM_TRAYICON; g_nid.hIcon = g_icoOk;
    std::snprintf(g_nid.szTip, sizeof(g_nid.szTip), "PxVC1100 Idler: Starting...");
    Shell_NotifyIconA(NIM_ADD, &g_nid);

    keepalive_tick();
    SetTimer(hwnd, IDT_KEEPALIVE, 30000, nullptr);

    MSG m{};
    while (GetMessageA(&m, nullptr, 0, 0)) { TranslateMessage(&m); DispatchMessageA(&m); }
    if (single) CloseHandle(single);
    return 0;
}
