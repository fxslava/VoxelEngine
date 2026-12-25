#include "editor/startupSplash.h"
#include "core/asyncProgress.h"
#include <future>

namespace {
    constexpr wchar_t splashClass[] = L"ISOLITHStartup";
    constexpr int width = 444, height = 254;

    struct Display {
        const core::AsyncProgress& progress;
        std::string status;
    };

    void paint(HWND hwnd, HDC dc, const std::string& status) {
        const auto px = [dpi = GetDpiForWindow(hwnd)](int value) {
            return MulDiv(value, static_cast<int>(dpi), 96);
        };
        RECT area{};
        GetClientRect(hwnd, &area);
        auto fill = [dc](RECT rect, COLORREF color) {
            HBRUSH brush = CreateSolidBrush(color);
            FillRect(dc, &rect, brush);
            DeleteObject(brush);
        };
        fill(area, RGB(26,28,31));
        fill({px(24),px(198),px(width-24),px(199)}, RGB(59,63,68));
        const auto instance = GetModuleHandleW(nullptr);
        int side = px(128);
        auto icon = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(101),
            IMAGE_ICON, side, side, LR_DEFAULTCOLOR));
        if (icon) {
            DrawIconEx(dc, (area.right-side)/2, px(12), icon, side, side, 0, nullptr, DI_NORMAL);
            DestroyIcon(icon);
        }

        SetBkMode(dc, TRANSPARENT);
        auto label = [dc,px](const wchar_t* text, RECT rect, UINT align, bool wordmark, COLORREF color) {
            HFONT font = CreateFontW(-px(wordmark ? 28 : 14), 0, 0, 0,
                wordmark ? FW_SEMIBOLD : FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
            auto previous = SelectObject(dc, font);
            SetTextColor(dc, color);
            SetTextCharacterExtra(dc, wordmark ? px(8) : 0);
            DrawTextW(dc, text, -1, &rect, align | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS);
            SelectObject(dc, previous);
            DeleteObject(font);
        };
        label(L"ISOLITH", {px(8),px(128),area.right,px(168)}, DT_CENTER, true, RGB(246,246,245));
        wchar_t version[48]{};
        LoadStringW(instance, 102, version, ARRAYSIZE(version));
        label(version, {px(width-104),px(199),px(width-24),area.bottom}, DT_RIGHT, false, RGB(163,169,177));
        std::wstring message(status.size(), 0);
        MultiByteToWideChar(CP_UTF8, 0, status.data(), static_cast<int>(status.size()),
                            message.data(), static_cast<int>(message.size()));
        label(message.c_str(), {px(24),px(199),px(width-104),area.bottom}, DT_LEFT, false, RGB(206,211,217));
    }

    LRESULT CALLBACK handleMessage(HWND hwnd, UINT msg, WPARAM w, LPARAM l) {
        if (msg == WM_NCCREATE) {
            auto* create = reinterpret_cast<CREATESTRUCTW*>(l);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
        }
        auto* display = reinterpret_cast<Display*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        switch (msg) {
        case WM_TIMER:
            if (auto latest = display->progress.status(); display->status != latest) {
                display->status = std::move(latest);
                InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        case WM_DPICHANGED: {
            auto* rect = reinterpret_cast<RECT*>(l);
            SetWindowPos(hwnd, nullptr, rect->left, rect->top, rect->right - rect->left,
                         rect->bottom - rect->top, SWP_NOZORDER | SWP_NOACTIVATE);
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        }
        case WM_PRINT:
        case WM_PRINTCLIENT:
            paint(hwnd, reinterpret_cast<HDC>(w), display->status);
            return 0;
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            paint(hwnd, BeginPaint(hwnd, &ps), display->status);
            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_CLOSE: // Keep the handle alive until the main thread signals completion.
            return 0;
        case WM_APP:
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
        }
        return DefWindowProcW(hwnd, msg, w, l);
    }
}

void editor::StartupSplash::show(const core::AsyncProgress& progress) {
    std::promise<HWND> ready;
    auto result = ready.get_future();
    thread = std::thread([&progress, ready = std::move(ready)]() mutable {
        WNDCLASSW wc{};
        wc.hInstance = GetModuleHandleW(nullptr);
        wc.lpszClassName = splashClass;
        wc.lpfnWndProc = handleMessage;
        wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
        wc.hIcon = LoadIconW(wc.hInstance, MAKEINTRESOURCEW(101));
        RegisterClassW(&wc);
        Display display{progress, progress.status()};
        RECT area{};
        SystemParametersInfoW(SPI_GETWORKAREA, 0, &area, 0);
        const auto dpi = static_cast<int>(GetDpiForSystem());
        const int w = MulDiv(width, dpi, 96), h = MulDiv(height, dpi, 96);
        HWND hwnd = CreateWindowExW(WS_EX_TOOLWINDOW, splashClass, L"ISOLITH Editor - Startup",
            WS_POPUP, (area.left + area.right - w)/2, (area.top + area.bottom - h)/2,
            w, h, nullptr, nullptr, wc.hInstance, &display);
        if (hwnd) {
            SetTimer(hwnd, 1, 50, nullptr);
            ShowWindow(hwnd, SW_SHOWNORMAL);
            UpdateWindow(hwnd);
        }
        ready.set_value(hwnd);
        if (!hwnd) return;
        MSG msg{};
        while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    });
    window = result.get();
}

void editor::StartupSplash::close() {
    if (window) PostMessageW(window, WM_APP, 0, 0);
    if (thread.joinable()) thread.join();
    window = nullptr;
}
