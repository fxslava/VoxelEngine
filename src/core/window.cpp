#include "core/window.h"
#include "input/inputManager.h"
#include <imgui.h>
#include <shellapi.h>
#include <iostream>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace core
{
    static bool isCursorClipped = false;

    void ClipCursorToWindow(HWND hwnd)
    {
        RECT rect;
        GetClientRect(hwnd, &rect);
        MapWindowPoints(hwnd, nullptr, reinterpret_cast<POINT*>(&rect), 2);
        ClipCursor(&rect);
    }

    window::window(int w, int h) : hwnd(nullptr), width(w), height(h), renderer(nullptr) {}

    window::~window() {}

    bool window::initialize(LPCSTR title, bool visible)
    {
        SetProcessDPIAware();

        WNDCLASS wc = {};
        wc.lpfnWndProc = WindowProc;
        wc.hInstance = GetModuleHandle(nullptr);
        wc.lpszClassName = "DX12WindowClass";
        wc.hIcon = LoadIcon(wc.hInstance, MAKEINTRESOURCE(101));

        RegisterClass(&wc);

        RECT rect = { 0, 0, width, height };
        AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, FALSE);

        hwnd = CreateWindowEx(
            0,
            "DX12WindowClass",
            title,
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT, CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            nullptr, nullptr, GetModuleHandle(nullptr), this
        );

        if (!hwnd) return false;

        SetWindowLongPtr(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
        if (visible) ShowWindow(hwnd, SW_SHOW);
        return true;
    }

    bool window::processMessages()
    {
        MSG msg = {};
        while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE))
        {
            if (msg.message == WM_QUIT) return false;
            TranslateMessage(&msg);
            DispatchMessage(&msg);
        }
        return true;
    }

    void window::setFullscreen(bool state) {
        if (isFullscreen == state) return;
        isFullscreen = state;

        if (isFullscreen) {
            GetWindowRect(hwnd, &windowedRect);
            SetWindowLong(hwnd, GWL_STYLE, WS_POPUP | WS_VISIBLE);
            HMONITOR hMonitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            MONITORINFO monitorInfo = { sizeof(MONITORINFO) };
            GetMonitorInfo(hMonitor, &monitorInfo);
            SetWindowPos(hwnd, HWND_TOP,
                monitorInfo.rcMonitor.left, monitorInfo.rcMonitor.top,
                monitorInfo.rcMonitor.right - monitorInfo.rcMonitor.left,
                monitorInfo.rcMonitor.bottom - monitorInfo.rcMonitor.top,
                SWP_NOZORDER | SWP_FRAMECHANGED);
        } else {
            SetWindowLong(hwnd, GWL_STYLE, WS_OVERLAPPEDWINDOW | WS_VISIBLE);
            SetWindowPos(hwnd, HWND_NOTOPMOST,
                windowedRect.left, windowedRect.top,
                windowedRect.right - windowedRect.left,
                windowedRect.bottom - windowedRect.top,
                SWP_NOZORDER | SWP_FRAMECHANGED);
        }
    }

    LRESULT CALLBACK window::WindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam)
    {
        if (ImGui_ImplWin32_WndProcHandler(hwnd, uMsg, wParam, lParam))
            return true;

        window* pThis = reinterpret_cast<window*>(GetWindowLongPtr(hwnd, GWLP_USERDATA));

        if (pThis && pThis->inputMgr) {
            pThis->inputMgr->processMessage(uMsg, wParam, lParam);
        }

        switch (uMsg)
        {
        case WM_DROPFILES: {
            auto files = reinterpret_cast<HDROP>(wParam);
            if (pThis && pThis->onFileDrop) {
                const auto count = DragQueryFileW(files, 0xffffffff, nullptr, 0);
                for (UINT i = 0; i < count; ++i) {
                    std::wstring path(DragQueryFileW(files, i, nullptr, 0) + 1, 0);
                    path.resize(DragQueryFileW(files, i, path.data(), static_cast<UINT>(path.size())));
                    pThis->onFileDrop(path);
                }
            }
            DragFinish(files);
            return 0;
        }
        case WM_ENTERSIZEMOVE:
            if (pThis) pThis->isResizing = true;
            return 0;

        case WM_EXITSIZEMOVE:
            if (pThis) {
                pThis->isResizing = false;
                if (pThis->renderer) {
                    RECT clientRect;
                    GetClientRect(hwnd, &clientRect);
                    pThis->width = clientRect.right - clientRect.left;
                    pThis->height = clientRect.bottom - clientRect.top;
                    pThis->renderer->resize(pThis->width, pThis->height);
                }
            }
            return 0;

        case WM_SIZE:
            if (pThis) {
                if (wParam == SIZE_MINIMIZED) {
                    pThis->isMinimized = true;
                } else {
                    pThis->isMinimized = false;

                    if (!pThis->isResizing && pThis->renderer) {
                        pThis->width = LOWORD(lParam);
                        pThis->height = HIWORD(lParam);
                        pThis->renderer->resize(pThis->width, pThis->height);
                    }
                }
            }
            return 0;

        case WM_SYSKEYDOWN:
            if (pThis && pThis->editorHandlesKeys) break;
            if (wParam == VK_RETURN && (lParam & (1 << 29))) {
                if (pThis) pThis->setFullscreen(!pThis->isFullscreen);
                return 0;
            }
            break;

        case WM_KEYDOWN:
            if (pThis && pThis->editorHandlesKeys) break;
            if (wParam == VK_F11) {
                if (pThis) pThis->setFullscreen(!pThis->isFullscreen);
                return 0;
            }
            if (wParam == VK_ESCAPE && (!pThis || pThis->closeOnEscape)) {
                PostQuitMessage(0);
                return 0;
            }
            if (wParam == VK_F2) {
                isCursorClipped = !isCursorClipped;
                if (isCursorClipped) {
                    ClipCursorToWindow(hwnd);
                } else {
                    ClipCursor(nullptr);
                }
            }
            break;

        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
        }

        return DefWindowProc(hwnd, uMsg, wParam, lParam);
    }
}
