#include "core/window.h"
#include "input/inputManager.h"
#include <imgui.h>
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

    bool window::initialize(LPCSTR title)
    {
        WNDCLASS wc = {};
        wc.lpfnWndProc = WindowProc;
        wc.hInstance = GetModuleHandle(nullptr);
        wc.lpszClassName = "DX12WindowClass";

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
        ShowWindow(hwnd, SW_SHOW);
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

    // ==========================================
    // ЛОГИКА FULLSCREEN (Borderless)
    // ==========================================
    void window::toggleFullscreen() {
        isFullscreen = !isFullscreen;

        if (isFullscreen) {
            // Запоминаем текущие размеры окна перед расширением
            GetWindowRect(hwnd, &windowedRect);

            // Убираем рамки (WS_OVERLAPPEDWINDOW -> WS_POPUP)
            SetWindowLong(hwnd, GWL_STYLE, WS_POPUP | WS_VISIBLE);

            // Получаем размеры монитора, на котором сейчас окно
            HMONITOR hMonitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            MONITORINFO monitorInfo = {};
            monitorInfo.cbSize = sizeof(MONITORINFO);
            GetMonitorInfo(hMonitor, &monitorInfo);

            // Растягиваем на весь экран
            SetWindowPos(hwnd, HWND_TOP,
                monitorInfo.rcMonitor.left, monitorInfo.rcMonitor.top,
                monitorInfo.rcMonitor.right - monitorInfo.rcMonitor.left,
                monitorInfo.rcMonitor.bottom - monitorInfo.rcMonitor.top,
                SWP_NOZORDER | SWP_FRAMECHANGED);
        } else {
            // Возвращаем рамки
            SetWindowLong(hwnd, GWL_STYLE, WS_OVERLAPPEDWINDOW | WS_VISIBLE);

            // Возвращаем старый размер
            SetWindowPos(hwnd, HWND_NOTOPMOST,
                windowedRect.left, windowedRect.top,
                windowedRect.right - windowedRect.left,
                windowedRect.bottom - windowedRect.top,
                SWP_NOZORDER | SWP_FRAMECHANGED);
        }
    }

    // ==========================================
    // ОБРАБОТКА СООБЩЕНИЙ
    // ==========================================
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
        // [NEW] Пользователь начал тянуть за край окна
        case WM_ENTERSIZEMOVE:
            if (pThis) pThis->isResizing = true;
            return 0;

        // [NEW] Пользователь отпустил край окна — делаем ресайз!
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
                    // Вызываем ресайз только если мы НЕ в процессе перетаскивания (например, при Maximize или Fullscreen)
                    if (!pThis->isResizing && pThis->renderer) {
                        pThis->width = LOWORD(lParam);
                        pThis->height = HIWORD(lParam);
                        pThis->renderer->resize(pThis->width, pThis->height);
                    }
                }
            }
            return 0;

        // [NEW] Горячая клавиша для Fullscreen (Alt + Enter)
        case WM_SYSKEYDOWN:
            if (wParam == VK_RETURN && (lParam & (1 << 29))) { // (1 << 29) проверяет, зажат ли Alt
                if (pThis) pThis->toggleFullscreen();
                return 0;
            }
            break;

        case WM_KEYDOWN:
            if (wParam == VK_F11) { // Альтернатива — по кнопке F11
                if (pThis) pThis->toggleFullscreen();
                return 0;
            }
            if (wParam == VK_ESCAPE) {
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