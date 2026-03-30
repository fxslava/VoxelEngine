#include "core/window.h"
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

    void window::run(iRenderer* rendererInstance)
    {
        renderer = rendererInstance;

        renderer->populateDefaultScene(sceneRegistry);

        if (isCursorClipped) {
            ClipCursorToWindow(hwnd);
        }

        MSG msg = {};
        bool running = true;
        while (running)
        {
            while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE))
            {
                if (msg.message == WM_QUIT) {
                    running = false;
                }
                TranslateMessage(&msg);
                DispatchMessage(&msg);
            }

            if (!renderer->render(sceneRegistry))
            {
                if (renderer->isDeviceLost())
                {
                    std::cout << "Device lost! Attempting to recreate..." << std::endl;
                    renderer->destroy();
                    renderer->initialize(hwnd, width, height);
                    
                    sceneRegistry.clear();
                    renderer->populateDefaultScene(sceneRegistry);
                }
                else
                {
                    running = false;
                }
            }
        }
    }

    LRESULT CALLBACK window::WindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam)
    {
        if (ImGui_ImplWin32_WndProcHandler(hwnd, uMsg, wParam, lParam))
            return true;

        window* pThis = reinterpret_cast<window*>(GetWindowLongPtr(hwnd, GWLP_USERDATA));

        switch (uMsg)
        {
        case WM_ACTIVATE:
            if (LOWORD(wParam) == WA_INACTIVE) {
                ClipCursor(nullptr);
            } else {
                if (isCursorClipped) ClipCursorToWindow(hwnd);
            }
            return 0;

        case WM_SIZE:
            if (pThis && pThis->renderer && wParam != SIZE_MINIMIZED) {
                int newWidth = LOWORD(lParam);
                int newHeight = HIWORD(lParam);
                pThis->width = newWidth;
                pThis->height = newHeight;
                pThis->renderer->resize(newWidth, newHeight);
            }
            return 0;

        case WM_KEYDOWN:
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