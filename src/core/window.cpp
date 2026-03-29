#include "core/window.h"
#include <thread>
#include <chrono>
#include "imgui_impl_win32.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace core {
    
    LRESULT CALLBACK window::windowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam) {
        if (ImGui_ImplWin32_WndProcHandler(hwnd, uMsg, wParam, lParam)) {
            return true;
        }

        window* win = reinterpret_cast<window*>(GetWindowLongPtr(hwnd, GWLP_USERDATA));

        switch (uMsg) {
            case WM_SIZE:
                if (win && win->currentRenderer && wParam != SIZE_MINIMIZED) {
                    win->currentWidth = LOWORD(lParam);
                    win->currentHeight = HIWORD(lParam);
                    if (win->currentWidth > 0 && win->currentHeight > 0) {
                        win->currentRenderer->resize(win->currentWidth, win->currentHeight);
                    }
                }
                return 0;

            case WM_DESTROY:
                PostQuitMessage(0);
                return 0;
        }

        return DefWindowProc(hwnd, uMsg, wParam, lParam);
    }

    bool window::initialize(int width, int height, const wchar_t* title, HINSTANCE hInstance) {
        currentWidth = width;
        currentHeight = height;

        WNDCLASSEXW wc = {};
        wc.cbSize = sizeof(WNDCLASSEXW);
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = windowProc;
        wc.hInstance = hInstance;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.lpszClassName = windowClassName;

        RegisterClassExW(&wc);

        RECT windowRect = { 0, 0, width, height };
        AdjustWindowRect(&windowRect, WS_OVERLAPPEDWINDOW, FALSE);

        windowHandle = CreateWindowExW(
            0, windowClassName, title,
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT, CW_USEDEFAULT,
            windowRect.right - windowRect.left,
            windowRect.bottom - windowRect.top,
            nullptr, nullptr, hInstance, nullptr
        );

        if (!windowHandle) return false;

        SetWindowLongPtr(windowHandle, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));

        ShowWindow(windowHandle, SW_SHOW);
        return true;
    }

    HWND window::getHandle() const { 
        return windowHandle; 
    }

    void window::handleDeviceLost() {
        if (!currentRenderer) return;
        
        currentRenderer->destroy();
        
        std::this_thread::sleep_for(std::chrono::seconds(2));
        
        currentRenderer->initialize(windowHandle, currentWidth, currentHeight);
    }

    void window::run(iRenderer* renderer) {
        currentRenderer = renderer;
        MSG msg = {};
        
        while (msg.message != WM_QUIT) {
            if (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)) {
                TranslateMessage(&msg);
                DispatchMessage(&msg);
            } else {
                if (!currentRenderer->render()) {
                    handleDeviceLost();
                }
            }
        }
    }
}