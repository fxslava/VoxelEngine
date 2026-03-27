#pragma once
#include <windows.h>
#include "core/iRenderer.h"

namespace core {
    class window {
    private:
        HWND windowHandle = nullptr;
        const wchar_t* windowClassName = L"DX12WindowClass";

        static LRESULT CALLBACK windowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam);

    public:
        bool initialize(int width, int height, const wchar_t* title, HINSTANCE hInstance);
        HWND getHandle() const;
        void run(iRenderer* renderer);
    };
}