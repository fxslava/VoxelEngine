#pragma once
#include <windows.h>
#include "core/iRenderer.h"
#include <entt/entt.hpp>

namespace core
{
    class window
    {
    private:
        HWND hwnd;
        int width;
        int height;
        iRenderer* renderer;

        entt::registry sceneRegistry;

        static LRESULT CALLBACK WindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam);

    public:
        window(int w, int h);
        ~window();

        bool initialize(LPCSTR title);
        void run(iRenderer* rendererInstance);

        HWND getHandle() const { return hwnd; }
        int getWidth() const { return width; }
        int getHeight() const { return height; }
    };
}