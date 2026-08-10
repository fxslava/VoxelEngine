#pragma once
#include <windows.h>
#include "core/iRenderer.h"
#include <entt/entt.hpp>

namespace input { class InputManager; }

namespace core
{
    class window
    {
    private:
        HWND hwnd;
        int width;
        int height;
        iRenderer* renderer;

        input::InputManager* inputMgr = nullptr;

        entt::registry sceneRegistry;

        bool isFullscreen = false;
        bool isResizing = false;
        bool isMinimized = false;
        RECT windowedRect = {};

        // Escape quits the game, where it is the only way out of an exclusive
        // input grab. A tool front end wants that key for cancelling whatever it
        // is doing, so it can opt out.
        bool closeOnEscape = true;

        static LRESULT CALLBACK WindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam);

    public:
        window(int w, int h);
        ~window();

        void setInputManager(input::InputManager* im) { inputMgr = im; }
        void setRenderer(iRenderer* r) { renderer = r; }

        bool initialize(LPCSTR title);
        bool processMessages();

        HWND getHandle() const { return hwnd; }
        int getWidth() const { return width; }
        int getHeight() const { return height; }

        void setFullscreen(bool state);
        void setCloseOnEscape(bool state) { closeOnEscape = state; }

        bool getIsResizing() const { return isResizing; }
        bool getIsMinimized() const { return isMinimized; }
    };
}