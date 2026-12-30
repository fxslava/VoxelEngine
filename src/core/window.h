#pragma once
#include <windows.h>
#include <functional>
#include <string>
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

        bool closeOnEscape = true;
        bool editorHandlesKeys = false;

        static LRESULT CALLBACK WindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam);

    public:
        window(int w, int h);
        ~window();

        void setInputManager(input::InputManager* im) { inputMgr = im; }
        void setRenderer(iRenderer* r) { renderer = r; }

        bool initialize(LPCSTR title, bool visible = true);
        bool processMessages();
        std::function<void(const std::wstring&)> onFileDrop;

        HWND getHandle() const { return hwnd; }
        int getWidth() const { return width; }
        int getHeight() const { return height; }

        void setFullscreen(bool state);
        void toggleFullscreen() { setFullscreen(!isFullscreen); }
        void setEditorHandlesKeys() { editorHandlesKeys = true; }
        void setCloseOnEscape(bool state) { closeOnEscape = state; }

        bool getIsResizing() const { return isResizing; }
        bool getIsMinimized() const { return isMinimized; }
    };
}
