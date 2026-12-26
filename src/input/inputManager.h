#pragma once
#include <windows.h>

namespace input {
    class InputManager {
    private:
        bool currentKeys[256] = { false };
        bool previousKeys[256] = { false };

        float mouseX = 0.0f;
        float mouseY = 0.0f;
        float mouseDeltaX = 0.0f;
        float mouseDeltaY = 0.0f;
        bool firstMouseInput = true;

        bool rightMouseDown = false;

    public:
        void initialize() {}

        void update() {
            for (int i = 0; i < 256; ++i) {
                previousKeys[i] = currentKeys[i];
            }

            mouseDeltaX = 0.0f;
            mouseDeltaY = 0.0f;
        }

        void processMessage(UINT message, WPARAM wParam, LPARAM lParam) {
            switch (message) {
                case WM_KILLFOCUS:
                    for (auto& key : currentKeys) key = false;
                    rightMouseDown = false;
                    firstMouseInput = true;
                    update();
                    break;

                case WM_KEYDOWN:
                case WM_SYSKEYDOWN:
                    if (wParam < 256) currentKeys[wParam] = true;
                    break;

                case WM_KEYUP:
                case WM_SYSKEYUP:
                    if (wParam < 256) currentKeys[wParam] = false;
                    break;

                case WM_RBUTTONDOWN:
                    rightMouseDown = true;
                    break;

                case WM_RBUTTONUP:
                    rightMouseDown = false;
                    break;

                case WM_MOUSEMOVE: {
                    float newX = static_cast<float>(LOWORD(lParam));
                    float newY = static_cast<float>(HIWORD(lParam));

                    if (firstMouseInput) {
                        mouseX = newX;
                        mouseY = newY;
                        firstMouseInput = false;
                    }

                    if (rightMouseDown) {
                        mouseDeltaX = newX - mouseX;
                        mouseDeltaY = newY - mouseY;
                    }

                    mouseX = newX;
                    mouseY = newY;
                    break;
                }
            }
        }

        bool isKeyDown(int vkCode) const {
            if (vkCode < 0 || vkCode >= 256) return false;
            return currentKeys[vkCode];
        }

        bool isKeyPressed(int vkCode) const {
            if (vkCode < 0 || vkCode >= 256) return false;
            return currentKeys[vkCode] && !previousKeys[vkCode];
        }

        bool isRightMouseDown() const { return rightMouseDown; }
        float getMouseDeltaX() const { return mouseDeltaX; }
        float getMouseDeltaY() const { return mouseDeltaY; }
    };
}
