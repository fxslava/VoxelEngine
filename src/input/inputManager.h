#pragma once
#include <windows.h>

namespace input {

    class InputManager {
    private:
        // Arrays for key states (256 Win32 virtual key codes)
        bool currentKeys[256] = { false };
        bool previousKeys[256] = { false };

        // Mouse state
        float mouseX = 0.0f;
        float mouseY = 0.0f;
        float mouseDeltaX = 0.0f;
        float mouseDeltaY = 0.0f;
        bool firstMouseInput = true; // Prevents the camera from jerking on the first click

        bool rightMouseDown = false;

    public:
        void initialize() {}

        // Call at the start of every frame (before window message processing)
        void update() {
            // Save the previous key states so we can detect clicks (single presses)
            for (int i = 0; i < 256; ++i) {
                previousKeys[i] = currentKeys[i];
            }
            
            // Reset the mouse delta every frame!
            mouseDeltaX = 0.0f;
            mouseDeltaY = 0.0f;
        }

        // Call from WindowProc (or wherever the message loop is handled)
        void processMessage(UINT message, WPARAM wParam, LPARAM lParam) {
            switch (message) {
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

                    // Only accumulate the delta while the right button is held (convenient for debugging with ImGui)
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

        // --- Convenience getters for gameplay code ---

        // Is the key held down (for WASD movement)
        bool isKeyDown(int vkCode) const {
            if (vkCode < 0 || vkCode >= 256) return false;
            return currentKeys[vkCode];
        }

        // Was it pressed this exact frame (for one-shot actions like Jump)
        bool isKeyPressed(int vkCode) const {
            if (vkCode < 0 || vkCode >= 256) return false;
            return currentKeys[vkCode] && !previousKeys[vkCode];
        }

        bool isRightMouseDown() const { return rightMouseDown; }
        float getMouseDeltaX() const { return mouseDeltaX; }
        float getMouseDeltaY() const { return mouseDeltaY; }
    };
}