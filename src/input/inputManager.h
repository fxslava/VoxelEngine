#pragma once
#include <windows.h>

namespace input {

    class InputManager {
    private:
        // Массивы для состояний клавиш (256 виртуальных кодов Win32)
        bool currentKeys[256] = { false };
        bool previousKeys[256] = { false };

        // Состояние мыши
        float mouseX = 0.0f;
        float mouseY = 0.0f;
        float mouseDeltaX = 0.0f;
        float mouseDeltaY = 0.0f;
        bool firstMouseInput = true; // Чтобы камера не дергалась при первом клике

        bool rightMouseDown = false;

    public:
        void initialize() {}

        // Вызывать в начале каждого кадра (до обработки оконных сообщений)
        void update() {
            // Сохраняем старые нажатия, чтобы ловить клики (одиночные нажатия)
            for (int i = 0; i < 256; ++i) {
                previousKeys[i] = currentKeys[i];
            }
            
            // Сбрасываем дельту мыши каждый кадр!
            mouseDeltaX = 0.0f;
            mouseDeltaY = 0.0f;
        }

        // Вызывать из WindowProc (или где у тебя обрабатывается цикл сообщений)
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

                    // Считаем сдвиг только если зажата правая кнопка (удобно для дебага с ImGui)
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

        // --- Удобные геттеры для Gameplay кода ---

        // Зажата ли кнопка (для движения WASD)
        bool isKeyDown(int vkCode) const {
            if (vkCode < 0 || vkCode >= 256) return false;
            return currentKeys[vkCode];
        }

        // Была ли нажата именно в этот кадр (для одиночных действий, типа Прыжок)
        bool isKeyPressed(int vkCode) const {
            if (vkCode < 0 || vkCode >= 256) return false;
            return currentKeys[vkCode] && !previousKeys[vkCode];
        }

        bool isRightMouseDown() const { return rightMouseDown; }
        float getMouseDeltaX() const { return mouseDeltaX; }
        float getMouseDeltaY() const { return mouseDeltaY; }
    };
}