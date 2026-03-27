#pragma once
#include <windows.h>

namespace core {
    class iRenderer {
    public:
        virtual ~iRenderer() = default;
        virtual void initialize(HWND hwnd, int width, int height) = 0;
        virtual void render() = 0;
        virtual void destroy() = 0;
    };
}