#pragma once
#include <windows.h>
#include <entt/entt.hpp>
#include "core/components.h"

namespace core {
    class iRenderer {
    public:
        virtual ~iRenderer() = default;

        virtual void initialize(HWND hwnd, int width, int height) = 0;
        virtual void destroy() = 0;

        virtual uint32_t createDefaultTexture() = 0;
        virtual MeshComponent createDefaultCube() = 0;
        virtual bool render(entt::registry& registry) = 0;
        
        virtual void resize(int width, int height) = 0;
        virtual bool isDeviceLost() = 0;
    };
}