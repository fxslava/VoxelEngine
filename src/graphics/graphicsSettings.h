#pragma once
#include <cstdint>

namespace graphics {
    struct graphicsSettings {
        int width{ 1280 };
        int height{ 720 };
        bool vsync{ true };
        bool fullscreen{ false };
        uint32_t frameCount{ 2 }; // Double buffering by default
    };
}