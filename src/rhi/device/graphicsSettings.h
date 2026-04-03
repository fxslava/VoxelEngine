// src/rhi/graphicsSettings.h
#pragma once
#include <cstdint>

namespace rhi {
    struct graphicsSettings {
        int width{ 1280 };
        int height{ 720 };
        bool vsync{ true };
        bool fullscreen{ false };
        uint32_t frameCount{ 2 }; 
        
        uint32_t refreshRateNumerator{ 0 };
        uint32_t refreshRateDenominator{ 0 };
    };

    struct DisplayMode {
        uint32_t width;
        uint32_t height;
        uint32_t refreshRateNum;
        uint32_t refreshRateDen;
    };
}