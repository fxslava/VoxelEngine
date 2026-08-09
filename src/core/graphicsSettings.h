// src/rhi/graphicsSettings.h
#pragma once
#include <cstdint>

namespace rhi {
    struct graphicsSettings {
        // Display (SwapChain / Window)
        int width{ 1920 };
        int height{ 1080 };
        
        // [NEW] Internal 3D Render Resolution
        int renderWidth{ 1920 };
        int renderHeight{ 1080 };
        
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