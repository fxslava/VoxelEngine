#pragma once
#include <cstdint>

namespace rhi {
    struct graphicsSettings {
        int width{ 1920 };
        int height{ 1080 };

        int renderWidth{ 1920 };
        int renderHeight{ 1080 };

#ifdef RETAIL_BUILD
        bool vsync{ true };
#else
        bool vsync{ false };
#endif
        bool fullscreen{ false };
        uint32_t frameCount{ 2 };

        uint32_t refreshRateNumerator{ 0 };
        uint32_t refreshRateDenominator{ 0 };
        bool pipelineFrames{ false };
    };

    struct DisplayMode {
        uint32_t width;
        uint32_t height;
        uint32_t refreshRateNum;
        uint32_t refreshRateDen;
    };
}
