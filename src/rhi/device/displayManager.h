
#pragma once
#include <dxgi1_6.h>
#include <wrl.h>
#include <vector>
#include "core/graphicsSettings.h"

namespace rhi {
    class DisplayManager {
    private:
        std::vector<DisplayMode> supportedModes;
        DisplayMode nativeMode{};

    public:
        bool queryDisplayModes(IDXGIAdapter1* adapter);

        const std::vector<DisplayMode>& getSupportedModes() const { return supportedModes; }

        const DisplayMode& getNativeMode() const { return nativeMode; }

        graphicsSettings validate(const graphicsSettings& requestedSettings) const;
    };
}
