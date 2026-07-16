// src/rhi/device/displayManager.h
#pragma once
#include <dxgi1_6.h>
#include <wrl.h>
#include <vector>
#include "rhi/device/graphicsSettings.h"

namespace rhi {
    class DisplayManager {
    private:
        std::vector<DisplayMode> supportedModes;
        DisplayMode nativeMode{};

    public:
        // Query the adapter (GPU) and the monitor (Output)
        bool queryDisplayModes(IDXGIAdapter1* adapter);

        // Get the list of all modes (e.g. for a settings menu UI)
        const std::vector<DisplayMode>& getSupportedModes() const { return supportedModes; }
        
        // Get the monitor's native resolution
        const DisplayMode& getNativeMode() const { return nativeMode; }

        // Validation: if the settings are broken, returns a corrected, safe copy
        graphicsSettings validate(const graphicsSettings& requestedSettings) const;
    };
}