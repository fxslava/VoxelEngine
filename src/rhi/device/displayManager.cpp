// src/rhi/device/displayManager.cpp
#include "displayManager.h"
#include <algorithm>

namespace rhi {

    bool DisplayManager::queryDisplayModes(IDXGIAdapter1* adapter) {
        supportedModes.clear();

        Microsoft::WRL::ComPtr<IDXGIOutput> output;
        // Take the first monitor (index 0). Multi-monitor systems need a loop here.
        if (FAILED(adapter->EnumOutputs(0, &output))) {
            return false;
        }

        UINT numModes = 0;
        DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM;

        // 1. Query the number of available modes
        if (FAILED(output->GetDisplayModeList(format, 0, &numModes, nullptr))) {
            return false;
        }

        std::vector<DXGI_MODE_DESC> modeDescs(numModes);
        // 2. Fetch the modes themselves
        if (FAILED(output->GetDisplayModeList(format, 0, &numModes, modeDescs.data()))) {
            return false;
        }

        // 3. Filter and store
        for (const auto& desc : modeDescs) {
            // Discard interlaced modes
            if (desc.ScanlineOrdering == DXGI_MODE_SCANLINE_ORDER_UPPER_FIELD_FIRST || 
                desc.ScanlineOrdering == DXGI_MODE_SCANLINE_ORDER_LOWER_FIELD_FIRST) {
                continue;
            }

            DisplayMode mode;
            mode.width = desc.Width;
            mode.height = desc.Height;
            mode.refreshRateNum = desc.RefreshRate.Numerator;
            mode.refreshRateDen = desc.RefreshRate.Denominator;
            
            supportedModes.push_back(mode);
        }

        // Store the highest resolution as "native" (it's usually last in the list)
        if (!supportedModes.empty()) {
            nativeMode = supportedModes.back();
        }

        return true;
    }

    graphicsSettings DisplayManager::validate(const graphicsSettings& requestedSettings) const {
        graphicsSettings validSettings = requestedSettings;

        // If the list is empty (something went wrong with DXGI), return as-is or hardcode a safe minimum
        if (supportedModes.empty()) return validSettings;

        bool resolutionFound = false;

        // Look for an exact resolution match
        for (const auto& mode : supportedModes) {
            if (mode.width == static_cast<uint32_t>(validSettings.width) &&
                mode.height == static_cast<uint32_t>(validSettings.height)) {
                resolutionFound = true;
                
                // If no refresh rate was requested, take the maximum for this resolution
                if (validSettings.refreshRateNumerator == 0) {
                    validSettings.refreshRateNumerator = mode.refreshRateNum;
                    validSettings.refreshRateDenominator = mode.refreshRateDen;
                }
            }
        }

        // If the user requested a nonexistent resolution (e.g. 9999x9999), reset to native
        if (!resolutionFound) {
            validSettings.width = nativeMode.width;
            validSettings.height = nativeMode.height;
            validSettings.refreshRateNumerator = nativeMode.refreshRateNum;
            validSettings.refreshRateDenominator = nativeMode.refreshRateDen;
        }

        // Fool-proofing: minimum buffer requirements
        if (validSettings.frameCount < 2) validSettings.frameCount = 2;
        if (validSettings.frameCount > 3) validSettings.frameCount = 3; // Triple buffering at most

        return validSettings;
    }
}