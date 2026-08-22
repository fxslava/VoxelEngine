
#include "displayManager.h"
#include <algorithm>

namespace rhi {
    bool DisplayManager::queryDisplayModes(IDXGIAdapter1* adapter) {
        supportedModes.clear();

        Microsoft::WRL::ComPtr<IDXGIOutput> output;

        if (FAILED(adapter->EnumOutputs(0, &output))) {
            return false;
        }

        UINT numModes = 0;
        DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM;

        if (FAILED(output->GetDisplayModeList(format, 0, &numModes, nullptr))) {
            return false;
        }

        std::vector<DXGI_MODE_DESC> modeDescs(numModes);

        if (FAILED(output->GetDisplayModeList(format, 0, &numModes, modeDescs.data()))) {
            return false;
        }

        for (const auto& desc : modeDescs) {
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

        if (!supportedModes.empty()) {
            nativeMode = supportedModes.back();
        }

        return true;
    }

    graphicsSettings DisplayManager::validate(const graphicsSettings& requestedSettings) const {
        graphicsSettings validSettings = requestedSettings;

        if (supportedModes.empty()) return validSettings;

        bool resolutionFound = false;

        for (const auto& mode : supportedModes) {
            if (mode.width == static_cast<uint32_t>(validSettings.width) &&
                mode.height == static_cast<uint32_t>(validSettings.height)) {
                resolutionFound = true;

                if (validSettings.refreshRateNumerator == 0) {
                    validSettings.refreshRateNumerator = mode.refreshRateNum;
                    validSettings.refreshRateDenominator = mode.refreshRateDen;
                }
            }
        }

        if (!resolutionFound) {
            validSettings.width = nativeMode.width;
            validSettings.height = nativeMode.height;
            validSettings.refreshRateNumerator = nativeMode.refreshRateNum;
            validSettings.refreshRateDenominator = nativeMode.refreshRateDen;
        }

        if (validSettings.frameCount < 2) validSettings.frameCount = 2;
        if (validSettings.frameCount > 3) validSettings.frameCount = 3;

        return validSettings;
    }
}
