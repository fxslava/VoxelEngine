// src/rhi/device/displayManager.cpp
#include "displayManager.h"
#include <algorithm>

namespace rhi {

    bool DisplayManager::queryDisplayModes(IDXGIAdapter1* adapter) {
        supportedModes.clear();

        Microsoft::WRL::ComPtr<IDXGIOutput> output;
        // Берем первый монитор (индекс 0). Для мультимониторных систем тут нужен цикл.
        if (FAILED(adapter->EnumOutputs(0, &output))) {
            return false;
        }

        UINT numModes = 0;
        DXGI_FORMAT format = DXGI_FORMAT_R8G8B8A8_UNORM;

        // 1. Узнаем количество доступных режимов
        if (FAILED(output->GetDisplayModeList(format, 0, &numModes, nullptr))) {
            return false;
        }

        std::vector<DXGI_MODE_DESC> modeDescs(numModes);
        // 2. Получаем сами режимы
        if (FAILED(output->GetDisplayModeList(format, 0, &numModes, modeDescs.data()))) {
            return false;
        }

        // 3. Фильтруем и сохраняем
        for (const auto& desc : modeDescs) {
            // Отбрасываем чересстрочную развертку (Interlaced)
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

        // Сохраняем самое высокое разрешение как "родное" (обычно оно последнее в списке)
        if (!supportedModes.empty()) {
            nativeMode = supportedModes.back();
        }

        return true;
    }

    graphicsSettings DisplayManager::validate(const graphicsSettings& requestedSettings) const {
        graphicsSettings validSettings = requestedSettings;

        // Если список пуст (что-то пошло не так с DXGI), возвращаем как есть или хардкодим безопасный минимум
        if (supportedModes.empty()) return validSettings;

        bool resolutionFound = false;

        // Ищем точное совпадение по разрешению
        for (const auto& mode : supportedModes) {
            if (mode.width == validSettings.width && mode.height == validSettings.height) {
                resolutionFound = true;
                
                // Если частота не задана, берем максимальную для этого разрешения
                if (validSettings.refreshRateNumerator == 0) {
                    validSettings.refreshRateNumerator = mode.refreshRateNum;
                    validSettings.refreshRateDenominator = mode.refreshRateDen;
                }
            }
        }

        // Если пользователь запросил несуществующее разрешение (например 9999x9999), сбрасываем в Native
        if (!resolutionFound) {
            validSettings.width = nativeMode.width;
            validSettings.height = nativeMode.height;
            validSettings.refreshRateNumerator = nativeMode.refreshRateNum;
            validSettings.refreshRateDenominator = nativeMode.refreshRateDen;
        }

        // Защита от дурака: минимальные требования к буферам
        if (validSettings.frameCount < 2) validSettings.frameCount = 2;
        if (validSettings.frameCount > 3) validSettings.frameCount = 3; // Triple buffering максимум

        return validSettings;
    }
}