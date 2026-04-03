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
        // Опрашиваем адаптер (видеокарту) и монитор (Output)
        bool queryDisplayModes(IDXGIAdapter1* adapter);

        // Получить список всех режимов (например, для UI меню настроек)
        const std::vector<DisplayMode>& getSupportedModes() const { return supportedModes; }
        
        // Получить родное разрешение монитора
        const DisplayMode& getNativeMode() const { return nativeMode; }

        // Валидация: если настройки кривые, возвращает исправленную и безопасную копию
        graphicsSettings validate(const graphicsSettings& requestedSettings) const;
    };
}