#pragma once
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl.h>
#include <DirectXMath.h>
#include <system_error>
#include <stdexcept>
#include <string>
#include <winerror.h>
#include <comdef.h>
#include <cuda.h>
#include <iostream>

#include "logger.h"

namespace core {

    inline std::wstring stringToWstring(const std::string& str) {
        if (str.empty()) return std::wstring();
        
        int size_needed = MultiByteToWideChar(CP_UTF8, 0, &str[0], (int)str.size(), NULL, 0);
        
        std::wstring wstrTo(size_needed, 0);
        MultiByteToWideChar(CP_UTF8, 0, &str[0], (int)str.size(), &wstrTo[0], size_needed);
        
        return wstrTo;
    }

    inline void throwIfFailed(HRESULT hr, const char* file, int line) {
        if (FAILED(hr)) {
            _com_error err(hr);
            std::string message = std::system_category().message(hr);
            
            // Пишем красивую ошибку во все синки (консоль, файл, VS Output)
            LOG_CRITICAL("DirectX 12 Critical Error! Message: {}, HRESULT: {:#010x}, File: {}, Line: {}", 
                         message, (uint32_t)hr, file, line);
            
            // Собираем минимальную строку для совместимости с try/catch блоками
            std::string fullError = "DirectX 12 Critical Error!\nMessage: " + message + 
                                    "\nHRESULT: " + std::to_string(hr);
            
            throw std::runtime_error(fullError);
        }
    }

    inline std::wstring getAssetFullPath(const std::wstring& assetName) {
        wchar_t path[MAX_PATH];
        GetModuleFileNameW(nullptr, path, MAX_PATH);
        std::wstring exePath(path);
        size_t lastSlash = exePath.find_last_of(L"\\/");
        return exePath.substr(0, lastSlash + 1) + assetName;
    }

    inline std::string getAssetFullPath(const std::string& assetName) {
	    char path[MAX_PATH];
	    // Используем ANSI версию функции (GetModuleFileNameA)
	    GetModuleFileNameA(nullptr, path, MAX_PATH);
	    
	    std::string exePath(path);
	    size_t lastSlash = exePath.find_last_of("\\/");
	    
	    // Если разделитель не найден, возвращаем просто имя ассета
	    if (lastSlash == std::string::npos) {
	        return assetName;
	    }
	    
	    return exePath.substr(0, lastSlash + 1) + assetName;
	}

    // Генерация последовательности Халтона
    inline float halton(uint32_t index, uint32_t base) {
        float f = 1.0f;
        float r = 0.0f;
        while (index > 0) {
            f /= static_cast<float>(base);
            r += f * static_cast<float>(index % base);
            index /= base;
        }
        return r;
    }

    // Получаем Jitter для текущего кадра (обычно используют 16 фаз для TAA)
    inline DirectX::XMFLOAT2 getJitter(uint64_t frameIndex, uint32_t screenWidth, uint32_t screenHeight) {
        // Берем индекс от 1 до 16
        uint32_t index = (frameIndex % 16) + 1; 

        // Халтон (база 2 и 3) дает значения от 0 до 1. 
        // Смещаем их в -0.5 .. 0.5 и делим на разрешение экрана
        float jitterX = (halton(index, 2) - 0.5f) / static_cast<float>(screenWidth);
        float jitterY = (halton(index, 3) - 0.5f) / static_cast<float>(screenHeight);

        return { jitterX * 2.0f, jitterY * 2.0f }; // Умножаем на 2.0, так как NDC пространство от -1 до 1
    }

    inline bool getCudaFormatFromDxgi(DXGI_FORMAT format, CUarray_format& outCuFormat, unsigned int& outNumChannels) {
        switch (format) {
            case DXGI_FORMAT_R32_FLOAT:
                outCuFormat = CU_AD_FORMAT_FLOAT;
                outNumChannels = 1;
                return true;
            case DXGI_FORMAT_R32G32_FLOAT:
                outCuFormat = CU_AD_FORMAT_FLOAT;
                outNumChannels = 2;
                return true;
            case DXGI_FORMAT_R32G32B32A32_FLOAT:
                outCuFormat = CU_AD_FORMAT_FLOAT;
                outNumChannels = 4;
                return true;
            case DXGI_FORMAT_R16G16_FLOAT:
                outCuFormat = CU_AD_FORMAT_HALF;
                outNumChannels = 2;
                return true;
            case DXGI_FORMAT_R16G16B16A16_FLOAT:
                outCuFormat = CU_AD_FORMAT_HALF;
                outNumChannels = 4;
                return true;
            case DXGI_FORMAT_R8_UNORM:
                outCuFormat = CU_AD_FORMAT_UNSIGNED_INT8;
                outNumChannels = 1;
                return true;
            case DXGI_FORMAT_R8G8B8A8_UNORM:
            case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
                outCuFormat = CU_AD_FORMAT_UNSIGNED_INT8;
                outNumChannels = 4;
                return true;
            default:
                std::cerr << "[dxHelper] Unsupported DXGI_FORMAT for CUDA interop: " << format << "\n";
                return false;
        }
    }
}

#define DX_CHECK(hr) core::throwIfFailed(hr, __FILE__, __LINE__)