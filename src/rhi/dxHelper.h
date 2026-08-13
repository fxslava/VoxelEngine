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

#include "core/logger.h"

namespace core {

    inline std::wstring stringToWstring(const std::string& str) {
        if (str.empty()) return std::wstring();
        
        int size_needed = MultiByteToWideChar(CP_UTF8, 0, &str[0], (int)str.size(), NULL, 0);
        
        std::wstring wstrTo(size_needed, 0);
        MultiByteToWideChar(CP_UTF8, 0, &str[0], (int)str.size(), &wstrTo[0], size_needed);
        
        return wstrTo;
    }

    inline std::string wstringToString(const std::wstring& wstr) {
        if (wstr.empty()) return std::string();

        int size_needed = WideCharToMultiByte(CP_UTF8, 0, &wstr[0], (int)wstr.size(), NULL, 0, NULL, NULL);

        std::string strTo(size_needed, 0);
        WideCharToMultiByte(CP_UTF8, 0, &wstr[0], (int)wstr.size(), &strTo[0], size_needed, NULL, NULL);

        return strTo;
    }

    inline void throwIfFailed(HRESULT hr, const char* file, int line) {
        if (FAILED(hr)) {
            _com_error err(hr);
            std::string message = std::system_category().message(hr);
            
            // Write a nicely formatted error to all sinks (console, file, VS Output)
            LOG_CRITICAL("DirectX 12 Critical Error! Message: {}, HRESULT: {:#010x}, File: {}, Line: {}", 
                         message, (uint32_t)hr, file, line);
            
            // Build a minimal string for compatibility with try/catch blocks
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
	    // Use the ANSI version of the function (GetModuleFileNameA)
	    GetModuleFileNameA(nullptr, path, MAX_PATH);
	    
	    std::string exePath(path);
	    size_t lastSlash = exePath.find_last_of("\\/");
	    
	    // If no separator is found, return just the asset name
	    if (lastSlash == std::string::npos) {
	        return assetName;
	    }
	    
	    return exePath.substr(0, lastSlash + 1) + assetName;
	}

    // Halton sequence generation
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

    // Get the jitter for the current frame (16 phases are typically used for TAA)
    inline DirectX::XMFLOAT2 getJitter(uint64_t frameIndex, uint32_t screenWidth, uint32_t screenHeight) {
        // Take an index from 1 to 16
        uint32_t index = (frameIndex % 16) + 1; 

        // Halton (base 2 and 3) yields values in 0..1.
        // Shift them into -0.5..0.5 and divide by the screen resolution
        float jitterX = (halton(index, 2) - 0.5f) / static_cast<float>(screenWidth);
        float jitterY = (halton(index, 3) - 0.5f) / static_cast<float>(screenHeight);

        return { jitterX * 2.0f, jitterY * 2.0f }; // Multiply by 2.0 since NDC space spans -1..1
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
            // The terrain canvas's cover/material channel. Two bytes rather than
            // four because they are always fetched together and never
            // separately: R is a coverage mask, G a material index. See
            // compute::svo::TerrainCanvas -- and note that anything sampling G
            // must point-filter, since a material index interpolated between 3
            // and 7 is 5, which is a different material.
            case DXGI_FORMAT_R8G8_UNORM:
                outCuFormat = CU_AD_FORMAT_UNSIGNED_INT8;
                outNumChannels = 2;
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