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
            
            std::string fullError = "DirectX 12 Critical Error!\n"
                                    "Message: " + message + "\n"
                                    "HRESULT: " + std::to_string(hr) + "\n"
                                    "File: " + std::string(file) + "\n"
                                    "Line: " + std::to_string(line);
            
            OutputDebugStringA(fullError.c_str());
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
}

#define DX_CHECK(hr) core::throwIfFailed(hr, __FILE__, __LINE__)