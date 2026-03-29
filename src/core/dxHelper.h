#pragma once
#include <system_error>
#include <stdexcept>
#include <string>
#include <winerror.h>
#include <comdef.h>

namespace core {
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
}

#define DX_CHECK(hr) core::throwIfFailed(hr, __FILE__, __LINE__)