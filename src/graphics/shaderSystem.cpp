#include "graphics/shaderSystem.h"
#include <stdexcept>

namespace graphics {
    Microsoft::WRL::ComPtr<ID3DBlob> shaderCache::compileFromFile(const std::wstring& filename, const std::string& entryPoint, const std::string& target) {
        UINT compileFlags = D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES;
#if defined(_DEBUG)
        compileFlags |= D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION;
#endif

        Microsoft::WRL::ComPtr<ID3DBlob> byteCode = nullptr;
        Microsoft::WRL::ComPtr<ID3DBlob> errors = nullptr;

        HRESULT hr = D3DCompileFromFile(
            filename.c_str(), 
            nullptr, 
            D3D_COMPILE_STANDARD_FILE_INCLUDE, 
            entryPoint.c_str(), 
            target.c_str(), 
            compileFlags, 
            0, 
            &byteCode, 
            &errors
        );

        if (errors != nullptr) {
            OutputDebugStringA((char*)errors->GetBufferPointer());
        }

        if (FAILED(hr)) {
            throw std::runtime_error("Failed to compile shader.");
        }

        return byteCode;
    }

    ID3DBlob* shaderCache::getOrCompile(const std::string& name, const std::wstring& filename, const std::string& entryPoint, const std::string& target) {
        auto it = cache.find(name);
        if (it != cache.end()) {
            return it->second.Get(); // Return cached
        }

        // Compile and store in cache
        Microsoft::WRL::ComPtr<ID3DBlob> shader = compileFromFile(filename, entryPoint, target);
        cache[name] = shader;
        return shader.Get();
    }

    void shaderCache::clear() {
        cache.clear();
    }
}