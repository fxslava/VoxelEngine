#pragma once
#include <d3d12.h>
#include <dxcapi.h>
#include <wrl.h>
#include <string>
#include <unordered_map>

namespace rhi {
    // =========================================
    // Single Responsibility: Compiles and caches shader bytecode
    // =========================================
    class shaderCache {
    private:
        std::unordered_map<std::string, Microsoft::WRL::ComPtr<IDxcBlob>> cache;

        Microsoft::WRL::ComPtr<IDxcUtils> dxcUtils;
        Microsoft::WRL::ComPtr<IDxcCompiler3> dxcCompiler;
        Microsoft::WRL::ComPtr<IDxcIncludeHandler> includeHandler;

        Microsoft::WRL::ComPtr<IDxcBlob> compileFromFile(const std::wstring& filename, const std::wstring& entryPoint, const std::wstring& target);

    public:
        shaderCache();

        // Returns cached shader or compiles it if not found
        IDxcBlob* getOrCompile(const std::string& name, const std::wstring& filename, const std::wstring& entryPoint, const std::wstring& target);
        
        void clear();
    };
}