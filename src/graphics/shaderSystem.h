#pragma once
#include <d3d12.h>
#include <d3dcompiler.h>
#include <wrl.h>
#include <string>
#include <unordered_map>

namespace graphics {
    // =========================================
    // Single Responsibility: Compiles and caches shader bytecode
    // =========================================
    class shaderCache {
    private:
        std::unordered_map<std::string, Microsoft::WRL::ComPtr<ID3DBlob>> cache;

        Microsoft::WRL::ComPtr<ID3DBlob> compileFromFile(const std::wstring& filename, const std::string& entryPoint, const std::string& target);

    public:
        // Returns cached shader or compiles it if not found
        ID3DBlob* getOrCompile(const std::string& name, const std::wstring& filename, const std::string& entryPoint, const std::string& target);
        
        void clear();
    };
}