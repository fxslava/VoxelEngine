#include "rhi/pipeline/shaderSystem.h"
#include <stdexcept>
#include <vector>

#pragma comment(lib, "dxcompiler.lib") 

namespace rhi {

    shaderCache::shaderCache() {
        if (FAILED(DxcCreateInstance(CLSID_DxcUtils, IID_PPV_ARGS(&dxcUtils)))) {
            throw std::runtime_error("Failed to create DXC Utils.");
        }
        if (FAILED(DxcCreateInstance(CLSID_DxcCompiler, IID_PPV_ARGS(&dxcCompiler)))) {
            throw std::runtime_error("Failed to create DXC Compiler.");
        }
        dxcUtils->CreateDefaultIncludeHandler(&includeHandler);
    }

    Microsoft::WRL::ComPtr<IDxcBlob> shaderCache::compileFromFile(const std::wstring& filename, const std::wstring& entryPoint, const std::wstring& target) {
        
        Microsoft::WRL::ComPtr<IDxcBlobEncoding> sourceBlob;
        if (FAILED(dxcUtils->LoadFile(filename.c_str(), nullptr, &sourceBlob))) {
            throw std::runtime_error("Failed to load shader file.");
        }

        DxcBuffer sourceBuffer;
        sourceBuffer.Ptr = sourceBlob->GetBufferPointer();
        sourceBuffer.Size = sourceBlob->GetBufferSize();
        sourceBuffer.Encoding = DXC_CP_ACP;

        std::vector<LPCWSTR> arguments = {
            filename.c_str(),         
            L"-E", entryPoint.c_str(),
            L"-T", target.c_str(),    
            L"-Qstrip_reflect",       
            L"-enable-16bit-types"    
        };

#if defined(_DEBUG)
        arguments.push_back(L"-Zi"); // Включаем отладочную информацию
        arguments.push_back(L"-Od"); // Отключаем оптимизации
        arguments.push_back(L"-Qembed_debug"); // Встраиваем дебаг прямо в блоб
#endif

        Microsoft::WRL::ComPtr<IDxcResult> result;
        dxcCompiler->Compile(
            &sourceBuffer, 
            arguments.data(), 
            static_cast<UINT32>(arguments.size()), 
            includeHandler.Get(), 
            IID_PPV_ARGS(&result)
        );

        Microsoft::WRL::ComPtr<IDxcBlobUtf8> errors;
        result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
        if (errors != nullptr && errors->GetStringLength() > 0) {
            OutputDebugStringA(errors->GetStringPointer());
            throw std::runtime_error("Shader compilation failed. Check output window.");
        }

        Microsoft::WRL::ComPtr<IDxcBlob> shaderBlob;
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&shaderBlob), nullptr);
        
        return shaderBlob;
    }

    IDxcBlob* shaderCache::getOrCompile(const std::string& name, const std::wstring& filename, const std::wstring& entryPoint, const std::wstring& target) {
        auto it = cache.find(name);
        if (it != cache.end()) {
            return it->second.Get();
        }

        Microsoft::WRL::ComPtr<IDxcBlob> shader = compileFromFile(filename, entryPoint, target);
        cache[name] = shader;
        return shader.Get();
    }

    void shaderCache::clear() {
        cache.clear();
    }
}