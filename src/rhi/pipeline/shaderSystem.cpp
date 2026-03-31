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

    Microsoft::WRL::ComPtr<IDxcBlob> shaderCache::compileShader(const ShaderDesc& desc) {
        Microsoft::WRL::ComPtr<IDxcBlobEncoding> sourceBlob;
        if (FAILED(dxcUtils->LoadFile(desc.path.c_str(), nullptr, &sourceBlob))) {
            throw std::runtime_error("Failed to load shader file.");
        }

        DxcBuffer sourceBuffer;
        sourceBuffer.Ptr = sourceBlob->GetBufferPointer();
        sourceBuffer.Size = sourceBlob->GetBufferSize();
        sourceBuffer.Encoding = DXC_CP_ACP;

        std::vector<LPCWSTR> arguments = {
            desc.path.c_str(),
            L"-E", desc.entryPoint.c_str(),
            L"-T", desc.targetProfile.c_str(),
            L"-Qstrip_reflect",
            L"-enable-16bit-types"
        };

#if defined(_DEBUG)
        arguments.push_back(L"-Zi");
        arguments.push_back(L"-Od");
        arguments.push_back(L"-Qembed_debug");
#endif

        std::vector<std::wstring> defineStrings;
        for (const auto& macro : desc.defines) {
            arguments.push_back(L"-D");
            defineStrings.push_back(macro.name + L"=" + macro.value);
            arguments.push_back(defineStrings.back().c_str());
        }

        Microsoft::WRL::ComPtr<IDxcResult> result;
        dxcCompiler->Compile(&sourceBuffer, arguments.data(), static_cast<UINT32>(arguments.size()), includeHandler.Get(), IID_PPV_ARGS(&result));

        Microsoft::WRL::ComPtr<IDxcBlobUtf8> errors;
        result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
        if (errors != nullptr && errors->GetStringLength() > 0) {
            OutputDebugStringA(errors->GetStringPointer());
            throw std::runtime_error("Shader compilation failed.");
        }

        Microsoft::WRL::ComPtr<IDxcBlob> shaderBlob;
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&shaderBlob), nullptr);
        
        return shaderBlob;
    }

    IDxcBlob* shaderCache::getOrCompile(const ShaderDesc& desc) {
        size_t hash = desc.computeHash();
        auto it = cache.find(hash);
        if (it != cache.end()) {
            return it->second.Get();
        }

        Microsoft::WRL::ComPtr<IDxcBlob> shader = compileShader(desc);
        cache[hash] = shader;
        return shader.Get();
    }

    void shaderCache::clear() {
        cache.clear();
    }
}