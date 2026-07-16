#include "rhi/pipeline/shaderSystem.h"
#include <stdexcept>
#include <vector>
#include <string>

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

    bool shaderCache::compileShader(const ShaderDesc& desc, CachedShader& outShader) {
        std::vector<uint8_t> sourceData = assets->readRawBytesSync(desc.path);
        
        if (sourceData.empty()) {
            OutputDebugStringA("Failed to load shader source via AssetManager!\n");
            return false;
        }

        DxcBuffer sourceBuffer;
        sourceBuffer.Ptr = sourceData.data();
        sourceBuffer.Size = sourceData.size();
        sourceBuffer.Encoding = DXC_CP_ACP;

        std::vector<LPCWSTR> arguments = {
            desc.path.c_str(),
            L"-E", desc.entryPoint.c_str(),
            L"-T", desc.targetProfile.c_str(),
            L"-Qstrip_reflect", // Keep it! Extremely useful for Release.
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
        HRESULT hr = dxcCompiler->Compile(
            &sourceBuffer,
            arguments.data(),
            (UINT32)arguments.size(),
            includeHandler.Get(),
            IID_PPV_ARGS(&result)
        );

        Microsoft::WRL::ComPtr<IDxcBlobUtf8> errors;
        result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
        if (errors != nullptr && errors->GetStringLength() > 0) {
            OutputDebugStringA(errors->GetStringPointer());
            throw std::runtime_error("Shader compilation failed.");
        }

        // 1. Get the clean, stripped binary for the GPU
        result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&outShader.blob), nullptr);

        // 2. [NEW] Extract the separate reflection blob!
        Microsoft::WRL::ComPtr<IDxcBlob> reflectionBlob;
        if (SUCCEEDED(result->GetOutput(DXC_OUT_REFLECTION, IID_PPV_ARGS(&reflectionBlob), nullptr)) && reflectionBlob != nullptr) {
            // Feed the reflector full data including strings
            outShader.reflector.reflect(reflectionBlob.Get());
        } else {
            // Fallback in case -Qstrip_reflect gets removed
            outShader.reflector.reflect(outShader.blob.Get());
        }
        
        return outShader.blob != nullptr;
    }

    CachedShader* shaderCache::getOrCompile(const ShaderDesc& desc) {
        size_t hash = desc.computeHash();
        auto it = cache.find(hash);
        if (it != cache.end()) {
            return &it->second; 
        }

        CachedShader newShader;
        
        // Compile and reflect in a single pass
        if (compileShader(desc, newShader)) {
            logReflection(desc, newShader.reflector);
            cache[hash] = std::move(newShader);
            return &cache[hash];
        }

        return nullptr;
    }

    void shaderCache::logReflection(const ShaderDesc& desc, const shaderReflector& reflector) {
        // Convert the wstring (entryPoint) to string for output
        std::string entry(desc.entryPoint.begin(), desc.entryPoint.end());
        std::string path(desc.path.begin(), desc.path.end());
        
        // Extract the short file name from the path (optional, for readability)
        size_t lastSlash = path.find_last_of("/\\");
        std::string fileName = (lastSlash != std::string::npos) ? path.substr(lastSlash + 1) : path;

        const auto& rDesc = reflector.getDesc();
        char msg[512];
        
        sprintf_s(msg, "[ShaderCache] Compiled & Reflected: %s::%s | Bound resources: %d\n", 
                  fileName.c_str(), entry.c_str(), rDesc.BoundResources);
        OutputDebugStringA(msg);

        for (const auto& bind : reflector.getBindings()) {
            sprintf_s(msg, "    -> %s (Type: %d, Slot: %d, Space: %d)\n", 
                      bind.name.c_str(), bind.type, bind.bindPoint, bind.space);
            OutputDebugStringA(msg);
        }
    }

    void shaderCache::clear() {
        cache.clear();
    }
}