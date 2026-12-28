#include "rhi/pipeline/shaderSystem.h"
#include "rhi/dxHelper.h"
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
            L"-Qstrip_reflect",
            L"-enable-16bit-types"
        };

#if defined(_DEBUG)
        arguments.push_back(L"-Zi");
        arguments.push_back(L"-Od");
        arguments.push_back(L"-Qembed_debug");
#endif

        std::vector<std::wstring> defineStrings;
        // The argument array retains c_str pointers, including small-string storage.
        defineStrings.reserve(desc.defines.size());
        for (const auto& macro : desc.defines) {
            arguments.push_back(L"-D");
            defineStrings.push_back(macro.name + L"=" + macro.value);
            arguments.push_back(defineStrings.back().c_str());
        }

        const std::string shaderLabel = core::wstringToString(desc.path) + ":" +
                                        core::wstringToString(desc.entryPoint);

        Microsoft::WRL::ComPtr<IDxcResult> result;
        HRESULT hr = dxcCompiler->Compile(
            &sourceBuffer,
            arguments.data(),
            (UINT32)arguments.size(),
            includeHandler.Get(),
            IID_PPV_ARGS(&result)
        );

        if (FAILED(hr) || result == nullptr) {
            LOG_ERROR("DXC Compile() could not run for '{}' (HRESULT {:#010x})",
                      shaderLabel, static_cast<uint32_t>(hr));
            return false;
        }

        HRESULT compileStatus = S_OK;
        if (FAILED(result->GetStatus(&compileStatus))) {
            LOG_ERROR("DXC GetStatus() failed for '{}'", shaderLabel);
            return false;
        }

        Microsoft::WRL::ComPtr<IDxcBlobUtf8> errors;
        if (SUCCEEDED(result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr)) &&
            errors != nullptr && errors->GetStringLength() > 0) {
            if (FAILED(compileStatus)) {
                LOG_ERROR("Shader compilation failed for '{}':\n{}", shaderLabel, errors->GetStringPointer());
            } else {
                LOG_WARN("Shader compiled with diagnostics for '{}':\n{}", shaderLabel, errors->GetStringPointer());
            }
        }

        if (FAILED(compileStatus)) {
            LOG_ERROR("DXC reported failure for '{}' (status {:#010x})",
                      shaderLabel, static_cast<uint32_t>(compileStatus));
            return false;
        }

        if (FAILED(result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&outShader.blob), nullptr)) ||
            outShader.blob == nullptr) {
            LOG_ERROR("DXC produced no object blob for '{}'", shaderLabel);
            return false;
        }

        Microsoft::WRL::ComPtr<IDxcBlob> reflectionBlob;
        if (SUCCEEDED(result->GetOutput(DXC_OUT_REFLECTION, IID_PPV_ARGS(&reflectionBlob), nullptr)) && reflectionBlob != nullptr) {
            outShader.reflector.reflect(reflectionBlob.Get());
        } else {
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

        if (compileShader(desc, newShader)) {
            logReflection(desc, newShader.reflector);
            cache[hash] = std::move(newShader);
            return &cache[hash];
        }

        return nullptr;
    }

    void shaderCache::logReflection(const ShaderDesc& desc, const shaderReflector& reflector) {
        std::string entry = core::wstringToString(desc.entryPoint);
        std::string path  = core::wstringToString(desc.path);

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
