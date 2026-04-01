#pragma once
#include <d3d12.h>
#include <dxcapi.h>
#include <wrl.h>
#include <string>
#include <vector>
#include <unordered_map>
#include "core/hash.h"
#include "assets/AssetManager.h"
#include "rhi/pipeline/shaderReflector.h"

namespace rhi {

    struct ShaderMacro {
        std::wstring name;
        std::wstring value;
    };

    struct ShaderDesc {
        std::wstring path;
        std::wstring entryPoint;
        std::wstring targetProfile;
        std::vector<ShaderMacro> defines;

        size_t computeHash() const {
            std::size_t seed = 0;
            core::hash_combine(seed, path, entryPoint, targetProfile);
            for (const auto& macro : defines) {
                core::hash_combine(seed, macro.name, macro.value);
            }
            return seed;
        }
    };

    struct CachedShader {
        Microsoft::WRL::ComPtr<IDxcBlob> blob;
        shaderReflector reflector;
    };

    class shaderCache {
    private:
        core::AssetManager* assets = nullptr;
        std::unordered_map<size_t, CachedShader> cache;

        Microsoft::WRL::ComPtr<IDxcUtils> dxcUtils;
        Microsoft::WRL::ComPtr<IDxcCompiler3> dxcCompiler;
        Microsoft::WRL::ComPtr<IDxcIncludeHandler> includeHandler;

        Microsoft::WRL::ComPtr<IDxcBlob> compileShader(const ShaderDesc& desc);

        void logReflection(const ShaderDesc& desc, const shaderReflector& reflector);

    public:
        shaderCache();
        void initialize(core::AssetManager* assetManager) { assets = assetManager; }

        CachedShader* getOrCompile(const ShaderDesc& desc);
        void clear();
    };
}