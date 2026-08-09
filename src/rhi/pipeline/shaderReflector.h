#pragma once
#include <d3d12.h>
#include <d3d12shader.h>
#include <dxcapi.h>
#include <wrl.h>
#include <string>
#include <vector>
#include <unordered_map>
#include "core/shaderContracts.h"
#include "core/hash.h"

namespace rhi {
    struct shaderBinding {
        std::string name;
        D3D_SHADER_INPUT_TYPE type; 
        uint32_t bindPoint;
        uint32_t bindCount;
        uint32_t space;    
    };

    class shaderReflector {
    private:
        Microsoft::WRL::ComPtr<ID3D12ShaderReflection> reflector;
        D3D12_SHADER_DESC shaderDesc{};
        std::vector<shaderBinding> bindings;

        std::unordered_map<uint32_t, core::ShaderVariableInfo> materialProperties;
        uint32_t materialBufferSize = 0;

    public:
        bool reflect(IDxcBlob* shaderBlob);
        
        const D3D12_SHADER_DESC& getDesc() const;
        const std::vector<shaderBinding>& getBindings() const;
        const shaderBinding* findBinding(const std::string& name) const;

        const std::unordered_map<uint32_t, core::ShaderVariableInfo>& getMaterialProperties() const { return materialProperties; }
        uint32_t getMaterialBufferSize() const { return materialBufferSize; }
    };
}