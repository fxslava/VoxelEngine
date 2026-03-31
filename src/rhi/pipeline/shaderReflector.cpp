#include "rhi/pipeline/shaderReflector.h"
#include <stdexcept>

#pragma comment(lib, "dxguid.lib") 

namespace rhi {
    bool shaderReflector::reflect(IDxcBlob* shaderBlob) {
        if (!shaderBlob) return false;

        Microsoft::WRL::ComPtr<IDxcUtils> utils;
        if (FAILED(DxcCreateInstance(CLSID_DxcUtils, IID_PPV_ARGS(&utils)))) {
            return false;
        }

        DxcBuffer reflectionBuffer;
        reflectionBuffer.Ptr = shaderBlob->GetBufferPointer();
        reflectionBuffer.Size = shaderBlob->GetBufferSize();
        reflectionBuffer.Encoding = DXC_CP_ACP; 

        HRESULT hr = utils->CreateReflection(&reflectionBuffer, IID_PPV_ARGS(&reflector));
        if (FAILED(hr)) return false;

        reflector->GetDesc(&shaderDesc);
        bindings.clear();

        for (uint32_t i = 0; i < shaderDesc.BoundResources; ++i) {
            D3D12_SHADER_INPUT_BIND_DESC bindDesc;
            reflector->GetResourceBindingDesc(i, &bindDesc);

            shaderBinding binding;
            binding.name = bindDesc.Name;
            binding.type = bindDesc.Type;
            binding.bindPoint = bindDesc.BindPoint;
            binding.bindCount = bindDesc.BindCount;
            binding.space = bindDesc.Space;

            bindings.push_back(binding);
        }

        return true;
    }

    const D3D12_SHADER_DESC& shaderReflector::getDesc() const { return shaderDesc; }
    
    const std::vector<shaderBinding>& shaderReflector::getBindings() const { return bindings; }
    
    const shaderBinding* shaderReflector::findBinding(const std::string& name) const {
        for (const auto& binding : bindings) {
            if (binding.name == name) return &binding;
        }
        return nullptr;
    }
}