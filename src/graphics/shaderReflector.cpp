#include "graphics/shaderReflector.h"
#include <stdexcept>

namespace graphics {
    bool shaderReflector::reflect(ID3DBlob* shaderBlob) {
        if (!shaderBlob) return false;

        // Use D3DReflect to get the reflection interface
        HRESULT hr = D3DReflect(
            shaderBlob->GetBufferPointer(),
            shaderBlob->GetBufferSize(),
            IID_PPV_ARGS(&reflector)
        );

        if (FAILED(hr)) return false;

        reflector->GetDesc(&shaderDesc);
        bindings.clear();

        // Extract all bound resources (CBVs, SRVs, UAVs, Samplers)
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

    const D3D12_SHADER_DESC& shaderReflector::getDesc() const {
        return shaderDesc;
    }

    const std::vector<shaderBinding>& shaderReflector::getBindings() const {
        return bindings;
    }

    const shaderBinding* shaderReflector::findBinding(const std::string& name) const {
        for (const auto& binding : bindings) {
            if (binding.name == name) {
                return &binding;
            }
        }
        return nullptr;
    }
}