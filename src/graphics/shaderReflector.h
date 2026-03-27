#pragma once
#include <d3d12.h>
#include <d3dcompiler.h>
#include <wrl.h>
#include <string>
#include <vector>

namespace graphics {
    // Represents a resource bound to a shader (Buffer, Texture, Sampler, etc.)
    struct shaderBinding {
        std::string name;
        D3D_SHADER_INPUT_TYPE type; // CBuffer, Texture, Sampler, etc.
        uint32_t bindPoint;         // Register number (e.g., 0 for b0, t0)
        uint32_t bindCount;         // Array size
        uint32_t space;             // Register space
    };

    // =========================================
    // Single Responsibility: Extracts metadata from compiled shader bytecode
    // =========================================
    class shaderReflector {
    private:
        Microsoft::WRL::ComPtr<ID3D12ShaderReflection> reflector;
        D3D12_SHADER_DESC shaderDesc{};
        std::vector<shaderBinding> bindings;

    public:
        bool reflect(ID3DBlob* shaderBlob);
        
        const D3D12_SHADER_DESC& getDesc() const;
        const std::vector<shaderBinding>& getBindings() const;
        
        // Helper to find a specific binding by name
        const shaderBinding* findBinding(const std::string& name) const;
    };
}