#pragma once
#include <d3d12.h>
#include <wrl.h>
#include <vector>

namespace rhi {
    class commandSignatureBuilder {
    private:
        std::vector<D3D12_INDIRECT_ARGUMENT_DESC> arguments;
        UINT byteStride = 0;

    public:
        // Adds a classic DrawInstanced
        commandSignatureBuilder& addDrawInstanced();
        
        // Adds DrawIndexedInstanced (what your voxels and tiles need)
        commandSignatureBuilder& addDrawIndexedInstanced();
        
        // Allows modifying push constants straight from a GPU buffer!
        commandSignatureBuilder& addConstant(UINT rootParameterIndex, UINT destOffsetIn32BitValues, UINT num32BitValuesToSet);

        // Set a custom stride (when the buffer holds more than just the arguments)
        commandSignatureBuilder& setByteStride(UINT stride);

        Microsoft::WRL::ComPtr<ID3D12CommandSignature> build(ID3D12Device* device, ID3D12RootSignature* rootSignature = nullptr);
    };
}