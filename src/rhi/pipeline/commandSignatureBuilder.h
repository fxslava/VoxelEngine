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
        commandSignatureBuilder& addDrawInstanced();

        commandSignatureBuilder& addDrawIndexedInstanced();

        commandSignatureBuilder& addConstant(UINT rootParameterIndex, UINT destOffsetIn32BitValues, UINT num32BitValuesToSet);

        commandSignatureBuilder& setByteStride(UINT stride);

        Microsoft::WRL::ComPtr<ID3D12CommandSignature> build(ID3D12Device* device, ID3D12RootSignature* rootSignature = nullptr);
    };
}
