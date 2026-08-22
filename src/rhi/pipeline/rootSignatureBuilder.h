#pragma once
#include <d3d12.h>
#include <wrl.h>
#include <vector>

namespace rhi {
    class rootSignatureBuilder {
    private:
        struct tableParameter {
            std::vector<D3D12_DESCRIPTOR_RANGE> ranges;
        };

        std::vector<D3D12_ROOT_PARAMETER> parameters;
        std::vector<tableParameter> tableParameters;
        std::vector<D3D12_STATIC_SAMPLER_DESC> staticSamplers;
        D3D12_ROOT_SIGNATURE_FLAGS flags;

    public:
        rootSignatureBuilder();

        rootSignatureBuilder& addConstants(uint32_t num32BitValues, uint32_t shaderRegister, uint32_t registerSpace = 0, D3D12_SHADER_VISIBILITY visibility = D3D12_SHADER_VISIBILITY_ALL);

        rootSignatureBuilder& addConstantBufferView(uint32_t shaderRegister, uint32_t registerSpace = 0, D3D12_SHADER_VISIBILITY visibility = D3D12_SHADER_VISIBILITY_ALL);
        rootSignatureBuilder& addShaderResourceView(uint32_t shaderRegister, uint32_t registerSpace = 0, D3D12_SHADER_VISIBILITY visibility = D3D12_SHADER_VISIBILITY_ALL);

        rootSignatureBuilder& beginDescriptorTable(D3D12_SHADER_VISIBILITY visibility = D3D12_SHADER_VISIBILITY_ALL);
        rootSignatureBuilder& addDescriptorRange(
		    D3D12_DESCRIPTOR_RANGE_TYPE type,
		    uint32_t numDescriptors,
		    uint32_t baseShaderRegister,
		    uint32_t registerSpace = 0,
		    uint32_t offsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND
		);
        rootSignatureBuilder& endDescriptorTable();

        rootSignatureBuilder& addStaticSampler(const D3D12_STATIC_SAMPLER_DESC& samplerDesc);
        rootSignatureBuilder& setFlags(D3D12_ROOT_SIGNATURE_FLAGS newFlags);

        Microsoft::WRL::ComPtr<ID3D12RootSignature> build(ID3D12Device* device);
    };
}
