#include "rhi/pipeline/rootSignatureBuilder.h"
#include <stdexcept>

#include "core/logger.h"

namespace rhi {
    rootSignatureBuilder::rootSignatureBuilder() {
        // Allow input layout to be used by default (crucial for Vertex Shaders)
        flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    }

    rootSignatureBuilder& rootSignatureBuilder::addConstants(uint32_t num32BitValues, uint32_t shaderRegister, uint32_t registerSpace, D3D12_SHADER_VISIBILITY visibility) {
        D3D12_ROOT_PARAMETER param = {};
        param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        param.Constants.Num32BitValues = num32BitValues;
        param.Constants.ShaderRegister = shaderRegister;
        param.Constants.RegisterSpace = registerSpace;
        param.ShaderVisibility = visibility;
        parameters.push_back(param);
        return *this;
    }

    rootSignatureBuilder& rootSignatureBuilder::addConstantBufferView(uint32_t shaderRegister, uint32_t registerSpace, D3D12_SHADER_VISIBILITY visibility) {
        D3D12_ROOT_PARAMETER param = {};
        param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        param.Descriptor.ShaderRegister = shaderRegister;
        param.Descriptor.RegisterSpace = registerSpace;
        param.ShaderVisibility = visibility;
        parameters.push_back(param);
        return *this;
    }

    rootSignatureBuilder& rootSignatureBuilder::addShaderResourceView(uint32_t shaderRegister, uint32_t registerSpace, D3D12_SHADER_VISIBILITY visibility) {
        D3D12_ROOT_PARAMETER param = {};
        param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        param.Descriptor.ShaderRegister = shaderRegister;
        param.Descriptor.RegisterSpace = registerSpace;
        param.ShaderVisibility = visibility;
        parameters.push_back(param);
        return *this;
    }

    rootSignatureBuilder& rootSignatureBuilder::beginDescriptorTable(D3D12_SHADER_VISIBILITY visibility) {
        tableParameters.push_back(tableParameter());
        
        D3D12_ROOT_PARAMETER param = {};
        param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        param.ShaderVisibility = visibility;
        // Pointers will be linked in build() to avoid vector reallocation invalidation
        parameters.push_back(param);
        
        return *this;
    }

    rootSignatureBuilder& rootSignatureBuilder::addDescriptorRange(
	    D3D12_DESCRIPTOR_RANGE_TYPE type, 
	    uint32_t numDescriptors, 
	    uint32_t baseShaderRegister, 
	    uint32_t registerSpace,
	    uint32_t offsetInDescriptorsFromTableStart) 
	{
	    if (tableParameters.empty()) {
	        throw std::runtime_error("Call beginDescriptorTable() before adding ranges.");
	    }

	    D3D12_DESCRIPTOR_RANGE range = {};
	    range.RangeType = type;
	    range.NumDescriptors = numDescriptors;
	    range.BaseShaderRegister = baseShaderRegister;
	    range.RegisterSpace = registerSpace;
	    range.OffsetInDescriptorsFromTableStart = offsetInDescriptorsFromTableStart;

	    tableParameters.back().ranges.push_back(range);
	    return *this;
	}

    rootSignatureBuilder& rootSignatureBuilder::endDescriptorTable() {
        // Just syntactic sugar for readability in the fluent API
        return *this;
    }

    rootSignatureBuilder& rootSignatureBuilder::addStaticSampler(const D3D12_STATIC_SAMPLER_DESC& samplerDesc) {
        staticSamplers.push_back(samplerDesc);
        return *this;
    }

    rootSignatureBuilder& rootSignatureBuilder::setFlags(D3D12_ROOT_SIGNATURE_FLAGS newFlags) {
        flags = newFlags;
        return *this;
    }

    Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSignatureBuilder::build(ID3D12Device* device) {
        // 1. Link table ranges to parameters right before building
        // This prevents dangling pointers if tableParameters vector was reallocated during pushes
        uint32_t tableIndex = 0;
        for (auto& param : parameters) {
            if (param.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
                param.DescriptorTable.NumDescriptorRanges = static_cast<UINT>(tableParameters[tableIndex].ranges.size());
                param.DescriptorTable.pDescriptorRanges = tableParameters[tableIndex].ranges.data();
                tableIndex++;
            }
        }

        // 2. Describe the signature
        D3D12_ROOT_SIGNATURE_DESC rootSigDesc = {};
        rootSigDesc.NumParameters = static_cast<UINT>(parameters.size());
        rootSigDesc.pParameters = parameters.empty() ? nullptr : parameters.data();
        rootSigDesc.NumStaticSamplers = static_cast<UINT>(staticSamplers.size());
        rootSigDesc.pStaticSamplers = staticSamplers.empty() ? nullptr : staticSamplers.data();
        rootSigDesc.Flags = flags;

        // 3. Serialize and Create
        Microsoft::WRL::ComPtr<ID3DBlob> signatureBlob;
        Microsoft::WRL::ComPtr<ID3DBlob> errorBlob;

        HRESULT hr = D3D12SerializeRootSignature(&rootSigDesc, D3D_ROOT_SIGNATURE_VERSION_1, &signatureBlob, &errorBlob);
        if (FAILED(hr)) {
            if (errorBlob) {
                LOG_ERROR("Root Signature Serialization Error: {}", (char*)errorBlob->GetBufferPointer());
            }
            throw std::runtime_error("Failed to serialize Root Signature.");
        }

        Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSignature;
        hr = device->CreateRootSignature(0, signatureBlob->GetBufferPointer(), signatureBlob->GetBufferSize(), IID_PPV_ARGS(&rootSignature));
        if (FAILED(hr)) {
            throw std::runtime_error("Failed to create Root Signature.");
        }

        return rootSignature;
    }
}
