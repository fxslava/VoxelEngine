#include "rhi/pipeline/commandSignatureBuilder.h"
#include <stdexcept>

namespace rhi {

    commandSignatureBuilder& commandSignatureBuilder::addDrawInstanced() {
        D3D12_INDIRECT_ARGUMENT_DESC desc = {};
        desc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        arguments.push_back(desc);
        byteStride += sizeof(D3D12_DRAW_ARGUMENTS);
        return *this;
    }

    commandSignatureBuilder& commandSignatureBuilder::addDrawIndexedInstanced() {
        D3D12_INDIRECT_ARGUMENT_DESC desc = {};
        desc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
        arguments.push_back(desc);
        byteStride += sizeof(D3D12_DRAW_INDEXED_INSTANCED_ARGUMENTS);
        return *this;
    }

    commandSignatureBuilder& commandSignatureBuilder::addConstant(UINT rootParameterIndex, UINT destOffsetIn32BitValues, UINT num32BitValuesToSet) {
        D3D12_INDIRECT_ARGUMENT_DESC desc = {};
        desc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
        desc.Constant.RootParameterIndex = rootParameterIndex;
        desc.Constant.DestOffsetIn32BitValues = destOffsetIn32BitValues;
        desc.Constant.Num32BitValuesToSet = num32BitValuesToSet;
        arguments.push_back(desc);
        byteStride += (num32BitValuesToSet * 4);
        return *this;
    }

    commandSignatureBuilder& commandSignatureBuilder::setByteStride(UINT stride) {
        byteStride = stride;
        return *this;
    }

    Microsoft::WRL::ComPtr<ID3D12CommandSignature> commandSignatureBuilder::build(ID3D12Device* device, ID3D12RootSignature* rootSignature) {
        D3D12_COMMAND_SIGNATURE_DESC desc = {};
        desc.NumArgumentDescs = static_cast<UINT>(arguments.size());
        desc.pArgumentDescs = arguments.data();
        desc.ByteStride = byteStride;

        Microsoft::WRL::ComPtr<ID3D12CommandSignature> commandSignature;
        HRESULT hr = device->CreateCommandSignature(&desc, rootSignature, IID_PPV_ARGS(&commandSignature));
        if (FAILED(hr)) {
            throw std::runtime_error("Failed to create Command Signature.");
        }
        return commandSignature;
    }
}