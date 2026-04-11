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
        // Добавление классического DrawInstanced
        commandSignatureBuilder& addDrawInstanced();
        
        // Добавление DrawIndexedInstanced (то, что нужно для ваших вокселей и тайлов)
        commandSignatureBuilder& addDrawIndexedInstanced();
        
        // Позволяет изменять Push Constants прямо из GPU-буфера!
        commandSignatureBuilder& addConstant(UINT rootParameterIndex, UINT destOffsetIn32BitValues, UINT num32BitValuesToSet);

        // Установить кастомный шаг (если в буфере лежат не только аргументы, но и другие данные)
        commandSignatureBuilder& setByteStride(UINT stride);

        Microsoft::WRL::ComPtr<ID3D12CommandSignature> build(ID3D12Device* device, ID3D12RootSignature* rootSignature = nullptr);
    };
}