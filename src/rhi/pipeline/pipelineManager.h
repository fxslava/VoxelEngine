#pragma once
#include "rhi/pipeline/shaderSystem.h"
#include "rhi/pipeline/psoSystem.h"
#include <string>
#include <vector>

namespace rhi {
    class PipelineManager {
    private:
        ID3D12Device* nativeDevice = nullptr;
        ID3D12RootSignature* globalRS = nullptr;
        
        shaderCache sCache;
        psoCache pCache;

        bool validateShader(IDxcBlob* shaderBlob, const std::string& debugName);

    public:
        void initialize(ID3D12Device* device, ID3D12RootSignature* rs);
        void destroy();

        ID3D12PipelineState* getComputePSO(
            const std::string& psoName, 
            const ShaderDesc& csDesc
        );

        ID3D12PipelineState* getGraphicsPSO(
            const std::string& psoName, 
            const ShaderDesc& vsDesc, 
            const ShaderDesc& psDesc, 
            const std::vector<D3D12_INPUT_ELEMENT_DESC>& inputLayout,
            const std::vector<DXGI_FORMAT>& rtvFormats,
            DXGI_FORMAT dsvFormat = DXGI_FORMAT_D32_FLOAT
        );
    };
}