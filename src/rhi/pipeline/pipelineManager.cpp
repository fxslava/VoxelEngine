#include "rhi/pipeline/pipelineManager.h"
#include "rhi/pipeline/rootSignatureBuilder.h"
#include <stdexcept>

namespace rhi {

    void PipelineManager::initialize(ID3D12Device* dev, core::AssetManager* assetManager) {
        device = dev;
        assets = assetManager;
        sCache.initialize(assets);
        buildGlobalRootSignature();
    }

    void PipelineManager::destroy() {
        pCache.clear();
        sCache.clear();
    }

    void PipelineManager::buildGlobalRootSignature() {
        globalRootSignature = rootSignatureBuilder()
            .setFlags(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)
            
            // Слот 0: b0 (Push Constants)
            .addConstants(4, 0, 0, D3D12_SHADER_VISIBILITY_ALL) 
            
            // Слот 1: b1 (SceneData)
            .addConstantBufferView(1, 0, D3D12_SHADER_VISIBILITY_ALL) 

            // Слот 2: b2 (MaterialData)
            .addConstantBufferView(2, 0, D3D12_SHADER_VISIBILITY_ALL)
            
            // Слот 3: t0, space0 (Textures)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 0) 
            .endDescriptorTable()
            
            // Слот 4: t0, space1 (Bindless Vertices)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 1) 
            .endDescriptorTable()
            
            // Слот 5: t0, space2 (Bindless Indices)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 2) 
            .endDescriptorTable()
            
            // Слот 6: u0, space0 (Compute UAVs)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UINT_MAX, 0, 0) 
            .endDescriptorTable()
            
            .addStaticSampler(D3D12_STATIC_SAMPLER_DESC{
                D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                0.0f, 16, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
                0.0f, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_ALL
            })
            .build(device);
    }

    ID3D12PipelineState* PipelineManager::getComputePSO(const std::string& psoName, const ShaderDesc& csDesc) {
        if (ID3D12PipelineState* cached = pCache.get(psoName)) return cached;

        CachedShader* cs = sCache.getOrCompile(csDesc); // [UPDATED]

        auto pso = computePsoBuilder()
            .setRootSignature(globalRootSignature.Get())
            .setComputeShader(cs->blob.Get()) // [UPDATED]
            .build(device);

        pCache.store(psoName, pso);
        return pso.Get();
    }

    ID3D12PipelineState* PipelineManager::getGraphicsPSO(const std::string& psoName, const ShaderDesc& vsDesc, const ShaderDesc& psDesc, const std::vector<D3D12_INPUT_ELEMENT_DESC>& inputLayout, const std::vector<DXGI_FORMAT>& rtvFormats, DXGI_FORMAT dsvFormat, const RenderStateDesc& renderState) {
        if (ID3D12PipelineState* cached = pCache.get(psoName)) return cached;

        CachedShader* vs = sCache.getOrCompile(vsDesc); // [UPDATED]
        CachedShader* ps = sCache.getOrCompile(psDesc); // [UPDATED]

        auto pso = graphicsPsoBuilder()
            .setRootSignature(globalRootSignature.Get())
            .setVertexShader(vs->blob.Get()) // [UPDATED]
            .setPixelShader(ps->blob.Get())  // [UPDATED]
            .setInputLayout(inputLayout)
            .setRenderTargetFormats(rtvFormats)
            .setDepthStencilFormat(dsvFormat)
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
			.setRenderState(renderState)
            .build(device);

        pCache.store(psoName, pso);
        return pso.Get();
    }
}