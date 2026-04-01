#include "rhi/pipeline/pipelineManager.h"
#include "rhi/pipeline/shaderReflector.h"
#include <stdexcept>
#include <iostream>

namespace rhi {

    void PipelineManager::initialize(ID3D12Device* dev) {
        device = dev;
        buildGlobalRootSignature();
    }

    void PipelineManager::destroy() {
        pCache.clear();
        sCache.clear();
    }

    void PipelineManager::buildGlobalRootSignature() {
        globalRootSignature = rootSignatureBuilder()
            .setFlags(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)
            
            // Root Parameter 0: b0
            .addConstants(16, 0, 0, D3D12_SHADER_VISIBILITY_ALL) 
            
            // Root Parameter 1: b1
            .addConstantBufferView(1, 0, D3D12_SHADER_VISIBILITY_ALL) 
            
            // Root Parameter 2: t0, space0 (Textures)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 0) 
            .endDescriptorTable()
            
            // Root Parameter 3: t0, space1 (Vertex Buffers)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 1) 
            .endDescriptorTable()
            
            // Root Parameter 4: t0, space2 (Index Buffers)
            .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
                .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 2) 
            .endDescriptorTable()
            
            // Root Parameter 5: u0, space0 (UAVs for Compute)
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

    bool PipelineManager::validateShader(IDxcBlob* shaderBlob, const std::string& debugName) {
        shaderReflector reflector;
        if (!reflector.reflect(shaderBlob)) {
            OutputDebugStringA(("Failed to reflect shader: " + debugName + "\n").c_str());
            return false;
        }

        const auto& desc = reflector.getDesc();
        char msg[256];
        sprintf_s(msg, "[PipelineManager] Shader '%s' validated. Bound resources: %d\n", debugName.c_str(), desc.BoundResources);
        OutputDebugStringA(msg);

        for (const auto& bind : reflector.getBindings()) {
            sprintf_s(msg, "    -> %s (Type: %d, Slot: %d, Space: %d)\n", bind.name.c_str(), bind.type, bind.bindPoint, bind.space);
            OutputDebugStringA(msg);
        }
        return true;
    }

    ID3D12PipelineState* PipelineManager::getComputePSO(const std::string& psoName, const ShaderDesc& csDesc) {
        if (ID3D12PipelineState* cached = pCache.get(psoName)) return cached;

        IDxcBlob* csBlob = sCache.getOrCompile(csDesc);
        validateShader(csBlob, psoName + " (Compute)");

        auto pso = computePsoBuilder()
            .setRootSignature(globalRootSignature.Get())
            .setComputeShader(csBlob)
            .build(device);

        pCache.store(psoName, pso);
        return pso.Get();
    }

    ID3D12PipelineState* PipelineManager::getGraphicsPSO(const std::string& psoName, const ShaderDesc& vsDesc, const ShaderDesc& psDesc, const std::vector<D3D12_INPUT_ELEMENT_DESC>& inputLayout, const std::vector<DXGI_FORMAT>& rtvFormats, DXGI_FORMAT dsvFormat) {
        if (ID3D12PipelineState* cached = pCache.get(psoName)) return cached;

        IDxcBlob* vsBlob = sCache.getOrCompile(vsDesc);
        IDxcBlob* psBlob = sCache.getOrCompile(psDesc);

        validateShader(vsBlob, psoName + " (Vertex)");
        validateShader(psBlob, psoName + " (Pixel)");

        auto pso = graphicsPsoBuilder()
            .setRootSignature(globalRootSignature.Get())
            .setVertexShader(vsBlob)
            .setPixelShader(psBlob)
            .setInputLayout(inputLayout)
            .setRenderTargetFormats(rtvFormats)
            .setDepthStencilFormat(dsvFormat)
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
            .build(device);

        pCache.store(psoName, pso);
        return pso.Get();
    }
}