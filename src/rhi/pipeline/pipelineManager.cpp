#include "rhi/pipeline/pipelineManager.h"
#include "rhi/pipeline/shaderReflector.h"
#include <stdexcept>
#include <iostream>

namespace rhi {

    void PipelineManager::initialize(ID3D12Device* device, ID3D12RootSignature* rs) {
        nativeDevice = device;
        globalRS = rs;
    }

    void PipelineManager::destroy() {
        pCache.clear();
        sCache.clear();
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
            .setRootSignature(globalRS)
            .setComputeShader(csBlob)
            .build(nativeDevice);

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
            .setRootSignature(globalRS)
            .setVertexShader(vsBlob)
            .setPixelShader(psBlob)
            .setInputLayout(inputLayout)
            .setRenderTargetFormats(rtvFormats)
            .setDepthStencilFormat(dsvFormat)
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
            .build(nativeDevice);

        pCache.store(psoName, pso);
        return pso.Get();
    }
}