#include "rhi/pipeline/pipelineManager.h"
#include "rhi/pipeline/rootSignatureBuilder.h"
#include <stdexcept>

namespace rhi {
    void PipelineManager::initialize(ID3D12Device* dev, core::IAssetSource* assetSource) {
        device = dev;
        assets = assetSource;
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

	        .addConstants(4, 0, 0, D3D12_SHADER_VISIBILITY_ALL)
	        .addConstantBufferView(1, 0, D3D12_SHADER_VISIBILITY_ALL)
	        .addConstantBufferView(2, 0, D3D12_SHADER_VISIBILITY_ALL)
	        .addConstantBufferView(3, 0, D3D12_SHADER_VISIBILITY_ALL)
		    .addConstantBufferView(4, 0, D3D12_SHADER_VISIBILITY_ALL)

	        .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
	            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 0, 0)
	            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 1, 0)
	            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 2, 0)
	            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 3, 0)
	            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 4, 0)
	            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 5, 0)
				.addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 6, 0)
	        .endDescriptorTable()

	        .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
	            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UINT_MAX, 0, 0, 0)
	            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UINT_MAX, 0, 1, 0)
	            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UINT_MAX, 0, 2, 0)
	            .addDescriptorRange(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UINT_MAX, 0, 3, 0)
	        .endDescriptorTable()

	        .addStaticSampler(D3D12_STATIC_SAMPLER_DESC{
	            D3D12_FILTER_MIN_MAG_MIP_LINEAR,
	            D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP,
	            0.0f, 16, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
	            0.0f, D3D12_FLOAT32_MAX, 0, 0, D3D12_SHADER_VISIBILITY_ALL
	        })
	        .addStaticSampler(D3D12_STATIC_SAMPLER_DESC{
	            D3D12_FILTER_MIN_MAG_MIP_LINEAR,
	            D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_WRAP,
	            0.0f, 16, D3D12_COMPARISON_FUNC_NEVER, D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
	            0.0f, D3D12_FLOAT32_MAX, 1, 0, D3D12_SHADER_VISIBILITY_ALL
	        })
	        .build(device);
	}

    ID3D12PipelineState* PipelineManager::getComputePSO(const std::string& psoName, const ShaderDesc& csDesc) {
        if (ID3D12PipelineState* cached = pCache.get(psoName)) return cached;

        CachedShader* cs = sCache.getOrCompile(csDesc);

        if (cs == nullptr || cs->blob == nullptr) {
            throw std::runtime_error("Compute shader compilation failed for PSO '" + psoName + "'");
        }

        auto pso = computePsoBuilder()
            .setRootSignature(globalRootSignature.Get())
            .setComputeShader(cs->blob.Get())
            .build(device);

        pCache.store(psoName, pso);
        return pso.Get();
    }

    ID3D12PipelineState* PipelineManager::getGraphicsPSO(const std::string& psoName, const ShaderDesc& vsDesc, const ShaderDesc& psDesc, const std::vector<D3D12_INPUT_ELEMENT_DESC>& inputLayout, const std::vector<DXGI_FORMAT>& rtvFormats, DXGI_FORMAT dsvFormat, const RenderStateDesc& renderState) {
        if (ID3D12PipelineState* cached = pCache.get(psoName)) return cached;

        CachedShader* vs = sCache.getOrCompile(vsDesc);
        CachedShader* ps = sCache.getOrCompile(psDesc);

        if (vs == nullptr || vs->blob == nullptr) {
            throw std::runtime_error("Vertex shader compilation failed for PSO '" + psoName + "'");
        }
        if (ps == nullptr || ps->blob == nullptr) {
            throw std::runtime_error("Pixel shader compilation failed for PSO '" + psoName + "'");
        }

        auto pso = graphicsPsoBuilder()
            .setRootSignature(globalRootSignature.Get())
            .setVertexShader(vs->blob.Get())
            .setPixelShader(ps->blob.Get())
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
