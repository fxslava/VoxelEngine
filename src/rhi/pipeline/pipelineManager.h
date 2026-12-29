#pragma once
#include "core/iAssetSource.h"
#include "rhi/pipeline/shaderSystem.h"
#include "rhi/pipeline/psoSystem.h"
#include "rhi/pipeline/shaderReflector.h"
#include <string>
#include <vector>

namespace rhi {
    class PipelineManager {
    private:
        core::IAssetSource* assets = nullptr;

        Microsoft::WRL::ComPtr<ID3D12RootSignature> globalRootSignature;
        ID3D12Device* device = nullptr;

        shaderCache sCache;
        psoCache pCache;

        void buildGlobalRootSignature();

    public:
        void initialize(ID3D12Device* device, core::IAssetSource* assetSource);
        void destroy();

        ID3D12RootSignature* getGlobalRootSignature() const { return globalRootSignature.Get(); }

        // For passes whose root signature differs from the global one.
        Microsoft::WRL::ComPtr<IDxcBlob> getShaderBytecode(const ShaderDesc& desc) {
            CachedShader* cached = sCache.getOrCompile(desc);
            if (!cached) return {};
            return cached->blob;
        }

        const shaderReflector* getShaderReflector(const ShaderDesc& desc) {
            CachedShader* cached = sCache.getOrCompile(desc);
            return cached ? &cached->reflector : nullptr;
        }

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
            DXGI_FORMAT dsvFormat = DXGI_FORMAT_D32_FLOAT,
            const RenderStateDesc& renderState = RenderStateDesc::Opaque()
        );
    };
}
