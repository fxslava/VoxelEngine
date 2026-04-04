#pragma once
#include <d3d12.h>
#include <wrl.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <dxcapi.h>
#include "rhi/pipeline/renderState.h"

namespace rhi {
    // =========================================
    // Builder Pattern: Graphics Pipeline
    // =========================================
    class graphicsPsoBuilder {
    private:
        D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
        std::vector<D3D12_INPUT_ELEMENT_DESC> inputLayout;

    public:
        graphicsPsoBuilder();
        graphicsPsoBuilder& setRenderState(const RenderStateDesc& state);
        graphicsPsoBuilder& setRootSignature(ID3D12RootSignature* rootSignature);
        graphicsPsoBuilder& setVertexShader(IDxcBlob* vsBlob);
        graphicsPsoBuilder& setPixelShader(IDxcBlob* psBlob);
        graphicsPsoBuilder& setInputLayout(const std::vector<D3D12_INPUT_ELEMENT_DESC>& layout);
        graphicsPsoBuilder& setRenderTargetFormats(const std::vector<DXGI_FORMAT>& formats);
        graphicsPsoBuilder& setDepthStencilFormat(DXGI_FORMAT format);
        graphicsPsoBuilder& setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE type);
        graphicsPsoBuilder& setWireframe(bool wireframe);

        Microsoft::WRL::ComPtr<ID3D12PipelineState> build(ID3D12Device* device);
    };

    // =========================================
    // [NEW] Builder Pattern: Compute Pipeline
    // =========================================
    class computePsoBuilder {
    private:
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};

    public:
        computePsoBuilder();

        computePsoBuilder& setRootSignature(ID3D12RootSignature* rootSignature);
        computePsoBuilder& setComputeShader(IDxcBlob* csBlob);

        Microsoft::WRL::ComPtr<ID3D12PipelineState> build(ID3D12Device* device);
    };

    // =========================================
    // Cache
    // =========================================
    class psoCache {
    private:
        std::unordered_map<std::string, Microsoft::WRL::ComPtr<ID3D12PipelineState>> cache;

    public:
        void store(const std::string& name, Microsoft::WRL::ComPtr<ID3D12PipelineState> pso);
        ID3D12PipelineState* get(const std::string& name);
        void clear();
    };
}