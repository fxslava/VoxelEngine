#include "rhi/pipeline/psoSystem.h"
#include <stdexcept>

namespace rhi {
    graphicsPsoBuilder::graphicsPsoBuilder() {
        // Sane defaults for a standard opaque pass
        desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        desc.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
        desc.RasterizerState.FrontCounterClockwise = FALSE;
        desc.RasterizerState.DepthBias = D3D12_DEFAULT_DEPTH_BIAS;
        desc.RasterizerState.DepthBiasClamp = D3D12_DEFAULT_DEPTH_BIAS_CLAMP;
        desc.RasterizerState.SlopeScaledDepthBias = D3D12_DEFAULT_SLOPE_SCALED_DEPTH_BIAS;
        desc.RasterizerState.DepthClipEnable = TRUE;
        desc.RasterizerState.MultisampleEnable = FALSE;
        desc.RasterizerState.AntialiasedLineEnable = FALSE;
        desc.RasterizerState.ForcedSampleCount = 0;
        desc.RasterizerState.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;

        desc.BlendState.AlphaToCoverageEnable = FALSE;
        desc.BlendState.IndependentBlendEnable = FALSE;
        const D3D12_RENDER_TARGET_BLEND_DESC defaultRenderTargetBlendDesc = {
            FALSE, FALSE,
            D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD,
            D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD,
            D3D12_LOGIC_OP_NOOP,
            D3D12_COLOR_WRITE_ENABLE_ALL,
        };
        for (UINT i = 0; i < D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT; ++i) {
            desc.BlendState.RenderTarget[i] = defaultRenderTargetBlendDesc;
        }

        desc.DepthStencilState.DepthEnable = FALSE;
        desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        desc.DepthStencilState.StencilEnable = FALSE;
        
        desc.SampleMask = UINT_MAX;
        desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        desc.NumRenderTargets = 1;
        desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
    }

    graphicsPsoBuilder& graphicsPsoBuilder::setRootSignature(ID3D12RootSignature* rootSignature) {
        desc.pRootSignature = rootSignature;
        return *this;
    }

    graphicsPsoBuilder& graphicsPsoBuilder::setVertexShader(IDxcBlob* vsBlob) {
        if (vsBlob) {
            desc.VS = { vsBlob->GetBufferPointer(), vsBlob->GetBufferSize() };
        }
        return *this;
    }

    graphicsPsoBuilder& graphicsPsoBuilder::setPixelShader(IDxcBlob* psBlob) {
        if (psBlob) {
            desc.PS = { psBlob->GetBufferPointer(), psBlob->GetBufferSize() };
        }
        return *this;
    }

    graphicsPsoBuilder& graphicsPsoBuilder::setInputLayout(const std::vector<D3D12_INPUT_ELEMENT_DESC>& layout) {
        inputLayout = layout; 
        desc.InputLayout.pInputElementDescs = inputLayout.data();
        desc.InputLayout.NumElements = static_cast<UINT>(inputLayout.size());
        return *this;
    }

    graphicsPsoBuilder& graphicsPsoBuilder::setRenderTargetFormats(const std::vector<DXGI_FORMAT>& formats) {
        desc.NumRenderTargets = static_cast<UINT>(formats.size());
        for (UINT i = 0; i < desc.NumRenderTargets; i++) {
            desc.RTVFormats[i] = formats[i];
        }
        return *this;
    }

    graphicsPsoBuilder& graphicsPsoBuilder::setDepthStencilFormat(DXGI_FORMAT format) {
        desc.DSVFormat = format;
        desc.DepthStencilState.DepthEnable = (format != DXGI_FORMAT_UNKNOWN) ? TRUE : FALSE;
        return *this;
    }

    graphicsPsoBuilder& graphicsPsoBuilder::setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE type) {
        desc.PrimitiveTopologyType = type;
        return *this;
    }

    graphicsPsoBuilder& graphicsPsoBuilder::setWireframe(bool wireframe) {
        desc.RasterizerState.FillMode = wireframe ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
        return *this;
    }

    Microsoft::WRL::ComPtr<ID3D12PipelineState> graphicsPsoBuilder::build(ID3D12Device* device) {
        if (!desc.pRootSignature) {
            throw std::runtime_error("Root Signature must be set before building PSO.");
        }

        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        if (FAILED(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&pso)))) {
            throw std::runtime_error("Failed to create Graphics Pipeline State.");
        }
        return pso;
    }

    // =========================================
    // [NEW] computePsoBuilder Implementation
    // =========================================
    computePsoBuilder::computePsoBuilder() {
        desc = {};
    }

    computePsoBuilder& computePsoBuilder::setRootSignature(ID3D12RootSignature* rootSignature) {
        desc.pRootSignature = rootSignature;
        return *this;
    }

    computePsoBuilder& computePsoBuilder::setComputeShader(IDxcBlob* csBlob) {
        if (csBlob) {
            desc.CS = { csBlob->GetBufferPointer(), csBlob->GetBufferSize() };
        }
        return *this;
    }

    Microsoft::WRL::ComPtr<ID3D12PipelineState> computePsoBuilder::build(ID3D12Device* device) {
        if (!desc.pRootSignature) throw std::runtime_error("Root Signature missing for Compute PSO.");
        if (!desc.CS.pShaderBytecode) throw std::runtime_error("Compute Shader missing for Compute PSO.");

        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;
        if (FAILED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)))) {
            throw std::runtime_error("Failed to create Compute Pipeline State.");
        }
        return pso;
    }

    // --- psoCache Implementation ---

    void psoCache::store(const std::string& name, Microsoft::WRL::ComPtr<ID3D12PipelineState> pso) {
        cache[name] = pso;
    }

    ID3D12PipelineState* psoCache::get(const std::string& name) {
        auto it = cache.find(name);
        return (it != cache.end()) ? it->second.Get() : nullptr;
    }

    void psoCache::clear() {
        cache.clear();
    }
}