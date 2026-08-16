#include "rhi/pipeline/psoSystem.h"
#include <stdexcept>

namespace rhi {
    RenderStateDesc RenderStateDesc::Opaque() {
        RenderStateDesc desc = {};
        
        // Rasterizer
        desc.rasterizer.FillMode = D3D12_FILL_MODE_SOLID;
        desc.rasterizer.CullMode = D3D12_CULL_MODE_BACK;
        desc.rasterizer.FrontCounterClockwise = FALSE;
        desc.rasterizer.DepthBias = D3D12_DEFAULT_DEPTH_BIAS;
        desc.rasterizer.DepthBiasClamp = D3D12_DEFAULT_DEPTH_BIAS_CLAMP;
        desc.rasterizer.SlopeScaledDepthBias = D3D12_DEFAULT_SLOPE_SCALED_DEPTH_BIAS;
        desc.rasterizer.DepthClipEnable = TRUE;
        desc.rasterizer.MultisampleEnable = FALSE;
        desc.rasterizer.AntialiasedLineEnable = FALSE;
        desc.rasterizer.ForcedSampleCount = 0;
        desc.rasterizer.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;

        // Blend (disabled)
        desc.blend.AlphaToCoverageEnable = FALSE;
        desc.blend.IndependentBlendEnable = FALSE;
        const D3D12_RENDER_TARGET_BLEND_DESC defaultRTBlend = {
            FALSE, FALSE,
            D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD,
            D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD,
            D3D12_LOGIC_OP_NOOP, D3D12_COLOR_WRITE_ENABLE_ALL,
        };
        for (UINT i = 0; i < D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT; ++i) {
            desc.blend.RenderTarget[i] = defaultRTBlend;
        }

        // Depth Stencil (read and write)
        desc.depthStencil.DepthEnable = TRUE;
        desc.depthStencil.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        desc.depthStencil.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        desc.depthStencil.StencilEnable = FALSE;

        return desc;
    }

    RenderStateDesc RenderStateDesc::Additive() {
        RenderStateDesc desc = Opaque(); // Inherit the base from Opaque

        // Switch the blend to additive
        desc.blend.RenderTarget[0].BlendEnable = TRUE;
        desc.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA; // Or D3D12_BLEND_ONE
        desc.blend.RenderTarget[0].DestBlend = D3D12_BLEND_ONE;
        desc.blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
        desc.blend.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
        desc.blend.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO;
        desc.blend.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;

        // Change Depth (read but DON'T write, so particles don't occlude each other)
        desc.depthStencil.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        // LESS_EQUAL helps avoid z-fighting
        desc.depthStencil.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL; 

        // Disable culling (particles are usually two-sided billboards)
        desc.rasterizer.CullMode = D3D12_CULL_MODE_NONE;

        return desc;
    }

    // Opaque, drawn as edges. See the note in renderState.h for why culling comes
    // off with the fill: back-face culled wireframe hides the far half of every
    // shape and stops reading as a wireframe at all.
    RenderStateDesc RenderStateDesc::Wireframe() {
        RenderStateDesc desc = Opaque();
        desc.rasterizer.FillMode = D3D12_FILL_MODE_WIREFRAME;
        desc.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        return desc;
    }

    // See renderState.h for what this is a tie-break for and what it is not.
    RenderStateDesc RenderStateDesc::OpaqueDepthBiased(int bias, float slopeScaled) {
        RenderStateDesc desc = Opaque();
        desc.rasterizer.DepthBias            = bias;
        desc.rasterizer.SlopeScaledDepthBias = slopeScaled;

        // The clamp stays at the default (0 = unclamped). A clamp here would
        // cap exactly the glancing-angle case the slope term exists to cover.
        return desc;
    }

    RenderStateDesc RenderStateDesc::NoDepth() {
        RenderStateDesc desc = Opaque();
        desc.depthStencil.DepthEnable = FALSE;
        desc.depthStencil.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        return desc;
    }

    // Straight (non-premultiplied) source-over blending with the depth test off.
    // For full-screen overlays drawn into a target with no depth buffer attached --
    // the editor viewport's grid takes this path.
    RenderStateDesc RenderStateDesc::AlphaBlendNoDepth() {
        RenderStateDesc desc = NoDepth();

        desc.blend.RenderTarget[0].BlendEnable = TRUE;
        desc.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        desc.blend.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        desc.blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
        desc.blend.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
        desc.blend.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
        desc.blend.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;

        // A full-screen triangle has no meaningful winding.
        desc.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        return desc;
    }

    // Same blending, but the depth test stays on while depth writes stay off, so
    // the overlay is occluded by scene geometry without ever contributing to the
    // Z-buffer. LESS_EQUAL rather than LESS because a shader writing SV_Depth can
    // land exactly on an existing sample.
    //
    // Note this deliberately leaves the depth buffer in DEPTH_WRITE rather than
    // DEPTH_READ: the engine's depth textures only carry a writable DSV, and
    // binding one while the resource sits in DEPTH_READ is a debug-layer error.
    // See the audit note on readDepthStencil().
    RenderStateDesc RenderStateDesc::AlphaBlendDepthRead() {
        RenderStateDesc desc = AlphaBlendNoDepth();

        desc.depthStencil.DepthEnable = TRUE;
        desc.depthStencil.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        desc.depthStencil.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        return desc;
    }

    // === THE UPDATED BUILDER CONSTRUCTOR ===
    graphicsPsoBuilder::graphicsPsoBuilder() {
        desc = {};
        desc.SampleMask = UINT_MAX;
        desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        desc.NumRenderTargets = 1;
        desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        
        // Default to the Opaque state
        setRenderState(RenderStateDesc::Opaque()); 
    }

    graphicsPsoBuilder& graphicsPsoBuilder::setRenderState(const RenderStateDesc& state) {
        desc.RasterizerState = state.rasterizer;
        desc.BlendState = state.blend;
        desc.DepthStencilState = state.depthStencil;
        return *this;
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