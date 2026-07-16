#pragma once
#include <d3d12.h>

namespace rhi {
    
    // A pure state container
    struct RenderStateDesc {
        D3D12_RASTERIZER_DESC rasterizer;
        D3D12_BLEND_DESC blend;
        D3D12_DEPTH_STENCIL_DESC depthStencil;

        // --- Preset factories ---

        // 1. Standard (opaque, reads and writes depth, back-face culling)
        static RenderStateDesc Opaque();

        // 2. For our particles! (additive blend, reads depth but does NOT write)
        static RenderStateDesc Additive();

        // 3. For UI / ImGui (alpha blend, no depth)
        static RenderStateDesc AlphaBlendNoDepth();

        // 4. Groundwork for the future (your stencil shadows)
        static RenderStateDesc StencilWrite();

        static RenderStateDesc NoDepth();
    };
}