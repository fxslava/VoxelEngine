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

        // 3. For UI / full-screen overlays (straight alpha blend, no depth)
        static RenderStateDesc AlphaBlendNoDepth();

        // 4. Overlays that must be hidden by scene geometry: same blending, depth
        //    test on, depth writes off. The editor grid uses this in the deferred
        //    pipeline, where MainDepth is bound.
        static RenderStateDesc AlphaBlendDepthRead();

        static RenderStateDesc NoDepth();
    };
}