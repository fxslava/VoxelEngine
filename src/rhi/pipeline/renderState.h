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

        // 5. Opaque geometry drawn as edges -- the viewport's Wireframe view
        //    mode. Culling is off as well as the fill being lines: a wireframe
        //    whose back faces are culled shows only the near half of a shape,
        //    which reads as a solid object with a scribble on it rather than as
        //    a wireframe. Depth still tests and writes, so the lines occlude
        //    each other the way the surfaces they belong to would.
        static RenderStateDesc Wireframe();
    };
}