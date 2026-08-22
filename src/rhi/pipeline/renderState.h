#pragma once
#include <d3d12.h>

namespace rhi {
    struct RenderStateDesc {
        D3D12_RASTERIZER_DESC rasterizer;
        D3D12_BLEND_DESC blend;
        D3D12_DEPTH_STENCIL_DESC depthStencil;

        static RenderStateDesc Opaque();

        static RenderStateDesc Additive();

        static RenderStateDesc AlphaBlendNoDepth();

        static RenderStateDesc AlphaBlendDepthRead();

        static RenderStateDesc NoDepth();

        static RenderStateDesc Wireframe();

        static RenderStateDesc OpaqueDepthBiased(int bias, float slopeScaled);

        static constexpr int   kLodFadeDepthBias        = 64;
        static constexpr float kLodFadeSlopeScaledBias  = 1.5f;
    };
}
