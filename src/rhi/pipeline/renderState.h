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

        // 6. Opaque, pushed very slightly AWAY from the camera.
        //
        // For the coarse half of the voxel LOD cross-fade. The two cascades of
        // a fading chunk are two independent runs of Marching Cubes over the
        // same surface at different steps, so wherever the surface is close to
        // flat they land within a depth ULP of each other and of the SOLID
        // draws of the chunks around them. Which one then wins the depth test
        // is decided by rounding, flips as the camera moves a fraction of a
        // pixel, and reads as the dither pattern crawling.
        //
        // ⚠️ THIS IS A TIE-BREAK AND NOT A COVER FOR THE WHOLE DISAGREEMENT.
        // Where the two cascades genuinely differ they differ by up to half a
        // coarse voxel -- metres at LOD2 -- which no rasteriser bias reaches.
        // What it fixes is the near-coplanar case, which is the one that
        // flickers; the rest is a silhouette difference and is what the fade
        // exists to hide.
        //
        // @param bias           in depth units, as D3D12_RASTERIZER_DESC takes it.
        // @param slopeScaled    the slope term, which is what covers surfaces
        //                       seen at a glancing angle -- a constant bias is
        //                       nearly useless there.
        static RenderStateDesc OpaqueDepthBiased(int bias, float slopeScaled);

        /// The bias the voxel LOD cross-fade uses for the COARSER cascade of a
        /// fading pair. Named here rather than spelled at the call site so the
        /// draw pass and anything that later wants to match it read one number.
        ///
        /// The depth buffer is D32_FLOAT, where the unit is scaled by the
        /// exponent of the primitive's maximum depth -- so this is a relative
        /// nudge of a few ULPs at any distance rather than a fixed one that
        /// would be invisible near and enormous far.
        static constexpr int   kLodFadeDepthBias        = 64;
        static constexpr float kLodFadeSlopeScaledBias  = 1.5f;
    };
}