/**
 * @file canvasContracts.h
 * @brief CPU/GPU struct contract for the 2D terrain canvas compositor.
 *
 * Mirror of CanvasLayerParams in src/kernels/terrain_canvas.cu. Same arrangement
 * as rockContracts.h and sphereContracts.h, and for the same reason: the kernel
 * cannot include a C++ header, so the layout is written twice and pinned by
 * static_assert on both sides. Changing a field here without changing
 * terrain_canvas.cu produces terrain at the wrong altitude rather than a compile
 * error, so keep the two adjacent in review.
 *
 * THE BLEND OP IS NOT DECLARED HERE. core::TerrainBlendOp lives in
 * scene/sceneComponents.h, beside VoxelRenderMode and TextureChannel, because it
 * is an authored value that ends up in a .scene file and engine_core -- which
 * owns the serialiser -- sits below this layer and may not name a type from it.
 * What this file does own is the obligation to keep the kernel's numbering in
 * step with it, which is what the static_asserts below are.
 */

#pragma once

#include "scene/sceneComponents.h"

#include <cstdint>

namespace compute::svo {

    /**
     * @brief The resolved, GPU-ready form of one layer in the compositing stack.
     *
     * NOTE WHAT IS ABSENT: there is no worldToLocal affine, unlike the rock and
     * the sphere. A canvas layer is a function of world X and Z sampled on the
     * world axes; rotating it would make the lookup a function of a transform,
     * and a heightfield rotated out of the XZ plane is not a heightfield. The
     * entity's transform therefore does not move it -- the footprint rect and
     * baseHeight place it.
     *
     * NOTE ALSO WHAT IS NOT HERE: layerOrder. Ordering is resolved on the HOST,
     * by sorting the stack before any dispatch, so the kernel never has to know
     * its own position. That is deliberate -- see TerrainCanvas::recomposite()
     * for why the sort is the determinism guarantee and the GPU is the wrong
     * place to keep it.
     */
    struct alignas(16) CanvasLayerParams {
        /// World-space XZ rect the layer is confined to, in metres. Texels
        /// outside it are not touched by this layer, which is what lets several
        /// layers tile a world.
        float minX, minZ;
        float maxX, maxZ;

        /// Surface is baseHeight + amplitude * sample, in world metres.
        float amplitude;
        float baseHeight;

        /// Smooth-min/max k in world metres for Max and Min; <= 0 is a hard
        /// merge. Ignored by Add and Sub, which have nothing to smooth between.
        float blendRadius;

        /// core::TerrainBlendOp, as its underlying type.
        uint32_t blendOp;

        /// 0 when no height texture has resolved yet, in which case `sample` is
        /// taken as 1.0 and the layer contributes a flat baseHeight + amplitude.
        /// A layer whose asset has not arrived contributes a plane rather than
        /// sampling a handle the asset system may since have freed.
        uint32_t hasTexture;

        /// Written into the canvas material channel by every texel this layer
        /// touches. Last writer in STACK order wins -- deterministic because the
        /// stack is sorted, unlike "last writer in entt order".
        uint32_t materialId;

        uint32_t _pad[2];
    };
    static_assert(sizeof(CanvasLayerParams) == 48,
                  "CanvasLayerParams layout mismatch - must match terrain_canvas.cu byte for byte");

    // The kernel switches on these as raw integers (CANVAS_OP_* in
    // terrain_canvas.cu). Renumbering core::TerrainBlendOp without editing the
    // kernel would silently turn every Sub layer into a Max -- terrain at the
    // wrong altitude, no crash, no assert -- so the correspondence is pinned
    // here rather than left to a comment.
    static_assert(static_cast<uint32_t>(core::TerrainBlendOp::Add) == 0u,
                  "CANVAS_OP_ADD drift - see src/kernels/terrain_canvas.cu");
    static_assert(static_cast<uint32_t>(core::TerrainBlendOp::Sub) == 1u,
                  "CANVAS_OP_SUB drift - see src/kernels/terrain_canvas.cu");
    static_assert(static_cast<uint32_t>(core::TerrainBlendOp::Max) == 2u,
                  "CANVAS_OP_MAX drift - see src/kernels/terrain_canvas.cu");
    static_assert(static_cast<uint32_t>(core::TerrainBlendOp::Min) == 3u,
                  "CANVAS_OP_MIN drift - see src/kernels/terrain_canvas.cu");

} // namespace compute::svo
