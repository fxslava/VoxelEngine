/**
 * @file terrainCanvas.h
 * @brief The 2D terrain G-buffer, the layer stack composited into it, and the
 *        persistent sculpt layer that survives that compositing.
 *
 * THE CANVAS
 *
 * Two world-spanning textures over the XZ plane, shared with DX12 so the tile
 * renderer can draw straight from them and CUDA can composite into them:
 *
 *     height  R32_FLOAT   world metres, absolute
 *     cover   R8G8_UNORM  R = coverage (0 = hole), G = material id / 255
 *
 * That is the whole of terrain, for every column that has not been promoted to
 * 3D. At an 8192 canvas it is 256 MB + 128 MB and describes a world the voxel
 * path could not have held at any resolution: 327,680 macro-chunks against a
 * 32,768-page pool.
 *
 * READ THE MATERIAL CHANNEL WITH POINT FILTERING. The R8G8 pair is one texture
 * because they are always fetched together, but the two halves want opposite
 * treatment: coverage is a mask and benefits from bilinear softening at a hole's
 * rim, while a material INDEX interpolated between 3 and 7 is 5, which is a
 * different material. Anything sampling G must snap.
 *
 * THE STACK, AND WHY IT IS SORTED
 *
 * Layers are found by walking an entt registry. entt's iteration order is an
 * implementation detail -- it changes when a component is added, when one is
 * removed, and when a pool is compacted -- and the stack is DESTRUCTIVE, so
 * compositing in that order gives terrain that differs between one run and the
 * next, and between a scene and the same scene reloaded. The stack is therefore
 * sorted by (layerOrder, stableId) before any dispatch, and nothing downstream
 * of that sort knows its own position. See recomposite().
 *
 * THE SCULPT LAYER
 *
 * The stack being destructive is also what makes a manual brush hard: a
 * recomposite rebuilds its dirty rect from nothing, so a stroke painted onto the
 * canvas survives exactly until the next procedural edit touches the same
 * ground. PersistentSculptLayer is the answer -- see its own comment.
 *
 * @see compute/svo/terrainFootprint.h for BakeRect, the dirty-rect type.
 * @see src/kernels/terrain_canvas.cu for the kernels.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/canvasContracts.h"
#include "compute/svo/terrainFootprint.h"
#include "scene/sceneComponents.h"

#include <cstdint>
#include <vector>

namespace rhi { class gpuTexture; }
namespace renderer { class renderTargetManager; }

namespace compute::svo {

    /// Default canvas edge, in texels. 8192 over the editor's 4 km world is
    /// ~0.5 m a texel -- finer than a LOD0 voxel, so promoting a column to 3D
    /// never loses detail the canvas was carrying.
    inline constexpr uint32_t kDefaultCanvasResolution = 8192;

    // ==========================================
    // TerrainLayer embeds CanvasLayerParams, which is alignas(16) because it is
    // a kernel argument. The compiler therefore pads the enclosing struct, which
    // is exactly the intent -- so C4324 ("structure was padded due to alignment
    // specifier") is pure noise here and is suppressed for this struct only.
    // Do NOT widen this region: outside it, C4324 usually signals an accidental
    // layout bug. Same treatment, and same reasoning, as the constant-buffer
    // block in core/renderContracts.h.
    // ==========================================
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4324)
#endif

    /**
     * @brief One resolved entry in the compositing stack.
     *
     * Resolved rather than authored: the URI has already become a CUDA texture
     * handle and the footprint has already become a BakeRect, because both of
     * those need context the component does not have (the asset system, and the
     * world config).
     */
    struct TerrainLayer {
        /// Entity UUID. The sort's tiebreak, and the handle the editor updates
        /// or removes a layer by. An entt handle would not survive a save/load
        /// or the Play/Stop snapshot round trip, and the layer it named would be
        /// stranded on the canvas with nothing able to move it.
        uint64_t stableId = 0;

        /// Authored position in the stack. Lower composites first.
        int32_t layerOrder = 0;

        /// The imported height texture. A raw CUtexObject rather than anything
        /// owning: it is a view onto memory the ASSET SYSTEM owns and this
        /// subsystem only borrows. Zero is legal and means "not resolved yet" --
        /// the layer then contributes a flat plane rather than sampling a handle
        /// that may since have been freed.
        CUtexObject tex = 0;

        /// Kernel-ready parameters, including the blend op.
        CanvasLayerParams params{};

        /// Canvas texels this layer claims. Its half of every dirty rect.
        BakeRect rect;
    };

#if defined(_MSC_VER)
#pragma warning(pop) // 4324 -- end of the aligned-layer block
#endif

    /**
     * @brief Manual brush strokes, kept OUT of the canvas so a procedural
     *        recomposite cannot destroy them.
     *
     * THE PROBLEM THIS SOLVES
     *
     * Compositing is destructive over its dirty rect: the only way to take a
     * layer back out of a stack with no per-layer storage is to clear the rect
     * and replay every layer into it. So anything that was on the canvas and is
     * not in the stack is gone the moment a neighbouring hill is dragged. A
     * sculpt brush that wrote the canvas directly would therefore work perfectly
     * until the user touched a procedural layer, and then silently lose an
     * afternoon's work -- the worst possible failure mode, because it is
     * invisible until it is unrecoverable.
     *
     * THE SHAPE OF THE ANSWER
     *
     * Strokes are not stored on the canvas. They are stored HERE, as a
     * canvas-resolution buffer of per-texel height DELTAS in world metres, and
     * re-applied as the last step of every recomposite:
     *
     *     clear(rect) -> layer 0 -> layer 1 -> ... -> layer n -> APPLY SCULPT
     *
     * which makes the sculpt layer an INPUT to compositing and never an output
     * of it. A procedural edit rebuilds the first n+1 steps and the stroke comes
     * back on top unchanged. That ordering is the whole design; everything below
     * is bookkeeping.
     *
     * WHY A DELTA AND NOT AN ABSOLUTE HEIGHT
     *
     * Because "untouched" has to be free. A delta of 0 is a no-op that the
     * kernel skips in one comparison, so re-applying the layer over a rect the
     * user has never sculpted costs a read per texel and nothing else -- which
     * is what makes it affordable to run on EVERY recomposite rather than only
     * when the brush moved. An absolute height would need a companion mask to
     * distinguish "sculpted to zero" from "not sculpted", and would fight the
     * procedural layers underneath it instead of riding on them: raise a hill by
     * 10 m and the strokes on its flank should go up with it.
     *
     * ALLOCATED LAZILY. A world nobody has sculpted pays nothing; the buffer is
     * 256 MB at an 8192 canvas and most scenes never touch it.
     *
     * SERIALISATION is bounded by touchedExtent() rather than by the buffer.
     * Writing 256 MB into a .scene file for four brush strokes is not a thing to
     * do, and the extent is the smallest rect that provably contains every
     * non-zero delta.
     */
    class PersistentSculptLayer {
    public:
        /// Allocates and zeroes the delta buffer if it is not already up.
        /// Called on the first stroke rather than at startup.
        bool ensureAllocated(CudaManager* cuda, uint32_t resolution);

        void destroy();

        /// True once there is a buffer to composite from. A false here is the
        /// signal to skip the apply step entirely, not an error.
        bool isAllocated() const { return m_delta != 0; }

        CUdeviceptr deltaBuffer() const { return m_delta; }
        uint32_t    resolution()  const { return m_resolution; }

        /**
         * @brief The smallest rect known to contain every non-zero delta.
         *
         * Grown by every stroke and never shrunk -- sculpting a hill down to
         * nothing leaves the extent covering it, which costs a few thousand
         * texels of redundant re-apply and avoids a full-buffer scan to prove
         * the rect can come back in. The tradeoff is deliberate: the scan would
         * be 67 million reads to save a launch that is already bounded.
         */
        const BakeRect& touchedExtent() const { return m_touched; }

        /// Records that @p rect now contains sculpted texels.
        void markTouched(const BakeRect& rect) { m_touched.unionWith(rect); }

        /// Drops every stroke. What loading a scene does before replaying the
        /// serialised ones.
        void clear(CUstream stream);

    private:
        CUdeviceptr m_delta      = 0;
        uint32_t    m_resolution = 0;
        BakeRect    m_touched;
    };

    /**
     * @class TerrainCanvas
     * @brief Owns the G-buffer, the sorted layer stack and the sculpt layer.
     */
    class TerrainCanvas {
    public:
        /**
         * @brief Creates the G-buffer and shares it with CUDA.
         *
         * @param rtManager Where the DX12 textures come from. They are
         *                  PERSISTENT targets -- the canvas outlives any one
         *                  frame's graph and is imported by pointer on the CUDA
         *                  side, so it must not go through the transient pool.
         * @param resolution Canvas edge in texels.
         */
        bool initialize(CudaManager* cuda,
                        renderer::renderTargetManager* rtManager,
                        const SvoWorldConfig& config,
                        uint32_t resolution);

        void destroy();

        bool isReady() const { return m_heightSurface != 0 && m_coverSurface != 0; }

        /** @name The G-buffer @{ */
        CUsurfObject heightSurface() const { return m_heightSurface; }
        CUtexObject  heightTexture() const { return m_heightTexture; }
        CUsurfObject coverSurface()  const { return m_coverSurface; }
        uint32_t     heightSrv()     const { return m_heightSrv; }
        uint32_t     coverSrv()      const { return m_coverSrv; }
        uint32_t     resolution()    const { return m_resolution; }
        /** @} */

        /**
         * @brief Replaces the whole stack and marks everything it covers dirty.
         *
         * SORTS @p layers by (layerOrder, stableId) before storing them. The
         * caller may hand them over in whatever order entt produced -- that is
         * the point, and doing the sort here rather than asking every caller to
         * is what makes the determinism a property of the system rather than of
         * each call site.
         */
        void setLayers(std::vector<TerrainLayer> layers);

        /// The stack as it will be composited. Sorted; the debug panel and the
        /// tests read it to check that.
        const std::vector<TerrainLayer>& layers() const { return m_layers; }

        /**
         * @brief Rebuilds @p rect from the stack, then re-applies the sculpt
         *        layer over it.
         *
         * The one write path. Everything -- a layer edit, a brush stroke, the
         * initial fill -- goes through here, because the ORDER of the steps is
         * the part that must not be got subtly differently twice.
         *
         * An empty rect is a no-op and reports success: a layer authored
         * entirely outside the world dirties nothing, which is not a failure.
         */
        bool recomposite(const BakeRect& rect, CUstream stream);

        /// Rebuilds the entire canvas. What initialize() and a scene load do.
        bool recompositeAll(CUstream stream);

        /**
         * @brief Stamps one brush dab into the sculpt layer and shows it.
         *
         * @param worldX,worldZ Brush centre in world metres.
         * @param radius        Brush radius in world metres.
         * @param strength      Metres added at the centre, falling smoothly to
         *                      zero at the rim. Negative digs.
         *
         * Accumulates per DAB, not per stroke, so a held brush deepens the way a
         * user expects and the editor can throttle its stamp rate without
         * changing what a stroke means.
         */
        bool sculpt(float worldX, float worldZ, float radius, float strength, CUstream stream);

        /**
         * @brief Where a world-space ray first meets the composited ground.
         *
         * What the sculpt brush aims with. SYNCHRONOUS -- it launches, then
         * blocks on a sixteen-byte readback -- because the caller is an
         * interactive gesture that needs the answer to act on this frame, and
         * there is nothing useful to overlap it with.
         *
         * @param dir Need not be normalised; it is normalised here, so a caller
         *            handing over an unprojected screen vector gets the right
         *            march length rather than one scaled by the vector's size.
         * @param outHit World-space hit point, untouched when this returns false.
         * @return False when the ray leaves the world without crossing the
         *         surface, or when it starts underground -- both of which are
         *         "the user is not pointing at ground", not errors.
         */
        bool raycast(float originX, float originY, float originZ,
                     float dirX, float dirY, float dirZ,
                     DirectX::XMFLOAT3* outHit);

        /**
         * @brief Copies the sculpted region out of VRAM, ready to serialise.
         *
         * Bounded by touchedExtent(), NOT by the buffer: the full delta is
         * 256 MB at the default canvas and a scene with four brush strokes must
         * not write that into a file. Returns false -- leaving @p out untouched
         * -- when nothing has been sculpted, which is the normal case and not an
         * error.
         *
         * Row-major in Z then X over the extent rect, which is the layout
         * restoreSculpt() expects and the layout SculptLayerData documents.
         */
        bool captureSculpt(core::SculptLayerData& out) const;

        /**
         * @brief Replays serialised strokes into the layer and shows them.
         *
         * CLEARS FIRST, unconditionally. Loading a scene over a session in which
         * something was already sculpted must not leave the previous strokes
         * underneath the new ones -- the delta is additive, so what survives is
         * not "the old scene" or "the new scene" but the sum of the two, which is
         * neither and is not undoable.
         *
         * Refuses a resolution mismatch rather than resampling; see
         * core::SculptLayerData for why there is no meaningful resampling.
         *
         * Recomposites the whole canvas afterwards, because a scene load has
         * usually just replaced the procedural stack as well.
         */
        bool restoreSculpt(const core::SculptLayerData& data, CUstream stream);

        PersistentSculptLayer&       sculptLayer()       { return m_sculpt; }
        const PersistentSculptLayer& sculptLayer() const { return m_sculpt; }

        /// World metres below which a texel counts as a hole rather than ground.
        float worldFloorY() const { return m_config.worldMin.y; }

    private:
        /// Dispatch geometry for a rect, shared by all four kernels so a rect
        /// cannot be turned into a launch two slightly different ways.
        struct RectDispatch {
            uint32_t x0 = 0, z0 = 0, w = 0, h = 0;
            uint32_t gridX = 0, gridY = 0;
            float worldMinX = 0.0f, worldMinZ = 0.0f;
            float stepX = 0.0f, stepZ = 0.0f;
            bool valid = false;
        };

        RectDispatch makeDispatch(const BakeRect& rect) const;

        CudaManager*   m_cuda = nullptr;
        SvoWorldConfig m_config{};
        uint32_t       m_resolution = 0;

        rhi::gpuTexture* m_heightTex = nullptr;
        rhi::gpuTexture* m_coverTex  = nullptr;

        CUexternalMemory m_heightExtMem = nullptr;
        CUmipmappedArray m_heightMipArray = nullptr;
        CUsurfObject     m_heightSurface = 0;
        CUtexObject      m_heightTexture = 0;
        uint32_t         m_heightSrv = 0;

        CUexternalMemory m_coverExtMem = nullptr;
        CUmipmappedArray m_coverMipArray = nullptr;
        CUsurfObject     m_coverSurface = 0;
        CUtexObject      m_coverTextureObj = 0;
        uint32_t         m_coverSrv = 0;

        std::vector<TerrainLayer> m_layers;
        PersistentSculptLayer     m_sculpt;

        /// Four floats the raycast kernel writes its answer into. Allocated once
        /// rather than per query: a brush drag issues one of these per dab and a
        /// cuMemAlloc/cuMemFree pair around each would cost more than the march.
        CUdeviceptr m_rayResult = 0;
    };

} // namespace compute::svo
