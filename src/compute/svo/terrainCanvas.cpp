#include "compute/svo/terrainCanvas.h"

#include "core/logger.h"
#include "rhi/memory/renderTargetManager.h"
#include "rhi/resources/gpuTexture.h"

#include <algorithm>
#include <cmath>

namespace compute::svo {

namespace {

    /// 16x16, the same tile every 2D kernel in this engine uses. Wide enough
    /// that a row of a dirty rect coalesces, small enough that a rect only a few
    /// texels across does not round up to a wasted warp in both directions.
    constexpr uint32_t kBlockDim = 16;

    constexpr uint32_t divRoundUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

    /// The intersection of two rects, which is what a per-layer dispatch is
    /// bounded by: a layer only rewrites the part of itself that is dirty.
    BakeRect intersect(const BakeRect& a, const BakeRect& b) {
        if (a.isEmpty() || b.isEmpty()) return BakeRect{};

        BakeRect out;
        out.minX = std::max(a.minX, b.minX);
        out.minZ = std::max(a.minZ, b.minZ);
        out.maxX = std::min(a.maxX, b.maxX);
        out.maxZ = std::min(a.maxZ, b.maxZ);

        // max/min can cross, which is two rects that do not touch. isEmpty()
        // reports that correctly, so there is nothing to normalise.
        return out;
    }

} // namespace

// ===========================================================================
// PersistentSculptLayer
// ===========================================================================

bool PersistentSculptLayer::ensureAllocated(CudaManager* cuda, uint32_t resolution) {
    if (m_delta && m_resolution == resolution) return true;

    if (!cuda || resolution == 0) return false;

    // A resolution change invalidates the strokes: the delta is indexed by
    // canvas texel and there is no meaningful resampling of "the user pushed
    // this point down by 3 m" onto a different grid that does not also move
    // every stroke half a texel. Dropping them is the honest outcome, and the
    // canvas resolution is not something the editor changes mid-session.
    if (m_delta) {
        cuMemFree(m_delta);
        m_delta = 0;
        m_touched = BakeRect{};
    }

    const size_t bytes = (size_t)resolution * resolution * sizeof(float);
    if (cuMemAlloc(&m_delta, bytes) != CUDA_SUCCESS) {
        LOG_ERROR("[TerrainCanvas] out of VRAM allocating the {} MB sculpt layer",
                  bytes / (1024 * 1024));
        m_delta = 0;
        return false;
    }

    CUDA_CHECK(cuMemsetD8(m_delta, 0, bytes));
    m_resolution = resolution;
    m_touched = BakeRect{};

    LOG_INFO("[TerrainCanvas] sculpt layer allocated ({}x{}, {} MB)",
             resolution, resolution, bytes / (1024 * 1024));
    return true;
}

void PersistentSculptLayer::destroy() {
    if (m_delta) {
        cuMemFree(m_delta);
        m_delta = 0;
    }
    m_resolution = 0;
    m_touched = BakeRect{};
}

void PersistentSculptLayer::clear(CUstream stream) {
    if (!m_delta) return;

    const size_t bytes = (size_t)m_resolution * m_resolution * sizeof(float);
    CUDA_CHECK(cuMemsetD8Async(m_delta, 0, bytes, stream));
    m_touched = BakeRect{};
}

// ===========================================================================
// TerrainCanvas
// ===========================================================================

bool TerrainCanvas::initialize(CudaManager* cuda,
                               renderer::renderTargetManager* rtManager,
                               const SvoWorldConfig& config,
                               uint32_t resolution) {
    m_cuda   = cuda;
    m_config = config;

    if (!m_cuda || !rtManager || resolution == 0) {
        LOG_ERROR("[TerrainCanvas] initialize() needs CUDA, a render-target manager "
                  "and a non-zero resolution");
        return false;
    }

    m_cuda->warmupCache({
        "shaders/terrain_canvas.ptx|canvas_clear_rect_kernel",
        "shaders/terrain_canvas.ptx|canvas_composite_layer_kernel",
        "shaders/terrain_canvas.ptx|canvas_apply_sculpt_kernel",
        "shaders/terrain_canvas.ptx|canvas_sculpt_brush_kernel",
        "shaders/terrain_canvas.ptx|canvas_raycast_kernel",
        "shaders/terrain_canvas.ptx|canvas_seed_chunks_kernel"
    });

    // PERSISTENT, not transient, and shared. Transient targets are recycled by
    // description, so handing one whose memory CUDA still holds a mapping of to
    // the next pass that asks for that size is a use-after-free with a two-frame
    // fuse on it. The canvas also simply outlives any one frame's graph.
    renderer::textureDesc heightDesc =
        renderer::textureDesc::renderTarget(resolution, resolution, DXGI_FORMAT_R32_FLOAT);
    heightDesc.allowUAV = true;
    heightDesc.shared   = true;

    renderer::textureDesc coverDesc =
        renderer::textureDesc::renderTarget(resolution, resolution, DXGI_FORMAT_R8G8_UNORM);
    coverDesc.allowUAV = true;
    coverDesc.shared   = true;

    m_heightTex = rtManager->getPersistentTarget(heightDesc, "TerrainCanvas.Height");
    m_coverTex  = rtManager->getPersistentTarget(coverDesc,  "TerrainCanvas.Cover");

    if (!m_heightTex || !m_coverTex) {
        LOG_ERROR("[TerrainCanvas] could not allocate the {}x{} canvas G-buffer",
                  resolution, resolution);
        return false;
    }

    if (!m_cuda->importDx12TextureAndSurface(
            m_heightTex->getSharedHandle(), m_heightTex->getAllocationSize(),
            m_heightTex->getWidth(), m_heightTex->getHeight(),
            m_heightTex->getMipLevels(), m_heightTex->getFormat(),
            &m_heightExtMem, &m_heightMipArray, &m_heightTexture, &m_heightSurface)) {
        LOG_ERROR("[TerrainCanvas] CUDA import of the height channel failed");
        return false;
    }

    if (!m_cuda->importDx12TextureAndSurface(
            m_coverTex->getSharedHandle(), m_coverTex->getAllocationSize(),
            m_coverTex->getWidth(), m_coverTex->getHeight(),
            m_coverTex->getMipLevels(), m_coverTex->getFormat(),
            &m_coverExtMem, &m_coverMipArray, &m_coverTextureObj, &m_coverSurface)) {
        LOG_ERROR("[TerrainCanvas] CUDA import of the cover channel failed");
        return false;
    }

    m_heightSrv  = m_heightTex->getSrv().index;
    m_coverSrv   = m_coverTex->getSrv().index;
    m_resolution = resolution;

    LOG_INFO("[TerrainCanvas] canvas up: {}x{} over {:.0f} x {:.0f} m "
             "({:.2f} m/texel), height SRV {}, cover SRV {}",
             resolution, resolution, m_config.getSizeX(), m_config.getSizeZ(),
             m_config.getSizeX() / static_cast<float>(resolution),
             m_heightSrv, m_coverSrv);

    return true;
}

void TerrainCanvas::destroy() {
    m_sculpt.destroy();

    if (m_rayResult) { cuMemFree(m_rayResult); m_rayResult = 0; }

    if (m_heightTexture)  { cuTexObjectDestroy(m_heightTexture);       m_heightTexture = 0; }
    if (m_heightSurface)  { cuSurfObjectDestroy(m_heightSurface);      m_heightSurface = 0; }
    if (m_heightMipArray) { cuMipmappedArrayDestroy(m_heightMipArray); m_heightMipArray = nullptr; }
    if (m_heightExtMem)   { cuDestroyExternalMemory(m_heightExtMem);   m_heightExtMem = nullptr; }

    if (m_coverTextureObj) { cuTexObjectDestroy(m_coverTextureObj);   m_coverTextureObj = 0; }
    if (m_coverSurface)    { cuSurfObjectDestroy(m_coverSurface);     m_coverSurface = 0; }
    if (m_coverMipArray)   { cuMipmappedArrayDestroy(m_coverMipArray); m_coverMipArray = nullptr; }
    if (m_coverExtMem)     { cuDestroyExternalMemory(m_coverExtMem);   m_coverExtMem = nullptr; }

    // The textures themselves belong to the render-target manager's persistent
    // pool and are released by its clearAll(). Freeing them here would leave it
    // holding a dangling entry under a name it will hand out again.
    m_heightTex = nullptr;
    m_coverTex  = nullptr;

    m_layers.clear();
    m_resolution = 0;
}

// ===========================================================================
// THE SORT IS THE DETERMINISM GUARANTEE
//
// Layers arrive in whatever order the caller walked its entt registry in, and
// that order is an implementation detail of entt's pools: it changes when a
// component is added, when one is removed, and when a pool is compacted. The
// stack is DESTRUCTIVE -- a Sub layer composited before the Add it was meant to
// carve into subtracts from the clear height instead -- so an unsorted stack
// produces terrain that differs between one run and the next, and between a
// scene and the same scene reloaded.
//
// Sorting HERE rather than asking every caller to sort makes that a property of
// the system rather than of each call site. layerOrder is the authored key;
// stableId (the entity UUID) breaks ties, and is the right tiebreak precisely
// because it survives a save/load and the Play/Stop snapshot round trip. An
// entt handle would not, and two layers at the same layerOrder would then swap
// places across a reload -- which is the same bug wearing a hat.
// ===========================================================================
void TerrainCanvas::setLayers(std::vector<TerrainLayer> layers) {
    std::sort(layers.begin(), layers.end(),
              [](const TerrainLayer& a, const TerrainLayer& b) {
                  if (a.layerOrder != b.layerOrder) return a.layerOrder < b.layerOrder;
                  return a.stableId < b.stableId;
              });

    m_layers = std::move(layers);
}

TerrainCanvas::RectDispatch TerrainCanvas::makeDispatch(const BakeRect& rect) const {
    RectDispatch d;

    BakeRect clipped = rect;
    clipped.clipToCanvas(m_resolution);
    if (clipped.isEmpty()) return d;

    d.x0 = static_cast<uint32_t>(clipped.minX);
    d.z0 = static_cast<uint32_t>(clipped.minZ);
    d.w  = clipped.width();
    d.h  = clipped.height();

    d.gridX = divRoundUp(d.w, kBlockDim);
    d.gridY = divRoundUp(d.h, kBlockDim);

    // Through bakeRectToWorld() rather than computed here, so the texel->world
    // affine has exactly one definition. Two ends of one map written in two
    // places is how terrain ends up half a texel off the geometry standing on
    // it.
    bakeRectToWorld(m_config, m_resolution, clipped,
                    &d.worldMinX, &d.worldMinZ, &d.stepX, &d.stepZ);

    d.valid = true;
    return d;
}

// ===========================================================================
// THE ONE WRITE PATH
//
// Clear the rect, replay every layer that reaches into it in stack order, then
// re-apply the sculpt layer. Everything -- a layer edit, a brush dab, the
// initial fill -- comes through here, because the ORDER of those three steps is
// exactly the thing that must not be got subtly differently in two places.
//
// THE SCULPT STEP IS LAST, AND THAT IS THE WHOLE ANSWER TO "how do manual
// strokes survive a procedural recomposite". They survive because they are not
// on the canvas to be destroyed: they live in PersistentSculptLayer's delta
// buffer, which is an INPUT to this function and never an output of it. Steps 1
// and 2 rebuild the procedural result from nothing; step 3 puts the strokes back
// on top. Move the sculpt apply anywhere earlier in this sequence and the next
// hill a user drags erases their afternoon.
// ===========================================================================
bool TerrainCanvas::recomposite(const BakeRect& rect, CUstream stream) {
    if (!isReady() || !m_cuda) return false;

    const RectDispatch d = makeDispatch(rect);
    if (!d.valid) return true;   // nothing dirty is not a failure

    // --- 1. Reset the rect to the world floor ------------------------------
    // To the floor rather than to zero: zero is a world coordinate like any
    // other, and a world whose floor sits at -64 m would show a 64 m cliff along
    // the edge of every dirty rect until the base layer covered it.
    const float clearHeight = m_config.worldMin.y;

    m_cuda->launchKernel("shaders/terrain_canvas.ptx|canvas_clear_rect_kernel",
        d.gridX, d.gridY, 1,  kBlockDim, kBlockDim, 1,  stream,
        m_heightSurface, m_coverSurface,
        d.x0, d.z0, d.w, d.h,
        clearHeight, worldFloorY(), 0u
    );

    // --- 2. Replay the stack, in order -------------------------------------
    for (const TerrainLayer& layer : m_layers) {
        const BakeRect touched = intersect(layer.rect, rect);
        if (touched.isEmpty()) continue;

        const RectDispatch ld = makeDispatch(touched);
        if (!ld.valid) continue;

        m_cuda->launchKernel("shaders/terrain_canvas.ptx|canvas_composite_layer_kernel",
            ld.gridX, ld.gridY, 1,  kBlockDim, kBlockDim, 1,  stream,
            m_heightSurface, m_coverSurface, layer.tex,
            ld.x0, ld.z0, ld.w, ld.h,
            ld.worldMinX, ld.worldMinZ, ld.stepX, ld.stepZ,
            worldFloorY(),
            layer.params
        );
    }

    // --- 3. Put the manual strokes back on top ------------------------------
    if (m_sculpt.isAllocated()) {
        const BakeRect sculpted = intersect(m_sculpt.touchedExtent(), rect);
        if (!sculpted.isEmpty()) {
            const RectDispatch sd = makeDispatch(sculpted);
            if (sd.valid) {
                m_cuda->launchKernel("shaders/terrain_canvas.ptx|canvas_apply_sculpt_kernel",
                    sd.gridX, sd.gridY, 1,  kBlockDim, kBlockDim, 1,  stream,
                    m_heightSurface, m_coverSurface,
                    m_sculpt.deltaBuffer(), m_resolution,
                    sd.x0, sd.z0, sd.w, sd.h,
                    worldFloorY()
                );
            }
        }
    }

    return true;
}

bool TerrainCanvas::recompositeAll(CUstream stream) {
    BakeRect whole;
    whole.minX = 0; whole.minZ = 0;
    whole.maxX = static_cast<int32_t>(m_resolution);
    whole.maxZ = static_cast<int32_t>(m_resolution);
    return recomposite(whole, stream);
}

// ===========================================================================
// SERIALISATION
//
// The delta buffer is device memory and is mostly zeroes. Both directions
// therefore work on the touched EXTENT rather than the buffer, and both copy
// row by row: the extent is a sub-rect of a wider buffer, so its rows are not
// contiguous in VRAM and a single memcpy of width*height*4 bytes would pick up
// whatever sits between them.
// ===========================================================================
bool TerrainCanvas::captureSculpt(core::SculptLayerData& out) const {
    if (!m_sculpt.isAllocated()) return false;

    const BakeRect& extent = m_sculpt.touchedExtent();
    if (extent.isEmpty()) return false;

    const uint32_t w = extent.width();
    const uint32_t h = extent.height();

    out.minX = extent.minX;
    out.minZ = extent.minZ;
    out.maxX = extent.maxX;
    out.maxZ = extent.maxZ;
    out.resolution = m_resolution;
    out.deltas.assign(static_cast<size_t>(w) * h, 0.0f);
    out.replayed = true;   // it came FROM the live layer; nothing to push back

    const CUdeviceptr base = m_sculpt.deltaBuffer();

    for (uint32_t row = 0; row < h; ++row) {
        const size_t srcTexel = (static_cast<size_t>(extent.minZ) + row) * m_resolution
                              + static_cast<size_t>(extent.minX);

        const CUresult rc = cuMemcpyDtoH(out.deltas.data() + static_cast<size_t>(row) * w,
                                         base + srcTexel * sizeof(float),
                                         static_cast<size_t>(w) * sizeof(float));
        if (rc != CUDA_SUCCESS) {
            LOG_ERROR("[TerrainCanvas] sculpt readback failed on row {} of {}", row, h);
            out.deltas.clear();
            return false;
        }
    }

    LOG_INFO("[TerrainCanvas] captured {}x{} sculpted texels ({} KB) for serialisation",
             w, h, (out.deltas.size() * sizeof(float)) / 1024);
    return true;
}

bool TerrainCanvas::restoreSculpt(const core::SculptLayerData& data, CUstream stream) {
    if (!isReady() || !m_cuda) return false;

    // A scene with no strokes still has to CLEAR, or strokes from whatever was
    // open before survive into it.
    if (m_sculpt.isAllocated()) m_sculpt.clear(stream);

    if (data.isEmpty()) return true;

    if (data.resolution != m_resolution) {
        LOG_WARN("[TerrainCanvas] scene was sculpted at a {} canvas and this world runs at {}; "
                 "the strokes are dropped rather than resampled onto a different grid.",
                 data.resolution, m_resolution);
        return false;
    }

    const uint32_t w = data.width();
    const uint32_t h = data.height();
    if (data.deltas.size() != static_cast<size_t>(w) * h) {
        LOG_ERROR("[TerrainCanvas] sculpt block claims {}x{} texels but carries {} floats; "
                  "the strokes are dropped.", w, h, data.deltas.size());
        return false;
    }

    if (!m_sculpt.ensureAllocated(m_cuda, m_resolution)) return false;

    for (uint32_t row = 0; row < h; ++row) {
        const size_t dstTexel = (static_cast<size_t>(data.minZ) + row) * m_resolution
                              + static_cast<size_t>(data.minX);

        CUDA_CHECK(cuMemcpyHtoDAsync(m_sculpt.deltaBuffer() + dstTexel * sizeof(float),
                                     data.deltas.data() + static_cast<size_t>(row) * w,
                                     static_cast<size_t>(w) * sizeof(float),
                                     stream));
    }

    // The extent has to come back too, or recomposite() would intersect the
    // dirty rect against an EMPTY extent and skip the apply step entirely --
    // the strokes would be in the buffer and never on the canvas.
    BakeRect extent;
    extent.minX = data.minX; extent.minZ = data.minZ;
    extent.maxX = data.maxX; extent.maxZ = data.maxZ;
    m_sculpt.markTouched(extent);

    // The whole canvas, not just the extent: a scene load has usually replaced
    // the procedural stack as well, and the two have to be composited together.
    const bool ok = recompositeAll(stream);

    LOG_INFO("[TerrainCanvas] replayed {}x{} sculpted texels from the scene.", w, h);
    return ok;
}

bool TerrainCanvas::raycast(float originX, float originY, float originZ,
                            float dirX, float dirY, float dirZ,
                            DirectX::XMFLOAT3* outHit) {
    if (!isReady() || !m_cuda || !outHit) return false;

    const float len = std::sqrt(dirX * dirX + dirY * dirY + dirZ * dirZ);
    if (!(len > 0.0f)) return false;

    dirX /= len; dirY /= len; dirZ /= len;

    if (!m_rayResult) {
        if (cuMemAlloc(&m_rayResult, 4 * sizeof(float)) != CUDA_SUCCESS) {
            LOG_ERROR("[TerrainCanvas] could not allocate the raycast result buffer");
            m_rayResult = 0;
            return false;
        }
    }

    // Long enough to cross the world corner to corner, so a grazing ray from
    // outside still finds the ground. The step is a metre and a half: fine
    // enough not to tunnel through anything a heightfield can express at half a
    // metre per texel, coarse enough that the march is a few thousand samples
    // rather than a few hundred thousand.
    const float sizeX = m_config.getSizeX();
    const float sizeZ = m_config.getSizeZ();
    const float sizeY = m_config.worldMax.y - m_config.worldMin.y;
    const float tMax  = std::sqrt(sizeX * sizeX + sizeY * sizeY + sizeZ * sizeZ);

    CUstream stream = m_cuda->getMainStream();

    m_cuda->launchKernel("shaders/terrain_canvas.ptx|canvas_raycast_kernel",
        1, 1, 1,  1, 1, 1,  stream,
        m_heightTexture,
        originX, originY, originZ,
        dirX, dirY, dirZ,
        m_config.worldMin.x, m_config.worldMin.z,
        sizeX, sizeZ,
        tMax, 1.5f,
        m_rayResult
    );

    float hit[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    CUDA_CHECK(cuMemcpyDtoHAsync(hit, m_rayResult, sizeof(hit), stream));
    CUDA_CHECK(cuStreamSynchronize(stream));

    if (hit[3] == 0.0f) return false;

    outHit->x = hit[0];
    outHit->y = hit[1];
    outHit->z = hit[2];
    return true;
}

bool TerrainCanvas::sculpt(float worldX, float worldZ, float radius, float strength,
                           CUstream stream) {
    if (!isReady() || !m_cuda) return false;
    if (!(radius > 0.0f)) return false;

    // Lazily, on the first dab. A world nobody has sculpted pays nothing, and
    // at an 8192 canvas "nothing" is 256 MB of VRAM that most scenes never want.
    if (!m_sculpt.ensureAllocated(m_cuda, m_resolution)) return false;

    // The brush's own rect, from the disc's bounding box. One texel of skirt,
    // because the falloff reaches zero AT the rim and a consumer taking a
    // derivative there needs the neighbour outside it to be current.
    const float texelsPerMetreX = static_cast<float>(m_resolution) / m_config.getSizeX();
    const float texelsPerMetreZ = static_cast<float>(m_resolution) / m_config.getSizeZ();

    BakeRect brush;
    brush.minX = static_cast<int32_t>(std::floor((worldX - radius - m_config.worldMin.x) * texelsPerMetreX));
    brush.minZ = static_cast<int32_t>(std::floor((worldZ - radius - m_config.worldMin.z) * texelsPerMetreZ));
    brush.maxX = static_cast<int32_t>(std::ceil ((worldX + radius - m_config.worldMin.x) * texelsPerMetreX));
    brush.maxZ = static_cast<int32_t>(std::ceil ((worldZ + radius - m_config.worldMin.z) * texelsPerMetreZ));
    brush.dilate(1);
    brush.clipToCanvas(m_resolution);

    const RectDispatch d = makeDispatch(brush);
    if (!d.valid) return true;   // brushed off the edge of the world

    // --- 1. Accumulate the dab into the persistent delta --------------------
    m_cuda->launchKernel("shaders/terrain_canvas.ptx|canvas_sculpt_brush_kernel",
        d.gridX, d.gridY, 1,  kBlockDim, kBlockDim, 1,  stream,
        m_sculpt.deltaBuffer(), m_resolution,
        d.x0, d.z0, d.w, d.h,
        d.worldMinX, d.worldMinZ, d.stepX, d.stepZ,
        worldX, worldZ, radius, strength
    );

    // --- 2. Grow the extent BEFORE the recomposite --------------------------
    // recomposite() applies the sculpt layer over the intersection of the dirty
    // rect and this extent. Growing it afterwards would mean the very dab just
    // written is outside the extent when the canvas is rebuilt, so the stroke
    // would not appear until some later edit happened to widen the rect --
    // which reads as a brush that works intermittently.
    m_sculpt.markTouched(brush);

    // --- 3. Show it ---------------------------------------------------------
    // The full recomposite over the brush rect rather than a direct write to the
    // canvas: the dab has to land on top of whatever the procedural stack says
    // is there, and replaying the stack over a disc-sized rect is cheap.
    return recomposite(brush, stream);
}

} // namespace compute::svo
