#include "compute/svo/rockModifierSystem.h"

#include "core/logger.h"

#include <DirectXMath.h>
#include <algorithm>
#include <cmath>

using namespace DirectX;

namespace compute::svo {

namespace {

    /// Must agree with MC_ISOVALUE in mc.cu and ROCK_ISOVALUE in rock.cu. The
    /// kernels are compiled to PTX separately and cannot share a header, so this
    /// is where the three are tied together.
    constexpr float kIsoValue = 127.0f;
    static_assert(kIsoValue == 127.0f, "MC_ISOVALUE / ROCK_ISOVALUE drift");

    /// Half-width of the quantised density band, in voxels.
    ///
    /// Two voxels rather than one: Marching Cubes interpolates the vertex
    /// position between neighbouring densities, so a band that saturates within
    /// a single voxel gives it only two distinct values to interpolate between
    /// and the surface quantises into visible terraces. Much wider and the rock
    /// starts dissolving into the terrain it should be sitting on.
    constexpr float kBandVoxels = 2.0f;

    /// Sorted-unique by macro index. The chunk list drives three kernels in a
    /// row, and a duplicate would have the rock kernel's CAS loop contend with
    /// itself and the mip kernel filter the same page twice.
    void sortUnique(std::vector<ChunkRef>& chunks) {
        std::sort(chunks.begin(), chunks.end(),
                  [](const ChunkRef& a, const ChunkRef& b) { return a.macroIdx < b.macroIdx; });
        chunks.erase(std::unique(chunks.begin(), chunks.end(),
                                 [](const ChunkRef& a, const ChunkRef& b) {
                                     return a.macroIdx == b.macroIdx;
                                 }),
                     chunks.end());
    }

} // namespace

RockGpuParams makeRockGpuParams(const core::VoxelRockComponent& rock,
                                const core::transform& xf,
                                float voxelSize,
                                bool* outSingular) {
    if (outSingular) *outSingular = false;

    RockGpuParams params{};

    // World -> local, scale included, so the kernel evaluates a plain sphere and
    // the authored ellipsoid falls out of the transform on the way back.
    const XMMATRIX localToWorld = xf.getMatrix();
    XMVECTOR determinant{};
    const XMMATRIX worldToLocal = XMMatrixInverse(&determinant, localToWorld);

    if (XMVectorGetX(XMVectorAbs(determinant)) < 1e-12f) {
        if (outSingular) *outSingular = true;
        return params;
    }

    XMFLOAT4X4 wl;
    XMStoreFloat4x4(&wl, worldToLocal);

    // DirectXMath is row-vector (v' = v * M), so the affine ROWS the kernel
    // multiplies by are the COLUMNS of the stored matrix. Writing the rows out
    // in storage order instead is the transpose, and produces a rock rotated the
    // wrong way about every axis at once.
    params.worldToLocal[0]  = wl._11; params.worldToLocal[1]  = wl._21;
    params.worldToLocal[2]  = wl._31; params.worldToLocal[3]  = wl._41;
    params.worldToLocal[4]  = wl._12; params.worldToLocal[5]  = wl._22;
    params.worldToLocal[6]  = wl._32; params.worldToLocal[7]  = wl._42;
    params.worldToLocal[8]  = wl._13; params.worldToLocal[9]  = wl._23;
    params.worldToLocal[10] = wl._33; params.worldToLocal[11] = wl._43;

    params.radius         = std::fabs(rock.radius);
    params.ridgeAmplitude = rock.ridgeAmplitude;
    params.noiseFrequency = rock.noiseFrequency;
    params.warpStrength   = rock.warpStrength;
    params.blendRadius    = rock.blendRadius;
    params.octaves        = std::clamp<uint32_t>(rock.octaves, 1u, 8u);
    params.seed           = rock.seed;

    // Local distances are not world distances under a non-uniform scale. The
    // smallest axis is the conservative converter: it can only under-state how
    // far away the surface is, which widens the band slightly and never reports
    // a voxel as solid that is not.
    params.lipschitz = std::min({ std::fabs(xf.scale.x),
                                  std::fabs(xf.scale.y),
                                  std::fabs(xf.scale.z) });
    if (!(params.lipschitz > 0.0f)) params.lipschitz = 1.0f;

    params.bandMetres = kBandVoxels * voxelSize;
    return params;
}

bool RockModifierSystem::initialize(CudaManager* cuda, SvoManager* svo, Voxelizer* voxelizer) {
    m_cuda      = cuda;
    m_svo       = svo;
    m_voxelizer = voxelizer;

    if (!m_cuda || !m_svo || !m_voxelizer) {
        LOG_ERROR("[RockModifier] initialize() needs CUDA, the SVO and the voxeliser");
        return false;
    }

    m_cuda->warmupCache({
        "shaders/rock.ptx|rock_apply_kernel",
        "shaders/voxelize.ptx|voxelize_chunk_kernel",
        "shaders/svo.ptx|generate_brick_mip_kernel"
    });

    LOG_INFO("[RockModifier] initialized");
    return true;
}

void RockModifierSystem::destroy() {
    if (m_dChunkList) {
        CUDA_CHECK(cuMemFree(m_dChunkList));
        m_dChunkList = 0;
    }
    m_capacity = 0;
    m_placements.clear();
    m_current.clear();
    m_affected.clear();
    m_chunkParams.clear();
    m_lastChunkCount = 0;
}

RockModifierSystem::Placement* RockModifierSystem::findPlacement(RockKey key) {
    for (Placement& p : m_placements) {
        if (p.key == key) return &p;
    }
    return nullptr;
}

const RockModifierSystem::Placement* RockModifierSystem::findPlacement(RockKey key) const {
    for (const Placement& p : m_placements) {
        if (p.key == key) return &p;
    }
    return nullptr;
}

bool RockModifierSystem::erasePlacement(RockKey key) {
    for (auto it = m_placements.begin(); it != m_placements.end(); ++it) {
        if (it->key == key) {
            m_placements.erase(it);
            return true;
        }
    }
    return false;
}

bool RockModifierSystem::overlaps(const std::vector<ChunkRef>& a, const std::vector<ChunkRef>& b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].macroIdx == b[j].macroIdx) return true;
        if (a[i].macroIdx < b[j].macroIdx) ++i;
        else                               ++j;
    }
    return false;
}

bool RockModifierSystem::isReady() const {
    return m_cuda && m_svo && m_voxelizer && m_voxelizer->getTerrainSource().valid;
}

bool RockModifierSystem::ensureCapacity(uint32_t count) {
    if (count <= m_capacity) return true;

    // Grow geometrically: dragging a scale slider walks the chunk count up one
    // step at a time, and reallocating on each step would stall the stream.
    uint32_t newCapacity = m_capacity ? m_capacity : 64u;
    while (newCapacity < count) newCapacity *= 2u;

    if (m_dChunkList) {
        CUDA_CHECK(cuMemFree(m_dChunkList));
        m_dChunkList = 0;
    }

    if (cuMemAlloc(&m_dChunkList, (size_t)newCapacity * sizeof(RockChunkParams)) != CUDA_SUCCESS) {
        LOG_ERROR("[RockModifier] out of VRAM growing the chunk list to {} entries", newCapacity);
        m_capacity = 0;
        m_dChunkList = 0;
        return false;
    }

    m_capacity = newCapacity;
    return true;
}

bool RockModifierSystem::materialise(const std::vector<ChunkRef>& chunks,
                                     std::vector<RockChunkParams>& outParams) {
    outParams.clear();
    outParams.reserve(chunks.size());

    uint32_t allocated = 0;
    uint32_t failed    = 0;

    for (const ChunkRef& ref : chunks) {
        // getPage() only knows about real pages. EMPTY / SOLID / FALLBACK are
        // written straight into the page table by the voxeliser and never enter
        // the page map, so they land here as "missing" -- which is exactly
        // right, because they have no memory behind them.
        PageHandle* page = m_svo->getPage(ref.cx, ref.cy, ref.cz);
        if (!page) {
            page = m_svo->allocPage(ref.cx, ref.cy, ref.cz);
            if (page) ++allocated;
        }

        if (!page) {
            // Out of pool, or outside the page table. Dropping the chunk is the
            // only safe response: passing 0xFFFFFFFF through would have the
            // kernel compute an offset into a page that belongs to someone else.
            ++failed;
            continue;
        }

        RockChunkParams p{};
        p.cx        = static_cast<uint16_t>(ref.cx);
        p.cy        = static_cast<uint16_t>(ref.cy);
        p.cz        = static_cast<uint16_t>(ref.cz);
        p._pad      = 0;
        p.pageIndex = page->pageIndex;
        p._pad2     = 0;
        outParams.push_back(p);
    }

    if (failed > 0) {
        LOG_WARN("[RockModifier] {} of {} chunks could not be materialised and were skipped "
                 "(page pool exhausted or outside the grid)",
                 failed, static_cast<uint32_t>(chunks.size()));
    }
    if (allocated > 0) {
        LOG_INFO("[RockModifier] materialised {} new pages", allocated);
    }

    return allocated > 0;
}

void RockModifierSystem::fenceAgainstPageClears(bool pagesAllocated) {
    if (!pagesAllocated) return;

    // SvoManager::allocPage() zeroes the new page in every LOD pool with
    // cuMemsetD8Async on the CUDA manager's ASYNC stream, while everything here
    // runs on the main stream. Nothing orders the two, so without this fence the
    // clear is free to land *after* the rock has been written and blank the page
    // it was written into.
    //
    // The symptom would be a rock that appears and then intermittently vanishes
    // -- only for freshly materialised chunks, only sometimes, and never under a
    // debugger slow enough for the memset to win the race anyway.
    CUDA_CHECK(cuStreamSynchronize(m_cuda->getAsyncStream()));
}

void RockModifierSystem::regenerateMips(uint32_t chunkCount, CUstream stream) {
    if (chunkCount == 0) return;

    // LOD0 (32) -> LOD1 (16). Block sizes copied from the voxeliser's bulk pass:
    // the kernel indexes a 3D thread grid and loops internally, so these are
    // chosen to stay inside the 1024-thread limit rather than to match the
    // target dimension.
    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        chunkCount, 1, 1,
        16, 8, 8,
        stream,
        m_dChunkList, chunkCount,
        m_svo->getVoxelPool(0), m_svo->getVoxelPool(1), 16u
    );

    // LOD1 (16) -> LOD2 (8).
    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        chunkCount, 1, 1,
        8, 8, 8,
        stream,
        m_dChunkList, chunkCount,
        m_svo->getVoxelPool(1), m_svo->getVoxelPool(2), 8u
    );
}

bool RockModifierSystem::rebuildAndRestamp(const std::vector<ChunkRef>& affected, CUstream stream) {
    m_lastChunkCount = 0;

    // --- 1. Give every affected chunk real memory --------------------------
    const bool allocatedPages = materialise(affected, m_chunkParams);
    const uint32_t chunkCount = static_cast<uint32_t>(m_chunkParams.size());
    if (chunkCount == 0) return false;

    if (!ensureCapacity(chunkCount)) return false;

    fenceAgainstPageClears(allocatedPages);

    // Page allocation rewrote table entries; the GPU copy has to catch up before
    // any kernel that reads the table runs. Cheap relative to the edit, and the
    // voxeliser flushes wholesale at the same point for the same reason.
    m_svo->flushTableToGPU(stream);

    CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkList, m_chunkParams.data(),
                                 (size_t)chunkCount * sizeof(RockChunkParams), stream));

    // --- 2. Restore the base terrain ---------------------------------------
    // Uniform across every page state: a chunk above the surface comes back all
    // air, one below all solid, one straddling it gets the interpolated skin.
    // It also wipes every rock in these chunks, which is what step 3 repairs.
    if (!m_voxelizer->rebuildChunksFromHeightmap(m_dChunkList, chunkCount, stream)) {
        LOG_ERROR("[RockModifier] terrain rebuild failed; aborting to avoid a half-applied edit");
        return false;
    }

    // --- 3. Stamp every rock that reaches into the rebuilt set -------------
    // Each is dispatched over the whole affected list rather than over its own
    // footprint. The kernel rejects voxels outside the rock's reach before
    // evaluating any noise, so a chunk a rock does not occupy costs it a bounds
    // test per voxel column -- cheaper than the second upload the alternative
    // needs, and it is what lets the vacated chunks of a moving rock be cleaned
    // by the same launch that stamps its new position.
    const SvoWorldConfig config = m_svo->getWorldConfig();
    const float voxelSize = config.getVoxelSizeX();

    for (const Placement& placement : m_placements) {
        if (!overlaps(placement.chunks, affected)) continue;

        bool singular = false;
        const RockGpuParams params = makeRockGpuParams(placement.rock, placement.xf,
                                                       voxelSize, &singular);
        if (singular) continue; // registered placements are non-singular; belt and braces

        m_cuda->launchKernel("shaders/rock.ptx|rock_apply_kernel",
            chunkCount, 1, 1,
            SVO_PAGE_DIM, SVO_PAGE_DIM, 1,
            stream,
            m_dChunkList, chunkCount,
            m_svo->getVoxelPool(0), SVO_PAGE_DIM,
            config.worldMin.x, config.worldMin.y, config.worldMin.z,
            voxelSize,
            params
        );
    }

    // --- 4. Bring LOD1 and LOD2 back in step -------------------------------
    regenerateMips(chunkCount, stream);

    m_lastChunkCount = chunkCount;
    return true;
}

bool RockModifierSystem::apply(RockKey key,
                               const core::VoxelRockComponent& rock,
                               const core::transform& xf,
                               CUstream stream) {
    if (!m_cuda || !m_svo || !m_voxelizer) return false;

    if (!m_voxelizer->getTerrainSource().valid) {
        if (!m_warnedNoTerrain) {
            LOG_WARN("[RockModifier] no terrain source yet -- the world has not been voxelised, "
                     "so there is nothing to restore edits against. Ignoring until it is.");
            m_warnedNoTerrain = true;
        }
        return false;
    }

    const SvoWorldConfig config = m_svo->getWorldConfig();

    // A transform with a zeroed scale axis has no inverse and so no field. It is
    // a state a gizmo drag passes through rather than an error, and the right
    // response is to take the rock out of the world for as long as it lasts --
    // not to leave the previous placement stranded where the gizmo no longer is.
    bool singular = false;
    makeRockGpuParams(rock, xf, config.getVoxelSizeX(), &singular);
    if (singular) {
        return remove(key, stream);
    }

    // --- 1. Which chunks does the rock cover now? ---------------------------
    m_current.clear();
    collectRockChunks(config, rock, xf, m_current);
    sortUnique(m_current);

    // --- 2. Everything that has to be rebuilt -------------------------------
    // The union with this rock's previous placement is what makes the modifier
    // movable: chunks it has just left must go back to bare terrain, or the rock
    // smears across the world as it is dragged.
    Placement* existing = findPlacement(key);

    m_affected.clear();
    m_affected.insert(m_affected.end(), m_current.begin(), m_current.end());
    if (existing) {
        m_affected.insert(m_affected.end(), existing->chunks.begin(), existing->chunks.end());
    }
    sortUnique(m_affected);

    if (m_affected.empty()) {
        // Never was anywhere and is nowhere now -- a rock authored outside the
        // world grid. Nothing to rebuild and nothing to record.
        erasePlacement(key);
        return false;
    }

    // --- 3. Commit the new placement BEFORE the write ----------------------
    // rebuildAndRestamp() stamps from the registry, so a rock that is not in it
    // by this point is a rock that gets erased by its own edit.
    const bool leavesWorld = m_current.empty();
    if (leavesWorld) {
        erasePlacement(key);
    } else if (existing) {
        existing->rock   = rock;
        existing->xf     = xf;
        existing->chunks = m_current;
    } else {
        Placement placed;
        placed.key    = key;
        placed.rock   = rock;
        placed.xf     = xf;
        placed.chunks = m_current;
        m_placements.push_back(std::move(placed));
    }

    if (!rebuildAndRestamp(m_affected, stream)) return false;

    return !leavesWorld;
}

bool RockModifierSystem::remove(RockKey key, CUstream stream) {
    if (!m_cuda || !m_svo || !m_voxelizer) return false;

    const Placement* placement = findPlacement(key);
    if (!placement) return false;

    // Copied out before the erase: erasing invalidates the pointer, and the
    // footprint is exactly what still has to be rebuilt.
    m_affected = placement->chunks;
    erasePlacement(key);

    if (m_affected.empty()) return false;
    if (!m_voxelizer->getTerrainSource().valid) return false;

    return rebuildAndRestamp(m_affected, stream);
}

bool RockModifierSystem::clearAll(CUstream stream) {
    if (!m_cuda || !m_svo || !m_voxelizer) return false;
    if (m_placements.empty()) return false;

    m_affected.clear();
    for (const Placement& placement : m_placements) {
        m_affected.insert(m_affected.end(), placement.chunks.begin(), placement.chunks.end());
    }
    sortUnique(m_affected);

    m_placements.clear();

    if (m_affected.empty()) return false;
    if (!m_voxelizer->getTerrainSource().valid) return false;

    // With the registry empty the restamp loop does nothing, so this is a pure
    // terrain restore over everything the rocks used to occupy.
    return rebuildAndRestamp(m_affected, stream);
}

} // namespace compute::svo
