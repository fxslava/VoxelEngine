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

SphereGpuParams makeSphereGpuParams(const core::VoxelSphereComponent& sphere,
                                    const core::transform& xf,
                                    float voxelSize,
                                    bool* outSingular) {
    if (outSingular) *outSingular = false;

    SphereGpuParams params{};

    const XMMATRIX localToWorld = xf.getMatrix();
    XMVECTOR determinant{};
    const XMMATRIX worldToLocal = XMMatrixInverse(&determinant, localToWorld);

    if (XMVectorGetX(XMVectorAbs(determinant)) < 1e-12f) {
        if (outSingular) *outSingular = true;
        return params;
    }

    XMFLOAT4X4 wl;
    XMStoreFloat4x4(&wl, worldToLocal);

    // Columns, not rows -- see makeRockGpuParams() for why, and for what the
    // transpose looks like when it is got wrong.
    params.worldToLocal[0]  = wl._11; params.worldToLocal[1]  = wl._21;
    params.worldToLocal[2]  = wl._31; params.worldToLocal[3]  = wl._41;
    params.worldToLocal[4]  = wl._12; params.worldToLocal[5]  = wl._22;
    params.worldToLocal[6]  = wl._32; params.worldToLocal[7]  = wl._42;
    params.worldToLocal[8]  = wl._13; params.worldToLocal[9]  = wl._23;
    params.worldToLocal[10] = wl._33; params.worldToLocal[11] = wl._43;

    params.radius      = std::fabs(sphere.radius);
    params.centreX     = sphere.centreOffset.x;
    params.centreY     = sphere.centreOffset.y;
    params.centreZ     = sphere.centreOffset.z;
    params.blendRadius = sphere.blendRadius;

    // Exact under uniform scale, conservative otherwise. The sphere is the
    // shape whose exactness is the point, so this is the one number that decides
    // whether the "ground truth" is actually ground truth -- see sphere.cu.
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
        "shaders/sphere.ptx|sphere_apply_kernel",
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
    // No terrain test. An empty world -- one with no heightmap at all -- is a
    // fully editable world now that restoreBaseField() can restore a chunk to
    // air; requiring a voxelised terrain here is what used to make a pristine
    // scene silently refuse every edit, including the edits that would have
    // cleared it.
    return m_cuda && m_svo && m_voxelizer;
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

void RockModifierSystem::regenerateMips(CUdeviceptr dChunkList, uint32_t chunkCount, CUstream stream) {
    if (chunkCount == 0 || !dChunkList) return;

    // LOD0 (32) -> LOD1 (16). Block sizes copied from the voxeliser's bulk pass:
    // the kernel indexes a 3D thread grid and loops internally, so these are
    // chosen to stay inside the 1024-thread limit rather than to match the
    // target dimension.
    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        chunkCount, 1, 1,
        16, 8, 8,
        stream,
        dChunkList, chunkCount,
        m_svo->getVoxelPool(0), m_svo->getVoxelPool(1), 16u
    );

    // LOD1 (16) -> LOD2 (8).
    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        chunkCount, 1, 1,
        8, 8, 8,
        stream,
        dChunkList, chunkCount,
        m_svo->getVoxelPool(1), m_svo->getVoxelPool(2), 8u
    );
}

// ===========================================================================
// THE STAMP STEP, ON SOMEBODY ELSE'S BUFFER AND SOMEBODY ELSE'S STREAM
//
// Steps 3 and 4 of rebuildAndRestamp(), extracted so VoxelStreamer can reuse
// them verbatim. It has to be the same code rather than a second copy: which
// placements reach into a chunk list, and the fact that the mips have to follow
// in the same launch sequence, are precisely the things a divergent copy would
// get subtly differently -- and the symptom would be geometry that is correct
// when you edit it and wrong when you fly back to it.
//
// NOTHING HERE SYNCHRONISES. That is the contract the streamer needs: it is
// called once per streaming tick from the frame loop, and a cuStreamSynchronize
// anywhere in it would put the whole point of the streamer -- not stalling the
// camera -- on the wrong side of the ledger. The caller owns the ordering, and
// owns having materialised the pages and uploaded @p dChunkList first.
// ===========================================================================
void RockModifierSystem::stampPlacementsInto(CUdeviceptr dChunkList, uint32_t chunkCount,
                                             const std::vector<ChunkRef>& chunks, CUstream stream) {
    if (!m_cuda || !m_svo || chunkCount == 0 || !dChunkList) return;

    const SvoWorldConfig config = m_svo->getWorldConfig();
    const float voxelSize = config.getVoxelSizeX();

    for (const Placement& placement : m_placements) {
        if (!overlaps(placement.chunks, chunks)) continue;

        bool singular = false;

        switch (placement.shape) {
            case ModifierShape::Rock: {
                const RockGpuParams params = makeRockGpuParams(placement.rock, placement.xf,
                                                               voxelSize, &singular);
                if (singular) continue;

                m_cuda->launchKernel("shaders/rock.ptx|rock_apply_kernel",
                    chunkCount, 1, 1,
                    SVO_PAGE_DIM, SVO_PAGE_DIM, 1,
                    stream,
                    dChunkList, chunkCount,
                    m_svo->getVoxelPool(0), SVO_PAGE_DIM,
                    config.worldMin.x, config.worldMin.y, config.worldMin.z,
                    voxelSize,
                    params
                );
                break;
            }

            case ModifierShape::Sphere: {
                const SphereGpuParams params = makeSphereGpuParams(placement.sphere, placement.xf,
                                                                   voxelSize, &singular);
                if (singular) continue;

                m_cuda->launchKernel("shaders/sphere.ptx|sphere_apply_kernel",
                    chunkCount, 1, 1,
                    SVO_PAGE_DIM, SVO_PAGE_DIM, 1,
                    stream,
                    dChunkList, chunkCount,
                    m_svo->getVoxelPool(0), SVO_PAGE_DIM,
                    config.worldMin.x, config.worldMin.y, config.worldMin.z,
                    voxelSize,
                    params
                );
                break;
            }
        }
    }

    regenerateMips(dChunkList, chunkCount, stream);
}

std::vector<ChunkRef> RockModifierSystem::chunksCoveredByPlacements(
        const std::vector<ChunkRef>& candidates) const {
    std::vector<ChunkRef> covered;
    for (const ChunkRef& chunk : candidates) {
        for (const Placement& placement : m_placements) {
            const auto it = std::lower_bound(
                placement.chunks.begin(), placement.chunks.end(), chunk.macroIdx,
                [](const ChunkRef& a, uint32_t idx) { return a.macroIdx < idx; });

            if (it != placement.chunks.end() && it->macroIdx == chunk.macroIdx) {
                covered.push_back(chunk);
                break;
            }
        }
    }
    return covered;
}

bool RockModifierSystem::restoreBaseField(uint32_t chunkCount, CUstream stream) {
    if (chunkCount == 0) return false;

    // --- The world was built from a heightmap ------------------------------
    // Uniform across every page state: a chunk above the surface comes back all
    // air, one below all solid, one straddling it gets the interpolated skin.
    if (m_voxelizer->getTerrainSource().valid) {
        return m_voxelizer->rebuildChunksFromHeightmap(m_dChunkList, chunkCount, stream);
    }

    // --- The world is empty ------------------------------------------------
    //
    // There is no terrain to restore to, so the base field is air and the
    // restore is a zero-fill. This is the branch that makes a pristine scene
    // editable at all: without it the whole write path -- apply, remove and
    // clearAll alike -- refused to run, which is precisely why an edit made in
    // an empty world could never be taken back out of it.
    //
    // Driven from the HOST-side m_chunkParams rather than from m_dChunkList,
    // because a memset needs the page index as a number and the device copy has
    // it only as bytes. The two are the same list -- rebuildAndRestamp() uploads
    // one from the other immediately before calling this -- and the host copy is
    // the one that is already in registers.
    //
    // LOD0 only, matching the heightmap branch exactly: regenerateMips() runs
    // over the same chunk list afterwards and is what brings LOD1 and LOD2 back
    // into step. Zeroing them here as well would be correct but redundant, and a
    // second place for the two paths to drift.
    for (const RockChunkParams& chunk : m_chunkParams) {
        m_svo->clearPage(chunk.pageIndex, 0, stream);
    }
    return true;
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

    // --- 2. Restore the base field -----------------------------------------
    // It also wipes every modifier in these chunks, which is what step 3 repairs.
    if (!restoreBaseField(chunkCount, stream)) {
        LOG_ERROR("[RockModifier] base-field restore failed; aborting to avoid a half-applied edit");
        return false;
    }

    // --- 3. Stamp every rock that reaches into the rebuilt set -------------
    // Each is dispatched over the whole affected list rather than over its own
    // footprint. The kernel rejects voxels outside the rock's reach before
    // evaluating any noise, so a chunk a rock does not occupy costs it a bounds
    // test per voxel column -- cheaper than the second upload the alternative
    // needs, and it is what lets the vacated chunks of a moving rock be cleaned
    // by the same launch that stamps its new position.
    // One launch per placement, whatever its shape, followed by the mips. The
    // same call the streamer makes when a chunk flies into range -- see
    // stampPlacementsInto(), and see its header comment for why this must not
    // become two copies of the same loop.
    stampPlacementsInto(m_dChunkList, chunkCount, affected, stream);

    // --- 5. Give back the chunks this edit emptied -------------------------
    releaseEmptiedChunks(affected, stream);

    m_lastChunkCount = chunkCount;
    return true;
}

void RockModifierSystem::releaseEmptiedChunks(const std::vector<ChunkRef>& affected, CUstream stream) {
    // Only in an empty world. Where a heightmap exists, a rebuilt chunk holds
    // whatever terrain the heightmap put there -- which may be a full surface --
    // and there is no way to know it is air without reading the density back.
    // Here there is: the chunk was zeroed by restoreBaseField() and then written
    // only by the placements that overlap it, so a chunk no placement overlaps
    // is provably all air.
    if (m_voxelizer->getTerrainSource().valid) return;

    // The kernels above are queued on `stream` and write through the page table
    // and pool indices these chunks own. Freeing an index makes it available to
    // the very next allocPage(), whose zeroing memset would then land on top of
    // a restamp that has not run yet. Cheap here in absolute terms -- this path
    // already synchronises the async stream when it materialises pages -- and it
    // is the difference between a correct edit and an intermittently blank one.
    CUDA_CHECK(cuStreamSynchronize(stream));

    uint32_t released = 0;

    for (const ChunkRef& chunk : affected) {
        bool occupied = false;
        for (const Placement& placement : m_placements) {
            // A linear scan of a sorted-unique list per chunk. The registry holds
            // tens of entries and `affected` is the footprint of one edit, so
            // this is bounded by what the user can author in one drag.
            for (const ChunkRef& owned : placement.chunks) {
                if (owned.macroIdx == chunk.macroIdx) { occupied = true; break; }
            }
            if (occupied) break;
        }
        if (occupied) continue;

        if (m_svo->freePage(chunk.cx, chunk.cy, chunk.cz)) ++released;
    }

    if (released > 0) {
        // The page table changed, so the GPU copy has to catch up -- otherwise
        // the extraction kernels keep resolving these chunks to pool indices
        // that have been handed back and may already belong to someone else.
        m_svo->flushTableToGPU(stream);

        LOG_TRACE("[RockModifier] released {} emptied chunk(s) back to the page pool ({} in use)",
                  released, m_svo->pagesInUse());
    }
}

bool RockModifierSystem::apply(RockKey key,
                               const core::VoxelRockComponent& rock,
                               const core::transform& xf,
                               CUstream stream) {
    if (!m_cuda || !m_svo || !m_voxelizer) return false;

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

    Placement incoming;
    incoming.key    = key;
    incoming.shape  = ModifierShape::Rock;
    incoming.rock   = rock;
    incoming.xf     = xf;
    incoming.chunks = m_current;

    return applyResolved(key, std::move(incoming), stream);
}

bool RockModifierSystem::apply(RockKey key,
                               const core::VoxelSphereComponent& sphere,
                               const core::transform& xf,
                               CUstream stream) {
    if (!m_cuda || !m_svo || !m_voxelizer) return false;

    const SvoWorldConfig config = m_svo->getWorldConfig();

    // Same treatment as the rock: a zeroed scale axis is a state a gizmo drag
    // passes through, and the sphere comes out of the world for as long as it
    // lasts rather than being stranded at its last good transform.
    bool singular = false;
    makeSphereGpuParams(sphere, xf, config.getVoxelSizeX(), &singular);
    if (singular) {
        return remove(key, stream);
    }

    m_current.clear();
    collectSphereChunks(config, sphere, xf, m_current);
    sortUnique(m_current);

    Placement incoming;
    incoming.key    = key;
    incoming.shape  = ModifierShape::Sphere;
    incoming.sphere = sphere;
    incoming.xf     = xf;
    incoming.chunks = m_current;

    return applyResolved(key, std::move(incoming), stream);
}

bool RockModifierSystem::applyResolved(RockKey key, Placement&& incoming, CUstream stream) {
    // --- 1. Everything that has to be rebuilt -------------------------------
    // The union with this key's PREVIOUS footprint is what makes a modifier
    // movable and shrinkable: chunks it has just left -- because it moved, or
    // because its radius came down -- must go back to bare terrain, or the shape
    // smears across the world as it is dragged. This is the entire mechanism by
    // which a shrinking sphere stops leaving its old shell behind, and it is
    // driven by the stored footprint rather than by any dirty flag.
    Placement* existing = findPlacement(key);

    m_affected.clear();
    m_affected.insert(m_affected.end(), incoming.chunks.begin(), incoming.chunks.end());
    if (existing) {
        m_affected.insert(m_affected.end(), existing->chunks.begin(), existing->chunks.end());
    }
    sortUnique(m_affected);

    if (m_affected.empty()) {
        // Never was anywhere and is nowhere now -- authored outside the world
        // grid. Nothing to rebuild and nothing to record.
        erasePlacement(key);
        return false;
    }

    // --- 2. Commit the new placement BEFORE the write ----------------------
    // rebuildAndRestamp() stamps from the registry, so a shape that is not in it
    // by this point is a shape that gets erased by its own edit.
    const bool leavesWorld = incoming.chunks.empty();
    if (leavesWorld) {
        erasePlacement(key);
    } else if (existing) {
        // Assigned wholesale, so a key that changes shape -- which is what
        // swapping the component on an entity does -- replaces the tag and both
        // parameter blocks together rather than leaving the old shape's numbers
        // behind for the restamp loop to read.
        *existing = std::move(incoming);
    } else {
        m_placements.push_back(std::move(incoming));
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

    // With the registry empty the restamp loop does nothing, so this is a pure
    // base-field restore over everything the modifiers used to occupy -- the
    // terrain surface where there is one, and air where there is not.
    return rebuildAndRestamp(m_affected, stream);
}

void RockModifierSystem::forgetPlacements() {
    // Registry only. The density these placements wrote is NOT restored, because
    // the one caller -- SimulationEngine::clearVoxelWorld() -- is about to zero
    // the entire pool and drop every page behind it. Restoring chunk by chunk
    // first would be work whose result is overwritten a microsecond later, and
    // worse, it would resolve pages through a page table that is about to stop
    // describing them.
    //
    // Separate from clearAll() rather than a flag on it for that reason: the two
    // differ in whether the world is left standing, and a bool argument named
    // something like `restore` reads identically at both call sites.
    m_placements.clear();
    m_affected.clear();
    m_current.clear();
    m_chunkParams.clear();
    m_lastChunkCount = 0;
}

} // namespace compute::svo
