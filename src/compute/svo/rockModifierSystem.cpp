#include "compute/svo/rockModifierSystem.h"

#include "compute/svo/terrainCanvas.h"   // restoreBaseField() seeds from it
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
    // The one definition lives in rockContracts.h, beside the struct
    // contracts, because the CSG bounds algebra has to dilate by exactly what
    // this quantises with. Aliased rather than re-spelled.
    constexpr float kBandVoxels = kDensityBandVoxels;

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
    params.blendMode  = static_cast<uint32_t>(rock.blendMode);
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
    params.blendMode  = static_cast<uint32_t>(sphere.blendMode);
    return params;
}

CaveGpuParams makeCaveGpuParams(const core::VoxelCaveComponent& cave,
                                const core::transform& xf,
                                float voxelSize,
                                bool* outSingular) {
    if (outSingular) *outSingular = false;

    CaveGpuParams params{};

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
    // transpose looks like when it is got wrong. On a cave the symptom is worse
    // than a mis-oriented rock: the void is cut somewhere the promotion set does
    // not cover, so the chunks that were materialised come back solid and the
    // ones that were carved were never allocated.
    params.worldToLocal[0]  = wl._11; params.worldToLocal[1]  = wl._21;
    params.worldToLocal[2]  = wl._31; params.worldToLocal[3]  = wl._41;
    params.worldToLocal[4]  = wl._12; params.worldToLocal[5]  = wl._22;
    params.worldToLocal[6]  = wl._32; params.worldToLocal[7]  = wl._42;
    params.worldToLocal[8]  = wl._13; params.worldToLocal[9]  = wl._23;
    params.worldToLocal[10] = wl._33; params.worldToLocal[11] = wl._43;

    params.radius      = std::fabs(cave.radius);
    params.centreX     = cave.centreOffset.x;
    params.centreY     = cave.centreOffset.y;
    params.centreZ     = cave.centreOffset.z;
    params.blendRadius = cave.blendRadius;

    params.lipschitz = std::min({ std::fabs(xf.scale.x),
                                  std::fabs(xf.scale.y),
                                  std::fabs(xf.scale.z) });
    if (!(params.lipschitz > 0.0f)) params.lipschitz = 1.0f;

    params.bandMetres = kBandVoxels * voxelSize;
    params.blendMode  = static_cast<uint32_t>(cave.blendMode);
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
        "shaders/cave.ptx|cave_apply_kernel",
        "shaders/terrain_canvas.ptx|canvas_seed_chunks_kernel",
        "shaders/voxelize.ptx|voxelize_chunk_kernel",
        "shaders/svo.ptx|generate_brick_mip_kernel",

        // The AST interpreter. Warmed with the rest so the first edit does not
        // pay a module load in the middle of an interactive drag.
        "shaders/csg_eval.ptx|csg_eval_chunk_kernel"
    });

    if (!m_csg.initialize(m_cuda, m_svo)) {
        LOG_ERROR("[RockModifier] the CSG evaluator could not be brought up");
        return false;
    }

    LOG_INFO("[RockModifier] initialized");
    return true;
}

void RockModifierSystem::destroy() {
    m_csg.destroy();

    if (m_dChunkList) {
        CUDA_CHECK(cuMemFree(m_dChunkList));
        m_dChunkList = 0;
    }
    if (m_dRegenChunk) {
        CUDA_CHECK(cuMemFree(m_dRegenChunk));
        m_dRegenChunk = 0;
    }
    m_capacity = 0;
    m_placements.clear();
    m_current.clear();
    m_affected.clear();
    m_chunkParams.clear();
    m_chunkRefs.clear();
    m_regenParams.clear();
    m_regenChunks.clear();
    m_stackOrder.clear();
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

bool RockModifierSystem::Placement::reaches(const std::vector<ChunkRef>& list) const {
    // --- Range placements: containment, no enumeration ----------------------
    // A promotion set is an inclusive chunk box, so membership is six integer
    // comparisons and needs nothing read from `chunks`. That matters because
    // this runs once per placement per rebuilt chunk list -- the inner loop of
    // every edit in the scene -- and because a promotion range can legitimately
    // be far larger than the resident set it is being tested against. Merging
    // two sorted lists is O(n + m) in the SIZE OF THE RANGE; this is O(m) in the
    // size of the candidate list alone.
    if (!promotion.isEmpty()) {
        for (const ChunkRef& chunk : list) {
            if (promotion.contains(chunk.cx, chunk.cy, chunk.cz)) return true;
        }
        return false;
    }

    // --- Everything else: merge two sorted lists ----------------------------
    return RockModifierSystem::overlaps(chunks, list);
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

size_t RockModifierSystem::materialise(const std::vector<ChunkRef>& chunks, size_t first,
                                       std::vector<RockChunkParams>& outParams,
                                       std::vector<ChunkRef>& outKept,
                                       bool& outAllocatedPages,
                                       CUstream stream) {
    const size_t remaining = first < chunks.size() ? chunks.size() - first : 0;

    outParams.clear();
    outParams.reserve(remaining);
    outKept.clear();
    outKept.reserve(remaining);
    outAllocatedPages = false;

    uint32_t allocated = 0;
    uint32_t failed    = 0;

    // ======================================================================
    // THROUGH THE PAGER, WHEN THERE IS ONE.
    //
    // allocPage() and the arena cannot both own the pool. The arena reserves
    // one page per slot at startup and keeps it for life -- chunks move THROUGH
    // slots and the page table is re-pointed -- so a second allocator handing
    // out pages from the same pool would hand out pages a slot already owns.
    // That is why this is a branch rather than an added markWritten() call.
    //
    // Forced, because an edit is synchronous: see ResidencyMode::Forced. The
    // pins taken here are released by the caller's PinScope after the stamp has
    // been issued, NOT here -- the density is only safe once it has been
    // written and the arena told about it.
    // ======================================================================
    if (m_pager) {
        size_t consumed = 0;

        for (size_t i = first; i < chunks.size(); ++i) {
            const ChunkRef& ref = chunks[i];

            uint32_t pageIndex = UINT32_MAX;
            const ResidencyStatus st = m_pager->makeResident(
                ref.cx, ref.cy, ref.cz, pageIndex, stream, DensityPager::ResidencyMode::Forced);

            // ==============================================================
            // ARENA FULL IS WHERE THIS PASS ENDS -- IT IS NOT WHERE A CHUNK
            // IS LOST.
            //
            // Reaching it means every slot is pinned, and the pins are this
            // edit's own: forced residency has already encoded or discarded
            // everything that was not pinned. So the answer is not to drop
            // the chunk but to stop, let the caller write and unpin what has
            // been gathered, and ask again -- at which point the slots this
            // pass is holding become the ones the next pass takes.
            //
            // Note the asymmetry with Invalid below. A chunk outside the grid
            // will still be outside the grid on the next pass, so consuming
            // it is the only way the loop terminates.
            // ==============================================================
            if (st == ResidencyStatus::ArenaFull) break;

            ++consumed;

            if (st == ResidencyStatus::Invalid) {
                LOG_ERROR("[RockModifier] chunk ({},{},{}) is outside the world grid; "
                          "its edit is being dropped.", ref.cx, ref.cy, ref.cz);
                ++failed;
                continue;
            }
            if (st == ResidencyStatus::Decoded || st == ResidencyStatus::Cleared ||
                st == ResidencyStatus::Regenerated) {
                ++allocated;
            }

            m_pager->pin(ref.cx, ref.cy, ref.cz);
            m_pinned.push_back(ref);

            RockChunkParams p{};
            p.cx        = static_cast<uint16_t>(ref.cx);
            p.cy        = static_cast<uint16_t>(ref.cy);
            p.cz        = static_cast<uint16_t>(ref.cz);
            p._pad      = 0;
            p.pageIndex = pageIndex;
            p._pad2     = 0;
            outParams.push_back(p);
            outKept.push_back(ref);
        }

        if (failed > 0) {
            LOG_WARN("[RockModifier] {} of {} chunks were outside the grid and skipped",
                     failed, static_cast<uint32_t>(remaining));
        }

        // NO FENCE UNDER THE PAGER, and this is a correctness-neutral saving
        // rather than an oversight. fenceAgainstPageClears() exists because
        // allocPage() zeroes its pages on the CUDA manager's ASYNC stream while
        // the edit runs on the main one, and nothing orders the two. The pager
        // issues its zeroing memset on the edit's OWN stream, immediately ahead
        // of the decode or regeneration that fills the page -- so the ordering
        // is already there and the cuStreamSynchronize would be a stall on the
        // edit path in exchange for nothing.
        return consumed;
    }

    for (size_t i = first; i < chunks.size(); ++i) {
        const ChunkRef& ref = chunks[i];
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
        outKept.push_back(ref);
    }

    if (failed > 0) {
        LOG_WARN("[RockModifier] {} of {} chunks could not be materialised and were skipped "
                 "(page pool exhausted or outside the grid)",
                 failed, static_cast<uint32_t>(remaining));
    }
    if (allocated > 0) {
        LOG_INFO("[RockModifier] materialised {} new pages", allocated);
    }

    // The detached path has no back-pressure to express: allocPage() either
    // succeeds or the chunk is genuinely unservable, and either way the entry is
    // done with. So one pass always consumes the whole remainder.
    outAllocatedPages = allocated > 0;
    return remaining;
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
uint32_t RockModifierSystem::applyCsgEdits(CUstream stream) {
    if (!isReady()) return 0;

    CsgTree& tree = m_csg.tree();
    if (tree.dirtyRects().empty()) return 0;

    // Per rect rather than over their hull. Two edits at opposite corners of the
    // world have a hull covering everything between them, and rebuilding from
    // that would rewrite the whole world for two moved pebbles.
    std::vector<ChunkRef> dirty;
    tree.collectDirtyChunks(m_svo->getWorldConfig(), dirty);

    // Cleared BEFORE the dispatch, not after. rebuildAndRestamp() can fail --
    // the page pool is full, the chunks fall outside the grid -- and leaving the
    // rects standing would retry the same failing region every frame for the
    // rest of the session. The next real edit produces new rects.
    tree.clearDirty();

    if (dirty.empty()) return 0;

    // ========================================================================
    // A CHUNK THE SCENE NO LONGER DESCRIBES IS NOT THIS PASS'S TO REPAINT.
    //
    // rebuildAndRestamp() means "restore the base field, then re-stamp the
    // stack over it". That reproduces exactly what the stack produced, which is
    // the whole contract -- and it is a DESTRUCTIVE no-op for density the stack
    // did not produce and cannot produce again.
    //
    // Deleting a voxelized layer is precisely that case, and it is the one this
    // guard was written for. The delete pushes the layer's old influence box as
    // a dirty rect (csgTree.cpp: "its old box is still holding density that
    // nothing will write over otherwise"), which is correct reasoning about
    // live CSG and exactly wrong here: something DID write over it -- the
    // voxelize pass -- and what is in those chunks is now the only copy of the
    // layer. Without this filter the sequence was
    //
    //     restoreBaseField()   the voxelized density becomes air
    //     stampPlacementsInto() nothing to stamp; the AST is gone
    //     markWritten()        the air is dirty, so the encoder banks it
    //
    // ...and the third line is the one that makes it unrecoverable: the air is
    // written over the layer's own L2 sector. The layer then disappears from
    // the viewport, the geometry cache empties as every chunk re-bakes to
    // nothing, and the density cache still reads full -- because it is full,
    // of zeroes.
    //
    // ⚠️ THE LIVE CSG PATH IS UNTOUCHED, and that is what makes this safe. The
    // test is VOXELIZED and not the wider "irreproducible" -- see
    // DensityPager::isVoxelizedChunk() for why the wider one would freeze the
    // whole world in a build with no regenerator -- so a chunk only stops being
    // repaintable once a migration has explicitly said its primitives are going
    // away. Every moved, reshaped or deleted LIVE node repaints exactly as
    // before.
    //
    // Detached -- no pager -- nothing can have been voxelized, there is no L2 to
    // have banked anything, and the loop is skipped rather than run to no
    // effect.
    // ========================================================================
    if (m_pager) {
        const size_t before = dirty.size();

        dirty.erase(std::remove_if(dirty.begin(), dirty.end(),
                                   [this](const ChunkRef& ref) {
                                       return m_pager->isVoxelizedChunk(ref.cx, ref.cy, ref.cz);
                                   }),
                    dirty.end());

        if (dirty.size() != before) {
            LOG_INFO("[RockModifier] {} of {} chunk(s) in the CSG dirty set have been "
                     "voxelized; they are left alone. Repainting them would erase the "
                     "layer the migration just banked.",
                     static_cast<uint32_t>(before - dirty.size()), static_cast<uint32_t>(before));
        }

        if (dirty.empty()) return 0;
    }

    if (!rebuildAndRestamp(dirty, stream)) return 0;

    return static_cast<uint32_t>(dirty.size());
}

void RockModifierSystem::stampPlacementsInto(CUdeviceptr dChunkList,
                                             const std::vector<RockChunkParams>& chunkParams,
                                             const std::vector<ChunkRef>& chunks, CUstream stream) {
    const uint32_t chunkCount = static_cast<uint32_t>(chunkParams.size());
    if (!m_cuda || !m_svo || chunkCount == 0 || !dChunkList) return;

    // Refused rather than truncated. The two lists are the same chunks seen two
    // ways -- the params carry the page index the kernels need, the refs carry
    // the grid coordinates the compiler needs -- and a caller that has let them
    // diverge is one whose pages and whose coordinates no longer name the same
    // chunks. Stamping the shorter of the two would write real geometry into the
    // wrong pages, which reads as terrain from somewhere else appearing in a
    // chunk nothing was authored in.
    if (chunkParams.size() != chunks.size()) {
        LOG_ERROR("[RockModifier] stamp refused: {} chunk params against {} chunk refs.",
                  chunkParams.size(), chunks.size());
        return;
    }

    const SvoWorldConfig config = m_svo->getWorldConfig();
    const float voxelSize = config.getVoxelSizeX();

    // ======================================================================
    // ONE PASS, IN AUTHORED STACK ORDER.
    //
    // This used to be two passes -- every additive shape, then every
    // subtractive one -- which is a special case of a CSG stack with the order
    // hardcoded into the dispatcher rather than authored. It gave the right
    // answer for "boulders, then caves" and could not express anything else: a
    // rock inside a cave, a cave inside a rock, or an intersection anywhere.
    //
    // Each launch is now one CSG step against whatever the previous launches
    // left in the chunk. The GPU ordering is free -- every launch goes on the
    // same stream, so they serialise -- and the atomics remain because two
    // modifiers can still meet within a single launch's footprint.
    //
    // WHY THE ORDER IS SORTED HERE AND NOT SIMPLY ITERATED.
    //
    // m_placements is in insertion order, which is the order the editor's
    // reconciliation happened to walk an entt view in. That is an entt
    // implementation detail: it changes when a component is added, when one is
    // removed, and when a pool is compacted. CSG is order-dependent, so
    // iterating it directly gives a world that differs between one run and the
    // next and between a scene and the same scene reloaded -- and the symptom
    // is a cave that is sometimes filled in, which reads as a corruption bug
    // rather than as an ordering one.
    //
    // So the stack is sorted by (layerOrder, key). layerOrder is authored and
    // exposed in the inspector; the key is the entity UUID, which survives a
    // save/load and the Play/Stop snapshot round trip and therefore breaks ties
    // the same way every time.
    //
    // The sort is over INDICES, not the placements themselves: m_placements is
    // the registry every other method resolves keys against, and reordering it
    // under them to serve one dispatcher would be a poor trade.
    // ======================================================================
    // ======================================================================
    // THE AST PATH: ONE LAUNCH PER DISTINCT PROGRAM.
    //
    // What used to be N launches -- one per placement whose AABB overlapped the
    // list, sorted by (layerOrder, uuid), each read-modify-writing the byte the
    // last one left -- is now a compile per chunk followed by one launch per
    // DISTINCT program. For the common edit that is one or two launches for the
    // whole job, with the pruning decided on the CPU rather than per voxel.
    //
    // The chunks that fold to nothing but the base field are not dispatched at
    // all, which in open terrain is almost all of them.
    // ======================================================================
    const float bandMetres = kBandVoxels * voxelSize;

    if (m_csg.hasWork()) {
        m_csg.evaluateInto(chunkParams, chunks, bandMetres, stream);
    }

    // ======================================================================
    // THE LEGACY PATH, for entities that are NOT part of the tree.
    //
    // An entity carrying a shape component and no VoxelNodeComponent is still a
    // modifier on the flat stack, and still dispatched here. That is what keeps
    // a scene authored before the tree existed rendering identically while the
    // migration (sceneSerializer.cpp) converts it on the next load.
    //
    // Sorted by (layerOrder, key) for the reason it always was: m_placements is
    // in insertion order, which is the order the editor's reconciliation
    // happened to walk an entt view in -- an implementation detail that changes
    // when a component is added, when one is removed, and when a pool is
    // compacted. CSG is order-dependent, so iterating it directly gives a world
    // that differs between one run and the next.
    // ======================================================================
    m_stackOrder.clear();
    m_stackOrder.reserve(m_placements.size());

    for (size_t i = 0; i < m_placements.size(); ++i) {
        if (m_placements[i].reaches(chunks)) m_stackOrder.push_back(i);
    }

    std::sort(m_stackOrder.begin(), m_stackOrder.end(),
              [this](size_t a, size_t b) {
                  const Placement& pa = m_placements[a];
                  const Placement& pb = m_placements[b];
                  if (pa.layerOrder != pb.layerOrder) return pa.layerOrder < pb.layerOrder;
                  return pa.key < pb.key;
              });

    for (const size_t index : m_stackOrder) {
        const Placement& placement = m_placements[index];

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

            case ModifierShape::Cave: {
                const CaveGpuParams params = makeCaveGpuParams(placement.cave, placement.xf,
                                                               voxelSize, &singular);
                if (singular) continue;

                m_cuda->launchKernel("shaders/cave.ptx|cave_apply_kernel",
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

// ===========================================================================
// THE REGENERATOR
//
// See the header for why this exists and why it may not touch the edit path's
// scratch. What it is NOT is a smaller rebuildAndRestamp(): there is no
// materialisation (the pager owns the page and has already zeroed it), no
// eviction bookkeeping (the pager is mid-acquire and telling it about this
// write would be telling it about itself), and no invalidation callback (the
// chunk's density is being restored to what everything downstream already
// believes it is, so announcing a change would invalidate cached geometry that
// is still correct).
// ===========================================================================
bool RockModifierSystem::regenerateChunk(int32_t cx, int32_t cy, int32_t cz,
                                         uint32_t pageIndex, CUstream stream) {
    if (!isReady() || pageIndex == UINT32_MAX) return false;

    const SvoWorldConfig config = m_svo->getWorldConfig();
    if (cx < 0 || cy < 0 || cz < 0 ||
        cx >= (int32_t)config.gridX || cy >= (int32_t)config.gridY || cz >= (int32_t)config.gridZ) {
        return false;
    }

    if (!m_dRegenChunk) {
        if (cuMemAlloc(&m_dRegenChunk, sizeof(RockChunkParams)) != CUDA_SUCCESS) {
            LOG_ERROR("[RockModifier] out of VRAM allocating the regenerator's chunk slot");
            m_dRegenChunk = 0;
            return false;
        }
    }

    ChunkRef ref{};
    ref.cx = cx;
    ref.cy = cy;
    ref.cz = cz;
    ref.macroIdx = static_cast<uint32_t>((size_t)cy * config.gridX * config.gridZ
                                       + (size_t)cz * config.gridX + cx);

    RockChunkParams params{};
    params.cx        = static_cast<uint16_t>(cx);
    params.cy        = static_cast<uint16_t>(cy);
    params.cz        = static_cast<uint16_t>(cz);
    params._pad      = 0;
    params.pageIndex = pageIndex;
    params._pad2     = 0;

    m_regenParams.assign(1, params);
    m_regenChunks.assign(1, ref);

    CUDA_CHECK(cuMemcpyHtoDAsync(m_dRegenChunk, m_regenParams.data(),
                                 sizeof(RockChunkParams), stream));

    // --- the base field, for one chunk -------------------------------------
    //
    // The three branches of restoreBaseField() collapse to one call and one
    // no-op here. The page arrives zeroed, so "the world is empty" needs no
    // memset; the heightmap branch is dead in a canvas world; and the canvas
    // seed is the only one with work to do. It is spelled out rather than
    // routed through restoreBaseField() because that function reads
    // m_dChunkList and m_chunkParams, which belong to whatever edit is on the
    // stack above this call.
    if (!m_csg.tree().hasCanvasLayer()) {
        TerrainCanvas* canvas = m_svo->getTerrainCanvas();
        if (canvas && canvas->isReady()) {
            m_cuda->launchKernel("shaders/terrain_canvas.ptx|canvas_seed_chunks_kernel",
                1, 1, 1,
                SVO_PAGE_DIM, SVO_PAGE_DIM, 1,
                stream,
                canvas->heightTexture(),
                m_dRegenChunk, 1u,
                m_svo->getVoxelPool(0), SVO_PAGE_DIM,
                config.worldMin.y,
                config.getVoxelSizeX(),
                config.gridX, config.gridZ
            );
        }
    }

    // --- and everything that reaches into it -------------------------------
    // The AST, then the placements, then the mips -- the same call and the same
    // order an edit uses, which is what makes "re-running this reproduces those
    // voxels" true rather than nearly true.
    stampPlacementsInto(m_dRegenChunk, m_regenParams, m_regenChunks, stream);
    return true;
}

std::vector<ChunkRef> RockModifierSystem::chunksCoveredByPlacements(
        const std::vector<ChunkRef>& candidates) const {
    std::vector<ChunkRef> covered;

    // THE TREE COUNTS AS COVERAGE. Same argument as releaseEmptiedChunks(): a
    // CSG node is not a Placement, so a streamer filtering on placements alone
    // would refuse to materialise a page for a chunk the tree is about to write
    // geometry into -- and the shape would appear only where a legacy modifier
    // or the terrain had already paid for the page.
    //
    // Bounds-derived, so a chunk of open air inside a layer's box is covered
    // before anything has ever been written there. That is the point.
    std::vector<ChunkRef> treeCoverage;
    m_csg.tree().collectCoveredChunks(m_svo->getWorldConfig(), treeCoverage);

    // ── ...AND THE DENSITY THAT IS ALREADY THERE ────────────────────────────
    //
    // Read once, outside the loop: the table is a flat array indexed by macro
    // index, so this is the same lookup the two coverage lists cost a binary
    // search and a linear scan for. Null only before the world is up, in which
    // case there is no density to find and the two authored sources are the
    // whole answer -- which is what this function did before.
    const uint32_t* pageTable = m_svo->getHostPageTable();
    const size_t    tableCells = pageTable
        ? (size_t)m_svo->getGridX() * m_svo->getGridY() * m_svo->getGridZ()
        : 0;

    for (const ChunkRef& chunk : candidates) {
        // THE PAGE TABLE FIRST, because it is the cheapest of the three and
        // because it is the one that answers for density the scene no longer
        // describes. See the header on why "no AST" is not "no world".
        if (chunk.macroIdx < tableCells) {
            const uint32_t state = pageTable[chunk.macroIdx];
            if (svoPageIsResident(state) || state == SVO_PAGE_SOLID
                                         || state == SVO_PAGE_COMPRESSED) {
                covered.push_back(chunk);
                continue;
            }
        }

        const auto inTree = std::lower_bound(
            treeCoverage.begin(), treeCoverage.end(), chunk.macroIdx,
            [](const ChunkRef& a, uint32_t idx) { return a.macroIdx < idx; });

        if (inTree != treeCoverage.end() && inTree->macroIdx == chunk.macroIdx) {
            covered.push_back(chunk);
            continue;
        }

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

    // ========================================================================
    // FIRST: DOES THE TREE OWN THE TERRAIN?
    //
    // With a canvas node in the expression the heightfield is a LEAF
    // (CSG_OP_PUSH_CANVAS), so the evaluator writes the ground itself, out of
    // the same texture through the same UV. Seeding it here as well would be the
    // same surface computed twice -- indistinguishable while the two agree, and
    // a guaranteed divergence the first time one of them changes.
    //
    // It also has to be air rather than terrain for the deletion case to work at
    // all: turning the canvas node off must actually turn the terrain off, and
    // it cannot while this pass keeps putting it back underneath.
    //
    // The chunks are NOT stranded as air. The canvas leaf's bounds are the
    // world's, so every chunk within terrain range compiles a program and has
    // its ground written a few microseconds later in the same dispatch; chunks
    // above the terrain ceiling prune to nothing, and air is what they should be.
    //
    // Falls through to the zero-fill at the bottom, which is exactly the base an
    // absolute expression wants to be written over.
    // ========================================================================
    const bool treeOwnsTerrain = m_csg.tree().hasCanvasLayer();

    // --- The hybrid world: the base field IS the 2D canvas ------------------
    //
    // FIRST, ahead of the legacy heightmap branch, because in a hybrid world the
    // canvas is the definition of the terrain surface -- the composited result
    // of the whole layer stack plus the sculpt layer, which is strictly more
    // than any single imported heightmap ever said.
    //
    // This is also the step that makes PROMOTION work. A chunk being rebuilt
    // here may never have held voxels at all: it was 2.5D canvas until a cave
    // asked for it a few microseconds ago, and materialise() has just handed it
    // a freshly zeroed page. Seeding from the canvas is what puts ground in it
    // for the cave to be carved out of; without this the cave would be cut from
    // air and the player would see a hole in the world with nothing around it.
    //
    // The seam closes because this kernel and voxel_tile.hlsl sample the SAME
    // canvas through the SAME UV parameterisation -- see the comment on
    // canvas_seed_chunks_kernel for why the half-texel convention has to match.
    TerrainCanvas* canvas = m_svo->getTerrainCanvas();

    if (!treeOwnsTerrain && canvas && canvas->isReady()) {
        const SvoWorldConfig config = m_svo->getWorldConfig();

        m_cuda->launchKernel("shaders/terrain_canvas.ptx|canvas_seed_chunks_kernel",
            chunkCount, 1, 1,
            SVO_PAGE_DIM, SVO_PAGE_DIM, 1,
            stream,
            canvas->heightTexture(),
            m_dChunkList, chunkCount,
            m_svo->getVoxelPool(0), SVO_PAGE_DIM,
            config.worldMin.y,
            config.getVoxelSizeX(),   // uniform: see collectOverlappedChunks()
            config.gridX, config.gridZ
        );
        return true;
    }

    // --- The world was built from a heightmap ------------------------------
    // Uniform across every page state: a chunk above the surface comes back all
    // air, one below all solid, one straddling it gets the interpolated skin.
    if (!treeOwnsTerrain && m_voxelizer->getTerrainSource().valid) {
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

bool RockModifierSystem::applyEditBatch(const std::vector<ChunkRef>& affected, size_t first,
                                        size_t& outConsumed, CUstream stream) {
    outConsumed = 0;

    // ======================================================================
    // THE PINS THIS PASS TAKES, RELEASED ON EVERY PATH OUT OF THIS FUNCTION.
    //
    // Four of the returns below are failure paths, and a pin leaked on any of
    // them strands an arena slot for the rest of the session -- the symptom
    // being edits that stop working some minutes later, nowhere near the bug.
    // A scope guard rather than four copies of the cleanup, because the fifth
    // early return somebody adds later would not get one.
    //
    // ⚠️ IT IS PER PASS, NOT PER EDIT, AND THAT IS THE WHOLE MECHANISM. An edit
    // bigger than the arena works only because this pass's chunks stop being
    // pinned before the next pass asks for slots. Hoisting this guard back up
    // into rebuildAndRestamp() -- which is where it used to live, and where it
    // reads more naturally -- silently restores the drop it was moved to fix.
    //
    // markWritten is NOT part of this. Releasing a pin says "I have stopped
    // reading"; markWritten says "what is in there is new and unencoded", and
    // only the paths that actually wrote density may say it.
    // ======================================================================
    struct PinScope {
        RockModifierSystem* self;
        ~PinScope() { self->releasePins(); }
    } pinScope{ this };

    // --- 1. Give as many affected chunks as will fit real memory -----------
    bool allocatedPages = false;
    outConsumed = materialise(affected, first, m_chunkParams, m_chunkRefs, allocatedPages, stream);
    const uint32_t chunkCount = static_cast<uint32_t>(m_chunkParams.size());

    // No work in this pass is not a failure. It happens when everything the
    // pass consumed was outside the grid, and the right response is to let the
    // caller move on to the rest of the list rather than abandon the edit.
    // FALSE FROM HERE MEANS ABORT, and the caller treats it that way.
    if (chunkCount == 0) return true;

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
    // m_chunkRefs, not `affected`: a chunk that could not be given a page is in
    // one and not the other, and the AST evaluator pairs the two by index.
    stampPlacementsInto(m_dChunkList, m_chunkParams, m_chunkRefs, stream);

    // --- 4. Tell the arena this density is new and unencoded ---------------
    //
    // THE CALL THAT MAKES THE EVICTION SAFE. Without it the arena still thinks
    // these slots match their stored bitstreams, so it treats them as clean and
    // evicts one without either encoding it or arranging for it to be rebuilt.
    //
    // After the stamp is ISSUED rather than after it completes: the arena's
    // dirty flag is bookkeeping about what the page will contain, and the
    // encode that reads it is ordered behind the stamp on this same stream.
    // Waiting for completion here would put a synchronise on the edit path for
    // a fact already known.
    //
    // ── AND IT IS TAGGED PROCEDURAL, WHICH IS THE WHOLE POINT ───────────────
    //
    // Everything this function just wrote is derivable from the scene:
    // restoreBaseField() re-evaluates the substrate and the canvas, and
    // stampPlacementsInto() re-stamps placements that live in the registry as
    // authored entities. Re-running exactly this sequence on exactly this chunk
    // reproduces exactly these voxels -- so the density is worth VRAM while it
    // is being looked at and worth nothing in a save file.
    //
    // The tag is only honoured when a regenerator is installed to make good on
    // it; DensityPager::markWritten upgrades it to UserEdit otherwise. So this
    // is safe to say now and becomes load-bearing when the app wires the pager.
    //
    // ⚠️ A FREEFORM SCULPT BRUSH MUST NOT REACH THIS CALL. When one lands, its
    // writes are the case the arena's one rule exists for and they must be
    // tagged UserEdit -- which is the default, so the way to get it right is to
    // not pass a source at all rather than to remember to pass a different one.
    if (m_pager) {
        for (const ChunkRef& ref : m_pinned) {
            m_pager->markWritten(ref.cx, ref.cy, ref.cz, WriteSource::Procedural);
        }
    }

    m_lastChunkCount += chunkCount;
    return true;
}

bool RockModifierSystem::rebuildAndRestamp(const std::vector<ChunkRef>& affected, CUstream stream) {
    m_lastChunkCount = 0;
    if (affected.empty()) return false;

    // ======================================================================
    // AS MANY PASSES AS THE ARENA MAKES NECESSARY, AND EXACTLY ONE WITHOUT IT.
    //
    // The detached path always consumes the whole list in one go, so this loop
    // runs once and costs a comparison. Under the pager it runs
    // ceil(footprint / free slots) times -- see applyEditBatch() for why the
    // decomposition is sound, and for what would make it stop being sound.
    // ======================================================================
    size_t first = 0;

    while (first < affected.size()) {
        size_t consumed = 0;

        // False means ABORT -- a base-field restore that could not run, or a
        // chunk list that would not fit on the device. Carrying on past either
        // is what produces a half-applied edit, which every path here treats as
        // worse than a failed one. A pass that merely had nothing to do returns
        // true with a non-zero `consumed`.
        if (!applyEditBatch(affected, first, consumed, stream)) {
            LOG_ERROR("[RockModifier] aborting the edit after {} of {} chunks; see the failure "
                      "above. The remainder is deliberately not applied.",
                      static_cast<uint32_t>(first), static_cast<uint32_t>(affected.size()));
            break;
        }

        if (consumed == 0) {
            // No progress is possible and never will be on a later attempt:
            // forced residency has already encoded or discarded everything it
            // was allowed to, and this pass holds no pins of its own yet. So
            // every slot is pinned by somebody ELSE -- a bake job's residency
            // set, typically -- which means the arena is smaller than the
            // pipeline's working set rather than smaller than this brush.
            //
            // Reported as a configuration fault rather than an edit failure,
            // because that is what it is and because the fix is a number in
            // engineConfig.json rather than anything the user did.
            LOG_ERROR("[RockModifier] the edit stalled with {} of {} chunks unwritten: every "
                      "arena slot is pinned by something outside this edit. Raise the arena's "
                      "slotCount above the bake's residency set.",
                      static_cast<uint32_t>(affected.size() - first),
                      static_cast<uint32_t>(affected.size()));
            break;
        }

        first += consumed;
    }

    // Nothing was written anywhere: no chunk of this edit was inside the grid,
    // or the very first pass aborted. Same answer the single-pass version gave.
    if (m_lastChunkCount == 0) return false;

    // --- 5. Give back the chunks this edit emptied -------------------------
    //
    // Once, over the whole set, and not per pass: it asks which chunks no
    // placement covers, which is a question about the finished edit rather than
    // about whichever slice of it happened to fit in the arena.
    releaseEmptiedChunks(affected, stream);

    // --- 6. Tell whoever caches geometry that this density moved -----------
    //
    // AFTER releaseEmptiedChunks, deliberately. A chunk handed back to air is
    // one whose cached geometry is now wrong in the most visible way there is
    // -- it still draws a rock that no longer exists -- so the notification has
    // to describe the world as it ends up, not as it was mid-rebuild.
    //
    // `affected` and not m_affected: clearAll() and the remove path call in
    // with their own lists, and reading the member here would report the wrong
    // set for two of the three edit paths.
    if (m_onChunksChanged) m_onChunksChanged(affected);

    return true;
}

void RockModifierSystem::releasePins() {
    if (!m_pager) { m_pinned.clear(); return; }
    for (const ChunkRef& ref : m_pinned) {
        m_pager->unpin(ref.cx, ref.cy, ref.cz);
    }
    m_pinned.clear();
}

void RockModifierSystem::releaseEmptiedChunks(const std::vector<ChunkRef>& affected, CUstream stream) {
    // Only in an empty world. Where a heightmap exists, a rebuilt chunk holds
    // whatever terrain the heightmap put there -- which may be a full surface --
    // and there is no way to know it is air without reading the density back.
    // Here there is: the chunk was zeroed by restoreBaseField() and then written
    // only by the placements that overlap it, so a chunk no placement overlaps
    // is provably all air.
    if (m_voxelizer->getTerrainSource().valid) return;

    // ========================================================================
    // ...AND NOT AT ALL WHEN THE ARENA OWNS THE PAGES.
    //
    // freePage() below hands a page back to SvoManager. Under the pager that
    // page belongs to an arena SLOT, reserved once at startup and held for life
    // so that a page index can never be reused early (design.md R3). Freeing it
    // here breaks that invariant twice over: the slot keeps using a page the
    // allocator now considers free, and the chunk's table entry becomes EMPTY
    // rather than COMPRESSED -- which tells every later pass there was never
    // anything there, so nothing ever asks for it back.
    //
    // Defensive rather than observed: freePage() resolves through the page MAP,
    // which the pager never populates, so today it finds nothing and does
    // nothing. The guard is here because that is an accident of how freePage
    // looks chunks up, not a property anyone should rely on -- the day it
    // learns about the page table, this becomes a live page being handed back
    // out from under an arena slot.
    //
    // A chunk becoming air is still expressed, just not this way. It stays
    // resident, its density is zero, and the encode that follows stores an
    // empty chunk -- which the codec represents in a handful of bytes.
    if (m_pager) return;

    // ========================================================================
    // ...AND ONLY WHERE THE CSG TREE DOES NOT REACH EITHER.
    //
    // THIS IS THE CLIPPING BUG. A tree node is not a Placement -- placements are
    // the legacy flat-stack registry -- so the loop below looked at a chunk the
    // AST evaluator had just filled with geometry, found no placement covering
    // it, concluded "provably all air", and handed the page back. The very next
    // frame the mesher had nothing to mesh there.
    //
    // What survived was whatever happened to sit in a chunk some legacy
    // placement or the terrain also occupied, which is why the symptom was a
    // shape that rendered only inside certain chunk boundaries -- and why it
    // looked like a voxelisation limit rather than a page being freed.
    //
    // The tree's coverage is derived from the layers' influence bounds, so it
    // includes chunks that hold nothing yet: a page allocated for a shape in
    // open air is exactly the case this must not reclaim.
    m_treeCoverage.clear();
    m_csg.tree().collectCoveredChunks(m_svo->getWorldConfig(), m_treeCoverage);

    // The kernels above are queued on `stream` and write through the page table
    // and pool indices these chunks own. Freeing an index makes it available to
    // the very next allocPage(), whose zeroing memset would then land on top of
    // a restamp that has not run yet. Cheap here in absolute terms -- this path
    // already synchronises the async stream when it materialises pages -- and it
    // is the difference between a correct edit and an intermittently blank one.
    CUDA_CHECK(cuStreamSynchronize(stream));

    uint32_t released = 0;

    for (const ChunkRef& chunk : affected) {
        // The tree first: its coverage is sorted-unique by macro index, so this
        // is a binary search rather than the linear scan the placements need.
        const auto covered = std::lower_bound(
            m_treeCoverage.begin(), m_treeCoverage.end(), chunk.macroIdx,
            [](const ChunkRef& a, uint32_t idx) { return a.macroIdx < idx; });

        if (covered != m_treeCoverage.end() && covered->macroIdx == chunk.macroIdx) continue;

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
    incoming.layerOrder = rock.layerOrder;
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
    incoming.layerOrder = sphere.layerOrder;
    incoming.xf     = xf;
    incoming.chunks = m_current;

    return applyResolved(key, std::move(incoming), stream);
}

bool RockModifierSystem::apply(RockKey key,
                               const core::VoxelCaveComponent& cave,
                               const core::transform& xf,
                               CUstream stream) {
    if (!m_cuda || !m_svo || !m_voxelizer) return false;

    const SvoWorldConfig config = m_svo->getWorldConfig();

    // Same treatment as the two additive shapes: a zeroed scale axis is a state
    // a gizmo drag passes through, and the cave comes out of the world -- which
    // for a subtractive shape means the ground it was carving FILLS BACK IN,
    // because remove() rebuilds its footprint from the canvas with this
    // placement no longer in the registry. That is the correct behaviour and
    // worth stating: a cave is not a thing in the world, it is the absence of
    // one, so "removing" it restores solid.
    bool singular = false;
    makeCaveGpuParams(cave, xf, config.getVoxelSizeX(), &singular);
    if (singular) {
        return remove(key, stream);
    }

    // --- The promotion set --------------------------------------------------
    // Not collectOverlappedChunks(). The chunks a cave touches are chunks that
    // must STOP BEING 2.5D, and collectCaveChunks() goes through
    // collectPromotionBounds() to say so -- refusing outright, rather than
    // truncating, if the void is large enough to promote more than the pool can
    // hold. See caveModifier.cpp.
    m_current.clear();
    collectCaveChunks(config, cave, xf, m_current);
    sortUnique(m_current);

    Placement incoming;
    incoming.key   = key;
    incoming.shape = ModifierShape::Cave;
    incoming.cave  = cave;
    incoming.layerOrder = cave.layerOrder;
    incoming.xf    = xf;
    incoming.chunks = m_current;

    // The RANGE as well as the enumeration. Both are needed and they answer
    // different questions: `chunks` is what gets materialised and uploaded,
    // `promotion` is what reaches() tests without walking anything. Storing the
    // range here rather than recomputing it in reaches() keeps it in step with
    // the enumeration by construction -- the two are derived from the same call.
    incoming.promotion = cavePromotionBounds(config, cave, xf);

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

    auto contribute = [this](const Placement& placement) {
        m_affected.insert(m_affected.end(), placement.chunks.begin(), placement.chunks.end());
    };

    m_affected.clear();
    contribute(incoming);
    if (existing) contribute(*existing);
    sortUnique(m_affected);

    // --- 2. Commit the new placement BEFORE the write ----------------------
    // rebuildAndRestamp() stamps from the registry, so a shape that is not in it
    // by this point is a shape that gets erased by its own edit.
    //
    // "Leaves the world" is asked of the FOOTPRINT, not of the affected set --
    // they are the same thing for every shape now that terrain has gone, but
    // keeping them distinct is what will let a promotion set, whose footprint is
    // a range and whose affected set is the resident subset of it, come back
    // through this same path.
    const bool leavesWorld = incoming.chunks.empty();

    if (m_affected.empty() && leavesWorld) {
        // Never was anywhere and is nowhere now -- authored outside the world
        // grid. Nothing to rebuild and nothing to record.
        erasePlacement(key);
        return false;
    }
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

    // An empty affected set is success for a registered placement, not failure:
    // there is simply nothing resident to write into yet. rebuildAndRestamp()
    // would return false on a zero chunk count and make a correctly registered
    // heightmap look like a refused edit to the caller -- which the editor
    // caches as "do not retry".
    if (!m_affected.empty() && !rebuildAndRestamp(m_affected, stream)) return false;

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
