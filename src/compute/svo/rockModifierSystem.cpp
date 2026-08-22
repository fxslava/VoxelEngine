#include "compute/svo/rockModifierSystem.h"

#include "compute/svo/densityCompositor.h"
#include "compute/svo/terrainCanvas.h"
#include "core/logger.h"

#include <DirectXMath.h>
#include <algorithm>
#include <cmath>

using namespace DirectX;

namespace compute::svo {
namespace {
    constexpr float kIsoValue = 127.0f;
    static_assert(kIsoValue == 127.0f, "MC_ISOVALUE / ROCK_ISOVALUE drift");

    constexpr float kBandVoxels = kDensityBandVoxels;

    void sortUnique(std::vector<ChunkRef>& chunks) {
        std::sort(chunks.begin(), chunks.end(),
                  [](const ChunkRef& a, const ChunkRef& b) { return a.macroIdx < b.macroIdx; });
        chunks.erase(std::unique(chunks.begin(), chunks.end(),
                                 [](const ChunkRef& a, const ChunkRef& b) {
                                     return a.macroIdx == b.macroIdx;
                                 }),
                     chunks.end());
    }

}

RockGpuParams makeRockGpuParams(const core::VoxelRockComponent& rock,
                                const core::transform& xf,
                                float voxelSize,
                                bool* outSingular) {
    if (outSingular) *outSingular = false;

    RockGpuParams params{};

    const XMMATRIX localToWorld = xf.getMatrix();
    XMVECTOR determinant{};
    const XMMATRIX worldToLocal = XMMatrixInverse(&determinant, localToWorld);

    if (XMVectorGetX(XMVectorAbs(determinant)) < 1e-12f) {
        if (outSingular) *outSingular = true;
        return params;
    }

    XMFLOAT4X4 wl;
    XMStoreFloat4x4(&wl, worldToLocal);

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
    if (!promotion.isEmpty()) {
        for (const ChunkRef& chunk : list) {
            if (promotion.contains(chunk.cx, chunk.cy, chunk.cz)) return true;
        }
        return false;
    }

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
    return m_cuda && m_svo && m_voxelizer;
}

bool RockModifierSystem::ensureCapacity(uint32_t count) {
    if (count <= m_capacity) return true;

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

    if (m_pager) {
        size_t consumed = 0;

        for (size_t i = first; i < chunks.size(); ++i) {
            const ChunkRef& ref = chunks[i];

            uint32_t pageIndex = UINT32_MAX;
            const ResidencyStatus st = m_pager->makeResident(
                ref.cx, ref.cy, ref.cz, pageIndex, stream, DensityPager::ResidencyMode::Forced);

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

        return consumed;
    }

    for (size_t i = first; i < chunks.size(); ++i) {
        const ChunkRef& ref = chunks[i];

        PageHandle* page = m_svo->getPage(ref.cx, ref.cy, ref.cz);
        if (!page) {
            page = m_svo->allocPage(ref.cx, ref.cy, ref.cz);
            if (page) ++allocated;
        }

        if (!page) {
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

    outAllocatedPages = allocated > 0;
    return remaining;
}

void RockModifierSystem::fenceAgainstPageClears(bool pagesAllocated) {
    if (!pagesAllocated) return;

    CUDA_CHECK(cuStreamSynchronize(m_cuda->getAsyncStream()));
}

void RockModifierSystem::regenerateMips(CUdeviceptr dChunkList, uint32_t chunkCount, CUstream stream) {
    if (chunkCount == 0 || !dChunkList) return;

    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        chunkCount, 1, 1,
        16, 8, 8,
        stream,
        dChunkList, chunkCount,
        m_svo->getVoxelPool(0), m_svo->getVoxelPool(1), 16u
    );

    m_cuda->launchKernel("shaders/svo.ptx|generate_brick_mip_kernel",
        chunkCount, 1, 1,
        8, 8, 8,
        stream,
        dChunkList, chunkCount,
        m_svo->getVoxelPool(1), m_svo->getVoxelPool(2), 8u
    );
}

uint32_t RockModifierSystem::applyCsgEdits(CUstream stream) {
    if (!isReady()) return 0;

    CsgTree& tree = m_csg.tree();
    if (tree.dirtyRects().empty()) return 0;

    std::vector<ChunkRef> dirty;
    tree.collectDirtyChunks(m_svo->getWorldConfig(), dirty);

    tree.clearDirty();

    if (dirty.empty()) return 0;

    if (!rebuildAndRestamp(dirty, stream)) return 0;

    return static_cast<uint32_t>(dirty.size());
}

void RockModifierSystem::stampPlacementsInto(CUdeviceptr dChunkList,
                                             const std::vector<RockChunkParams>& chunkParams,
                                             const std::vector<ChunkRef>& chunks, CUstream stream,
                                             bool withMips) {
    const uint32_t chunkCount = static_cast<uint32_t>(chunkParams.size());
    if (!m_cuda || !m_svo || chunkCount == 0 || !dChunkList) return;

    if (chunkParams.size() != chunks.size()) {
        LOG_ERROR("[RockModifier] stamp refused: {} chunk params against {} chunk refs.",
                  chunkParams.size(), chunks.size());
        return;
    }

    const SvoWorldConfig config = m_svo->getWorldConfig();
    const float voxelSize = config.getVoxelSizeX();

    const float bandMetres = kBandVoxels * voxelSize;

    if (m_csg.hasWork()) {
        m_csg.evaluateInto(chunkParams, chunks, bandMetres, stream);
    }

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

    if (withMips) regenerateMips(dChunkList, chunkCount, stream);
}

bool RockModifierSystem::regenerateChunk(int32_t cx, int32_t cy, int32_t cz,
                                         uint32_t pageIndex, CUstream stream,
                                         bool withMips) {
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

    stampPlacementsInto(m_dRegenChunk, m_regenParams, m_regenChunks, stream, withMips);
    return true;
}

std::vector<ChunkRef> RockModifierSystem::chunksCoveredByPlacements(
        const std::vector<ChunkRef>& candidates) const {
    std::vector<ChunkRef> covered;

    std::vector<ChunkRef> treeCoverage;
    m_csg.tree().collectCoveredChunks(m_svo->getWorldConfig(), treeCoverage);

    for (const ChunkRef& chunk : candidates) {
        if (m_compositor && m_compositor->anyLayerCovers(chunk.cx, chunk.cy, chunk.cz)) {
            covered.push_back(chunk);
            continue;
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

    const bool treeOwnsTerrain = m_csg.tree().hasCanvasLayer();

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
            config.getVoxelSizeX(),
            config.gridX, config.gridZ
        );
        return true;
    }

    if (!treeOwnsTerrain && m_voxelizer->getTerrainSource().valid) {
        return m_voxelizer->rebuildChunksFromHeightmap(m_dChunkList, chunkCount, stream);
    }

    for (const RockChunkParams& chunk : m_chunkParams) {
        m_svo->clearPage(chunk.pageIndex, 0, stream);
    }
    return true;
}

bool RockModifierSystem::applyEditBatch(const std::vector<ChunkRef>& affected, size_t first,
                                        size_t& outConsumed, CUstream stream) {
    outConsumed = 0;

    struct PinScope {
        RockModifierSystem* self;
        ~PinScope() { self->releasePins(); }
    } pinScope{ this };

    bool allocatedPages = false;
    outConsumed = materialise(affected, first, m_chunkParams, m_chunkRefs, allocatedPages, stream);
    const uint32_t chunkCount = static_cast<uint32_t>(m_chunkParams.size());

    if (chunkCount == 0) return true;

    if (!ensureCapacity(chunkCount)) return false;

    fenceAgainstPageClears(allocatedPages);

    m_svo->flushTableToGPU(stream);

    CUDA_CHECK(cuMemcpyHtoDAsync(m_dChunkList, m_chunkParams.data(),
                                 (size_t)chunkCount * sizeof(RockChunkParams), stream));

    if (!restoreBaseField(chunkCount, stream)) {
        LOG_ERROR("[RockModifier] base-field restore failed; aborting to avoid a half-applied edit");
        return false;
    }

    const bool composites = m_compositor != nullptr;

    stampPlacementsInto(m_dChunkList, m_chunkParams, m_chunkRefs, stream,
                         !composites);

    if (composites) {
        m_compositor->compositeLayers(m_chunkRefs, m_chunkParams, stream);
        regenerateMips(m_dChunkList, chunkCount, stream);
    }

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

    size_t first = 0;

    while (first < affected.size()) {
        size_t consumed = 0;

        if (!applyEditBatch(affected, first, consumed, stream)) {
            LOG_ERROR("[RockModifier] aborting the edit after {} of {} chunks; see the failure "
                      "above. The remainder is deliberately not applied.",
                      static_cast<uint32_t>(first), static_cast<uint32_t>(affected.size()));
            break;
        }

        if (consumed == 0) {
            LOG_ERROR("[RockModifier] the edit stalled with {} of {} chunks unwritten: every "
                      "arena slot is pinned by something outside this edit. Raise the arena's "
                      "slotCount above the bake's residency set.",
                      static_cast<uint32_t>(affected.size() - first),
                      static_cast<uint32_t>(affected.size()));
            break;
        }

        first += consumed;
    }

    if (m_lastChunkCount == 0) return false;

    releaseEmptiedChunks(affected, stream);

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
    if (m_voxelizer->getTerrainSource().valid) return;

    if (m_pager) return;

    m_treeCoverage.clear();
    m_csg.tree().collectCoveredChunks(m_svo->getWorldConfig(), m_treeCoverage);

    CUDA_CHECK(cuStreamSynchronize(stream));

    uint32_t released = 0;

    for (const ChunkRef& chunk : affected) {
        const auto covered = std::lower_bound(
            m_treeCoverage.begin(), m_treeCoverage.end(), chunk.macroIdx,
            [](const ChunkRef& a, uint32_t idx) { return a.macroIdx < idx; });

        if (covered != m_treeCoverage.end() && covered->macroIdx == chunk.macroIdx) continue;

        bool occupied = false;
        for (const Placement& placement : m_placements) {
            for (const ChunkRef& owned : placement.chunks) {
                if (owned.macroIdx == chunk.macroIdx) { occupied = true; break; }
            }
            if (occupied) break;
        }
        if (occupied) continue;

        if (m_svo->freePage(chunk.cx, chunk.cy, chunk.cz)) ++released;
    }

    if (released > 0) {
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

    bool singular = false;
    makeRockGpuParams(rock, xf, config.getVoxelSizeX(), &singular);
    if (singular) {
        return remove(key, stream);
    }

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

    bool singular = false;
    makeCaveGpuParams(cave, xf, config.getVoxelSizeX(), &singular);
    if (singular) {
        return remove(key, stream);
    }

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

    incoming.promotion = cavePromotionBounds(config, cave, xf);

    return applyResolved(key, std::move(incoming), stream);
}

bool RockModifierSystem::applyResolved(RockKey key, Placement&& incoming, CUstream stream) {
    Placement* existing = findPlacement(key);

    auto contribute = [this](const Placement& placement) {
        m_affected.insert(m_affected.end(), placement.chunks.begin(), placement.chunks.end());
    };

    m_affected.clear();
    contribute(incoming);
    if (existing) contribute(*existing);
    sortUnique(m_affected);

    const bool leavesWorld = incoming.chunks.empty();

    if (m_affected.empty() && leavesWorld) {
        erasePlacement(key);
        return false;
    }
    if (leavesWorld) {
        erasePlacement(key);
    } else if (existing) {
        *existing = std::move(incoming);
    } else {
        m_placements.push_back(std::move(incoming));
    }

    if (!m_affected.empty() && !rebuildAndRestamp(m_affected, stream)) return false;

    return !leavesWorld;
}

bool RockModifierSystem::remove(RockKey key, CUstream stream) {
    if (!m_cuda || !m_svo || !m_voxelizer) return false;

    const Placement* placement = findPlacement(key);
    if (!placement) return false;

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

    return rebuildAndRestamp(m_affected, stream);
}

void RockModifierSystem::forgetPlacements() {
    m_placements.clear();
    m_affected.clear();
    m_current.clear();
    m_chunkParams.clear();
    m_lastChunkCount = 0;
}

}
