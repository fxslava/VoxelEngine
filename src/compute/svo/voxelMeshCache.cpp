#include "compute/svo/voxelMeshCache.h"

#include "core/logger.h"

#include <algorithm>
#include <cmath>

namespace compute::render {

    bool VoxelMeshCache::initialize(CudaManager* cuda, renderer::renderTargetManager* rtManager, uint32_t poolVertices) {
        if (!cuda || !rtManager || poolVertices == 0) return false;

        m_cuda = cuda;
        m_poolVertices = poolVertices;

        renderer::bufferDesc desc = renderer::bufferDesc::structured(poolVertices, kVertexStride, true, true);
        m_dxPool = rtManager->getPersistentBuffer(desc, "VoxelMeshCachePool");
        if (!m_dxPool) {
            LOG_ERROR("[VoxelMeshCache] Could not create the {} MiB vertex pool",
                      (static_cast<size_t>(poolVertices) * kVertexStride) / (1024 * 1024));
            return false;
        }

        m_dPool = m_cuda->importDx12Buffer(m_dxPool->getSharedHandle(),
                                           static_cast<size_t>(poolVertices) * kVertexStride, &m_extMem);
        if (!m_dPool) {
            LOG_ERROR("[VoxelMeshCache] CUDA could not import the vertex pool");
            return false;
        }

        m_allocator.initialize(poolVertices);

        LOG_INFO("[VoxelMeshCache] {} vertices ({:.1f} MiB), {} size classes, no index buffer",
                 poolVertices,
                 (static_cast<double>(poolVertices) * kVertexStride) / (1024.0 * 1024.0),
                 memory::MeshBlockAllocator::kClassCount);
        return true;
    }

    void VoxelMeshCache::destroy() {
        m_records.clear();
        m_deferred.clear();
        for (auto& list : m_drawLists) list.clear();

        if (m_extMem) { cuDestroyExternalMemory(m_extMem); m_extMem = nullptr; }
        m_dPool = 0;
        m_dxPool = nullptr; // owned by renderTargetManager
        m_poolVertices = 0;
        m_allocator.initialize(0);
    }

    memory::MeshBlockAlloc VoxelMeshCache::acquire(uint32_t vertexCount) {
        if (vertexCount == 0) return {};
        return m_allocator.allocate(vertexCount);
    }

    void VoxelMeshCache::discard(const memory::MeshBlockAlloc& block) {
        // Straight back to the allocator, NOT to the deferred queue: a block that
        // was never published was never in a record, so no command list can name
        // it and there is nothing to wait for.
        m_allocator.free(block);
    }

    void VoxelMeshCache::publish(const PendingChunkMesh& pending, uint64_t frameFenceValue) {
        ChunkMeshRecord& record = m_records[pending.macroIdx];

        // Whatever was there is now the OLD geometry. It may still be referenced
        // by command lists already submitted, so it goes to the queue rather than
        // to the allocator.
        for (auto& block : record.lod) {
            if (block.valid()) m_deferred.push_back({ block, frameFenceValue });
            block = {};
        }

        record.macroIdx   = pending.macroIdx;
        record.cx         = pending.cx;
        record.cy         = pending.cy;
        record.cz         = pending.cz;
        record.generation = pending.generation;
        record.state      = ChunkMeshState::Resident;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) record.lod[lod] = pending.lod[lod];

        // A chunk that baked to nothing at every LOD holds no blocks and no
        // interest. Keeping an empty record would grow the table by every chunk a
        // modifier has ever been dragged through -- the same leak
        // releaseEmptiedChunks() exists to prevent on the density side.
        if (!record.hasGeometry()) m_records.erase(pending.macroIdx);
    }

    void VoxelMeshCache::markStale(uint32_t macroIdx) {
        const auto it = m_records.find(macroIdx);
        if (it == m_records.end()) return;
        it->second.state = ChunkMeshState::Stale;
    }

    void VoxelMeshCache::evict(uint32_t macroIdx, uint64_t frameFenceValue) {
        const auto it = m_records.find(macroIdx);
        if (it == m_records.end()) return;

        for (auto& block : it->second.lod) {
            if (block.valid()) m_deferred.push_back({ block, frameFenceValue });
        }
        m_records.erase(it);
    }

    void VoxelMeshCache::clear() {
        m_records.clear();
        m_deferred.clear();
        for (auto& list : m_drawLists) list.clear();
        for (auto& v : m_drawnVertices) v = 0;
        m_allocator.reset();
    }

    void VoxelMeshCache::retire(uint64_t completedFenceValue) {
        if (m_deferred.empty()) return;

        // Stable partition rather than erase-in-place: the queue is small (one
        // entry per LOD per edited chunk, drained within a frame or two) and the
        // order is chronological, so the survivors are always a suffix.
        size_t write = 0;
        for (size_t read = 0; read < m_deferred.size(); ++read) {
            if (m_deferred[read].fenceValue <= completedFenceValue) {
                m_allocator.free(m_deferred[read].block);
            } else {
                m_deferred[write++] = m_deferred[read];
            }
        }
        m_deferred.resize(write);
    }

    // ==========================================================================
    // THE VRAM GOVERNOR
    //
    // Two responsibilities, and this function has exactly one of them: carrying
    // out a plan. Which blocks to drop is planMeshBudget()'s decision, in
    // compute/memory/meshBudget.cpp, where it can be exercised without a device.
    //
    // Everything below the plan is mechanical, with one rule that is not:
    // released blocks go to the DEFERRED queue, never straight to the allocator.
    // A block the governor frees this frame may still be named by a command list
    // that has been submitted and not yet retired, and handing it back would let
    // the next acquire() write geometry into memory the GPU is mid-draw from.
    // That is the file's one safety rule, and the governor is the newest way to
    // break it.
    // ==========================================================================
    memory::MeshBudgetPlan VoxelMeshCache::enforceBudget(float camVoxX, float camVoxY, float camVoxZ,
                                                         const memory::MeshBudgetRings& rings,
                                                         uint64_t frameFenceValue) {
        std::vector<memory::MeshBudgetCandidate> candidates;
        candidates.reserve(m_records.size());

        for (const auto& [macroIdx, record] : m_records) {
            // A chunk with a bake in flight is not a candidate. Its blocks are
            // not published yet, so there is nothing here to free -- and its
            // record would otherwise be evicted out from under the job that is
            // about to publish into it.
            if (record.state == ChunkMeshState::Baking) continue;

            memory::MeshBudgetCandidate candidate;
            candidate.macroIdx = macroIdx;

            // Chunk centre, in LOD0 voxels. The same expression buildDrawLists()
            // uses, deliberately: the governor and the draw path must agree on
            // which ring a chunk is in, or a chunk is demoted by one and then
            // asked to draw at the LOD the other wanted.
            const float dx = record.cx * 32.0f + 16.0f - camVoxX;
            const float dy = record.cy * 32.0f + 16.0f - camVoxY;
            const float dz = record.cz * 32.0f + 16.0f - camVoxZ;
            candidate.distance = std::sqrt(dx * dx + dy * dy + dz * dz);

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                candidate.lodVertices[lod] = record.lod[lod].valid()
                                           ? record.lod[lod].vertexCount : 0u;
            }

            candidates.push_back(candidate);
        }

        const memory::MeshBudgetPlan plan = memory::planMeshBudget(candidates, rings);

        for (const memory::MeshBudgetDrop& drop : plan.drops) {
            const auto it = m_records.find(drop.macroIdx);
            if (it == m_records.end()) continue;

            memory::MeshBlockAlloc& block = it->second.lod[drop.lod];
            if (block.valid()) {
                m_deferred.push_back({ block, frameFenceValue });
                block = memory::MeshBlockAlloc{};
            }

            // The planner has already worked out which drop was the last one for
            // this chunk. Testing hasGeometry() here instead would be the same
            // answer by luck rather than by construction -- and wrong the moment
            // a future stage drops two blocks of one chunk out of order.
            if (drop.evictsChunk) m_records.erase(it);
        }

        return plan;
    }

    uint64_t VoxelMeshCache::residentVertices() const {
        uint64_t total = 0;
        for (const auto& [macroIdx, record] : m_records) {
            for (const auto& block : record.lod) {
                if (block.valid()) total += block.vertexCount;
            }
        }
        return total;
    }

    const ChunkMeshRecord* VoxelMeshCache::find(uint32_t macroIdx) const {
        const auto it = m_records.find(macroIdx);
        return (it == m_records.end()) ? nullptr : &it->second;
    }

    ChunkMeshState VoxelMeshCache::stateOf(uint32_t macroIdx) const {
        const ChunkMeshRecord* record = find(macroIdx);
        return record ? record->state : ChunkMeshState::Empty;
    }

    void VoxelMeshCache::buildDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                                        const float* lodMinDist, const float* lodMaxDist) {
        for (auto& list : m_drawLists) list.clear();
        for (auto& v : m_drawnVertices) v = 0;

        for (const auto& [macroIdx, record] : m_records) {
            const float dx = record.cx * 32.0f + 16.0f - camVoxX;
            const float dy = record.cy * 32.0f + 16.0f - camVoxY;
            const float dz = record.cz * 32.0f + 16.0f - camVoxZ;
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);

            // Which band the chunk falls in. Same first-band-wins rule the
            // per-frame path used, so a chunk on a band seam is drawn once.
            uint32_t desired = svo::SVO_MAX_LODS;
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (dist >= lodMinDist[lod] && dist <= lodMaxDist[lod]) { desired = lod; break; }
            }
            if (desired >= svo::SVO_MAX_LODS) continue; // beyond the far plane of the coarsest band

            // Coarsen until something is actually cached. A chunk whose fine
            // block was evicted degrades instead of disappearing.
            uint32_t chosen = svo::SVO_MAX_LODS;
            for (uint32_t lod = desired; lod < svo::SVO_MAX_LODS; ++lod) {
                if (record.lod[lod].valid()) { chosen = lod; break; }
            }
            // ...and if nothing coarser exists either, take anything finer that
            // does. Drawing a near-field chunk at LOD0 when the bands wanted LOD1
            // costs bandwidth; drawing nothing costs a hole in the world.
            if (chosen == svo::SVO_MAX_LODS) {
                for (uint32_t lod = 0; lod < desired; ++lod) {
                    if (record.lod[lod].valid()) { chosen = lod; break; }
                }
            }
            if (chosen == svo::SVO_MAX_LODS) continue;

            const memory::MeshBlockAlloc& block = record.lod[chosen];
            m_drawLists[chosen].push_back({ block.vertexCount, block.firstVertex });
            m_drawnVertices[chosen] += block.vertexCount;
        }
    }

} // namespace compute::render
