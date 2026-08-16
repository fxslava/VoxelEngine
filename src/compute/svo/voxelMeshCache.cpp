#include "compute/svo/voxelMeshCache.h"

#include "core/logger.h"

#include <algorithm>
#include <cmath>

namespace compute::render {

    bool VoxelMeshCache::initialize(CudaManager* cuda, renderer::renderTargetManager* rtManager, uint32_t poolVertices,
                                    uint32_t poolShellInstances) {
        // EITHER pool may be zero, but not both -- a cache with no memory at all
        // is a caller mistake rather than a configuration. Which one is zero is
        // how the render mode is expressed here: see the header's XOR note.
        if (!cuda || !rtManager || (poolVertices == 0 && poolShellInstances == 0)) return false;

        m_cuda      = cuda;
        m_rtManager = rtManager;   // held so destroy() can hand the pools back

        if (poolVertices > 0) {
            m_poolVertices = poolVertices;

            renderer::bufferDesc desc = renderer::bufferDesc::structured(poolVertices, kVertexStride, true, true);
            m_dxPool = rtManager->getPersistentBuffer(desc, kPoolName);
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
        }

        // The Cubes pool is separate. Separate because the allocator's unit is
        // an ELEMENT, and one allocator cannot serve two element sizes -- its
        // offsets would mean vertices to one caller and instances to the other.
        if (poolShellInstances > 0) {
            renderer::bufferDesc shellDesc = renderer::bufferDesc::structured(poolShellInstances, kShellStride, true, true);
            m_dxShellPool = rtManager->getPersistentBuffer(shellDesc, kShellPoolName);
            if (!m_dxShellPool) {
                LOG_ERROR("[VoxelMeshCache] Could not create the {} MiB Cubes pool",
                          (static_cast<size_t>(poolShellInstances) * kShellStride) / (1024 * 1024));
                return false;
            }

            m_dShellPool = m_cuda->importDx12Buffer(m_dxShellPool->getSharedHandle(),
                                                    static_cast<size_t>(poolShellInstances) * kShellStride,
                                                    &m_shellExtMem);
            if (!m_dShellPool) {
                LOG_ERROR("[VoxelMeshCache] CUDA could not import the Cubes pool");
                return false;
            }

            m_shellAllocator.initialize(poolShellInstances);
            m_shellPoolInstances = poolShellInstances;

            LOG_INFO("[VoxelMeshCache] + {} shell instances ({:.1f} MiB) for the Cubes representation",
                     poolShellInstances,
                     (static_cast<double>(poolShellInstances) * kShellStride) / (1024.0 * 1024.0));
        }

        return true;
    }

    void VoxelMeshCache::destroy() {
        m_records.clear();
        m_deferred.clear();
        for (auto& list : m_drawLists) list.clear();
        for (auto& list : m_shellDrawLists) list.clear();

        // THE CUDA IMPORT FIRST, THEN THE BUFFER. The reverse order hands the
        // resource back to a pool that may destroy it while a CUexternalMemory
        // still maps it.
        //
        // And the buffer really is handed back, rather than merely forgotten.
        // This class is destroyed and re-created whenever the render mode or the
        // pool budget changes, and the pool it is NOT re-creating would
        // otherwise stay allocated under its name for the life of the process --
        // which is precisely the VRAM this whole exclusivity change exists to
        // reclaim.
        if (m_extMem) { cuDestroyExternalMemory(m_extMem); m_extMem = nullptr; }
        if (m_dxPool && m_rtManager) m_rtManager->releasePersistentBuffer(kPoolName);
        m_dPool = 0;
        m_dxPool = nullptr;
        m_poolVertices = 0;
        m_allocator.initialize(0);

        if (m_shellExtMem) { cuDestroyExternalMemory(m_shellExtMem); m_shellExtMem = nullptr; }
        if (m_dxShellPool && m_rtManager) m_rtManager->releasePersistentBuffer(kShellPoolName);
        m_dShellPool = 0;
        m_dxShellPool = nullptr;
        m_shellPoolInstances = 0;
        m_shellAllocator.initialize(0);

        m_rtManager = nullptr;
    }

    memory::MeshBlockAlloc VoxelMeshCache::acquire(uint32_t vertexCount) {
        if (vertexCount == 0 || m_poolVertices == 0) return {};
        return m_allocator.allocate(vertexCount);
    }

    memory::MeshBlockAlloc VoxelMeshCache::acquireShell(uint32_t instanceCount) {
        if (instanceCount == 0 || m_shellPoolInstances == 0) return {};
        return m_shellAllocator.allocate(instanceCount);
    }

    void VoxelMeshCache::discard(const memory::MeshBlockAlloc& block) {
        // Straight back to the allocator, NOT to the deferred queue: a block that
        // was never published was never in a record, so no command list can name
        // it and there is nothing to wait for.
        m_allocator.free(block);
    }

    void VoxelMeshCache::discardShell(const memory::MeshBlockAlloc& block) {
        m_shellAllocator.free(block);
    }

    void VoxelMeshCache::publish(const PendingChunkMesh& pending, uint64_t frameFenceValue) {
        ChunkMeshRecord& record = m_records[pending.macroIdx];

        // ONE LOD AT A TIME, OR ALL OF THEM -- see PendingChunkMesh::lodMask.
        // A LOD outside the mask is not part of this publication and its blocks
        // are left untouched: they hold geometry a previous, coarser pass
        // published and that nothing has invalidated.
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            if ((pending.lodMask & (1u << lod)) == 0) continue;

            // Whatever was there is now the OLD geometry. It may still be
            // referenced by command lists already submitted, so it goes to the
            // queue rather than to the allocator.
            if (record.lod[lod].valid()) {
                m_deferred.push_back({ record.lod[lod], frameFenceValue, false });
            }
            if (record.shell[lod].valid()) {
                m_deferred.push_back({ record.shell[lod], frameFenceValue, true });
            }

            record.lod[lod]   = pending.lod[lod];
            record.shell[lod] = pending.shell[lod];
        }

        record.macroIdx   = pending.macroIdx;
        record.cx         = pending.cx;
        record.cy         = pending.cy;
        record.cz         = pending.cz;
        record.generation = pending.generation;
        record.state      = ChunkMeshState::Resident;

        // A chunk that baked to nothing at every LOD holds no blocks and no
        // interest. Keeping an empty record would grow the table by every chunk a
        // modifier has ever been dragged through -- the same leak
        // releaseEmptiedChunks() exists to prevent on the density side.
        //
        // ⚠️ BUT THE FACT THAT IT BAKED TO NOTHING IS REMEMBERED, at this
        // generation. Erasing the record without recording that turns every air
        // and every solid chunk into one the cache can never claim to hold, and
        // under the pager the priming pass then re-queues each of them every
        // time the arena faults it back in. See isKnownEmptyAt() for the
        // measurement.
        if (!record.hasGeometry()) {
            m_records.erase(pending.macroIdx);
            m_emptyChunks[pending.macroIdx] = pending.generation;
        } else {
            // It has geometry now, so any previous "this is empty" answer is
            // wrong and must not outlive the bake that disproved it.
            m_emptyChunks.erase(pending.macroIdx);
        }
    }

    void VoxelMeshCache::markStale(uint32_t macroIdx) {
        const auto it = m_records.find(macroIdx);
        if (it == m_records.end()) return;
        it->second.state = ChunkMeshState::Stale;
    }

    void VoxelMeshCache::evict(uint32_t macroIdx, uint64_t frameFenceValue) {
        // Whatever the cache thought it knew about this chunk, it is dropping
        // it. An "empty" answer left behind would outlive the eviction and stop
        // the chunk ever being primed again -- and eviction is precisely the
        // path that exists so a chunk CAN come back.
        m_emptyChunks.erase(macroIdx);

        const auto it = m_records.find(macroIdx);
        if (it == m_records.end()) return;

        for (auto& block : it->second.lod) {
            if (block.valid()) m_deferred.push_back({ block, frameFenceValue, false });
        }
        for (auto& block : it->second.shell) {
            if (block.valid()) m_deferred.push_back({ block, frameFenceValue, true });
        }
        m_records.erase(it);
    }

    void VoxelMeshCache::clear() {
        m_records.clear();
        // A wipe means the density is gone, so "this chunk bakes to nothing" is
        // no longer a claim about anything. Kept across a wipe it would suppress
        // the priming of a world loaded afterwards into the same grid.
        m_emptyChunks.clear();
        m_deferred.clear();
        for (auto& list : m_drawLists) list.clear();
        for (auto& v : m_drawnVertices) v = 0;
        for (auto& list : m_shellDrawLists) list.clear();
        for (auto& v : m_drawnInstances) v = 0;
        m_allocator.reset();
        m_shellAllocator.reset();
    }

    void VoxelMeshCache::retire(uint64_t completedFenceValue) {
        if (m_deferred.empty()) return;

        // Stable partition rather than erase-in-place: the queue is small (one
        // entry per LOD per edited chunk, drained within a frame or two) and the
        // order is chronological, so the survivors are always a suffix.
        size_t write = 0;
        for (size_t read = 0; read < m_deferred.size(); ++read) {
            if (m_deferred[read].fenceValue <= completedFenceValue) {
                if (m_deferred[read].shell) m_shellAllocator.free(m_deferred[read].block);
                else                        m_allocator.free(m_deferred[read].block);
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
                m_deferred.push_back({ block, frameFenceValue, false });
                block = memory::MeshBlockAlloc{};
            }

            // The shell block for the same LOD goes with it. The planner budgets
            // in VERTICES and does not see shell instances at all -- at 8 bytes
            // against 60 they are ~2% of a chunk's cached bytes, so leaving them
            // out of the plan costs little. Leaving them in the POOL, though,
            // would strand a Cubes block for a LOD nothing can draw any more,
            // and the shell allocator would fill with geometry no record wants.
            memory::MeshBlockAlloc& shellBlock = it->second.shell[drop.lod];
            if (shellBlock.valid()) {
                m_deferred.push_back({ shellBlock, frameFenceValue, true });
                shellBlock = memory::MeshBlockAlloc{};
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
                                        const float* lodMinDist, const float* lodMaxDist,
                                        float blendVoxels) {
        for (auto& list : m_drawLists) list.clear();
        for (auto& v : m_drawnVertices) v = 0;
        for (auto& list : m_shellDrawLists) list.clear();
        for (auto& v : m_drawnInstances) v = 0;
        for (auto& list : m_fadeOut) list.clear();
        for (auto& list : m_fadeIn)  list.clear();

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
            //
            // ...and if nothing coarser exists either, take anything finer that
            // does. Drawing a near-field chunk at LOD0 when the bands wanted LOD1
            // costs bandwidth; drawing nothing costs a hole in the world.
            //
            // Run once per representation, over that representation's own
            // blocks: the mesh and the shell are allocated independently and
            // either can be missing a LOD the other has.
            const auto select = [desired](const memory::MeshBlockAlloc* blocks) -> uint32_t {
                for (uint32_t lod = desired; lod < svo::SVO_MAX_LODS; ++lod) {
                    if (blocks[lod].valid()) return lod;
                }
                for (uint32_t lod = 0; lod < desired; ++lod) {
                    if (blocks[lod].valid()) return lod;
                }
                return svo::SVO_MAX_LODS;
            };

            const uint32_t chosen = select(record.lod);
            if (chosen < svo::SVO_MAX_LODS) {
                const memory::MeshBlockAlloc& block = record.lod[chosen];

                // ── THE CROSS-FADE PARTNER ────────────────────────────────────
                //
                // Within blendVoxels of the OUTER edge of the band the chunk was
                // ACTUALLY PLACED IN, it is listed one cascade coarser as well.
                // Both draws survive because the shader clips them on
                // complementary halves of the same Bayer threshold.
                //
                // `chosen`, not `desired`: a chunk the fallback moved to a
                // different cascade is faded against the band it is being drawn
                // in or not at all. Pairing it against the band its distance
                // implies would clip a draw whose partner does not exist.
                //
                // The outer edge only. The inner edge of band L is the outer
                // edge of band L-1, and the chunks on the other side of that
                // boundary already emit their own partners across it; handling
                // both edges would list some chunks three times.
                const uint32_t partner = chosen + 1;
                const bool fading = blendVoxels > 0.0f
                                 && partner < svo::SVO_MAX_LODS
                                 && record.lod[partner].valid()
                                 && dist > lodMaxDist[chosen] - blendVoxels;

                if (fading) {
                    const memory::MeshBlockAlloc& coarse = record.lod[partner];
                    m_fadeOut[chosen].push_back({ block.vertexCount, block.firstVertex });
                    m_fadeIn[partner].push_back({ coarse.vertexCount, coarse.firstVertex });
                    m_drawnVertices[chosen]  += block.vertexCount;
                    m_drawnVertices[partner] += coarse.vertexCount;
                } else {
                    m_drawLists[chosen].push_back({ block.vertexCount, block.firstVertex });
                    m_drawnVertices[chosen] += block.vertexCount;
                }
            }

            const uint32_t chosenShell = select(record.shell);
            if (chosenShell < svo::SVO_MAX_LODS) {
                const memory::MeshBlockAlloc& block = record.shell[chosenShell];
                m_shellDrawLists[chosenShell].push_back({ block.vertexCount, block.firstVertex });
                m_drawnInstances[chosenShell] += block.vertexCount;
            }

            // ⚠️ NO PARTNER FOR THE CUBES. The dither lives in PSMainMesh, which
            // the shell PSO does not use, so a second shell draw would simply be
            // the same chunk rendered twice at two scales -- z-fighting across
            // every face of it. Cubes are the diagnostic view and pop.
        }

        // Concatenate into [SOLID | FADING OUT | FADING IN] and record the two
        // seams. One contiguous buffer per LOD is what lets the pass reach each
        // group with an offset into the command buffer it already builds,
        // instead of three buffers or a per-chunk root constant.
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            m_drawSolid[lod]   = static_cast<uint32_t>(m_drawLists[lod].size());
            m_drawFadeOut[lod] = static_cast<uint32_t>(m_fadeOut[lod].size());

            m_drawLists[lod].insert(m_drawLists[lod].end(), m_fadeOut[lod].begin(), m_fadeOut[lod].end());
            m_drawLists[lod].insert(m_drawLists[lod].end(), m_fadeIn[lod].begin(),  m_fadeIn[lod].end());
        }
    }

} // namespace compute::render
