#include "compute/svo/voxelMeshCache.h"

#include "compute/svo/voxelLayer.h"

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

            // ⚠️ PER CASCADE, AND ONLY FOR THE ONES THIS PUBLICATION SPEAKS FOR.
            // A job is one chunk at ONE cascade since the coarse-first
            // scheduler, so assigning the whole mask would clear the record of
            // what the OTHER cascades were meshed from -- and a plug that stops
            // reporting itself as one is a debug view that quietly lies.
            const uint16_t bit = static_cast<uint16_t>(1u << lod);
            if (pending.fallbackMask & bit) record.fallbackMask |= bit;
            else                            record.fallbackMask &= static_cast<uint16_t>(~bit);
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
        m_visibleChunks.clear();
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

    void VoxelMeshCache::setVisibleChunks(const uint32_t* macroIds, uint32_t count) {
        m_visibleChunks.clear();
        if (!macroIds) return;

        m_visibleChunks.reserve(count);
        for (uint32_t i = 0; i < count; ++i) m_visibleChunks.insert(macroIds[i]);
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
            candidate.visible  = m_visibleChunks.count(macroIdx) != 0;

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

    // ══════════════════ THE LABEL RUNS ══════════════════
    //
    // A cascade's list is [SOLID | FADING OUT | FADING IN], and the solid group
    // is itself [PROCEDURAL | LAYER | FALLBACK]. The draw pass reaches each run
    // by a byte offset into the command buffer it already builds.
    //
    // ⚠️ THIS IS A REORDERING AND NOTHING MORE. Every caller below has already
    // chosen which block covers which volume, by exactly the rules that were in
    // place before this shift. Nothing here may change that choice -- the
    // design that let the draw side react to a missing block by substituting
    // its coarse parent draws one parent mesh over eight children's volume and
    // z-fights with every child that IS resident. The substitution belongs in
    // the mesher, confined to the missing child's own cells (mc.cu).
    void VoxelMeshCache::pushLabelled(uint32_t lod, const memory::MeshBlockAlloc& block,
                                      DrawLabel label) {
        if (lod >= svo::SVO_MAX_LODS || !block.valid()) return;

        switch (label) {
            case DrawLabel::Fallback: m_fallbackRun[lod].push_back({ block.vertexCount, block.firstVertex }); break;
            case DrawLabel::Layer:    m_layerRun[lod].push_back({ block.vertexCount, block.firstVertex });    break;
            case DrawLabel::Procedural:
            default:                  m_drawLists[lod].push_back({ block.vertexCount, block.firstVertex });   break;
        }

        m_drawnVertices[lod] += block.vertexCount;
    }

    // ⚠️ COUNTED AND NOT ACTED ON, WHICH WAS MEASURED RATHER THAN ASSUMED.
    // Turning each hole into a bake request was built and reverted: the holes on
    // `Big_Vox.scene` are the MESH POOL refusing blocks, not density missing, so
    // every request came back with nothing allocated and the same chunk was
    // asked for again the next frame. Measured: 80,555 LOD0 bakes and climbing,
    // `allocFail` 10,213 and climbing, and the same 52 holes -- work
    // proportional to the failure rather than to the world. The counter is the
    // half that was worth keeping.
    void VoxelMeshCache::noteHole(uint32_t macroIdx) {
        (void)macroIdx;
        ++m_drawResolution.holeUnits;
    }

    void VoxelMeshCache::noteResolution(const ChunkMeshRecord& record, uint32_t chosen,
                                        uint32_t desired) {
        if (chosen >= svo::SVO_MAX_LODS) { noteHole(record.macroIdx); return; }

        if (chosen > desired) ++m_drawResolution.coarserUnits;
        else                  ++m_drawResolution.exactUnits;

        if (record.fallbackMask & (1u << chosen)) ++m_drawResolution.plugUnits;
    }

    void VoxelMeshCache::sealSolidRuns() {
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            m_drawProcedural[lod] = static_cast<uint32_t>(m_drawLists[lod].size());
            m_drawLayer[lod]      = static_cast<uint32_t>(m_layerRun[lod].size());
            m_drawFallback[lod]   = static_cast<uint32_t>(m_fallbackRun[lod].size());

            m_drawLists[lod].insert(m_drawLists[lod].end(),
                                    m_layerRun[lod].begin(), m_layerRun[lod].end());
            m_drawLists[lod].insert(m_drawLists[lod].end(),
                                    m_fallbackRun[lod].begin(), m_fallbackRun[lod].end());
        }
    }

    VoxelMeshCache::DrawLabel VoxelMeshCache::labelFor(const ChunkMeshRecord& record, uint32_t lod,
                                                       const CoarseDrawGrid& grid) const {
        // ⚠️ THE PLUG OUTRANKS EVERYTHING. "This surface is coarser than it
        // looks" is a more urgent fact about a draw than what produced the
        // density, and a view that painted a plug blue because it happened to be
        // layer-backed would hide the one thing it exists to show.
        if (lod < svo::SVO_MAX_LODS && (record.fallbackMask & (1u << lod))) return DrawLabel::Fallback;

        if (!grid.layers) return DrawLabel::Procedural;
        return grid.layers->anyCovers((int32_t)record.cx, (int32_t)record.cy, (int32_t)record.cz)
             ? DrawLabel::Layer : DrawLabel::Procedural;
    }

    void VoxelMeshCache::buildDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                                        const float* lodMinDist, const float* lodMaxDist,
                                        float blendVoxels,
                                        const CoarseDrawGrid& coarseGrid) {
        for (auto& list : m_drawLists) list.clear();
        for (auto& v : m_drawnVertices) v = 0;
        for (auto& list : m_shellDrawLists) list.clear();
        for (auto& v : m_drawnInstances) v = 0;
        for (auto& list : m_fadeOut) list.clear();
        for (auto& list : m_fadeIn)  list.clear();
        for (auto& list : m_layerRun)    list.clear();
        for (auto& list : m_fallbackRun) list.clear();
        for (auto& n : m_drawProcedural) n = 0;
        for (auto& n : m_drawLayer)      n = 0;
        for (auto& n : m_drawFallback)   n = 0;
        m_drawResolution = DrawResolution{};

        if (coarseGrid.any()) {
            buildCoarseDrawLists(camVoxX, camVoxY, camVoxZ, lodMinDist, lodMaxDist, coarseGrid);

            sealSolidRuns();
            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                m_drawSolid[lod]   = static_cast<uint32_t>(m_drawLists[lod].size());
                m_drawFadeOut[lod] = 0;
            }
            return;
        }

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
                    pushLabelled(chosen, block, labelFor(record, chosen, coarseGrid));
                }

                noteResolution(record, chosen, desired);
            } else {
                noteHole(record.macroIdx);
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
        sealSolidRuns();

        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            m_drawSolid[lod]   = static_cast<uint32_t>(m_drawLists[lod].size());
            m_drawFadeOut[lod] = static_cast<uint32_t>(m_fadeOut[lod].size());

            m_drawLists[lod].insert(m_drawLists[lod].end(), m_fadeOut[lod].begin(), m_fadeOut[lod].end());
            m_drawLists[lod].insert(m_drawLists[lod].end(), m_fadeIn[lod].begin(),  m_fadeIn[lod].end());
        }
    }

    // =========================================================================
    // THE COARSE DESCENT
    //
    // See CoarseDrawGrid for what goes wrong without it. Three passes, all
    // O(cached records):
    //
    //   1. resolve each record's band and its finest available mesh block, and
    //      the group it belongs to at each coarse cascade;
    //   2. aggregate, per group, whether ANYTHING inside it both wants and can
    //      be drawn finer than that group's cascade;
    //   3. walk the records once more, descending coarsest-first, and emit each
    //      covering block exactly once.
    //
    // ⚠️ THE CROSS-FADE IS OFF UNDER THIS PATH AND IS NOT MERELY UNIMPLEMENTED.
    // The dither pairs two draws of ONE VOLUME on complementary halves of a
    // Bayer threshold. A chunk's coarse partner is now its GROUP's block, which
    // covers up to 64 chunks -- so fading one chunk against it would issue the
    // group's whole geometry once per fading member, and the members that are
    // not fading would be overdrawn by the coarse half rather than paired with
    // it. Making it work needs the coarse draw clipped to the fine chunk's
    // volume, which nothing in the shader can express today. A hard LOD switch
    // pops; a wrong fade is z-fighting or a hole, and those are worse.
    // =========================================================================
    void VoxelMeshCache::buildCoarseDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                                              const float* lodMinDist, const float* lodMaxDist,
                                              const CoarseDrawGrid& grid) {
        m_drawEntries.clear();
        m_drawEntries.reserve(m_records.size());
        for (auto& map : m_groupNeedsFiner) map.clear();
        for (auto& map : m_groupEmitted)    map.clear();

        // ── PASS 1: resolve each record ─────────────────────────────────────
        for (const auto& [macroIdx, record] : m_records) {
            DrawEntry entry;
            entry.macroIdx = macroIdx;
            entry.record   = &record;

            const float dx = record.cx * 32.0f + 16.0f - camVoxX;
            const float dy = record.cy * 32.0f + 16.0f - camVoxY;
            const float dz = record.cz * 32.0f + 16.0f - camVoxZ;
            entry.dist = std::sqrt(dx * dx + dy * dy + dz * dz);

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (entry.dist >= lodMinDist[lod] && entry.dist <= lodMaxDist[lod]) {
                    entry.desired = lod;
                    break;
                }
            }

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (record.lod[lod].valid()) { entry.finestMesh = lod; break; }
            }

            for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
                if (!grid.coarse[lod]) { entry.group[lod] = macroIdx; continue; }

                const svo::GroupRef ref = svo::coarseGroupOf((int32_t)record.cx, (int32_t)record.cy,
                                                             (int32_t)record.cz, lod,
                                                             grid.gridX, grid.gridY, grid.gridZ);
                entry.group[lod] = ref.valid ? ref.index : UINT32_MAX;
            }

            m_drawEntries.push_back(entry);
        }

        // ── PASS 2: does anything inside each group want to be finer? ───────
        //
        // "Wants AND can". A record whose band asks for LOD0 but which holds no
        // LOD0 block cannot be drawn finer, so it must not force its group to
        // subdivide -- subdividing for it would leave it drawing nothing while
        // ALSO withdrawing the coarse block that was covering it. That is the
        // graceful-degradation step the per-chunk path expressed as "coarsen
        // until something is cached", restated as a property of the region.
        for (const DrawEntry& entry : m_drawEntries) {
            // Past the coarsest band: not drawn at all, and it constrains
            // nothing. Leaving it out is what lets a group whose far members
            // have fallen off the end still draw for the members that have not.
            if (entry.desired >= svo::SVO_MAX_LODS) continue;
            if (entry.finestMesh >= svo::SVO_MAX_LODS) continue;   // no geometry

            for (uint32_t lod = 1; lod < svo::SVO_MAX_LODS; ++lod) {
                if (!grid.coarse[lod]) continue;
                if (entry.group[lod] == UINT32_MAX) continue;

                const bool wantsFiner = entry.desired < lod;
                const bool canBeFiner = entry.finestMesh < lod;
                if (wantsFiner && canBeFiner) m_groupNeedsFiner[lod][entry.group[lod]] = 1u;
            }
        }

        // ── PASS 3: descend, coarsest first, and emit once ──────────────────
        for (const DrawEntry& entry : m_drawEntries) {
            if (entry.desired >= svo::SVO_MAX_LODS) continue;

            bool covered = false;

            for (uint32_t lod = svo::SVO_MAX_LODS; lod-- > 1; ) {
                if (!grid.coarse[lod]) continue;
                if (entry.group[lod] == UINT32_MAX) continue;

                // ⚠️ THERE IS DELIBERATELY NO BAND TEST HERE, AND AN EARLIER
                // VERSION OF THIS FUNCTION HAD ONE.
                //
                // "Only let cascade l cover a record whose band asks for l"
                // reads like the missing safety check and is the catch-22 of
                // §0.7.1 reopening. Coarse-first baking means the LOD2 shell
                // lands BEFORE anything else, so for the first seconds of a
                // scene every near chunk is exactly the case such a test would
                // reject: it wants LOD0, it has only its group's LOD2 block, and
                // refusing to draw that block leaves a hole -- which draws no
                // pixel, reports no PageID sample, and is ranked coldest by the
                // arena. That is the loop the coarse-first order exists to break.
                //
                // The bands still govern, through m_groupNeedsFiner: a group
                // subdivides exactly when something inside it both WANTS a finer
                // cascade and HAS a block there. So a fully-baked near region
                // resolves to LOD0 and a far one to LOD2, while a half-baked
                // region draws the coarsest thing it actually has. That is the
                // per-chunk path's "coarsen until something is cached" fallback,
                // restated as a property of the region -- and it is why the
                // condition is about availability rather than about distance.
                const auto needs = m_groupNeedsFiner[lod].find(entry.group[lod]);
                if (needs != m_groupNeedsFiner[lod].end()) continue;   // subdivide

                const ChunkMeshRecord* anchor = findGroupAnchorRecord(entry.group[lod], lod, grid);
                if (!anchor || !anchor->lod[lod].valid()) continue;    // no block; subdivide

                // ONE EMISSION PER GROUP. Up to 64 records resolve to the same
                // block, and issuing it per member is the far field drawn 64
                // times -- which is the exact cost the migration exists to
                // remove, reintroduced on the draw side.
                auto [it, fresh] = m_groupEmitted[lod].emplace(entry.group[lod], 1u);
                if (fresh) {
                    pushLabelled(lod, anchor->lod[lod], labelFor(*anchor, lod, grid));
                    noteResolution(*anchor, lod, entry.desired);
                }
                covered = true;
                break;
            }

            if (covered) continue;

            // ── The region was subdivided all the way down: this chunk draws
            //    its own block. Coarsen within the record's OWN per-chunk
            //    cascades only -- a coarse cascade's block is not this record's
            //    to draw unless it is the group anchor, and the anchor case was
            //    already handled above.
            uint32_t chosen = svo::SVO_MAX_LODS;
            for (uint32_t lod = entry.desired; lod < svo::SVO_MAX_LODS; ++lod) {
                if (grid.coarse[lod]) break;
                if (entry.record->lod[lod].valid()) { chosen = lod; break; }
            }
            if (chosen >= svo::SVO_MAX_LODS) {
                for (uint32_t lod = 0; lod < entry.desired && lod < svo::SVO_MAX_LODS; ++lod) {
                    if (grid.coarse[lod]) continue;
                    if (entry.record->lod[lod].valid()) { chosen = lod; break; }
                }
            }

            if (chosen < svo::SVO_MAX_LODS) {
                pushLabelled(chosen, entry.record->lod[chosen],
                             labelFor(*entry.record, chosen, grid));
                noteResolution(*entry.record, chosen, entry.desired);
            } else {
                // Nothing at any cascade this record is allowed to draw from.
                // A hole -- see DrawResolution::holeUnits for why it is counted
                // rather than shrugged off, and noteHole() for why counting is
                // all that is done about it.
                noteHole(entry.record->macroIdx);
            }

            // The Cubes list, on the same decision. It has no cross-fade and no
            // partner (see the note in the per-chunk path), so it is simply the
            // finest per-chunk shell block the record holds at or past its band.
            uint32_t shell = svo::SVO_MAX_LODS;
            for (uint32_t lod = entry.desired; lod < svo::SVO_MAX_LODS; ++lod) {
                if (grid.coarse[lod]) break;
                if (entry.record->shell[lod].valid()) { shell = lod; break; }
            }
            if (shell < svo::SVO_MAX_LODS) {
                const memory::MeshBlockAlloc& block = entry.record->shell[shell];
                m_shellDrawLists[shell].push_back({ block.vertexCount, block.firstVertex });
                m_drawnInstances[shell] += block.vertexCount;
            }
        }

        // The coarse cascades' Cubes blocks, on the same one-per-group rule the
        // mesh takes. Emitted from the group's own emission set rather than
        // re-descended, so the two representations cannot disagree about which
        // regions are covered coarsely.
        for (uint32_t lod = 1; lod < svo::SVO_MAX_LODS; ++lod) {
            if (!grid.coarse[lod]) continue;

            for (const auto& [groupIndex, emitted] : m_groupEmitted[lod]) {
                (void)emitted;
                const ChunkMeshRecord* anchor = findGroupAnchorRecord(groupIndex, lod, grid);
                if (!anchor || !anchor->shell[lod].valid()) continue;

                const memory::MeshBlockAlloc& block = anchor->shell[lod];
                m_shellDrawLists[lod].push_back({ block.vertexCount, block.firstVertex });
                m_drawnInstances[lod] += block.vertexCount;
            }
        }
    }

    const ChunkMeshRecord* VoxelMeshCache::findGroupAnchorRecord(
            uint32_t groupIndex, uint32_t lod, const CoarseDrawGrid& grid) const {
        const svo::GroupAnchor anchor = svo::coarseGroupAnchor(groupIndex, lod,
                                                               grid.gridX, grid.gridY, grid.gridZ);
        if (!anchor.valid) return nullptr;

        const uint32_t anchorIdx = static_cast<uint32_t>(
            (size_t)anchor.cy * grid.gridX * grid.gridZ + (size_t)anchor.cz * grid.gridX + anchor.cx);
        return find(anchorIdx);
    }

} // namespace compute::render
