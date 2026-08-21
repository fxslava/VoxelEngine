#include "compute/svo/voxelMeshCache.h"

#include "core/logger.h"

namespace compute::render {

    bool VoxelMeshCache::initialize(CudaManager* cuda, renderer::renderTargetManager* rtManager, uint32_t poolVertices,
                                    uint32_t poolShellInstances) {
        // EITHER pool may be zero, but not both -- a cache with no memory at all
        // is a caller mistake rather than a configuration.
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

        // The Cubes pool is separate, because the allocator's unit is an ELEMENT
        // and one allocator cannot serve two element sizes -- its offsets would
        // mean vertices to one caller and instances to the other.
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
        m_resolution.clear();
        m_released.clear();
        m_deferred.clear();

        // THE CUDA IMPORT FIRST, THEN THE BUFFER. The reverse order hands the
        // resource back to a pool that may destroy it while a CUexternalMemory
        // still maps it. And the buffer really is handed back rather than merely
        // forgotten: this class is re-created whenever the pool budget changes,
        // and the pool it is NOT re-creating would otherwise stay allocated under
        // its name for the life of the process.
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
        m_allocator.free(block);
    }

    void VoxelMeshCache::discardShell(const memory::MeshBlockAlloc& block) {
        m_shellAllocator.free(block);
    }

    void VoxelMeshCache::deferReleased(uint64_t frameFenceValue) {
        for (const ReleasedRun& released : m_released) {
            m_deferred.push_back({ blockOf(released.run), frameFenceValue, released.shell });
        }
        m_released.clear();
    }

    void VoxelMeshCache::publish(const PendingChunkMesh& pending, uint64_t frameFenceValue) {
        PendingResolution resolved;
        resolved.macroIdx     = pending.macroIdx;
        resolved.cx           = pending.cx;
        resolved.cy           = pending.cy;
        resolved.cz           = pending.cz;
        resolved.generation   = pending.generation;
        resolved.lodMask      = pending.lodMask;
        resolved.fallbackMask = pending.fallbackMask;
        for (uint32_t lod = 0; lod < svo::SVO_MAX_LODS; ++lod) {
            resolved.lod[lod]   = runOf(pending.lod[lod]);
            resolved.shell[lod] = runOf(pending.shell[lod]);
        }

        m_released.clear();
        m_resolution.publish(resolved, m_released);

        // The blocks the publication displaced may still be named by a submitted
        // command list, so they go to the queue rather than to the allocator.
        deferReleased(frameFenceValue);
    }

    void VoxelMeshCache::markStale(uint32_t macroIdx) {
        m_resolution.markStale(macroIdx);
    }

    void VoxelMeshCache::evict(uint32_t macroIdx, uint64_t frameFenceValue) {
        m_released.clear();
        m_resolution.evict(macroIdx, m_released);
        deferReleased(frameFenceValue);
    }

    void VoxelMeshCache::clear() {
        m_resolution.clear();
        m_released.clear();
        m_deferred.clear();
        m_allocator.reset();
        m_shellAllocator.reset();
    }

    void VoxelMeshCache::retire(uint64_t completedFenceValue) {
        if (m_deferred.empty()) return;

        // Stable partition rather than erase-in-place: the queue is small and the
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

    memory::MeshBudgetPlan VoxelMeshCache::enforceBudget(float camVoxX, float camVoxY, float camVoxZ,
                                                         const memory::MeshBudgetRings& rings,
                                                         uint64_t frameFenceValue) {
        m_released.clear();
        const memory::MeshBudgetPlan plan =
            m_resolution.enforceBudget(camVoxX, camVoxY, camVoxZ, rings, m_released);

        // A block the governor drops this frame may still be named by a command
        // list that has been submitted and not yet retired, so it goes to the
        // DEFERRED queue and never straight back to the allocator.
        deferReleased(frameFenceValue);
        return plan;
    }

} // namespace compute::render
