#pragma once
#include "compute/cudaManager.h"
#include "compute/svo/csgSpatialIndex.h"
#include "compute/graph/simGraph.h"
#include "core/engineConfig.h"
#include "scene/sceneComponents.h"
#include "compute/svo/voxelLayer.h"
#include "compute/svo/densityCompositor.h"
#include "compute/svo/voxelGenerationSource.h"
#include "scene/simComponents.h"
#include <entt/entt.hpp>
#include <vector>
#include <memory>
#include <string>

namespace rhi                { class graphicsDevice; }
namespace renderer           { class renderTargetManager; }
namespace compute::svo       { class SvoManager; class Voxelizer; class MeshBuilder; struct SvoWorldConfig;
                               class RockModifierSystem; class VoxelStreamer;
                               class DensityPager; class IBitstreamStore;
                               class BitstreamArena; class TieredBitstreamStore;
                               class CoarsePager; class GlobalPageManager;
                               class SectorBitstreamStore; class CascadeSectorSpace;
                               class GpuBitstreamCache;
                               class DensityCompositor; class VoxelLayerRegistry;
                               struct VoxelStreamingConfig; }
namespace compute::render    { class VoxelRenderManager; }
namespace compute::streaming { class StreamingManager; }
namespace core               { struct VoxelRockComponent; struct VoxelSphereComponent;
                               struct VoxelCaveComponent;
                               struct VoxelHeightmapComponent; class transform; }

namespace compute {
    class CudaParticlePool {
    private:
        CUdeviceptr m_pool     = 0;
        size_t      m_capacity = 0;
        size_t      m_head     = 0;

        static constexpr size_t CUB_TEMP_RESERVE = 1u << 20;
        static constexpr size_t ALIGN            = 256;

        static size_t alignUp(size_t v) { return (v + ALIGN - 1) & ~(ALIGN - 1); }

    public:
        bool          initialize(CudaManager* cuda, uint32_t maxTotalParticles);
        ParticleSlice alloc(uint32_t count);
        void          free(ParticleSlice) {  }
        void          destroy();
    };

    class SimulationEngine {
    private:
        CUexternalSemaphore m_sharedFence = nullptr;

        CUevent m_extractDoneEvent = nullptr;

        CUevent m_simDoneEvent = nullptr;

        CudaManager* m_cuda = nullptr;

        CudaParticlePool m_particlePool;

        std::vector<std::unique_ptr<SimGraph>> m_activeGraphs;
        std::vector<uint32_t>                  m_freeGraphIds;

        void releaseVoxelSources();
        void bindVoxelSources();
        uint32_t m_gridMaxChunks = 0, m_gridArenaSlots = 0, m_gridCascades = 0;
        core::VoxelStreamingSettings m_gridStreaming{};

        std::unique_ptr<svo::SvoManager>            m_svoManager;
        std::unique_ptr<svo::Voxelizer>             m_voxelizer;
        std::unique_ptr<svo::MeshBuilder>           m_meshBuilder;
        std::unique_ptr<render::VoxelRenderManager> m_voxelRenderer;
        std::unique_ptr<svo::RockModifierSystem>    m_rockSystem;
        std::unique_ptr<svo::VoxelStreamer>         m_streamer;

        std::unique_ptr<svo::GlobalPageManager>     m_pageManager;
        std::unique_ptr<svo::DensityPager>          m_densityPager;

        std::unique_ptr<svo::VoxelLayerRegistry>    m_voxelLayers;

        // The SVO-aligned occupancy index the vista culls against. Rebuilt lazily when the
        // CSG tree's version or the layer registry's generation moves -- see
        // csgSpatialIndex.h for why both halves are needed.
        std::unique_ptr<svo::CsgSpatialIndex>       m_csgIndex;
        std::unique_ptr<svo::DensityCompositor>     m_compositor;
        std::unique_ptr<svo::VoxelGenerationSource> m_generation;

        std::unique_ptr<svo::BitstreamArena>        m_densityWarmCache;
        std::unique_ptr<svo::TieredBitstreamStore>  m_densityStore;

        svo::IBitstreamStore*                       m_pagerOwnedStore = nullptr;

        std::unique_ptr<svo::CascadeSectorSpace>    m_sectorSpace;
        std::unique_ptr<svo::SectorBitstreamStore>  m_sectorStore;

        // ONE RING OF COMPRESSED CONTAINERS IN VRAM, over the one sector store both pagers
        // read. It is owned here rather than by either pager for the same reason the store
        // is: LOD0 and the coarse cascades are two views of the same bytes, and a container
        // is worth keeping for as long as ANY cascade might fault out of it. Two private
        // rings would be two budgets to tune and would double-upload every sector a coarse
        // fill and a LOD0 fault both wanted.
        std::unique_ptr<svo::GpuBitstreamCache>     m_sectorBitstreams;

        std::unique_ptr<svo::CoarsePager>           m_coarsePager;

        // THE STREAMER. It owns the disk, the upload, the decode and its own CUDA stream;
        // both pagers read its toroidal window. There is no second path any more -- null
        // here means bring-up failed, and a world with no window is a world of holes.
        std::unique_ptr<streaming::StreamingManager> m_streaming;

    public:
        SimulationEngine();
        ~SimulationEngine();

        SimulationEngine(const SimulationEngine&)            = delete;
        SimulationEngine& operator=(const SimulationEngine&) = delete;

        bool initialize(CudaManager* cudaManager, uint32_t maxTotalParticles = 10'000'000);

        bool initializeSvo(const svo::SvoWorldConfig& config,
                           uint32_t maxPages  = 32768,
                           uint32_t maxChunks = 256 * 256 * 128,
                           uint32_t densityArenaSlots = 0,
                           uint32_t cascadeCount = 0);

        bool initializeSvoRenderer(rhi::graphicsDevice*           device,
                                   renderer::renderTargetManager* rtManager,
                                   uint32_t maxTiles       = 256 * 256,
                                   uint32_t maxShellVoxels = 300000,
                                   uint32_t maxMcCells     = 256 * 256,
                                   uint32_t maxTotalSmoothVertices = 0,
                                   const core::VoxelMemoryBudget& cacheBudget = {},
                                   core::VoxelRenderMode initialRenderMode = core::VoxelRenderMode::SmoothMesh);

        bool registerSyncFence(HANDLE fenceSharedHandle);

        // Without one, waitOnSyncFence and signalSyncFence are no-ops -- so a caller that
        // hands the graphics queue a value to wait on has to ask first.
        bool hasSyncFence() const { return m_sharedFence != nullptr; }

        void clearVoxelWorld();

        bool reconfigureVoxelWorld(const svo::SvoWorldConfig& config);

        void waitForVoxelWorkIdle();

    private:


    public:
        void waitOnSyncFence(uint64_t value, CUstream stream);

        void signalSyncFence(uint64_t value, CUstream stream);

        void bridgeExtractionToMainStream();

        void destroy();

        ParticleSlice allocParticleSlice(uint32_t count);
        uint32_t      createGraph(SimDataBundle bundle, const std::string& name = "UnnamedGraph");
        SimGraph*     getGraph(uint32_t id);
        void          destroyGraph(uint32_t id);

        void update(entt::registry& registry, float dt, uint64_t waitValue, uint64_t signalValue);

        svo::SvoManager*            getSvoManager()    const { return m_svoManager.get(); }
        svo::Voxelizer*             getVoxelizer()     const { return m_voxelizer.get(); }
        svo::MeshBuilder*           getMeshBuilder()   const { return m_meshBuilder.get(); }
        render::VoxelRenderManager* getVoxelRenderer() const { return m_voxelRenderer.get(); }
        svo::RockModifierSystem*    getRockSystem()    const { return m_rockSystem.get(); }
        svo::VoxelStreamer*         getStreamer()      const { return m_streamer.get(); }
        svo::DensityPager*          getDensityPager()  const { return m_densityPager.get(); }
        svo::GlobalPageManager*     getPageManager()   const { return m_pageManager.get(); }
        svo::DensityCompositor*     getCompositor()    const { return m_compositor.get(); }
        svo::VoxelGenerationSource* getGenerationSource() const { return m_generation.get(); }
        svo::VoxelLayerRegistry*    getVoxelLayers()   const { return m_voxelLayers.get(); }

        const svo::CsgSpatialIndex* getCsgIndex()      const { return m_csgIndex.get(); }
        svo::CoarsePager*           getCoarsePager()   const { return m_coarsePager.get(); }

        svo::SectorBitstreamStore*  getSectorStore()   const { return m_sectorStore.get(); }
        const svo::CascadeSectorSpace* getSectorSpace() const { return m_sectorSpace.get(); }

        svo::BitstreamArena* getDensityWarmCache() const { return m_densityWarmCache.get(); }

        // The VRAM half of L2, shared by both pagers. Null when the ring would not come up,
        // which leaves the decoder on its own transfer buffer.
        svo::GpuBitstreamCache* getSectorBitstreams() const { return m_sectorBitstreams.get(); }

        streaming::StreamingManager* getStreamingManager() const { return m_streaming.get(); }

        // One tick of the streamer, driven from extractForCamera. Never blocks.
        void tickStreaming(const DirectX::XMFLOAT3& cameraWorldPos);

        // Bring the streamer up and hand both pagers its window. Call after initializeSvo().
        //
        // ⚠️ A FALSE RETURN IS NOT A DEGRADATION ANY MORE. There is no fault path to fall
        // back to: every coarse cascade and every baked LOD0 chunk reads this window, so a
        // world without one draws its live CSG and nothing else.
        bool bringUpStreaming(const core::VoxelStreamingSettings& settings);

        void shutdownStreaming();

        // ORDER `stream` BEHIND EVERY DECODE THE STREAMER HAS QUEUED. One event record and
        // one wait, no host synchronisation. Any stream that will read a page out of the
        // toroidal cube this frame must take this, or it reads the clear that preceded the
        // decode -- the streaming stream is non-blocking and is therefore in NEITHER half
        // of the frame handshake by construction. tickStreaming() already covers main and
        // async; the geometry stream belongs to VirtualGeometryManager, so its owner takes
        // it explicitly.
        void fenceStreamingInto(CUstream stream);

        bool setDensityBitstreamStore(svo::IBitstreamStore* store);

        void tickDensityPaging();


        bool applyRockModifier(uint64_t key, const core::VoxelRockComponent& rock,
                               const core::transform& xf);

        bool applySphereModifier(uint64_t key, const core::VoxelSphereComponent& sphere,
                                 const core::transform& xf);

        bool applyCaveModifier(uint64_t key, const core::VoxelCaveComponent& cave,
                               const core::transform& xf);

        bool removeRockModifier(uint64_t key);

        bool clearAllRockModifiers();

        bool applyRockModifier(const core::VoxelRockComponent& rock, const core::transform& xf);
        bool clearRockModifier();
    };

}
