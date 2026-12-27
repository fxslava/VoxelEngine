#pragma once

#include "assets/assetManager.h"

#include "core/engineContext.h"
#include "compute/cudaManager.h"
#include "compute/simulationEngine.h"
#include "compute/svo/rockModifierSystem.h"

#include "compute/svo/densityArena.h"
#include "compute/svo/terrainFootprint.h"
#include "compute/svo/offlineVoxelizer.h"
#include "compute/svo/voxelizeTask.h"
#include "compute/svo/autonomousBrushManager.h"
#include "editor/sceneEdits.h"
#include "compute/svo/voxelLayer.h"


#include "compute/streaming/packetIoThread.h"
#include "compute/streaming/packetStore.h"
#include "compute/streaming/ramStagingCache.h"
#include "compute/streaming/vramPacketManager.h"
#include "compute/streaming/waterfallStreamer.h"
#include "compute/streaming/waterfallBitstreamStore.h"
#include "scene/sceneComponents.h"

#include <DirectXMath.h>
#include <atomic>
#include <cstdint>
#include <entt/entt.hpp>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

namespace core     { struct EngineContext; class transform; }
namespace rhi      { class graphicsDevice; }
namespace renderer { class renderTargetManager; }

namespace editor {
    struct ToroidalCacheView;

    class EditorVoxelWorld {
    public:
        bool initializeCompute(core::EngineContext* context, core::AssetManager* assetManager);

        bool initializeRenderer(rhi::graphicsDevice* device,
                                renderer::renderTargetManager* rtManager,
                                HANDLE simFenceSharedHandle);

        compute::render::VoxelRenderManager* voxelRenderer();

        // Returns whether the shared fence was actually signalled. A caller that makes the
        // graphics queue wait on `signalValue` must not do so when this says false: nothing
        // will ever publish it, and the queue blocks forever with no error and no log.
        bool extractForCamera(const DirectX::XMFLOAT3& eye,
                              const DirectX::XMFLOAT3& focus,
                              float fovY, float aspect, float nearZ, float farZ,
                              uint64_t waitValue, uint64_t signalValue);

        void destroy();

        bool isAvailable() const { return available; }

        bool hasTerrain() const { return terrainReady; }

        bool isWorldReady() const {
            return available && (!terrainRequested() || terrainReady || terrainFailed);
        }

        bool isVoxelising() const { return voxelisationStarted && !terrainReady; }

        const core::GlobalVoxelSettings& worldSettings() const { return settings; }

        core::VoxelStreamingStatus streamingStatus() const;

        core::WaterfallMetrics waterfallMetrics() const;

        void applyWorldSettings(const core::GlobalVoxelSettings& next);

        void clearVoxelWorld(entt::registry& registry);

        void update(entt::registry& registry);

        // THE BITSTREAM CLIPMAP, flattened for the debug panel. Returns false when there is
        // no streamer, which the panel renders as "not streaming" rather than as an empty
        // clipmap -- those are different answers.
        //
        // Only called while the panel is open: the walk is a few hundred cells and pure
        // waste otherwise. The world placement travels WITH the snapshot so the panel can
        // project a cell into world space without an engine pointer.
        bool snapshotToroidalCache(ToroidalCacheView& out) const;

        void clearRocks();

        bool estimateVoxelize(entt::registry& registry, uint64_t layerUuid,
                              uint64_t& outPages, uint64_t& outBytes);

        static std::string layerName(const entt::registry& registry, uint64_t uuid);
        static core::VoxelBlendMode layerBlendMode(const entt::registry& registry, uint64_t uuid,
                                                   float& outRadius, int32_t& outOrder);

        struct VoxelizeOutcome {
            uint64_t sourceUuid = 0;

            uint64_t voxelizedUuid = 0;
        };

        bool beginVoxelize(entt::registry& registry, uint64_t sourceUuid, uint64_t voxelizedUuid,
                           std::function<void(const VoxelizeOutcome&)> onComplete);

        const compute::svo::VoxelLayer* storedLayer(uint64_t id) {
            auto* layers=simEngine.getVoxelLayers();
            return layers ? layers->find(id) : nullptr;
        }
        void syncVoxelLayers(entt::registry& registry);

        using LayerWriter = std::function<bool(const std::filesystem::path&)>;
        LayerWriter captureVoxelLayers(const entt::registry&);
        bool stageVoxelLayers(entt::registry&, const std::filesystem::path&);
        void publishVoxelLayers(entt::registry&);
        bool snapshotReady() const { return !brush.isReady() || !brush.stats().queueDepth; }

        bool voxelizeRunning() const {
            return voxelizeTask.isRunning();
        }
        const core::AsyncProgress& voxelizeProgress() const { return voxelizeProgressState; }
        uint64_t voxelizeLayer() const { return voxelizingUuid; }
        void cancelVoxelize();

        // The set of baked layers changed, so the answer to "could this box hold
        // anything" changed with it. The vista caches its shells until something says
        // otherwise, and a still camera never rebuilds them on its own.
        void noteVoxelLayersChanged();

        compute::SimulationEngine* simulation() { return available ? &simEngine : nullptr; }
        CudaManager* cudaManager() { return available ? &cuda : nullptr; }

        bool bindCudaContextToThisThread();

        uint32_t placedRockCount() const { return static_cast<uint32_t>(placed.size()); }

        bool sculpt(DirectX::XMFLOAT3 center, float radius, float strength, int operation);
        compute::svo::TerrainSampler captureBakeSampler(const entt::registry& scene, const compute::svo::CsgTree& tree) {
            if (!edits || edits != editsOf(scene)) return {};
            return brush.captureSampler(true,&tree);
        }
        compute::svo::TerrainSampler captureSampler(bool procedural = true) { return brush.captureSampler(procedural); }
        bool canSculpt() const { return brush.isReady(); }
        bool prepareEdits() { return !brush.isReady() || brush.flushPending(); }

        std::string dumpDebugDiagnostics();

        // Applied on the first frame the render manager exists, because it does not until
        // the simulation engine's async bring-up has finished.
        struct StartupRenderOptions {
            bool renderListModeSet = false;
            bool seamless          = true;
            bool disableFeedback = false;
            bool traceHoles      = false;
            std::string traceGeometryPath;
            bool pending         = false;
        };
        void setStartupRenderOptions(const StartupRenderOptions& options) {
            startupRender = options;
            startupRender.pending = true;
        }

        // --- Geometry trace recording ---
        //
        // The record half only. Replay drives the camera, which this class does not own,
        // so the editor shell is what joins the two into one status for the UI.

        bool geometryTraceAvailable() const;
        bool isGeometryTracing() const;
        uint64_t geometryTraceFrames() const;
        std::string geometryTracePath() const;

        // An empty path is named after the clock under the configured directory.
        bool beginGeometryTrace(const std::string& path);
        void endGeometryTrace();

        bool recordTraceOnStartup() const { return engineConfig.editorTrace.recordOnStartup; }
        void setRecordTraceOnStartup(bool enabled);

        const std::string& traceDirectory() const { return engineConfig.editorTrace.directory; }

        // Names a trace after the wall clock, creating the directory if it is missing.
        // Empty when the directory could not be created.
        std::string nextTracePath() const;

    private:
        void applyStartupRenderOptions();

        StartupRenderOptions startupRender;

        void replaySculptFrom(entt::registry& registry);

    public:
    private:
        bool terrainRequested() const { return !settings.heightmapUri.empty(); }

        void updateTerrain();

        void applyStreamingConfig();

        void bringUpWaterfall();

        void shutdownWaterfall();

        void requestTerrainLoad();

        void dispatchVoxelisation(uint32_t width, uint32_t height);

        void releaseTerrain();

        compute::svo::SvoWorldConfig makeWorldConfig() const;

        bool ensureGlobalCanvas();

        void syncTerrainLayers(entt::registry& registry);

        CUtexObject resolveLayerTexture(const core::VoxelHeightmapComponent& layer);

        void releaseLayerTextures();

        void syncRocks(entt::registry& registry);

        template <typename Component, typename SameFn, typename DispatchFn, typename StoreFn>
        void reconcileModifier(entt::registry& registry,
                               compute::svo::ModifierShape shape,
                               SameFn&& same, DispatchFn&& dispatch, StoreFn&& store);

        struct AppliedRock {
            compute::svo::ModifierShape shape = compute::svo::ModifierShape::Rock;

            core::VoxelRockComponent   rock;
            core::VoxelSphereComponent sphere;
            core::VoxelCaveComponent   cave;

            DirectX::XMFLOAT3 position{};
            DirectX::XMFLOAT3 rotation{};
            DirectX::XMFLOAT3 scale{};

            bool seen = false;
        };

        struct ResolvedHeightmap {
            std::shared_ptr<core::AssetHandle> handle;

            CUexternalMemory extMem   = nullptr;
            CUmipmappedArray mipArray = nullptr;
            CUtexObject      tex      = 0;
            CUsurfObject     surface  = 0;

            bool failed = false;

            bool seen = false;
        };
        std::unordered_map<std::string, ResolvedHeightmap> layerTextures;

        struct AppliedTerrainLayer {
            core::VoxelHeightmapComponent authored;
            CUtexObject                   tex = 0;
            compute::svo::BakeRect        rect;
            bool                          seen = false;
        };
        std::unordered_map<uint64_t, AppliedTerrainLayer> appliedLayers;

        core::EngineContext* ctx = nullptr;
        core::AssetManager*  assets = nullptr;

        renderer::renderTargetManager* targets = nullptr;

        core::GlobalVoxelSettings settings;

        std::optional<core::GlobalVoxelSettings> rejectedSettings;

        core::EngineConfig engineConfig;

        CudaManager               cuda;
        compute::SimulationEngine simEngine;

        compute::streaming::FilePacketStore       packetStore;
        compute::streaming::PacketIoThreadPool    packetIo;
        compute::streaming::RamStagingCache       packetRam;
        compute::streaming::VramPacketManager     packetVram;
        compute::streaming::WaterfallStreamerSystem waterfall;

        compute::streaming::WaterfallBitstreamStore packetBitstreams;

        bool waterfallReady = false;

        bool warnedWaterfallUnavailable = false;

        std::unordered_map<uint64_t, AppliedRock> placed;

        std::shared_ptr<core::AssetHandle> heightmapHandle;

        CUexternalMemory  heightmapExtMem   = nullptr;
        CUmipmappedArray  heightmapMipArray = nullptr;
        CUtexObject       heightmapTex      = 0;
        CUsurfObject      heightmapSurface  = 0;

        bool available = false;


        std::unique_ptr<compute::svo::VoxelLayer> pendingLayer;

        compute::svo::VoxelizeTask      voxelizeTask;
        compute::svo::OfflineVoxelizer  offlineVoxelizer;

        uint64_t lastAllocFailures = 0;

        uint64_t voxelizingUuid = 0;

        uint64_t voxelizingSourceUuid = 0;



        DirectX::XMFLOAT3 lastEye{ 0.0f, 0.0f, 0.0f };

        std::function<void(const VoxelizeOutcome&)> voxelizeComplete;

        compute::svo::VoxelLayerDesc pendingLayerDesc;

        compute::svo::VoxelizeFootprint pendingFootprint;

        core::AsyncProgress voxelizeProgressState;

        uint64_t voxelizeSourceSignature = 0;

        uint32_t voxelizeBakePhases = 0;

        bool switchingScene = false;
        SceneEdits edits;
        compute::svo::AutonomousBrushManager brush;
        void bindEdits(entt::registry& registry);
        void tickVoxelize();

        void watchVoxelizeSource();

        bool settleVoxelize(const compute::svo::OfflineVoxelizeResult& result);



        void abandonVoxelize(const char* reason);

        uint64_t sourceSignature(uint64_t sourceUuid) const;

        bool rendererReady = false;

        std::atomic<bool> terrainReady{ false };

        bool voxelisationStarted = false;

        bool terrainFailed = false;

        bool replayPending = false;

        bool loggedWaitingForTerrain = false;

        uint32_t extractCount = 0;

        bool warnedNoHeightmap = false;
    };
}
