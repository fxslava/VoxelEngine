#pragma once
#include "core/engineContext.h"
#include "dxcompute/virtualGeometry.h"
#include "editor/sceneEdits.h"
#include "dxcompute/authoring.h"
#include "dxcompute/terrainSampler.h"
#include <chrono>
#include <future>
#include "dxcompute/offlineBake.h"
#include "core/engineConfig.h"

namespace editor {
    class EditorScene;
    class EditorUndo;

    // Editor-side adapter. The scene owns authoring data and the geometry
    // manager alone owns the page ledger and its GPU resources.
    class Dx12EditorWorld {
    public:
        bool initialize(rhi::graphicsDevice&, const entt::registry&);
        void attach(core::EngineContext&, const entt::registry&);
        uint64_t tick(entt::registry&, DirectX::XMFLOAT3 eye, const std::string& scenePath);
        const dxcompute::GeometryStats& geometryStats() const { return geometry->stats(); }
        bool memoryUsage(DXGI_MEMORY_SEGMENT_GROUP segment, DXGI_QUERY_VIDEO_MEMORY_INFO& info) const {
            return adapter && SUCCEEDED(adapter->QueryVideoMemoryInfo(0, segment, &info));
        }
        void setFeedbackEnabled(bool enabled) { geometry->packet.enableFeedback(enabled); }
        void endFrame();
        void finish();
        void destroy();
        struct VoxelizeOutcome { uint64_t sourceUuid, voxelizedUuid; };
        using Completion = std::function<void(const VoxelizeOutcome&)>;
        bool estimateVoxelize(const entt::registry&, uint64_t source, uint64_t& pages, uint64_t& bytes);
        bool beginVoxelize(entt::registry&, uint64_t source, uint64_t target, Completion);
        bool voxelizeRunning() const { return baking.valid(); }
        uint64_t voxelizeLayer() const { return input.source; }
        const core::AsyncProgress& voxelizeProgress() const { return progress; }
        void cancelVoxelize() { cancel.store(true); }
        dxcompute::TerrainSampler captureSampler(const entt::registry& scene, bool live) {
            return dxcompute::captureSampler(sampling, native, scene, editsOf(scene).get(), true, live);
        }
        dxcompute::TerrainSampler captureBakeSampler(const entt::registry& scene, const compute::svo::CsgTree& tree) {
            if (!edits || edits != editsOf(scene)) return {};
            return dxcompute::captureSampler(sampling,native,scene,edits.get(),true,true,&tree);
        }
        dxcompute::BakeCheck captureBakeCheck(const entt::registry& scene, const compute::svo::CsgTree& remaining) {
            if (!edits || edits != editsOf(scene)) return {};
            return dxcompute::captureBakeCheck(sampling,native,scene,edits.get(),remaining);
        }
        bool canSculpt() const { return authoring != nullptr; }
        bool snapshotReady() const { return prepareEdits(); }
        bool prepareEdits() const { return !authoring || authoring->idle(); }
        bool sculpt(DirectX::XMFLOAT3 center, float radius, float strength, const entt::registry& scene,
                    int operation = 0);

    private:
        void pollBake(entt::registry&);
        core::VoxelStorageSettings storage;
        dxcompute::BakeInput input;
        core::AsyncProgress progress;
        std::atomic<bool> cancel{false};
        Completion completed;
        std::future<std::shared_ptr<dxcompute::LayerAsset>> baking;

        void bindEdits(const entt::registry&);
        ID3D12Device* native = nullptr;
        std::shared_ptr<dxcompute::SamplerQueue> sampling;
        SceneEdits edits;
        std::unique_ptr<dxcompute::Authoring> authoring;
        std::unique_ptr<dxcompute::VirtualGeometryManager> geometry;
        Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
        std::chrono::steady_clock::time_point lastFrame;
        double wallMs = 0, peakMs = 0;
        uint64_t admitted = 0;
    };

    void exerciseFoundryEdits(EditorScene&, EditorUndo&, uint64_t frame);
}
