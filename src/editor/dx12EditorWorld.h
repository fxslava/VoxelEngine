#pragma once
#include "core/engineContext.h"
#include "dxcompute/virtualGeometry.h"
#include "editor/sceneEdits.h"
#include "dxcompute/authoring.h"
#include <chrono>

namespace editor {
    class EditorScene;
    class EditorUndo;

    // Editor-side adapter. The scene owns authoring data and the geometry
    // manager alone owns the page ledger and its GPU resources.
    class Dx12EditorWorld {
    public:
        bool initialize(rhi::graphicsDevice&, const entt::registry&);
        void attach(core::EngineContext&, const entt::registry&);
        uint64_t tick(const entt::registry&, DirectX::XMFLOAT3 eye);
        void endFrame();
        void finish();
        void destroy();
        bool canSculpt() const { return authoring != nullptr; }
        bool prepareEdits() const { return !authoring || authoring->idle(); }
        bool sculpt(DirectX::XMFLOAT3 center, float radius, float strength, const entt::registry& scene) {
            if (authoring && authoring->idle()) authoring->refresh(scene);
            return authoring && authoring->enqueue({center, radius, strength});
        }

    private:
        void bindEdits(const entt::registry&);
        ID3D12Device* native = nullptr;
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
