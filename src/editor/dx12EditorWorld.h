#pragma once
#include "core/engineContext.h"
#include "dxcompute/virtualGeometry.h"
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
        void destroy() { geometry.reset(); }

    private:
        std::unique_ptr<dxcompute::VirtualGeometryManager> geometry;
        Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
        std::chrono::steady_clock::time_point lastFrame;
        double wallMs = 0, peakMs = 0;
        uint64_t admitted = 0;
    };

    void exerciseFoundryEdits(EditorScene&, EditorUndo&, uint64_t frame);
}
