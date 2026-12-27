#pragma once
#include "physics/terrainDemand.h"
#include <memory>

namespace editor {
    class EditorScene;
    class EditorCamera;

    class TerrainContact {
    public:
        TerrainContact();
        ~TerrainContact();
        void shutdown();
        void toggle() { enabled = !enabled; }
        bool active() const { return enabled; }
        void update(void* device, EditorScene&, EditorCamera&, physics::Double3 start,
                    float dt, bool headless, const std::vector<physics::DemandBody>& bodies);
    private:
        struct Runtime;
        std::unique_ptr<Runtime> runtime;
        bool enabled = false;
        bool running = false;
    };
}
