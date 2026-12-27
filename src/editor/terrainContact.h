#pragma once
#include "physics/terrainDemand.h"
#include <memory>
#include "compute/svo/terrainAuthoring.h"

namespace compute::svo { class CsgTree; }

namespace editor {
    class EditorScene;
    class EditorCamera;

    class TerrainContact {
    public:
        TerrainContact();
        ~TerrainContact();
        void shutdown();
        using Capture = std::function<compute::svo::TerrainSampler(const compute::svo::CsgTree&)>;
        Capture capture;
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
