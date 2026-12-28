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
        void configure(bool headless);
        void suspendReplay();
        void toggle(bool persist = true);
        void drawButton(const char* shortcut);
        void drawPanel(const char* shortcut);
        bool active() const { return enabled; }
        void update(void* device, EditorScene&, EditorCamera&, physics::Double3 start,
                    float dt, bool headless, const std::vector<physics::DemandBody>& bodies);
    private:
        struct Runtime;
        std::unique_ptr<Runtime> runtime;
        bool enabled = false;
        bool showPanel = false, saveFailed = false;
        enum class Status { Off, Pending, Ready, Unsupported, Replay, Outside, Embedded, Failed, Unavailable };
        Status status = Status::Off;
        const char* description() const;
        void suspend(Status reason);
    };
}
