#pragma once
#include "editor/driverUI.h"
#include "editor/driveTape.h"
#include "editor/runtimeBodies.h"
#include "editor/buggyVisual.h"
#include "editor/terrainContact.h"
#include "editor/editorCamera.h"

namespace editor {
class DriveRuntime {
public:
    DriverUI ui;
    TerrainContact ground;
    DriveFrame frame;
    DriveSettings settings;
    void loaded(const std::string& path);
    void stop(EditorCamera&);
    void enqueueKeys(uint64_t index);
    void tick(void* device,core::AssetManager&,EditorScene&,EditorCamera&,DriveAction,double elapsed,
              uint64_t index,bool headless,bool autoPlay,unsigned visualPages);
    void submit(EditorScene&);
    void retire(EditorScene&);
    bool externalCamera() const { return frame.possessed || (frame.running && route=="eject"); }
private:
    physics::Buggy buggy;
    RuntimeBodies bodies;
    BuggyVisual visual;
    FixedClock clock;
    DriveTape tape;
    EditorCamera saved;
    physics::BuggyState previous,current;
    bool step=false,recover=false;
    float blend=1;
    std::string route;
    std::ofstream trace, ticks;
    std::vector<physics::DemandBody> interest;
    void demand();
    void action(DriveAction,void*,core::AssetManager&,EditorScene&,EditorCamera&);
};
}

