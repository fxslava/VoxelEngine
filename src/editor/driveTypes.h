#pragma once
#include "physics/buggy.h"
#include "physics/terrainDemand.h"
#include <string>

namespace editor {
struct DriveBudget {
    float detail=16, prepared=64, predictive=128;
    int memoryMB=128, pages=1024;
};
struct DriveStats {
    uint64_t bytes=0, hits=0, evictions=0, rejected=0;
    unsigned resident=0, pending=0, missing=0, stale=0;
    double generateMs=0, insertMs=0, queueMs=0;
    bool ready=false;
};
struct DrivePage {
    physics::Double3 low, high;
    bool ready=false, stale=false;
};
struct DriveLine { physics::Float3 a,b; };
struct DriveSettings {
    physics::BuggyConfig car;
    DriveBudget budget;
    physics::Double3 spawn{0,71,-30};
    float yaw=0;
    int hz=120, catchUp=12;
    bool track=false;
};
enum class DriveAction { None, Play, Simulate, Pause, Step, Stop, Restart, Eject, Record, Replay };
struct DriveFrame {
    physics::BuggyState vehicle;
    DriveStats collision;
    uint64_t tick=0;
    double physicsMs=0, vehicleMs=0, frameCpuMs=0, divergence=0;
    unsigned activeBodies=0;
    bool parked=false, running=false, possessed=false, paused=false, recording=false, replaying=false;
    std::string message;
    std::vector<DrivePage> pages;
    std::vector<DriveLine> triangles;
};
}

