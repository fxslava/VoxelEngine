#pragma once

#include "editor/driveTypes.h"
#include <fstream>
#include <filesystem>

namespace editor {
// Timestamp zero is the first input after a cold spawn. The associated pose
// is the completed fixed step, before rendering or interpolation.
class DriveTape {
public:
    DriveTape() = default;
    explicit DriveTape(const std::filesystem::path& file) : path(file) {}
    bool record(const DriveSettings&, const std::string& scene);
    bool replay(DriveSettings&, const std::string& scene);
    void close();
    physics::DriveInput input(uint64_t tick, physics::DriveInput live);
    void sample(const DriveFrame&);
    double divergence() const { return peakMetres; }
    bool ended() const { return finished; }
    bool failed() const { return error; }
private:
    bool readTick();
    std::filesystem::path path="vehicle-replay.jsonl";
    std::ifstream source;
    std::ofstream sink;
    physics::DriveInput controls{};
    physics::Double3 reference{};
    uint64_t nextTick=0;
    double peakMetres=0;
    bool finished=false, error=false;
};

physics::DriveInput routeInput(const std::string& route, double seconds);
}
