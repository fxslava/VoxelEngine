#pragma once
#include "compute/svo/terrainAuthoring.h"

namespace editor {
// Shared by both editors. Only the active settings are captured into a stroke.
// Presets are per mode and per tool because strength units and extra fields vary.
class SculptPalette {
public:
    using Dab = compute::svo::TerrainDab;
    using Tool = compute::svo::TerrainTool;

    Dab brush;
    float spacing = .25f;
    bool voxel = false;
    uint64_t layers[2] = {1, 2};
    int orders[2] = {0, 1};

    void draw();
    void setMode(bool volume);
    bool validTarget() const { return layers[voxel] && layers[0] != layers[1]; }
private:
    struct Settings {
        Dab dab;
        float spacing = .25f;
    };
    struct Bank {
        Bank();
        Settings slots[3];
        Settings current;
        int selected = 1;
    };
    Bank banks[2][8];
    int selected[2] = {};
    void choose(bool volume, int index);
    void load(int slot);
};
}
