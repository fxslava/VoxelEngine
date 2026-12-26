#pragma once
#include "compute/svo/terrainAuthoring.h"
#include "editor/input/editorShortcuts.h"
#include <algorithm>
#include <cmath>
#include <string>

namespace editor {
// A modal transaction borrows exactly one live palette field. Parameter ranges
// and units also drive the sliders, wheel increments and viewport readout.
class BrushAdjustment {
    using Dab = compute::svo::TerrainDab;
    using Action = EditorAction;
public:
    struct Parameter {
        float* value{};
        float minimum{}, maximum{};
        const char* name{};
        const char* unit{};
    };

    static Parameter parameter(Action action, Dab& dab, bool voxel) {
        using Tool = compute::svo::TerrainTool;
        if(action == Action::AdjustRadius) return {&dab.radius, .05f, 500.f, "Radius", " m"};
        if(action == Action::AdjustHardness) return {&dab.hardness, 0.f, 1.f, "Hardness", ""};
        if(action != Action::AdjustStrength) return {};
        const bool stamp = dab.tool == Tool::Stamp;
        const bool metres = !voxel && (dab.tool == Tool::Raise || dab.tool == Tool::Lower ||
                                        dab.tool == Tool::Noise || stamp);
        return {&dab.strength, .01f, metres ? 20.f : 1.f, "Strength",
                metres ? (stamp ? " m" : " m/s") : (stamp ? "" : " /s")};
    }

    void begin(Action action, Dab& dab, bool voxel) {
        finish(false);
        field = parameter(action, dab, voxel);
        if(active()) original = *field.value;
    }
    bool active() const { return field.value != nullptr; }
    const Parameter& current() const { return field; }
    void move(float pixels) {
        if(!active() || !std::isfinite(pixels)) return;
        // One octave per 96 px for positive ranges. Hardness includes zero.
        const float value = field.minimum > 0 ? *field.value * std::exp2(pixels / 96.f)
                                              : *field.value + pixels / 200.f;
        *field.value = std::clamp(value, field.minimum, field.maximum);
    }
    void finish(bool confirm) {
        if(active() && !confirm) *field.value = original;
        field = {};
    }
    static void step(Action action, Dab& dab, bool voxel, float amount) {
        BrushAdjustment edit;
        edit.begin(action, dab, voxel);
        edit.move(12.f * amount);
        edit.finish(true);
    }
private:
    Parameter field;
    float original{};
};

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

    void draw(const EditorShortcuts& keys);
    void handleCommands(EditorShortcuts& keys);
    std::string toolId() const;
    const char* normalModeName() const;
    bool normalLocked() const { return lockNormal; }
    void setMode(bool volume);
    bool validTarget() const { return layers[voxel] && layers[0] != layers[1]; }
private:
    // Independent of the terrain worker. The direction solver will consume
    // these preferences when it becomes available.
    bool lockNormal = true;
    int normalMode = 1;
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
