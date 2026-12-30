#pragma once
#include "editor/brushAlphas.h"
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
        return {&dab.strength, .01f, metres ? 20.f : dab.tool == Tool::ClayBuild ? 10.f : 1.f, "Strength",
                metres ? (stamp ? " m" : " m/s") : (stamp ? "" : " /s")};
    }

    void begin(Action action, Dab& dab, bool voxel) {
        begin(parameter(action,dab,voxel));
    }
    void begin(Parameter param) {
        finish(false);
        field = param;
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
    template<class ParameterFor>
    static void steps(EditorShortcuts& keys,ParameterFor parameterFor) {
        auto amount=[&](Action action) { return keys.consume(action)?keys.value(action):0.f; };
        auto apply=[&](Action action,float delta) {
            if(!delta) return;
            BrushAdjustment edit;
            edit.begin(parameterFor(action));
            edit.move(12.f*delta);
            edit.finish(true);
        };
        apply(Action::AdjustRadius,amount(Action::IncreaseRadius)-amount(Action::DecreaseRadius)+amount(Action::WheelRadius));
        apply(Action::AdjustStrength,amount(Action::IncreaseStrength)-amount(Action::DecreaseStrength)+amount(Action::WheelStrength));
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

    SculptPalette();
    explicit SculptPalette(std::filesystem::path profile);
    bool savePreset();
    std::string workspaceState() const;
    void restoreWorkspace(const std::string&);
    bool importAlpha(const std::filesystem::path& path);
    bool removeAlpha();
    size_t maskCount() const { return alphas.size(); }
    const Alpha& maskAt(size_t i) const { return alphas.at(i).mask; }
    std::string maskName(const Alpha& mask) const {
        for(const auto& item:alphas) if(item.mask==mask) return item.id;
        return alphas.front().id;
    }
    Alpha maskNamed(const std::string& id) const {
        for(const auto& item:alphas) if(item.id==id) return item.mask;
        return {};
    }
    const std::string& profileMessage() const { return feedback; }

    Dab brush;
    float spacing = .25f;
    bool voxel = false;

    bool draw(const EditorShortcuts& keys);
    bool quickTools(const EditorShortcuts&,bool active);
    void handleCommands(EditorShortcuts& keys);
    std::string toolId() const;
    const char* normalModeName() const;
    bool normalLocked() const { return brush.projection.alignment != Alignment::Live; }
    void setMode(bool volume);
private:
    using Alignment = compute::svo::BrushAlignment;
    Alignment locked = Alignment::Averaged;
    void setAlignment(Alignment mode);
    void drawAlphas();

    struct Tile {
        static constexpr int side = 24;
        Alpha mask;
        std::string id;
        std::array<unsigned char, side*side> thumbnail{};
        Tile(Alpha mask, std::string id);
    };
    std::vector<Tile> alphas;
    std::filesystem::path profile;
    std::string feedback;
    bool readOnly = false;
    bool persist(const Alpha& removed = {});
    void restore();
    void addCustom(const std::filesystem::path& name);
    static std::string toolKey(bool volume, int index);
    static int count(bool volume) { return volume ? 9 : 8; }
    struct Settings {
        Dab dab;
        float spacing = .25f;
    };
    struct Bank {
        Bank();
        Settings slots[3];
        Settings current;
        int selected = 1, saved = -1;
    };
    Bank banks[2][9];
    int selected[2] = {};
    void choose(bool volume, int index);
    void load(int slot);
};
}
