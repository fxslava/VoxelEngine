#pragma once

#include "scene/sceneComponents.h"
#include <imgui.h>
#include <optional>
#include <memory>

namespace compute::svo { class VoxelDataProvider; }

namespace editor {
class EditorScene;
class EditorUndo;
class EditorShortcuts;
class EditorCamera;
class ModelQuery;

// Session-only tool state. The component and its UUID are the only persistent
// data. In particular a pending ray never retains an entt component pointer.
class SplineEditor {
public:
    void initialize(EditorScene* scene, EditorUndo* undo, EditorCamera* camera,
                    ModelQuery& query, EditorShortcuts& shortcuts);
    bool active() const { return editing; }
    bool dragging() const { return gesture.part != Part::None; }
    void editSelected() { if(!editing && target()) toggle(); }
    void finish();
    void cancelDrag() { endDrag(true); }
    static void icon(ImVec2 p, float size, ImU32 color);
    bool toolbar();
    void overlay(DirectX::FXMMATRIX viewProjection, ImVec2 origin, ImVec2 size, bool hovered,
                 float distanceStep=0,float angleStep=0);
    void translate(const DirectX::XMFLOAT4X4& view, const DirectX::XMFLOAT4X4& projection,
                   bool hovered, bool local, float snap);
    ImVec2 tangentHandle() const { return tangentPoint; }
    ImVec2 scalarHandle(unsigned i) const { return i < 3 ? scalarPoints[i] : ImVec2{}; }
    void inspector();
    void route();

private:
    using Spline = core::VoxelSplineComponent;
    using Vec = DirectX::XMFLOAT3;
    enum class Part { None, Knot, Span, Tangent, Width, Height, Roll };
    struct Handle {
        Part part = Part::None;
        uint32_t index = 0;
        float t = .5f;
        ImVec2 axis{};
        float depth = 0;
    };
    void toggle();
    Spline* target();
    void edit(Spline& spline, const Spline& previous, const char* label);
    void place(Vec point, bool move);
    void requestPlacement(bool move);
    void erase(Spline& spline);
    void reverse(Spline& spline);
    void insert(Spline& spline, uint32_t span, float t);
    void endDrag(bool cancel = false);
    void drag(Spline& spline);
    void applyDrag(Spline& spline, Vec offset, ImVec2 mouse);
    Vec pivot(const Spline& spline) const;
    void profile(Spline& spline);
    bool selected(uint32_t i) const;
    uint32_t primary() const { return selection.empty() ? 0 : selection.back(); }

    EditorScene* scene = nullptr;
    EditorUndo* undo = nullptr;
    EditorCamera* camera = nullptr;
    EditorShortcuts* keys = nullptr;
    ModelQuery* query = nullptr;
    bool editing = false;
    bool surface = true;
    uint64_t owner = 0;
    uint64_t generation = 0;
    uint64_t draftVersion = 0;
    std::optional<Vec> draft;
    std::vector<uint32_t> selection;
    Handle hit, gesture;
    bool tangentSelected = false;
    bool translating = false;
    Vec dragOrigin{};
    ImVec2 tangentPoint{}, scalarPoints[3]{};
    ImGuiKey dragKey = ImGuiKey_None;
    std::optional<Spline> before;
    std::weak_ptr<compute::svo::VoxelDataProvider> vistaSource;
    uint64_t vistaHandle = 0;
    ImVec2 origin{}, size{}, press{};
    float profileSnap=0,rollSnap=0;
    DirectX::XMFLOAT4X4 screenToObject{};
};
}
