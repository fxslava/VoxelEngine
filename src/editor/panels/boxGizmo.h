#pragma once
#ifdef VOXEL_DX12_ONLY
#include "core/fields.h"
#include <DirectXMath.h>
#include <imgui.h>

namespace editor {
class EditorCamera;
class ModelQuery;
class EditorScene;

// Faces are paired in world order: -X, +X, -Y, +Y, -Z, +Z.
// Only transient pointer state lives here. The bounds survive camera changes.
class BoxGizmo {
public:
    void toggle(const EditorCamera&);
    void focusTerrain(EditorScene&,ModelQuery&,const EditorCamera&);
    void controls(const EditorCamera&);
    bool draw(const DirectX::XMMATRIX& view,const DirectX::XMMATRIX& projection,
              ImVec2 origin,ImVec2 size,bool interactive,ImVec2 sectionAxis);
    void reset() {
        const auto serial=placement+1;
        *this={};
        placement=serial;
    }
    bool dragging() const { return held>=0; }
    int activeFace() const { return held; }
    ImVec2 center(int i) const { return grips[i].target; }
    ImVec2 direction(int i) const { return grips[i].direction; }
private:
    struct Grip {
        ImVec2 center{},target{},direction{};
        float metresPerPixel=0;
        bool depth=false;
    };
    Grip grips[6]{}, captured{};
    core::fields::WorldBounds start{};
    int held=-1;
    ImVec2 press{};
    bool cancelled=false, pendingFocus=false;
    uint64_t placement=0;
};
}
#endif
