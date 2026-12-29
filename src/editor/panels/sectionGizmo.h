#pragma once
#ifdef VOXEL_DX12_ONLY
#include "core/fields.h"
#include <DirectXMath.h>
#include <imgui.h>

namespace editor {
class EditorCamera;

// Manipulation belongs to the viewport. It must own the press before the
// shortcut router can give that same mouse button to a sculpt or field stroke.
class SectionGizmo {
public:
    static void recenter(const EditorCamera&,bool chooseAxis);
    bool draw(const DirectX::XMMATRIX& view,const DirectX::XMMATRIX& projection,
              ImVec2 origin,ImVec2 size,bool interactive);
    void reset() { *this={}; }
    bool dragging() const { return held; }
    ImVec2 direction() const { return handle.direction; }
    core::fields::Point anchor() const { return current; }
private:
    struct Reference {
        core::fields::Point anchor{};
        ImVec2 direction{}, mouse{};
        float metresPerPixel=0;
        int axis=2;
        bool endOn=false, proxy=false;
    };
    Reference handle;
    core::fields::Point current{};
    bool held=false, cancelled=false;
};
}
#endif
