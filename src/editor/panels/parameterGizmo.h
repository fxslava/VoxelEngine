#pragma once
#include <DirectXMath.h>
#include <imgui.h>
#include <memory>

namespace editor {
class EditorScene;
class EditorUndo;

class ParameterGizmo {
    struct Drag;
    std::shared_ptr<Drag> drag;
    ImVec2 probe{};
    bool waitForRelease=false;
public:
    bool dragging() const { return drag || waitForRelease; }
    void cancel(EditorScene&);
    bool draw(EditorScene&,EditorUndo&,DirectX::FXMMATRIX viewProjection,
              ImVec2 origin,ImVec2 size,bool hover,bool local,float step);
    // Location sampled by the opt-in editor input test on the previous tick.
    ImVec2 replayTarget() const { return probe; }
};
}
