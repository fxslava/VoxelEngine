#ifdef VOXEL_DX12_ONLY
#include "editor/input/sectionReplay.h"
#include "editor/editorRenderer.h"
#include "editor/panels/viewportPanel.h"
#include "editor/editorCamera.h"
#include "core/fields.h"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace editor {
SectionReplay& sectionReplay() {
    static SectionReplay replay;
    return replay;
}
void SectionReplay::start() {
    const auto* path=std::getenv("ISOLITH_SECTION_INPUT_TRACE");
    if(!path || !*path) return;
    trace.open(path);
    if(!trace) throw std::runtime_error("Cannot open section replay trace");
    trace.precision(9);
    trace<<"frame,mx,my,left,right,hover,captured,drag,section,axis,offset,anchor_x,anchor_y,anchor_z,"
           "eye_x,eye_y,eye_z,yaw,pitch,armed,stroke,revision,pages\n";
}
void SectionReplay::widget(Widget id) {
    if(!enabled()) return;
    const auto a=ImGui::GetItemRectMin(),b=ImGui::GetItemRectMax();
    targets[id]={(a.x+b.x)*.5f,(a.y+b.y)*.5f};
}

void SectionReplay::input(uint64_t n,EditorRenderer& renderer,ViewportPanel& viewport) {
    if(n==1) viewport.showFields=true;
    const int f=int(n);
    const auto o=viewport.imageOrigin(), s=viewport.imageExtent();
    ImVec2 pos{o.x+s.x*.5f,o.y+s.y*.5f};
    bool left=false,right=false;
    if(f<24 || (f>=117 && f<=123)) {
        pos=targets[Toggle];
        left=f==20 || f==120;
    } else if(f<32) {
        pos=targets[Paint];
        left=f==28;
    } else if(f<36) {
        pos=targets[Sphere];
        left=f==33;
    } else if(f<76) {
        const int start=f<55 ? 38 : 58;
        const float distance=(start==38 ? 1.f : -1.f)*std::clamp(f-start,0,13)*3.f;
        const auto axis=viewport.sectionGizmo.direction();
        pos.x+=axis.x*distance;
        pos.y+=axis.y*distance;
        left=f>=start && f<start+14;
    } else if(f<96) {
        // Cross the handle during a live stroke. It must not steal ownership.
        pos.x+=(std::clamp(f-78,0,13)-6.5f)*14.f;
        pos.y+=6.f;
        left=f>=78 && f<92;
    } else if(f<110) {
        pos.x+=std::clamp(f-98,0,8)*10.f;
        pos.y+=70.f;
        right=f>=98 && f<107;
    } else if(f<117) {
        pos=targets[Recenter];
        left=f==113;
    }
    renderer.replayMouse(pos,left,false,false,right);
}

void SectionReplay::sample(uint64_t n,const ViewportPanel& viewport,const EditorCamera& camera) {
    using namespace core::fields;
    const auto& io=ImGui::GetIO();
    const auto& state=viewport.state();
    const auto& view=overlay();
    const auto anchor=viewport.sectionGizmo.anchor();
    const auto eye=camera.getPosition();
    const auto stats=library().stats(view.selected);
    trace<<n<<','<<io.MousePos.x<<','<<io.MousePos.y<<','<<io.MouseDown[0]<<','<<io.MouseDown[1]
         <<','<<state.hovered<<','<<state.gizmoActive<<','<<viewport.sectionGizmo.dragging()
         <<','<<view.section<<','<<view.axis<<','<<view.plane
         <<','<<anchor[0]<<','<<anchor[1]<<','<<anchor[2]
         <<','<<eye.x<<','<<eye.y<<','<<eye.z<<','<<camera.getYaw()<<','<<camera.getPitch()
         <<','<<viewport.isFieldMode()<<','<<painter().active()<<','<<stats.revision<<','<<stats.pages<<'\n';
    trace.flush();
}
}
#endif
