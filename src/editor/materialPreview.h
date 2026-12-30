#pragma once
#include "material/proceduralAssets.h"
#include <imgui.h>
#include <algorithm>
#include <array>
#include <cmath>

namespace editor::materialPreview {
constexpr int width=272, height=168, atlas=192, quick=96;
struct Camera {
    float yaw=0, pitch=0, azimuth=-.76f, elevation=.67f;
    unsigned shape=0;
    float zoom=1;
    bool operator==(const Camera& v) const {
        return yaw==v.yaw && pitch==v.pitch && azimuth==v.azimuth && elevation==v.elevation && shape==v.shape && zoom==v.zoom;
    }
};
// The UI passes a snapshot of the draft, even when live terrain editing is
// disabled. Only the renderer owns the textures and mutates completion state.
struct Request {
    isolith::materials::Asset asset;
    Camera camera;
    float radius=12;
    bool submitted=false, failed=false;
    ImTextureID image=0;
    int rows=0,frame=0,x=0,y=0,widthPixels=0;
};
inline Request request;
}

namespace editor {
inline void drawMaterialPreview(const isolith::materials::Asset& asset) {
    namespace mp=materialPreview;
    auto& q=mp::request;
    if(q.failed) {
        ImGui::TextDisabled("Material preview unavailable. See editor log.");
        return;
    }
    const auto available=ImGui::GetContentRegionAvail();
    const float w=std::max(1.f,std::min(available.x,
        std::max(100.f,available.y-4*ImGui::GetFrameHeightWithSpacing())*mp::width/mp::height));
    const ImVec2 origin=ImGui::GetCursorScreenPos();
    const ImVec2 size{w,w*mp::height/mp::width};
    const ImVec2 end{origin.x+size.x,origin.y+size.y};
    ImGui::InvisibleButton("##materialSphere",size,
                           ImGuiButtonFlags_MouseButtonLeft|ImGuiButtonFlags_MouseButtonRight);
    if(ImGui::IsItemVisible()) {
        q.submitted=true;
        q.frame=ImGui::GetFrameCount();
        q.x=int(origin.x+size.x*.5f);
        q.y=int(origin.y+size.y*.5f);
        q.widthPixels=int(size.x);
        q.asset=asset;
        auto& c=q.camera;
        if(ImGui::IsItemActive()) {
            const auto delta=ImGui::GetIO().MouseDelta;
            const bool light=ImGui::IsMouseDown(ImGuiMouseButton_Right);
            float& x=light?c.azimuth:c.yaw;
            float& y=light?c.elevation:c.pitch;
            x=std::remainder(x+delta.x*.015f,6.2831853f);
            y=std::clamp(y-delta.y*.015f,-1.56f,1.56f);
        }
        if(ImGui::IsItemHovered()) {
            ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
            c.zoom=std::clamp(c.zoom*std::exp(.13f*ImGui::GetIO().MouseWheel),.35f,4.f);
        }
        ImGui::SetItemTooltip("Drag to rotate, wheel to zoom, right-drag to move the light.");
        auto* draw=ImGui::GetWindowDrawList();
        if(q.image) draw->AddImageRounded(q.image,origin,end,{0,0},{1,1},IM_COL32_WHITE,5);
        else draw->AddRectFilled(origin,end,IM_COL32(45,52,61,255),5);
        if(q.rows<mp::atlas) {

            draw->AddRectFilled({origin.x,end.y-3},{origin.x+w*q.rows/mp::atlas,end.y},
                                ImGui::GetColorU32(ImGuiCol_SliderGrabActive));
        }
    }
    ImGui::PushID("materialPreview");
    int shape=int(q.camera.shape);
    ImGui::SetNextItemWidth(w*.48f);
    if(ImGui::Combo("##shape",&shape,"Sphere\0Cube\0Plane\0")) q.camera.shape=unsigned(shape);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(w*.48f);
    ImGui::SliderFloat("##zoom",&q.camera.zoom,.35f,4.f,"Zoom %.2fx",ImGuiSliderFlags_Logarithmic|ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetNextItemWidth(w*.48f);
    ImGui::SliderAngle("##azimuth",&q.camera.azimuth,-180,180,"Light %.0f deg");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(w*.48f);
    ImGui::SliderAngle("##elevation",&q.camera.elevation,-89,89,"Tilt %.0f deg");
    ImGui::SetNextItemWidth(w*.57f);
    ImGui::SliderFloat("##radius",&q.radius,1.f,64.f,"Radius %.1f",ImGuiSliderFlags_Logarithmic|ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetItemTooltip("Sample radius in generator space, before terrain tiling.");
    ImGui::SameLine();
    if(ImGui::Button("Reset view")) {
        q.camera={};
        q.radius=12;
    }
    ImGui::PopID();
}
}
