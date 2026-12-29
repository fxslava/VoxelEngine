#ifdef VOXEL_DX12_ONLY
#include "editor/panels/fieldPanel.h"
#include "editor/input/sectionReplay.h"
#include "editor/panels/viewportPanel.h"
#include "editor/editorScene.h"
#include "editor/editorCamera.h"
#include "editor/sceneEdits.h"
#include "editor/sculptPath.h"
#include "scene/sceneSerializer.h"
#include <imgui_internal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace editor {
using namespace core::fields;
using namespace compute::svo;
namespace {
constexpr const char* formats[]={"R8_UNORM","R16_UNORM","RGBA8_UNORM","BC1","BC4","BC5","BC7"};
constexpr const char* roles[]={"Scalar","Two channels","Color","Four weights","Vegetation","Colormap"};
constexpr auto accent=IM_COL32(93,220,217,255);
constexpr auto clampInput=ImGuiSliderFlags_AlwaysClamp;
constexpr Point mountain{-105.47f,30.58f,19.53f};
bool color(Role r) { return r==Role::Color || r==Role::Colormap; }
bool compatible(Role r, Format f) {
    if(channels(r)==1) return f==Format::R8 || f==Format::R16 || f==Format::BC4;
    if(f==Format::RGBA8) return true;
    if(r==Role::Pair) return f==Format::BC5;
    return f==Format::BC7 || (color(r) && f==Format::BC1);
}
template<class T>
bool combo(const char* label,T& current,const char* items) {
    int index=int(current);
    if(!ImGui::Combo(label,&index,items)) return false;
    current=T(index);
    return true;
}
void valueControl(const char* label,Value& v,Role role) {
    if(color(role))
        ImGui::ColorEdit4(label,v.data(),ImGuiColorEditFlags_Float|ImGuiColorEditFlags_AlphaBar);
    else {
        constexpr float low=0,high=1;
        ImGui::DragScalarN(label,ImGuiDataType_Float,v.data(),channels(role),.005f,&low,&high,"%.3f",clampInput);
    }
}
Point point(TerrainPoint p) { return {p.x,p.y,p.z}; }
TerrainPoint terrain(Point p) { return {p[0],p[1],p[2]}; }
}

void FieldPanel::failed(const char* fallback) {
    message=library().error();
    if(message.empty()) message=fallback;
}

void FieldPanel::select(Id id) {
    auto& view=overlay();
    const auto d=library().get(id);
    view.selected=d.id;
    view.display=!d.id ? Display::Off : color(d.role) ? Display::RGB : Display::Gray;
    brush.mask=(1u<<channels(d.role))-1;
    brush.radius=std::clamp(brush.radius,d.pitch(),24*d.pitch());
    message.clear();
    placing=false;
}

void FieldPanel::demo(EditorScene& scene,Point hit) {
    if(mountainDemo(hit)) {
        scene.markDirty();
        brush.mode=Mode::Section;
        brush.mask=15;
        message="Mountain layers added. Drag the section offset to inspect.";
    } else failed("Unable to create the Mountain layers.");
    placing=false;
}

void FieldPanel::history(EditorScene& scene,bool redo) {
    if(redo ? painter().redo() : painter().undo()) {
        scene.markDirty();
        message=redo ? "Field stroke redone." : "Field stroke undone.";
    } else message="No field stroke available.";
}

void FieldPanel::properties(EditorScene& scene,const Desc& active) {
    if(!ImGui::BeginPopupModal("Field properties",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return;
    auto& d=draft;
    const bool create=!d.id;
    const bool populated=!create && library().stats(d.id).pages;
    ImGui::PushItemWidth(220);
    char name[256]{},description[4097]{};
    std::snprintf(name,sizeof(name),"%s",d.name.c_str());
    std::snprintf(description,sizeof(description),"%s",d.description.c_str());
    if(ImGui::InputText("Name",name,sizeof(name))) d.name=name;
    if(ImGui::InputText("Description",description,sizeof(description))) d.description=description;
    int role=int(d.role);
    ImGui::BeginDisabled(!create);
    if(ImGui::Combo("Meaning",&role,roles,IM_ARRAYSIZE(roles))) {
        d.role=Role(role);
        d.format=channels(d.role)==1 ? Format::R16 : d.role==Role::Pair ? Format::BC5 :
            color(d.role) ? Format::BC7 : Format::RGBA8;
        d.srgb=false;
        d.fallback={d.role==Role::Vegetation ? .5f : 0.f,0,0,0};
    }
    ImGui::EndDisabled();
    if(ImGui::BeginCombo("GPU format",formats[int(d.format)])) {
        for(int i=0;i<IM_ARRAYSIZE(formats);++i)
            if(compatible(d.role,Format(i)) && ImGui::Selectable(formats[i],int(d.format)==i))
                d.format=Format(i);
        ImGui::EndCombo();
    }
    if(d.format==Format::BC1) ImGui::TextDisabled("BC1 stores binary coverage.");
    if(color(d.role)) ImGui::Checkbox("sRGB storage",&d.srgb);
    combo("Sampling",d.filter,"Nearest\0Trilinear\0");
    ImGui::BeginDisabled(populated);
    ImGui::DragFloat3("Origin",d.origin.data(),.1f,0,0,"%.2f");
    ImGui::DragFloat("Resolution",&d.resolution,.005f,.00001f,100000.f,"%.5f m",clampInput);
    int level=int(d.lod);
    if(ImGui::SliderInt("LOD",&level,0,16,"%d",clampInput)) d.lod=uint32_t(level);
    ImGui::EndDisabled();
    if(populated) ImGui::TextDisabled("Grid fixed while the field contains data.");
    ImGui::TextDisabled("Cell pitch   %.5g m",d.pitch());
    if(d.role==Role::Vegetation) ImGui::TextDisabled("Default 0.5 preserves the source mask.");
    else if(d.role==Role::Colormap) ImGui::TextDisabled("Zero alpha preserves the source color.");
    else valueControl("Default",d.fallback,d.role);
    ImGui::SeparatorText("Page budgets");
    ImGui::InputScalar("RAM",ImGuiDataType_U32,&d.ramPages);
    ImGui::InputScalar("GPU",ImGuiDataType_U32,&d.gpuPages);
    ImGui::InputScalar("Disk",ImGuiDataType_U32,&d.diskPages);
    ImGui::PopItemWidth();
    const bool convert=populated && (d.format!=active.format || d.srgb!=active.srgb);
    if(convert) {
        ImGui::TextDisabled("Runtime conversion can reduce precision.");
        ImGui::Checkbox("Allow lossy runtime conversion",&confirmLoss);
    }
    if(!message.empty()) ImGui::TextWrapped("%s",message.c_str());
    ImGui::BeginDisabled(d.name.empty() || (convert && !confirmLoss));
    if(ImGui::Button(create ? "Create" : "Apply")) {
        const auto id=create ? library().create(d) : library().update(d,confirmLoss) ? d.id : 0;
        if(id) {
            if(create) select(id);
            else brush.radius=std::clamp(brush.radius,d.pitch(),24*d.pitch());
            scene.markDirty();
            message.clear();
            ImGui::CloseCurrentPopup();
        } else failed("Check field settings.");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if(ImGui::Button("Cancel")) { message.clear(); ImGui::CloseCurrentPopup(); }
    ImGui::EndPopup();
}

void FieldPanel::brushControls(const Desc& d,const EditorCamera& camera) {
    auto& view=overlay();
    ImGui::PushItemWidth(-84);
    if(combo("Target",brush.mode,"Surface\0Free volume\0Cross-section\0")) {
        view.section=brush.mode==Mode::Section;
        if(view.section) {
            SectionGizmo::recenter(camera,!explicitAxis);
        }
    }
    if(brush.mode!=Mode::Surface) {
        ImGui::Checkbox("Show 3D brush extent",&sphere);
        sectionReplay().widget(SectionReplay::Sphere);
        ImGui::SetItemTooltip("Draw the full spherical brush, including both sides of the section.");
    }
    if(brush.mode==Mode::Volume) {
        ImGui::DragFloat("Ray depth",&depth,.05f,.01f,100000.f,"%.2f m",clampInput);
        ImGui::SetItemTooltip("Distance from the camera along each ray, even inside solid rock.");
    }
    combo("Operation",brush.op,"Paint / Replace\0Erase to default\0Add\0Subtract\0Smooth\0Fill\0");
    ImGui::DragFloat("Radius",&brush.radius,.05f*d.pitch(),d.pitch()*.5f,24*d.pitch(),"%.3f m",clampInput);
    ImGui::SliderFloat("Strength",&brush.strength,0,1,"%.2f",clampInput);
    ImGui::SliderFloat("Falloff",&brush.falloff,0,1,"%.2f",clampInput);
    ImGui::SliderFloat("Spacing",&brush.spacing,.05f,2.f,"%.2f x",clampInput);
    ImGui::SetItemTooltip("Distance between stamps in brush radii.");
    if(brush.op!=Op::Smooth && brush.op!=Op::Erase)
        valueControl(color(d.role) ? "Linear" : "Value",brush.value,d.role);
    if(channels(d.role)>1) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Channels");
        const char* labels[]={"R","G","B","A"};
        for(int i=0;i<channels(d.role);++i) {
            ImGui::SameLine();
            ImGui::CheckboxFlags(labels[i],&brush.mask,1u<<i);
        }
    }
    if(!brush.mask) ImGui::TextDisabled("Select a channel to paint.");
    if(d.role==Role::Vegetation) ImGui::TextWrapped("0 suppresses grass, 0.5 keeps the source and 1 adds grass.");
    if(d.role==Role::Colormap) ImGui::TextWrapped("Alpha controls the amount of color applied to grass.");
    ImGui::PopItemWidth();
}

void FieldPanel::sectionControls(const Desc& d,const EditorCamera& camera) {
    auto& view=overlay();
    if(ImGui::Checkbox("Cross-section",&view.section)) {
        if(view.section) {
            SectionGizmo::recenter(camera,!explicitAxis);
        }
        brush.mode=view.section ? Mode::Section : Mode::Surface;
    }
    sectionReplay().widget(SectionReplay::Toggle);
    ImGui::SetItemTooltip("Place a section in front of the camera. Drag its cyan handle in the viewport.");
    if(!view.section) {
        if(brush.mode==Mode::Section) brush.mode=Mode::Surface;
        return;
    }
    brush.mode=Mode::Section;
    ImGui::PushItemWidth(-80);
    int axis=view.axis;
    if(ImGui::Combo("Axis",&axis,"X\0Y\0Z\0")) {
        explicitAxis=true;
        view.axis=axis;
        SectionGizmo::recenter(camera,false);
    }
    ImGui::DragFloat("Offset",&view.plane,d.pitch()*.25f,0,0,"%.3f m");
    ImGui::SetItemTooltip("World coordinate. Drag to move the plane or Ctrl-click to enter a value.");
    if(ImGui::SmallButton("- Cell")) view.plane-=d.pitch();
    ImGui::SameLine();
    if(ImGui::SmallButton("+ Cell")) view.plane+=d.pitch();
    if(d.id) {
        ImGui::SameLine();
        if(ImGui::SmallButton("Through field")) {
            auto entries=library().directory(d.id);
            if(entries.empty()) view.plane=d.origin[axis];
            else {
                auto coord=[axis](Key k){return axis==0 ? k.x : axis==1 ? k.y : k.z;};
                auto bounds=std::minmax_element(entries.begin(),entries.end(),
                    [&](const auto& a,const auto& b){return coord(a.key)<coord(b.key);});
                view.plane=d.origin[axis]+(float(coord(bounds.first->key))+float(coord(bounds.second->key))+1)*2*d.pitch();
            }
        }
    }
    if(ImGui::Button("Recenter to camera")) SectionGizmo::recenter(camera,false);
    sectionReplay().widget(SectionReplay::Recenter);
    ImGui::SetItemTooltip("Move the selected axis plane to the camera focus and retain the far side.");
    if(d.id) {
        ImGui::SameLine();
        ImGui::Checkbox("Field only",&view.fieldOnly);
        ImGui::SetItemTooltip("Inspect the raw field, including air and cavities. Disables terrain clipping.");
    } else view.fieldOnly=false;
    ImGui::BeginDisabled(view.fieldOnly);
    ImGui::AlignTextToFramePadding();
    ImGui::Text("Keep %c","XYZ"[axis]);
    ImGui::SameLine();
    if(ImGui::RadioButton("Positive",view.keepPositive)) view.keepPositive=true;
    ImGui::SameLine();
    if(ImGui::RadioButton("Negative",!view.keepPositive)) view.keepPositive=false;
    ImGui::EndDisabled();
    ImGui::PopItemWidth();
}

void FieldPanel::controls(EditorScene& scene,ViewportPanel& viewport,const EditorCamera& camera) {
    auto& data=library();
    auto& view=overlay();
    auto rows=data.list();
    if(!rows.empty() && !data.get(view.selected).id) select(rows.front().id);
    const auto active=data.get(view.selected);
    auto edit=[&](Desc d) {
        draft=std::move(d);
        confirmLoss=false;
        message.clear();
        ImGui::OpenPopup("Field properties");
    };
    if(ImGui::Button("+ New")) {
        Desc d;
        d.name="Field "+std::to_string(rows.size()+1);
        edit(d);
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(!active.id || active.locked);
    if(ImGui::Button("Properties")) edit(active);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!active.id);
    if(ImGui::Button("Duplicate")) {
        std::string name=active.name+" copy";
        for(unsigned n=2;std::any_of(rows.begin(),rows.end(),[&](const auto& d){return d.name==name;});++n)
            name=active.name+" copy "+std::to_string(n);
        if(const auto id=data.duplicate(active.id,name)) {
            select(id);
            scene.markDirty();
        } else failed("Unable to duplicate.");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!active.id || active.locked);
    if(ImGui::Button("Delete")) ImGui::OpenPopup("Delete field?");
    ImGui::EndDisabled();
    properties(scene,active);
    if(ImGui::BeginPopupModal("Delete field?",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("Delete %s and its authored pages?",active.name.c_str());
        ImGui::TextDisabled("Stroke undo cannot recover a deleted field.");
        if(ImGui::Button("Delete")) {
            if(data.remove(active.id)) {
                if(viewport.isFieldMode()) viewport.setFieldMode(false);
                select(0);
                scene.markDirty();
            } else failed("Unable to delete.");
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if(ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if(rows.empty()) {
        ImGui::SeparatorText("No fields");
        ImGui::TextWrapped("Create a field to paint through terrain. Field edits leave the terrain shape intact.");
    } else {
        const float row=ImGui::GetFrameHeightWithSpacing();
        if(ImGui::BeginChild("Fields",{0,row*float(std::min<size_t>(4,rows.size()))+14},ImGuiChildFlags_Borders)) {
            for(auto& d:rows) {
                ImGui::PushID(std::to_string(d.id).c_str());
                bool changed=ImGui::Checkbox("##visible",&d.visible);
                ImGui::SetItemTooltip("Show field");
                ImGui::SameLine();
                ImGui::AlignTextToFramePadding();
                const float width=std::max(20.f,ImGui::GetContentRegionAvail().x-75);
                if(ImGui::Selectable(d.name.c_str(),d.id==view.selected,0,{width,0})) select(d.id);
                ImGui::SetItemTooltip("%s\n%s   %s   L%u\n%s",d.name.c_str(),roles[int(d.role)],
                                      formats[int(d.format)],d.lod,d.description.c_str());
                ImGui::SameLine();
                changed|=ImGui::Checkbox("Lock",&d.locked);
                if(changed) {
                    if(data.update(d)) scene.markDirty();
                    else failed("Unable to change field state.");
                }
                ImGui::PopID();
            }
        }
        ImGui::EndChild();
    }
    const auto d=data.get(view.selected);
    if(!d.id) sectionControls(d,camera);
    if(d.id) {
        const auto stats=data.stats(d.id);
        const auto gpu=residency(d.id);
        ImGui::TextDisabled("%s    %s    L%u    %.4g m",roles[int(d.role)],formats[int(d.format)],d.lod,d.pitch());
        ImGui::SetItemTooltip("ID %llu\n%s",static_cast<unsigned long long>(d.id),d.description.c_str());
        ImGui::PushItemWidth(-80);
        combo("Display",view.display,"Off\0Grayscale (R)\0RGB\0Red\0Green\0Blue\0Alpha\0");
        ImGui::SliderFloat("Opacity",&view.opacity,0,1,"%.2f",clampInput);
        ImGui::Checkbox("Isolate",&view.isolate);
        ImGui::SameLine();
        ImGui::PopItemWidth();
        sectionControls(d,camera);
        ImGui::Separator();
        const bool armed=viewport.isFieldMode() && !placing;
        if(armed) ImGui::PushStyleColor(ImGuiCol_Button,IM_COL32(19,113,112,255));
        ImGui::BeginDisabled(!armed && (d.locked || !d.visible));
        if(ImGui::Button(armed ? "Stop painting" : "Paint field")) {
            placing=false;
            viewport.setFieldMode(!armed);
            if(!armed && view.display==Display::Off) view.display=color(d.role) ? Display::RGB : Display::Gray;
        }
        ImGui::EndDisabled();
        sectionReplay().widget(SectionReplay::Paint);
        if(armed) ImGui::PopStyleColor();
        ImGui::SameLine();
        if(ImGui::Button("Undo")) history(scene,false);
        ImGui::SameLine();
        if(ImGui::Button("Redo")) history(scene,true);
        ImGui::BeginDisabled(d.locked || !d.visible);
        brushControls(d,camera);
        ImGui::EndDisabled();
        ImGui::SeparatorText("Residency");
        ImGui::Text("GPU  %u / %u pages    %u pending",gpu.resident,d.gpuPages,gpu.pending);
        ImGui::ProgressBar(std::min(1.f,float(gpu.resident)/d.gpuPages),{-1,4},"");
        ImGui::TextDisabled("GPU %.2f   RAM %.2f   Disk %.2f MiB",gpu.gpuBytes/1048576.,stats.ramBytes/1048576.,stats.diskBytes/1048576.);
        ImGui::SetItemTooltip("%u pages, %u constant\n%llu uploads, %llu GPU evictions, %llu RAM evictions",
            stats.pages,stats.constants,static_cast<unsigned long long>(gpu.uploads),
            static_cast<unsigned long long>(gpu.evictions),static_cast<unsigned long long>(stats.evictions));
    }
    if(ImGui::CollapsingHeader("Mountain demonstration",rows.empty() || placing ? ImGuiTreeNodeFlags_DefaultOpen : 0)) {
        ImGui::TextWrapped("Add hand-painted rock layers under a surface hit or at the Mountain sample site.");
        if(ImGui::Button(placing ? "Cancel placement" : "Pick surface")) {
            placing=!placing;
            viewport.setFieldMode(placing);
        }
        ImGui::SameLine();
        if(ImGui::Button("Mountain site")) {
            demo(scene,mountain);
            if(viewport.isFieldMode()) viewport.setFieldMode(false);
        }
        ImGui::SetItemTooltip("Use X %.2f, Y %.2f, Z %.2f m",mountain[0],mountain[1],mountain[2]);
    }
    if(!message.empty()) ImGui::TextWrapped("%s",message.c_str());
}

bool FieldPanel::busy() const { return painter().active() || stamping || queued.has_value(); }

void FieldPanel::cancel() {
    if(painter().active()) painter().end(true);
    placing=stamping=false;
    previous.reset();
    queued.reset();
    cursor.reset();
}

void FieldPanel::shutdown() {
    cancel();
    if(query.valid()) query.wait();
    sampler={};
}

bool FieldPanel::preview(Hit& hit,TerrainDab& shape) const {
    if(!cursor) return false;
    hit=*cursor;
    shape.radius=brush.radius;
    shape.hardness=brush.op==Op::Fill ? 1.f : 1-brush.falloff;
    return true;
}

void FieldPanel::send(EditorScene& scene,const Hit& hit) {
    if(placing) { demo(scene,point(hit.point)); return; }
    auto& p=painter();
    if(!p.active()) return;
    if(previous) {
        const float delta=sculpt::distance(previous->point,hit.point);
        if(delta<1.e-6f) return;
        // Never paint a chord across an occlusion or a depth discontinuity.
        if(InspectionPick::capture().crossesHole(previous->point,hit.point) ||
           (brush.mode==Mode::Surface && std::abs(previous->distance-hit.distance)>2*brush.radius))
            p.gap();
    }
    if(!p.move(point(hit.point),point(hit.normal))) {
        cancel();
        failed("Stroke exceeds the edit budget. Reduce the radius or use shorter strokes.");
        return;
    }
    message.clear();
    previous=hit;
}

void FieldPanel::gestures(EditorScene& scene,EditorCamera& camera,ViewportPanel& viewport,
                          EditorShortcuts& keys,const TerrainPanel::Factory& factory) {
    using A=EditorAction;
    auto& p=painter();
    auto& view=overlay();
    const auto d=library().get(view.selected);
    if(keys.consume(A::Cancel) || (!placing && (!d.id || d.locked || !d.visible || !brush.mask))) {
        cancel();
        viewport.setFieldMode(false);
        return;
    }
    if(keys.consume(A::Undo)) {history(scene,false); return;}
    if(keys.consume(A::Redo)) {history(scene,true); return;}
    if(!busy() && !placing) {
        const float step=keys.value(A::IncreaseRadius)-keys.value(A::DecreaseRadius)+keys.value(A::WheelRadius);
        brush.radius=std::clamp(brush.radius*std::pow(1.12f,step),d.pitch()*.5f,d.pitch()*24);
        const float gain=keys.value(A::IncreaseStrength)-keys.value(A::DecreaseStrength)+keys.value(A::WheelStrength);
        brush.strength=std::clamp(brush.strength+.05f*gain,0.f,1.f);
    }
    if(keys.modalActive()) keys.abortModal();
    const bool press=keys.consume(A::Stroke) || keys.consume(A::Invert) || keys.consume(A::TemporarySmooth);
    if(press && !placing) {
        Brush captured=brush;
        if(keys.active(A::TemporarySmooth)) captured.op=Op::Smooth;
        else if(keys.active(A::Invert))
            captured.op=brush.op==Op::Add ? Op::Subtract : brush.op==Op::Subtract ? Op::Add : Op::Erase;
        if(!p.begin(d.id,captured)) { failed("Cannot start this stroke."); return; }
        message.clear();
        previous.reset();
    }

    const auto& io=ImGui::GetIO();
    const auto& v=viewport.state();
    const auto o=viewport.imageOrigin(),s=viewport.imageExtent();
    DirectX::XMFLOAT3 eye{},dir{};
    const bool aim=v.hovered && v.isVisible() && !v.gizmoActive && !io.WantTextInput &&
        !io.MouseDown[1] && !io.MouseDown[2] &&
        camera.screenPointToRay((io.MousePos.x-o.x)*2/s.x-1,1-(io.MousePos.y-o.y)*2/s.y,eye,dir);
    // screenPointToRay returns a near-to-far segment. Depth and the
    // terrain ray marcher both use metres along a unit direction.
    if(aim) {
        DirectX::XMStoreFloat3(&dir,DirectX::XMVector3Normalize(DirectX::XMLoadFloat3(&dir)));
        eye=camera.getPosition();
    }
    const Ray ray{{eye.x,eye.y,eye.z},{dir.x,dir.y,dir.z},camera.getFarPlane(),InspectionPick::capture()};
    if(hover && hover->inspection!=ray.inspection) { cursor.reset(); hover.reset(); }
    const bool surface=placing || brush.mode==Mode::Surface;
    const auto current=editsOf(scene.registry());
    if(!aim) { cursor.reset(); hover.reset(); }
    if(query.valid() && query.wait_for(std::chrono::seconds(0))==std::future_status::ready) {
        const bool stamp=stamping;
        stamping=false;
        const auto result=query.get();
        if(surface && !(result.inspection!=ray.inspection) && source.lock()==current && current && generation==current->contentGeneration() &&
           serial==scene.editVersion()) {
            if(result.state==TerrainRay::Pending) hover.reset();
            if(result.state==TerrainRay::Hit) {
                if(aim) cursor=result.hit;
                if(stamp) {
                    const bool create=placing;
                    send(scene,result.hit);
                    if(create) { viewport.setFieldMode(false); return; }
                }
            } else {
                cursor.reset();
                if(p.active()) {
                    p.gap();
                    previous.reset();
                }
                if(stamp) message=result.state==TerrainRay::Pending ? "Surface pending." : "No surface hit.";
            }
        }
    }
    const bool moved=!hover || hover->origin!=ray.origin || hover->direction!=ray.direction ||
        hover->range!=ray.range || source.lock()!=current || serial!=scene.editVersion() ||
        (current && generation!=current->contentGeneration());
    if(!aim) {
        if(p.active()) p.gap();
    } else if(surface) {
        // Preserve the initial ray even when the pointer is released before
        // a hover query retires. Coalesce motion while GPU sampling catches up.
        if(press || (p.active() && keys.strokeDown() && moved && (!queued || stamping || previous)))
            queued=ray;
    } else {
        const int axis=view.axis;
        const float t=brush.mode==Mode::Volume ? depth :
            std::abs(ray.direction[axis])<1.e-6f ? -1.f : (view.plane-ray.origin[axis])/ray.direction[axis];
        if(t>0 && t<=ray.range) {
            Point pos{},normal{};
            for(int i=0;i<3;++i) pos[i]=ray.origin[i]+t*ray.direction[i];
            if(brush.mode==Mode::Section) {pos[axis]=view.plane; normal[axis]=1;}
            if(ray.inspection.retains(pos)) {
                cursor=Hit{terrain(pos),terrain(normal),t};
                if(p.active() && keys.strokeDown()) send(scene,*cursor);
            } else {
                cursor.reset();
                if(p.active()) p.gap();
            }
        } else {
            cursor.reset();
            if(p.active()) p.gap();
        }
    }

    if(!surface) hover.reset();
    if(surface && !query.valid() && (queued || (aim && moved))) {
        if(!current || !bindEditGrid(current,core::SceneSerializer::voxelSettingsOf(scene.registry()))) {
            message="A terrain grid is required for a surface hit.";
            cancel();
            viewport.setFieldMode(false);
            return;
        }
        if(!sampler || source.lock()!=current || generation!=current->contentGeneration() || serial!=scene.editVersion()) {
            source=current;
            generation=current->contentGeneration();
            serial=scene.editVersion();
            sampler=factory(true);
        }
        if(!sampler) {cancel(); message="Surface sampling unavailable."; viewport.setFieldMode(false); return;}
        const auto next=queued.value_or(ray);
        hover=next;
        stamping=queued.has_value();
        queued.reset();
        query=std::async(std::launch::async,[next,current,sample=sampler]{
            Pick result{};
            result.inspection=next.inspection;
            result.state=next.inspection.cast(current->terrain().grid(),sample,terrain(next.origin),
                                        terrain(next.direction),next.range,result.hit,true);
            return result;
        });
    }
    if(p.active() && !keys.strokeDown() && !queued && !stamping) {
        if(p.end()) scene.markDirty();
        previous.reset();
    }
    if(v.isVisible()) {
        auto* window=ImGui::FindWindowByName("Viewport");
        if(!window) return;
        auto* draw=window->DrawList;
        const std::string label=placing ? "Pick a surface for Mountain layers" :
            (brush.mode==Mode::Section ? "Section   /   " : surface ? "Surface   /   " : "Volume   /   ")+d.name;
        const auto size=ImGui::CalcTextSize(label.c_str());
        draw->PushClipRect(o,{o.x+s.x,o.y+s.y},true);
        const ImVec2 origin{o.x+12,o.y+s.y-size.y-26};
        draw->AddRectFilled(origin,{origin.x+size.x+20,origin.y+size.y+12},IM_COL32(19,31,34,234),5);
        draw->AddText({origin.x+10,origin.y+6},accent,label.c_str());
        draw->PopClipRect();
    }
}

void FieldPanel::draw(EditorScene& scene,EditorCamera& camera,ViewportPanel& viewport,EditorShortcuts& keys,
                      const TerrainPanel::Factory& factory,bool terrainBusy) {
    if(!initialized) {
        const auto* show=std::getenv("ISOLITH_FIELDS_PANEL");
        if(show && *show=='1') viewport.showFields=true;
        initialized=true;
    }
    const bool blocked=scene.fileBusy() || terrainBusy;
    if(viewport.showFields) {
        const auto* main=ImGui::GetMainViewport();
        if(!opened) {
            ImGui::SetNextWindowFocus();
            ImGui::SetNextWindowSize({362,std::min(688.f,main->WorkSize.y-76)},ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowPos({main->WorkPos.x+std::max(14.f,main->WorkSize.x-382.f),main->WorkPos.y+62},ImGuiCond_FirstUseEver);
        }
        ImGui::SetNextWindowSizeConstraints({300,190},{FLT_MAX,FLT_MAX});
        ImGui::PushStyleColor(ImGuiCol_TabSelectedOverline,accent);
        ImGui::PushStyleColor(ImGuiCol_CheckMark,accent);
        ImGui::PushStyleColor(ImGuiCol_SliderGrab,accent);
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram,accent);
        if(ImGui::Begin("Voxel Masks",&viewport.showFields)) {
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{5,3});
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{5,5});
            ImGui::BeginDisabled(blocked || busy() || viewport.sectionGizmo.dragging());
            controls(scene,viewport,camera);
            ImGui::EndDisabled();
            ImGui::PopStyleVar(2);
        }
        ImGui::End();
        ImGui::PopStyleColor(4);
    }
    if(opened && !viewport.showFields) {
        if(viewport.isFieldMode()) viewport.setFieldMode(false);
        overlay().display=Display::Off;
        overlay().section=false;
    }
    opened=viewport.showFields;
    if(!viewport.isFieldMode() || blocked) {
        if(busy() || placing || cursor) cancel();
        sampler={};
        source.reset();
        hover.reset();
        return;
    }
    try { gestures(scene,camera,viewport,keys,factory); }
    catch(const std::exception& e) { cancel(); message=e.what(); viewport.setFieldMode(false); }
}
}
#endif
