#include "editor/vegetationAsset.h"
#include "editor/fileDialog.h"
#include "scene/uuid.h"
#include <imgui.h>
#include <algorithm>
#include <cmath>

namespace editor::flora {
namespace {
struct State {
    Document d;
    bool visible=false, dirty=true, baked=false;
    int level=0,mode=3,views=8,view=0,channel=0;
    float yaw=0;
    Model preview;
    std::string message;
    void change() {
        dirty=true;
        baked=false;
        message.clear();
    }
    void invalidateBake() {
        d.asset.billboard={};
        d.asset.mode=0;
        change();
    }
} panel;

void show(Document d) {
    panel={};
    panel.visible=true;
    if(d.asset.mode) {
        panel.mode=int(d.asset.mode);
        panel.views=int(d.asset.views);
    }
    panel.d=std::move(d);
}
fs::path choose() {
    return fs::u8path(openFileDialog(ImGui::GetMainViewport()->PlatformHandleRaw,"Assign static mesh",
        "Static Mesh\0*.obj;*.isomesh\0"));
}
// Display a bounded thumbnail of the GPU targets. ImGui owns the frame's
// vertices, so closing the inspector cannot invalidate a queued texture.
void preview(const Model& m,int view,int channel) {
    constexpr int n=104;
    const auto p=ImGui::GetCursorScreenPos();
    float side=std::clamp(ImGui::GetContentRegionAvail().x,100.f,320.f);
    auto* list=ImGui::GetWindowDrawList();
    list->AddRectFilled(p,{p.x+side,p.y+side},IM_COL32(33,39,42,255),5);
    float pitch=side/n;
    for(int y=0;y<n;y++) for(int x=0;x<n;x++) {
        unsigned i=((2*y+1)*m.height/(2*n))*m.width+(2*x+1)*m.height/(2*n)+view*m.height;
        uint32_t c=m.albedo[i];
        if(!(c>>24)) continue;
        auto srgb=[](uint32_t v){return int(std::pow((v&255)/255.f,1/2.2f)*255);};
        auto normal=m.normalTint[i];
        if(!channel) c=IM_COL32(srgb(c),srgb(c>>8),srgb(c>>16),c>>24);
        else if(channel==1) c=normal|0xff000000u;
        else {
            auto a=channel==2 ? normal>>24 : channel==3 ? uint32_t(255*std::clamp(m.depth[i],0.f,1.f)) : c>>24;
            c=IM_COL32(a,a,a,255);
        }
        list->AddRectFilled({p.x+x*pitch,p.y+y*pitch},{p.x+(x+1)*pitch,p.y+(y+1)*pitch},c);
    }
    ImGui::Dummy({side,side});
}

void draw() {
    auto& d=panel.d;
    auto& a=d.asset;
    char name[257]{};
    std::snprintf(name,sizeof(name),"%s",a.name.c_str());
    if(ImGui::InputText("Name",name,sizeof(name))) a.name=name;
    ImGui::TextDisabled("%s",a.uri.c_str());
    if(ImGui::Combo("Preview LOD",&panel.level,"Near\0Middle\0Far\0")) panel.change();
    if(a.mode) {
        ImGui::Checkbox("Show baked atlas",&panel.baked);
        if(panel.baked && a.views>1) ImGui::SliderInt("View",&panel.view,0,int(a.views)-1);
    }
    if(!panel.baked) {
        if(ImGui::SliderAngle("Orbit",&panel.yaw,0,360)) panel.dirty=true;
        if(panel.dirty) {
            auto snapshot=transform(d);
            int level=panel.level;
            while(level && snapshot.lod[level].vertices.empty()) --level;
            panel.preview=rasterize(snapshot.lod[level],104,1,panel.yaw,a.cutoff,false);
            panel.dirty=false;
        }
    }
    ImGui::Combo("Channel",&panel.channel,"Albedo\0Normals\0Tint weight\0Depth\0Coverage\0");
    if(panel.baked) preview(a.billboard,std::clamp(panel.view,0,int(a.views)-1),panel.channel);
    else preview(panel.preview,0,panel.channel);
    ImGui::SeparatorText("Mesh assignments");
    for(int i=0;i<3;i++) {
        ImGui::PushID(i);
        if(ImGui::Button("Assign...")) {
            auto path=choose();
            if(!path.empty()) {
                assign(d,i,path);
                panel.level=i;
                panel.change();
            }
        }
        ImGui::SameLine();
        ImGui::Text("LOD %d   %zu tris   %s",i,a.lod[i].vertices.size()/3,
            d.sources[i].empty()?"Use previous":d.sources[i].c_str());
        if(i && !a.lod[i].vertices.empty()) {
            ImGui::SameLine();
            if(ImGui::SmallButton("Clear")) { a.lod[i]={}; d.sources[i].clear(); panel.change(); }
        }
        ImGui::PopID();
    }
    ImGui::TextWrapped("A matching PNG supplies cutout albedo. A matching JSON can supply per-vertex tint and RGB.");
    if(ImGui::CollapsingHeader("Pivot and placement",ImGuiTreeNodeFlags_DefaultOpen)) {
        bool stale=ImGui::DragFloat3("Pivot (m)",&d.pivot.x,.005f);
        stale|=ImGui::DragFloat3("Offset (m)",&d.offset.x,.005f);
        stale|=ImGui::DragFloat3("Rotation (deg)",&d.rotation.x,.5f,-360,360);
        stale|=ImGui::DragFloat("Pre-scale",&d.scale,.005f,.001f,1000);
        stale|=ImGui::SliderFloat("Tint weights",&d.tint,0,1);
        stale|=ImGui::SliderFloat("Alpha cutoff",&a.cutoff,.01f,1);
        if(stale) panel.invalidateBake();
        ImGui::SliderFloat("Terrain color",&a.inheritance,0,1);
        ImGui::SliderFloat("Align to surface",&a.align,0,1);
        ImGui::DragFloatRange2("Scale",&a.scaleMin,&a.scaleMax,.01f,.01f,100);
        ImGui::DragFloatRange2("Yaw (deg)",&a.yawMin,&a.yawMax,1,-360,360);
        ImGui::InputScalar("Seed",ImGuiDataType_U32,&a.seed);
    }
    ImGui::SeparatorText("GPU billboard baker");
    ImGui::Combo("Representation",&panel.mode,"Mesh only\0Camera facing\0Crossed cards\0Multi-view atlas\0");
    if(panel.mode) {
        ImGui::SliderInt("Pixels per view",&d.resolution,32,512);
        if(panel.mode==3) ImGui::SliderInt("Yaw directions",&panel.views,2,16);
        if(ImGui::Button("Bake from LOD 0")) {
            int views=panel.mode==3?panel.views:1;
            auto baked=rasterize(transform(d).lod[0],d.resolution,views,0,a.cutoff,panel.mode==2);
            a.billboard=std::move(baked);
            a.mode=panel.mode; a.views=views;
            panel.baked=true; panel.view=0;
            panel.message="Baked. Save to publish the atlas.";
        }
        if(a.mode) ImGui::TextDisabled("Current bake   %u x %u   %u view(s)",a.billboard.width,a.billboard.height,a.views);
    } else if(a.mode) panel.invalidateBake();
    ImGui::Separator();
    if(ImGui::Button("Save Distribution Asset")) {
        publish(d);
        panel.message="Saved to the distribution library.";
    }
    ImGui::SameLine();
    if(ImGui::Button("Duplicate")) {
        auto copy=d;
        copy.asset.uri="dist://"+core::uuidToString(core::makeUUID());
        copy.asset.name+=" copy";
        publish(copy);
        show(std::move(copy));
    }
}
}
void inspect(const std::string& uri) {show(library().at(uri));}
void inspect(const geometry::Mesh& mesh) {
    try {show(fromStatic(mesh));}
    catch(const std::exception& e) {show({}); panel.message=e.what();}
}
void open() {
    auto path=choose();
    if(path.empty()) return;
    try {
        Document d;
        d.asset.uri="dist://"+core::uuidToString(core::makeUUID());
        d.asset.name=path.stem().u8string();
        assign(d,0,path);
        show(std::move(d));
    } catch(const std::exception& e) {show({});panel.message=e.what();}
}
void drawInspector() {
    if(!panel.visible) return;
    ImGui::SetNextWindowSize({470,800},ImGuiCond_FirstUseEver);
    if(ImGui::Begin("Distribution Asset",&panel.visible)) {
        try { if(!panel.d.asset.uri.empty()) draw(); }
        catch(const std::exception& e) {panel.message=e.what();}
        if(!panel.message.empty()) ImGui::TextWrapped("%s",panel.message.c_str());
    }
    ImGui::End();
}
}

