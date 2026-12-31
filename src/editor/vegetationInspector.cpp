#include "editor/panels/collectionLayout.h"
#include "editor/vegetationAsset.h"
#include "editor/fileDialog.h"
#include "editor/panels/assetBrowser.h"
#include "scene/uuid.h"
#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <future>

namespace editor::flora {
namespace {
namespace optics {
struct float4 { float x,y,z,w; };
float saturate(float x) { return std::clamp(x,0.f,1.f); }
// Evaluate the actual runtime model in the inspector.
#include "shaders/vistaOptics.hlsli"
}
struct State {
    Document d, original;
    std::unique_ptr<Document> previous;
    bool redo=false, applyWhenReady=false;
    std::future<Document> pending;
    std::shared_ptr<std::atomic<bool>> cancel;
    bool visible=false, dirty=true, baked=false;
    int level=0,mode=3,views=8,view=0,channel=0;
    float yaw=0, ground[3]={.38f,.32f,.25f};
    int topChannel=2,mip=0;
    float lightElevation=.45f,lightAzimuth=0,eyeElevation=.28f,eyeAzimuth=3.14f;
    bool patchDirty=true;
    Model patchView;
    Model preview;
    std::string message;
    void change() {
        dirty=patchDirty=true;
        baked=false;
        message.clear();
    }
    void invalidateBake() {
        d.asset.footprint={};
        d.asset.billboard={};
        d.asset.mode=0;
        change();
    }
} panel;

void show(Document d) {
    if(panel.cancel) panel.cancel->store(true);
    panel={};
    panel.visible=true;
    panel.mode=int(d.asset.mode);
    if(d.asset.mode==3) panel.views=int(d.asset.views);
    panel.original=d;
    panel.d=std::move(d);
}
// Keep all D3D11 use on the editor thread. The expensive visibility and
// palette passes own an isolated draft, and only a successful Apply can
// replace a library snapshot. Cancellation also wins after the final row.
void updateAtlas(Document& d) {
    auto& a=d.asset;
    int views=panel.mode==3 ? panel.views : 1;
    if(!panel.mode) { a.mode=0; a.views=1; a.billboard={}; return; }
    if(int(a.mode)==panel.mode && int(a.views)==views && int(a.billboard.height)==d.resolution) return;
    a.billboard=rasterize(transform(d).lod[0],d.resolution,views,0,a.cutoff,panel.mode==2);
    a.mode=panel.mode;
    a.views=views;
}
void beginBake(bool apply) {
    auto next=panel.d;
    updateAtlas(next);
    prepareFootprint(next);
    panel.applyWhenReady=apply;
    panel.cancel=std::make_shared<std::atomic<bool>>(false);
    panel.pending=std::async(std::launch::async,[doc=std::move(next),stop=panel.cancel]() mutable {
        finishFootprint(doc,stop.get());
        return std::move(doc);
    });
    panel.message.clear();
}
void advanceBake() {
    ImGui::TextUnformatted("Filtering visibility, roughness and palette...");
    if(ImGui::Button("Cancel bake")) panel.cancel->store(true);
    if(panel.pending.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return;
    auto next=panel.pending.get();
    if(panel.cancel->load()) { panel.message="Vista bake cancelled."; return; }
    if(panel.applyWhenReady) {
        auto it=library().find(next.asset.uri);
        auto old=it==library().end() ? nullptr : std::make_unique<Document>(it->second);
        publish(next);
        panel.original=next;
        panel.previous=std::move(old);
        panel.redo=false;
        panel.message="Applied to the distribution library.";
    } else panel.message="Bake ready in this draft. Apply to publish.";
    panel.d=std::move(next);
    panel.mip=0;
    panel.patchDirty=panel.dirty=true;
}
void history(bool undo) {
    auto old=std::move(panel.previous);
    bool redo=panel.redo;
    if(undo) {
        try { publish(*old); }
        catch(...) { panel.previous=std::move(old); throw; }
        auto prior=std::make_unique<Document>(std::move(panel.original));
        show(library().at(old->asset.uri));
        panel.previous=std::move(prior);
        panel.redo=!redo;
    } else {
        show(std::move(panel.original));
        panel.previous=std::move(old);
        panel.redo=redo;
    }
}
fs::path choose() {
    return fs::u8path(openFileDialog(ImGui::GetMainViewport()->PlatformHandleRaw,"Assign static mesh",
        "Static Mesh\0*.obj;*.isomesh\0"));
}
// Display a bounded thumbnail of the GPU targets. ImGui owns the frame's
// vertices, so closing the inspector cannot invalidate a queued texture.
void preview(const Model& m,int view,int channel,int n=88) {
    const auto p=ImGui::GetCursorScreenPos();
    float side=std::clamp(ImGui::GetContentRegionAvail().x,100.f,320.f);
    auto* list=ImGui::GetWindowDrawList();
    list->AddRectFilled(p,{p.x+side,p.y+side},IM_COL32(33,39,42,255),5);
    // Each atlas column is square in texture space. Restore the fitted
    // physical aspect ratio before displaying it.
    float w=std::abs(m.vertices[1].x-m.vertices[0].x);
    float h=std::abs(m.vertices[2].y-m.vertices[0].y);
    float scale=side/std::max({.0001f,w,h});
    const ImVec2 origin{p.x+.5f*(side-w*scale),p.y+.5f*(side-h*scale)};
    float dx=w*scale/n,dy=h*scale/n;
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
        list->AddRectFilled({origin.x+x*dx,origin.y+y*dy},{origin.x+(x+1)*dx,origin.y+(y+1)*dy},c);
    }
    ImGui::Dummy({side,side});
}

// Small deterministic palette study. Smoothly interpolate weighted samples
// on a local lattice. Scene masks and neighboring species only exist in-world.
std::array<float,3> samplePalette(const Footprint& f,float x,float y) {
    if(f.palette.empty()) return f.stats.meanAlbedo;
    float u=x-std::floor(x),v=y-std::floor(y);
    u=u*u*(3-2*u); v=v*v*(3-2*v);
    std::array<float,3> rgb{};
    for(unsigned i=0;i<4;i++) {
        unsigned word=(unsigned(x)+(i&1))*0x9e3779b9u^(unsigned(y)+(i>>1))*0x85ebca6bu^panel.d.recipe.seed;
        word^=word>>16; word*=0x7feb352du; word^=word>>15;
        word*=0x846ca68bu; word^=word>>16;
        float q=float(word>>8)/16777216.f;
        auto chosen=&f.palette.back();
        for(auto& c:f.palette) if((q-=c[3])<0) { chosen=&c; break; }
        float weight=(i&1?u:1-u)*(i&2?v:1-v);
        for(int k=0;k<3;k++) rgb[k]+=weight*(*chosen)[k];
    }
    return rgb;
}
void displayTop(const Footprint& f) {
    auto& mip=f.mips.at(panel.mip);
    float side=std::clamp(ImGui::GetContentRegionAvail().x,100.f,320.f);
    const float scale=side/std::max(f.width,f.depth);
    const float w=scale*f.width,h=scale*f.depth;
    // Keep both previews below the 16-bit ImDrawIdx limit. Restore the
    // physical X/Z aspect in the display even though the map is square.
    const uint32_t n=std::min(mip.width,64u);
    auto p=ImGui::GetCursorScreenPos();
    auto* list=ImGui::GetWindowDrawList();
    int mode=panel.topChannel;
    float muI=std::sin(panel.lightElevation),muO=std::sin(panel.eyeElevation);
    float phase=muI*muO+std::cos(panel.lightElevation)*std::cos(panel.eyeElevation)*
                std::cos(panel.lightAzimuth-panel.eyeAzimuth);
    auto& c=f.response;
    float directional=optics::vistaResponse({c[0],c[1],c[2],c[3]},muI,muO,phase);
    for(uint32_t y=0;y<n;y++) for(uint32_t x=0;x<n;x++) {
        const uint32_t step=mip.width/n;
        float color[3]{},alpha=0,ground=0,leaf=0,rough=0,variance=0,depth=0;
        for(uint32_t j=0;j<step;j++) for(uint32_t i=0;i<step;i++) {
            auto k=(y*step+j)*mip.width+x*step+i;
            auto texel=mip.albedo[k];
            float a=float(texel>>24)/255.f;
            alpha+=a;
            if(mode==4) texel=mip.normalTint[k];
            uint32_t channels=mip.vista.empty()?0x0094ffffu:mip.vista[k];
            ground+=float(channels&255)/255;
            leaf+=a*float((channels>>8)&255)/255;
            rough+=a*float((channels>>16)&255)/255;
            variance+=a*float(channels>>24)/255;
            depth+=a*mip.depth[k];
            for(int l=0;l<3;l++) color[l]+=a*float((texel>>(8*l))&255)/255.f;
        }
        if(mode==11) {
            auto pigment=samplePalette(f,20.f*x/n,20.f*y/n);
            for(int l=0;l<3;l++) color[l]=pigment[l]*alpha;
        }
        float mass=std::max(alpha,1.e-8f);
        float soil=ground/(step*step);
        auto channel=[&](int l) {
            float v=color[l]/mass;
            float a=alpha/(step*step);
            if(mode==3) v=a;
            else if(mode==6) v=soil;
            else if(mode==7) v=leaf/mass;
            else if(mode==8) v=rough/mass;
            else if(mode==9) v=variance/mass;
            else if(mode==10) v=depth/mass;
            else if(mode!=4) {
                if(mode==5 || mode==11 || mode==12) {
                    float direct=mode==12?directional:0;
                    float ambient=mode==12?.22f:1.f;
                    float groundLight=(mode==12?muI:0)+ambient*soil;
                    v=v*a*(direct+ambient*leaf/mass)+(1-a)*std::pow(panel.ground[l],2.2f)*groundLight;
                }
                v=std::pow(std::max(0.f,v),1/2.2f);
            }
            return int(255*std::clamp(v,0.f,1.f)+.5f);
        };
        list->AddRectFilled({p.x+x*w/n,p.y+y*h/n},{p.x+(x+1)*w/n,p.y+(y+1)*h/n},
            IM_COL32(channel(0),channel(1),channel(2),255));
    }
    ImGui::Dummy({w,h});
}

void footprintControls(Document& d) {
    auto& r=d.recipe;
    auto& f=d.asset.footprint;
    bool stale=ImGui::Checkbox("Procedural cluster",&r.cluster);
    if(r.cluster) {
        stale|=ImGui::SliderFloat("Bake density",&r.density,.01f,2,"%.2fx",ImGuiSliderFlags_AlwaysClamp);
        stale|=ImGui::SliderInt("Instance count",&r.count,1,128,"%d",ImGuiSliderFlags_AlwaysClamp);
        stale|=ImGui::DragFloat("Patch width (m)",&r.width,.01f,.01f,1000,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        stale|=ImGui::DragFloat("Patch depth (m)",&r.depth,.01f,.01f,1000,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        stale|=ImGui::InputScalar("Patch seed",ImGuiDataType_U32,&r.seed);
        stale|=ImGui::SliderFloat("Yaw variation",&r.rotation,0,180,"+/- %.0f deg",ImGuiSliderFlags_AlwaysClamp);
        stale|=ImGui::SliderFloat("Scale variation",&r.scale,0,.95f,"+/- %.2f",ImGuiSliderFlags_AlwaysClamp);
        stale|=ImGui::SliderFloat("Position jitter",&r.jitter,0,1,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        stale|=ImGui::Combo("Pattern",&r.pattern,"Stratified\0Scatter\0");
        ImGui::TextDisabled("Bake %d plants after density adjustment",r.instances());
    }
    int index=0;
    while((32<<index)<r.resolution) ++index;
    if(ImGui::Combo("Top resolution",&index,"32\0""64\0""128\0""256\0""512\0")) {
        r.resolution=32<<index;
        stale=true;
    }
    stale|=ImGui::SliderFloat("Edge padding",&r.padding,0,1,"%.3f",ImGuiSliderFlags_AlwaysClamp);
    if(stale) { f={}; panel.patchDirty=true; panel.message.clear(); }
    ImGui::SeparatorText("Visibility and material");
    auto& v=d.vistaRecipe;
    ImGui::SliderFloat("AO reach (m)",&v.reach,.01f,8,"%.3f",ImGuiSliderFlags_AlwaysClamp|ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Leaf roughness",&v.roughness,.04f,1,"%.2f",ImGuiSliderFlags_AlwaysClamp);
    int colors=v.colors==4?0:v.colors==8?1:2;
    if(ImGui::Combo("Palette capacity",&colors,"4\0""8\0""16\0")) v.colors=4<<colors;
    ImGui::TextDisabled("LOD 0 normals at 4 x 4 samples per texel");
    if(f.mips.empty() || !d.hasVista || d.bakedVista.reach!=v.reach ||
       d.bakedVista.roughness!=v.roughness || d.bakedVista.colors!=v.colors)
        ImGui::TextWrapped("Pending changes. Rebake for a new preview or Apply to bake and publish.");
    if(ImGui::Button("Rebake")) { beginBake(false); return; }
    if(!f.palette.empty()) {
        for(int i=0;i<int(f.palette.size());i++) {
            auto& c=f.palette[i];
            ImGui::PushID(i);
            if(i%8) ImGui::SameLine();
            ImGui::ColorButton("##VistaColor",{std::pow(c[0],1/2.2f),std::pow(c[1],1/2.2f),std::pow(c[2],1/2.2f),1},
                               ImGuiColorEditFlags_NoTooltip,{26,20});
            ImGui::SetItemTooltip("%.2f%%   Linear RGB %.3f  %.3f  %.3f",100*c[3],c[0],c[1],c[2]);
            ImGui::PopID();
        }
    }
    if(d.hasVista && !f.mips.empty() && ImGui::TreeNode("Directional profile")) {
        ImGui::SliderFloat("Diffuse",&f.response[0],0,8,"%.3f",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Wrap",&f.response[1],0,8,"%.3f",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Forward",&f.response[2],0,8,"%.3f",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Front-lit gain",&f.response[3],0,8,"%.3f",ImGuiSliderFlags_AlwaysClamp);
        if(ImGui::Button("Reset profile")) f.response=Footprint{}.response;
        ImGui::TreePop();
    }
    if(ImGui::Combo("Top preview",&panel.topChannel,
                 "Original LOD 0\0Generated patch\0Albedo\0Alpha coverage\0Normals\0Over terrain\0"
                 "Ground AO (visibility)\0Vegetation AO (visibility)\0Roughness\0Normal variance\0"
                 "Relative depth\0Statistical palette\0Reflectance\0")) panel.patchDirty=true;
    if(panel.topChannel<2) {
        if(ImGui::SliderAngle("Patch orbit",&panel.yaw,0,360)) panel.dirty=panel.patchDirty=true;
        if(panel.patchDirty) {
            panel.patchView=panel.topChannel ? previewPatch(d,panel.yaw) :
                rasterize(transform(d).lod[0],128,1,panel.yaw,d.asset.cutoff,false);
            panel.patchDirty=false;
        }
        preview(panel.patchView,0,0,64);
    } else if(!f.mips.empty()) {
        panel.mip=std::clamp(panel.mip,0,int(f.mips.size())-1);
        ImGui::SliderInt("Footprint mip",&panel.mip,0,int(f.mips.size())-1,"%d",ImGuiSliderFlags_AlwaysClamp);
        if(panel.topChannel>=6 && !d.hasVista) {
            ImGui::TextDisabled("Rebake this legacy asset to inspect Vista products.");
            return;
        }
        if(panel.topChannel==5 || panel.topChannel>=11) ImGui::ColorEdit3("Terrain preview",panel.ground);
        if(panel.topChannel==12) {
            ImGui::SliderAngle("Light elevation",&panel.lightElevation,0,90);
            ImGui::SliderAngle("Light azimuth",&panel.lightAzimuth,0,360);
            ImGui::SliderAngle("Eye elevation",&panel.eyeElevation,0,90);
            ImGui::SliderAngle("Eye azimuth",&panel.eyeAzimuth,0,360);
            ImGui::TextDisabled("Unit white key and 22%% ambient, fixed top projection");
        }
        const auto& mip=f.mips[panel.mip];
        ImGui::Text("%.3f x %.3f m   %u px   %.2f%% coverage",f.width,f.depth,mip.width,100*footprint::coverage(mip));
        const auto& mean=f.stats.meanAlbedo;
        const auto& variance=f.stats.variance;
        ImGui::TextDisabled("Mean linear RGB   %.3f   %.3f   %.3f",mean[0],mean[1],mean[2]);
        ImGui::TextDisabled("Color variance   %.5f   %.5f   %.5f",variance[0],variance[1],variance[2]);
        ImGui::TextDisabled("Cluster %.3f m   Alpha frequency %.2f cycles/m",f.stats.clusterSize,f.frequency);
        displayTop(f);
    }
}

void geometryControls(const AssetBrowser& browser) {
    auto& d=panel.d;
    auto& a=d.asset;
    if(ImGui::Combo("Preview LOD",&panel.level,"Near\0Middle\0Far\0")) panel.change();
    if(a.mode) {
        ImGui::Checkbox("Show baked atlas",&panel.baked);
        if(panel.baked && a.views>1) ImGui::SliderInt("View",&panel.view,0,int(a.views)-1);
    }
    if(!panel.baked) {
        if(ImGui::SliderAngle("Orbit",&panel.yaw,0,360)) panel.dirty=panel.patchDirty=true;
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
        try {
            if(ImGui::Button("Assign...")) {
                auto path=choose();
                if(!path.empty()) {
                    assign(d,i,path);
                    panel.level=i;
                    panel.change();
                }
            }
            ImGui::SetItemTooltip("Open a file or drop an imported static mesh here.");
            const AssetEntry* drop=nullptr;
            if(ImGui::BeginDragDropTarget()) {
                if(auto payload=ImGui::AcceptDragDropPayload(kAssetDragDropId))
                    drop=browser.find(static_cast<const char*>(payload->Data));
                ImGui::EndDragDropTarget();
            }
            if(drop && drop->embedded) {
                a.lod[i]=convert(*drop->embedded);
                d.sources[i]=drop->embedded->source;
                panel.level=i;
                if(!i) panel.invalidateBake(); else panel.change();
            }
            ImGui::SameLine();
            if(!a.lod[i].vertices.empty()) {
                if(ImGui::SmallButton("Albedo...")) {
                    auto path=openFileDialog(ImGui::GetMainViewport()->PlatformHandleRaw,"Albedo and cutout",
                        "Texture\0*.png;*.tga;*.jpg;*.bmp\0");
                    if(!path.empty()) {
                        assignTexture(a.lod[i],fs::u8path(path));
                        if(!i) panel.invalidateBake(); else panel.change();
                    }
                }
                ImGui::SameLine();
            }
            ImGui::Text("LOD %d   %zu tris   %s",i,a.lod[i].vertices.size()/3,
                d.sources[i].empty()?"Use previous":d.sources[i].c_str());
            if(i && !a.lod[i].vertices.empty()) {
                ImGui::SameLine();
                if(ImGui::SmallButton("Clear")) { a.lod[i]={}; d.sources[i].clear(); panel.change(); }
            }
        } catch(const std::exception& e) {panel.message=e.what();}
        ImGui::PopID();
    }
    ImGui::TextWrapped("A matching PNG supplies cutout albedo. A matching JSON can supply per-vertex tint and RGB.");
    if(ImGui::CollapsingHeader("Pivot and placement",ImGuiTreeNodeFlags_DefaultOpen)) {
        bool stale=ImGui::DragFloat3("Pivot (m)",&d.pivot.x,.005f);
        stale|=ImGui::DragFloat3("Offset (m)",&d.offset.x,.005f);
        stale|=ImGui::DragFloat3("Rotation (deg)",&d.rotation.x,.5f,-360,360);
        stale|=ImGui::DragFloat("Pre-scale",&d.scale,.005f,.001f,1000);
        stale|=ImGui::SliderFloat("Tint weights",&d.tint,0,1);
        if(stale) panel.invalidateBake();
        if(ImGui::SliderFloat("Alpha cutoff",&a.cutoff,.01f,1)) {
            a.billboard={};
            a.mode=0;
            panel.change();
        }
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
            panel.message="Baked. Apply to publish the atlas.";
        }
        if(a.mode) ImGui::TextDisabled("Current bake   %u x %u   %u view(s)",a.billboard.width,a.billboard.height,a.views);
    } else if(a.mode) { a.mode=0; a.billboard={}; panel.change(); }
}
void draw(const AssetBrowser& browser) {
    auto& d=panel.d;
    auto& a=d.asset;
    char name[257]{};
    std::snprintf(name,sizeof(name),"%s",a.name.c_str());
    if(ImGui::InputText("Name",name,sizeof(name))) a.name=name;
    ImGui::TextDisabled("%s",a.uri.c_str());
    if(ImGui::Button("Apply")) { beginBake(true); return; }
    ImGui::SetItemTooltip("Bake changed products and save this distribution asset.");
    collection::next("Revert");
    if(ImGui::Button("Revert")) { history(false); return; }
    if(panel.previous) {
        collection::next("Undo Apply");
        if(ImGui::Button(panel.redo?"Redo Apply":"Undo Apply")) { history(true); return; }
    }
    collection::next("Export...");
    if(ImGui::Button("Export...")) {
        auto path=saveFileDialog(ImGui::GetMainViewport()->PlatformHandleRaw,"Export reusable asset",
            "Distribution Asset\0*.isodist\0","isodist",a.name+".isodist");
        if(!path.empty()) { auto copy=d; updateAtlas(copy); writeAsset(copy,fs::u8path(path)); panel.message="Exported."; }
    }
    collection::next("Duplicate");
    if(ImGui::Button("Duplicate")) {
        auto copy=d;
        copy.asset.uri="dist://"+core::uuidToString(core::makeUUID());
        copy.asset.name+=" copy";
        updateAtlas(copy);
        publish(copy);
        show(library().at(copy.asset.uri));
        return;
    }
    if(ImGui::BeginTabBar("Distribution tools")) {
        if(ImGui::BeginTabItem("Vista baker")) {
            try {
                collection::Body region("Vista settings",1);
                if(region) footprintControls(d);
            }
            catch(const std::exception& e) { panel.message=e.what(); }
            ImGui::EndTabItem();
        }
        if(ImGui::BeginTabItem("Geometry and billboards")) {
            try {
                collection::Body region("Mesh settings",1);
                if(region) geometryControls(browser);
            }
            catch(const std::exception& e) { panel.message=e.what(); }
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}
}
void inspect(const std::string& uri) {show(library().at(uri));}
void inspect(const geometry::Mesh& mesh) {
    try {show(fromStatic(mesh));}
    catch(const std::exception& e) {show({}); panel.message=e.what();}
}
void open() {
    auto path=fs::u8path(openFileDialog(ImGui::GetMainViewport()->PlatformHandleRaw,"Create or import Distribution Asset",
        "Distribution source\0*.obj;*.isomesh;*.isodist\0"));
    if(path.empty()) return;
    try {
        if(path.extension()==".isodist") {
            auto d=load(path);
            if(library().count(d.asset.uri)) d.asset.uri="dist://"+core::uuidToString(core::makeUUID());
            show(std::move(d));
            return;
        }
        Document d;
        d.asset.uri="dist://"+core::uuidToString(core::makeUUID());
        d.asset.name=path.stem().u8string();
        assign(d,0,path);
        show(std::move(d));
    } catch(const std::exception& e) {show({});panel.message=e.what();}
}
void drawInspector(const AssetBrowser& browser) {
    static bool first=true;
    if(first) {
        first=false;
        if(auto uri=std::getenv("ISOLITH_INSPECT_ASSET"); uri && library().count(uri)) inspect(uri);
    }
    if(!panel.visible) return;
    ImGui::SetNextWindowSize({470,800},ImGuiCond_FirstUseEver);
    if(ImGui::Begin("Distribution Asset",&panel.visible)) {
        try {
            if(!panel.visible && panel.cancel) panel.cancel->store(true);
            if(!panel.message.empty()) ImGui::TextWrapped("%s",panel.message.c_str());
            if(panel.pending.valid()) advanceBake();
            else if(!panel.d.asset.uri.empty()) draw(browser);
        }
        catch(const std::exception& e) {panel.message=e.what();}
    }
    if(!panel.visible && panel.cancel) panel.cancel->store(true);
    ImGui::End();
}
}
