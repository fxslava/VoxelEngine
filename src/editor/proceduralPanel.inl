#include "editor/proceduralPanel.h"
#include "material/contract.h"
#include "core/geologyFields.h"
#include "material/proceduralAssetIO.h"
#include "editor/materialPreview.h"
#include <sstream>

namespace editor {
namespace mat = isolith::materials;
namespace {
constexpr char materialTitle[]="Procedural Materials";
constexpr char materialFilter[]="Procedural material (*.isomat)\0*.isomat\0JSON (*.json)\0*.json\0";
constexpr const char* channelNames[]={"R","G","B","A"};

void editName(const char* label,std::string& value) {
    char text[513]{};
    std::snprintf(text,sizeof text,"%s",value.c_str());
    if(ImGui::InputText(label,text,sizeof text) && *text) value=text;
}

bool presetList(const char* label,unsigned& index) {
    bool changed=false;
    if(ImGui::BeginCombo(label,mat::preset(index).name.c_str())) {
        for(unsigned i=0;i<6;i++) {
            if(ImGui::Selectable(mat::preset(i).name.c_str(),i==index)) {
                index=i;
                changed=true;
            }
        }
        ImGui::EndCombo();
    }
    return changed;
}

void slider(const char* label,float& value,float minimum=0,float maximum=2) {
    ImGui::PushID(label);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::SameLine(120);
    ImGui::SetNextItemWidth(-57);
    ImGui::SliderFloat("##value",&value,minimum,maximum,"%.2f",ImGuiSliderFlags_AlwaysClamp);
    ImGui::SameLine();
    ImGui::BeginDisabled(value==1);
    if(ImGui::Button("Reset")) value=1;
    ImGui::EndDisabled();
    ImGui::PopID();
}
}

void ProceduralPanel::read(const char* line) {
    if(!std::strncmp(line,"MaterialView=",13)) {
        auto& sample=materialPreview::request;
        materialPreview::Camera c;
        float radius;
        std::istringstream input(line+13);
        if(input>>c.yaw>>c.pitch>>c.azimuth>>c.elevation>>radius &&
           std::abs(c.yaw)<=3.142f && std::abs(c.pitch)<=1.571f &&
           std::abs(c.azimuth)<=3.142f && std::abs(c.elevation)<=1.571f &&
           radius>=1 && radius<=64) {
            sample.camera=c;
            sample.radius=radius;
        }
        return;
    }
    if(std::strncmp(line,"Procedural=",11)) return;
    std::istringstream input(line+11);
    bool show, preview;
    Id asset, layer;
    int page;
    unsigned groups;
    if(input>>show>>preview>>asset>>layer>>page>>groups && page>=0 && page<3) {
        open=show;
        live=preview;
        draft.asset=asset;
        draft.layer=layer;
        tab=page;
        expanded=groups;
    }
}

void ProceduralPanel::write(ImGuiTextBuffer* buffer) const {
    buffer->appendf("\nProcedural=%d %d %llu %llu %d %u",int(open),int(live),
        static_cast<unsigned long long>(draft.asset),static_cast<unsigned long long>(draft.layer),tab,expanded);
    const auto& sample=materialPreview::request;
    const auto& c=sample.camera;
    buffer->appendf("\nMaterialView=%.6f %.6f %.6f %.6f %.6f",c.yaw,c.pitch,c.azimuth,c.elevation,sample.radius);
}

void ProceduralPanel::menu() {
    if(ImGui::MenuItem(materialTitle,nullptr,&open)) {
        reveal=open;
        ImGui::MarkIniSettingsDirty();
    }
}

void ProceduralPanel::sync() {
    if(document==mat::document() && revision==mat::revision()) return;
    past.clear();
    future.clear();
    if(document!=mat::document() && core::graphicsOption("ISOLITH_MATERIAL_RELOAD",0,0,1)) {
        const auto json=mat::io::encode(mat::current()).dump();
        std::printf("[MaterialReload] %s\n",json.c_str());
        std::fflush(stdout);
    }
    document=mat::document();
    revision=mat::revision();
    draft.stack=mat::current();
    if(!mat::find(draft.stack,draft.asset)) draft.asset=draft.stack.fallback;
    if(!activeRow()) draft.layer=0;
    notice.clear();
}

ProceduralPanel::Asset& ProceduralPanel::selected() {
    for(auto& asset:draft.stack.assets) if(asset.id==draft.asset) return asset;
    draft.asset=draft.stack.assets.front().id;
    return draft.stack.assets.front();
}

ProceduralPanel::Assignment* ProceduralPanel::activeRow() {
    for(auto& row:draft.stack.layers) if(row.id==draft.layer) return &row;
    return nullptr;
}

void ProceduralPanel::select(Id id,ViewportPanel& viewport) {
    draft.asset=id;
    notice.clear();
    viewport.workspace.inspect(DetailsKind::Material);
    ImGui::MarkIniSettingsDirty();
}

void ProceduralPanel::insert(Asset asset,ViewportPanel& viewport) {
    if(mat::find(draft.stack,asset.id)) asset.id=mat::newId();
    draft.stack.assets.push_back(std::move(asset));
    select(draft.stack.assets.back().id,viewport);
}

void ProceduralPanel::create(ViewportPanel& viewport) {
    auto asset=mat::preset(0);
    asset.id=mat::newId();
    asset.name="New material";
    insert(std::move(asset),viewport);
}

void ProceduralPanel::duplicate(Asset asset,ViewportPanel& viewport) {
    if(asset.name.size()<=507) asset.name+=" copy";
    insert(std::move(asset),viewport);
}

void ProceduralPanel::removeRow(size_t index) {
    auto& rows=draft.stack.layers;
    if(index>=rows.size()) return;
    if(draft.layer==rows[index].id) draft.layer=0;
    rows.erase(rows.begin()+index);
    ImGui::MarkIniSettingsDirty();
}

void ProceduralPanel::assign(Id field) {
    const auto& asset=selected();
    draft.layer=mat::newId();
    draft.stack.layers.insert(draft.stack.layers.begin(),Assignment{draft.layer,asset.name,asset.id,field});
    ImGui::MarkIniSettingsDirty();
}

void ProceduralPanel::paint(const Assignment& row,TerrainPanel* terrain,ViewportPanel& viewport) {
    if(!terrain || !terrain->activateFieldMask(viewport,row.field,row.channel))
        notice="Select a visible, unlocked mask and a valid channel.";
    else notice.clear();
}

void ProceduralPanel::commit(EditorScene& scene) {
    if(draft.stack==mat::current()) return;
    if(!mat::valid(draft.stack)) {
        notice="Invalid material settings. Revert or correct the changes.";
        return;
    }
    if(past.size()>=64) past.erase(past.begin());
    past.push_back({mat::current(),draft.asset,draft.layer});
    future.clear();
    mat::publish(draft.stack);
    revision=mat::revision();
    scene.markDirty();
}

bool ProceduralPanel::canHistory(bool redo) const {
    return idle && revision==mat::revision() && draft.stack==mat::current() && !(redo?future:past).empty();
}

void ProceduralPanel::history(bool redo,EditorScene& scene) {
    if(!canHistory(redo) || scene.fileBusy()) return;
    auto& from=redo ? future : past;
    auto& to=redo ? past : future;
    to.push_back(std::move(draft));
    draft=std::move(from.back());
    from.pop_back();
    if(!mat::find(draft.stack,draft.asset)) draft.asset=draft.stack.fallback;
    if(!activeRow()) draft.layer=0;
    mat::publish(draft.stack);
    revision=mat::revision();
    notice.clear();
    scene.markDirty();
    ImGui::MarkIniSettingsDirty();
}

bool ProceduralPanel::chooseAsset(const char* label,Id& asset) {
    bool changed=false;
    const auto* current=mat::find(draft.stack,asset);
    if(ImGui::BeginCombo(label,current?current->name.c_str():"None")) {
        for(const auto& item:draft.stack.assets) {
            ImGui::PushID(core::uuidToString(item.id).c_str());
            if(ImGui::Selectable(item.name.c_str(),asset==item.id)) {
                asset=item.id;
                changed=true;
            }
            if(item.id==asset) ImGui::SetItemDefaultFocus();
            ImGui::SetItemTooltip("%s",core::uuidToString(item.id).c_str());
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    return changed;
}

void ProceduralPanel::browser(ViewportPanel& viewport) {
    ImGui::SetNextItemWidth(-1);
    if(chooseAsset("##Assets",draft.asset)) select(draft.asset,viewport);
    if(ImGui::Button("New")) create(viewport);
    ImGui::SameLine();
    if(ImGui::Button("Duplicate")) duplicate(selected(),viewport);
    auto* owner=ImGui::GetMainViewport()->PlatformHandleRaw;
    try {
        ImGui::SameLine();
        if(ImGui::Button("Save...")) {
            auto path=saveFileDialog(owner,"Save material",materialFilter,"isomat","Material.isomat");
            if(!path.empty()) {
                mat::saveAsset(path,selected());
                notice="Material saved.";
            }
        }
        ImGui::SameLine();
        if(ImGui::Button("Load...")) {
            auto path=openFileDialog(owner,"Open material",materialFilter);
            if(!path.empty()) {
                auto asset=mat::loadAsset(path);
                const bool copy=mat::find(draft.stack,asset.id)!=nullptr;
                insert(std::move(asset),viewport);
                if(copy) notice="Asset ID already in use. Imported a copy.";
            }
        }
    } catch(const std::exception& e) { notice=e.what(); }
    ImGui::PushID(core::uuidToString(draft.asset).c_str());
    editName("Name",selected().name);
    ImGui::PopID();
}

bool ProceduralPanel::section(unsigned bit,const char* label) {
    const bool was=(expanded & (1u<<bit))!=0;
    ImGui::SetNextItemOpen(was,ImGuiCond_Always);
    const bool visible=ImGui::CollapsingHeader(label);
    if(visible!=was && ImGui::IsItemToggledOpen()) {
        expanded^=1u<<bit;
        ImGui::MarkIniSettingsDirty();
    }
    return visible;
}

void ProceduralPanel::parameters() {
    auto& asset=selected();
    const bool changed=presetList("Preset",asset.preset);
    if(ImGui::Button("Restore preset") || changed) {
        auto base=mat::preset(asset.preset);
        base.id=asset.id;
        base.name=asset.name;
        asset=std::move(base);
    }
    ImGui::SameLine();
    ImGui::TextDisabled("Octaves %d (global)",wave6::settings.octaves);
    constexpr const char* titles[]={"Voronoi and rock","Fractures and deposits","Gravel and sand",
                                     "Fractal noise","Height and occlusion"};
    constexpr const char* labels[]={"Clusters","Jitter","Rock scale","Angularity","Fractures","Stratification",
        "Scree","Sediment","Gravel size","Gravel shape","Roundness","Sand","Fine detail","Noise scale",
        "Persistence","Height","Normals","AO strength","AO radius"};
    constexpr unsigned offsets[]={0,4,8,13,15,19};
    static_assert(std::size(labels)==std::size(mat::properties));
    for(unsigned group=0;group<std::size(titles);group++) {
        if(section(group+1,titles[group])) {
            for(unsigned k=offsets[group];k<offsets[group+1];k++) {
                const auto p=mat::properties[k];
                slider(labels[k],asset.params.*p.member,p.minimum);
            }
        }
    }
}

void ProceduralPanel::colors() {
    auto& a=selected();
    ImGui::TextWrapped("Shared terrain palette. The weight adjusts the first mineral's occurrence relative to the others.");
    for(unsigned i=0;i<4;i++) {
        ImGui::PushID(int(i));
        constexpr const char* names[]={"Rock","Coarse gravel","Fine gravel","Sand and grains"};
        ImGui::SeparatorText(names[i]);
        ImGui::SetNextItemWidth(-128);
        presetList("Palette",a.palette[i]);
        ImGui::SameLine();
        if(ImGui::SmallButton("Reset")) a.palette[i]=a.preset;
        slider("Occurrence",a.probability[i]);
        ImGui::PopID();
    }
}

void ProceduralPanel::assignments(TerrainPanel* terrain,ViewportPanel& viewport) {
    auto& rows=draft.stack.layers;
    chooseAsset("Default",draft.stack.fallback);
    ImGui::SetItemTooltip("Fills the area without effective mask coverage.");
    if(ImGui::Button("Assign selected material")) {
        const auto mask=core::fields::overlay().selected;
        assign(core::fields::library().get(mask).id);
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%zu layers",rows.size());
    if(rows.empty()) {
        ImGui::TextWrapped("The default material covers the terrain.");
        return;
    }
    if(!activeRow()) draft.layer=rows.front().id;
    if(ImGui::BeginChild("Layers",ImVec2(0,ImGui::GetTextLineHeightWithSpacing()*4.6f),ImGuiChildFlags_Borders)) {
        for(auto& row:rows) {
            ImGui::PushID(core::uuidToString(row.id).c_str());
            ImGui::Checkbox("##enabled",&row.enabled);
            ImGui::SameLine();
            ImGui::AlignTextToFramePadding();
            if(ImGui::Selectable(row.name.c_str(),row.id==draft.layer)) {
                draft.layer=row.id;
                select(row.asset,viewport);
            }
            ImGui::SetItemTooltip("%s  /  %s  [%s]",mat::find(draft.stack,row.asset)->name.c_str(),
                core::fields::library().get(row.field).name.c_str(),channelNames[row.channel]);
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
    auto& row=*activeRow();
    ImGui::PushID(core::uuidToString(row.id).c_str());
    editName("Layer",row.name);
    if(chooseAsset("Material",row.asset)) select(row.asset,viewport);
    auto mask=core::fields::library().get(row.field);
    if(ImGui::BeginCombo("Mask",mask.id?mask.name.c_str():(row.field?"Missing field":"None"))) {
        if(ImGui::Selectable("None",!row.field)) { row.field=0; row.channel=0; }
        for(const auto& field:core::fields::library().list()) {
            ImGui::PushID(core::uuidToString(field.id).c_str());
            if(ImGui::Selectable(field.name.c_str(),row.field==field.id)) {
                row.field=field.id;
                row.channel=0;
            }
            ImGui::PopID();
        }
        mask=core::fields::library().get(row.field);
        ImGui::EndCombo();
    }
    const int count=mask.id?core::fields::channels(mask.role):0;
    ImGui::BeginDisabled(count==0);
    int channel=int(row.channel);
    ImGui::SetNextItemWidth(60);
    if(ImGui::Combo("##Channel",&channel,channelNames,count)) row.channel=unsigned(channel);
    ImGui::SameLine();
    ImGui::Checkbox("Invert",&row.invert);
    ImGui::SameLine();
    if(ImGui::Button("Paint mask")) paint(row,terrain,viewport);
    ImGui::EndDisabled();
    if(!count || int(row.channel)>=count) ImGui::TextDisabled("Select a mask and a valid channel.");
    slider("Weight",row.weight,0,16);
    const auto index=size_t(&row-rows.data());
    ImGui::BeginDisabled(index==0);
    if(ImGui::Button("Up") && index) std::swap(rows[index],rows[index-1]);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(index+1>=rows.size());
    if(ImGui::Button("Down") && index+1<rows.size()) std::swap(rows[index],rows[index+1]);
    ImGui::EndDisabled();
    ImGui::SameLine();
    if(ImGui::Button("Remove")) removeRow(index);
    ImGui::PopID();
}

void ProceduralPanel::details() {
    const auto& a=selected();
    ImGui::SeparatorText("Procedural material");
    ImGui::TextWrapped("%s",a.name.c_str());
    ImGui::TextDisabled("%s   /   %s",mat::preset(a.preset).name.c_str(),core::uuidToString(a.id).c_str());
    if(ImGui::Button("Edit material")) {
        open=reveal=true;
        tab=0;
        ImGui::MarkIniSettingsDirty();
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(a.id==draft.stack.fallback);
    if(ImGui::Button("Make default")) draft.stack.fallback=a.id;
    ImGui::EndDisabled();
    if(!live && draft.stack!=mat::current()) ImGui::TextWrapped("Apply pending edits in Procedural Materials.");
    ImGui::SeparatorText("Terrain assignments");
    if(a.id==draft.stack.fallback) ImGui::TextDisabled("Default for uncovered terrain");
    int count=0;
    for(const auto& row:draft.stack.layers) if(row.asset==a.id) {
        ++count;
        ImGui::PushID(core::uuidToString(row.id).c_str());
        if(ImGui::Selectable(row.name.c_str(),draft.layer==row.id)) {
            draft.layer=row.id;
            tab=1;
            open=reveal=true;
            ImGui::MarkIniSettingsDirty();
        }
        const auto field=core::fields::library().get(row.field);
        ImGui::TextDisabled("%s [%s]   /   %s%.2f",field.id?field.name.c_str():"Unbound",
            channelNames[row.channel],row.enabled?"":"Off   ",row.weight);
        ImGui::PopID();
    }
    if(!count) ImGui::TextDisabled("No mask assignments");
}

void ProceduralPanel::replay(EditorScene& scene,TerrainPanel* terrain,ViewportPanel& viewport) {
    static const bool enabled=core::graphicsOption("ISOLITH_MATERIAL_DEMO",0,0,1)!=0;
    constexpr uint64_t frames[]={45,85,125,140,210,240,300,340,365,410};
    constexpr const char* steps[]={"new","granite","assign","paint","modify","share","P7a","P14b","remove","restore"};
    const auto frame=static_cast<unsigned long long>(frameCount);
    if(!enabled || replayStep>=std::size(frames) || frame<frames[replayStep]) return;
    const auto masks=core::fields::geology::bindings(core::fields::library());
    if(!masks[0] || !masks[1]) {
        std::printf("[MaterialDemo] frame=%llu status=missing-ridge-or-talus\n",frame);
        replayStep=unsigned(std::size(frames));
        return;
    }
    live=true;
    open=true;
    const auto previous=mat::current();
    bool success=true;
    switch(replayStep) {
    case 0:
        create(viewport);
        tab=0;
        break;
    case 1:
        if(const auto* granite=mat::find(draft.stack,mat::preset(5).id)) {
            duplicate(*granite,viewport);
            selected().name="Weathered granite";
            replayGranite=draft.asset;
        } else success=false;
        break;
    case 2:
        assign(masks[0]);
        tab=1;
        break;
    case 3:
        if(auto* row=activeRow()) {
            paint(*row,terrain,viewport);
            success=notice.empty() && viewport.isFieldMode() && core::fields::overlay().selected==masks[0];
        } else success=false;
        break;
    case 4: {
        if(draft.asset!=replayGranite || selected().preset!=5) {
            success=false;
            break;
        }
        auto& p=selected().params;
        p.fractures=1.85f;
        p.stratification=1.5f;
        p.sediment=.35f;
        expanded=5;
        tab=0;
        reveal=true;
        select(draft.asset,viewport);
        break;
    }
    case 5:
        assign(masks[1]);
        tab=1;
        break;
    case 6: wave6::settings.generator=2; break;
    case 7: wave6::settings.generator=1; break;
    case 8:
        while(!draft.stack.layers.empty()) removeRow(draft.stack.layers.size()-1);
        break;
    case 9: {
        history(false,scene);
        bool ridge=false,talus=false;
        for(const auto& row:draft.stack.layers) if(row.asset==replayGranite && row.enabled) {
            ridge |= row.field==masks[0];
            talus |= row.field==masks[1];
        }
        success=ridge && talus;
        break;
    }
    }
    commit(scene);
    success &= draft.stack==mat::current();
    if(replayStep==4 || replayStep==5) {
        const auto applied=mat::current();
        const auto start=mat::revision();
        history(false,scene);
        success &= mat::current()==previous;
        history(true,scene);
        success &= mat::current()==applied && mat::revision()==start+2;
        std::printf("[MaterialHistory] action=%s undo-redo=%s\n",steps[replayStep],success?"ok":"failed");
    }
    const auto field=core::fields::library().get(activeRow()?activeRow()->field:0);
    std::printf("[MaterialDemo] frame=%llu action=%s asset=%s layers=%zu field=%s status=%s revision=%llu mask=%s\n",
        frame,steps[replayStep],selected().name.c_str(),draft.stack.layers.size(),
        core::uuidToString(field.id).c_str(),success?"ok":"failed",
        static_cast<unsigned long long>(mat::revision()),field.name.c_str());
    std::fflush(stdout);
    ++replayStep;
}

void ProceduralPanel::draw(EditorScene& scene,TerrainPanel* terrain,ViewportPanel& viewport,bool editable) {
    sync();
    auto& w=viewport.workspace;
    if(++frameCount==1) {
        const bool demo=core::graphicsOption("ISOLITH_MATERIAL_DEMO",0,0,1)!=0;
        if(demo || core::graphicsOption("ISOLITH_MATERIAL_EDITOR",0,0,1)) open=reveal=true;
        if(demo) {
            std::printf("[MaterialDemo] frame=1 ImGui=%d action=open status=ok\n",ImGui::GetFrameCount());
            std::fflush(stdout);
        }
    }
    idle=editable && !scene.fileBusy() && !(terrain && terrain->busy());
    if(idle) replay(scene,terrain,viewport);
    const bool showDetails=viewport.showDetails && w.frameDetails==DetailsKind::Material;
    if(!open && !showDetails && draft.stack==mat::current()) {
        focused=false;
        return;
    }
    const bool before=open;
    bool owns=false;
    const auto track=[&] {
        owns|=ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    };
    if(open) {
        Workspace::reveal(materialTitle,reveal);
        ImGui::SetNextWindowSize(ImVec2(360,720),ImGuiCond_FirstUseEver);
        if(ImGui::Begin(materialTitle,&open)) {
            track();
            ImGui::BeginDisabled(!idle);
            if(ImGui::Checkbox("Live preview",&live)) ImGui::MarkIniSettingsDirty();
            ImGui::SameLine();
            ImGui::BeginDisabled(!canHistory(false));
            if(ImGui::Button("Undo")) history(false,scene);
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::BeginDisabled(!canHistory(true));
            if(ImGui::Button("Redo")) history(true,scene);
            ImGui::EndDisabled();
            if(!live) {
                ImGui::BeginDisabled(draft.stack==mat::current());
                if(ImGui::Button("Apply to terrain")) commit(scene);
                ImGui::SameLine();
                if(ImGui::Button("Revert")) {
                    draft.stack=mat::current();
                    if(!mat::find(draft.stack,draft.asset)) draft.asset=draft.stack.fallback;
                    notice.clear();
                }
                ImGui::EndDisabled();
            }
            const auto* startup=std::getenv("ISOLITH_GEO_GENERATOR");
            const char* generators[]={startup && !std::strcmp(startup,"P7a") ?
                "P7a (startup)" : "P14b (startup)","P14b","P7a"};
            ImGui::Combo("Generator",&wave6::settings.generator,generators,3);
            browser(viewport);
            if(!notice.empty()) ImGui::TextWrapped("%s",notice.c_str());
            if(section(0,"Preview")) {
                const auto& sample=materialPreview::request;
                const auto camera=sample.camera;
                const float radius=sample.radius;
                drawMaterialPreview(selected());
                if(!(camera==sample.camera) || radius!=sample.radius) ImGui::MarkIniSettingsDirty();
            }
            const char* tabs[]={"Parameters","Layers","Palette"};
            for(int i=0;i<3;i++) {
                if(i) ImGui::SameLine();
                if(tab==i) ImGui::PushStyleColor(ImGuiCol_Button,ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
                const bool click=ImGui::Button(tabs[i]);
                if(tab==i) ImGui::PopStyleColor();
                if(click) {
                    tab=i;
                    ImGui::MarkIniSettingsDirty();
                }
            }
            if(tab==0) parameters();
            else if(tab==1) assignments(terrain,viewport);
            else colors();
            ImGui::EndDisabled();
        }
        ImGui::End();
    }
    if(showDetails) {
        if(ImGui::Begin("Details",&viewport.showDetails)) {
            track();
            ImGui::BeginDisabled(!idle);
            details();
            ImGui::EndDisabled();
        }
        ImGui::End();
    }
    if(before!=open) ImGui::MarkIniSettingsDirty();
    if(!ImGui::IsPopupOpen(nullptr,ImGuiPopupFlags_AnyPopup)) focused=owns;
    // Edits stay local during a drag. A release commits the entire gesture
    // as one revision and one history entry, even when the asset is shared.
    if(idle && live && !ImGui::IsAnyItemActive()) commit(scene);
}
}
