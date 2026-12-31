#include "editor/panels/collectionLayout.h"
#include "editor/proceduralPanel.h"
#ifdef ISOLITH_GRAPH_RUNTIME
#include "graph/Runtime.h"
#endif
#include "editor/panels/grassControls.h"
#include "editor/paintTools.h"
#include "material/densityAuthoring.h"
#include "editor/input/sectionReplay.h"
#include "material/contract.h"
#include "material/terrainColor.h"
#include "core/geologyFields.h"
#include "material/proceduralAssetIO.h"
#include "editor/materialPreview.h"
#include <sstream>
#include "core/assetInput.h"

namespace editor {
namespace mat = isolith::materials;
namespace {
constexpr char layerTitle[]="Terrain Layers";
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

bool surfaceDrop(std::string& path) {
#ifdef ISOLITH_GRAPH_RUNTIME
    if(ImGui::BeginDragDropTarget()) {
        const auto* payload=ImGui::AcceptDragDropPayload("ISOLITH_GRAPH_URI");
        ImGui::EndDragDropTarget();
        if(payload && payload->DataSize>7) {
            std::string uri(static_cast<const char*>(payload->Data),payload->DataSize-1);
            if(uri.rfind("file://assets/materials/",0)==0) { path=uri.substr(7); return true; }
        }
    }
#endif
    return false;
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
    if(!std::strncmp(line,"DetachedPreview=",16)) { detached=line[16]!='0'; return; }
    if(!std::strncmp(line,"TerrainLayers=",14)) {
        showLayers=line[14]!='0';
        return;
    }
    if(!std::strncmp(line,"MaterialView=",13)) {
        auto& sample=materialPreview::request;
        materialPreview::Camera c;
        float radius;
        std::istringstream input(line+13);
        if(input>>c.yaw>>c.pitch>>c.azimuth>>c.elevation>>radius &&
           std::abs(c.yaw)<=3.142f && std::abs(c.pitch)<=1.571f &&
           std::abs(c.azimuth)<=3.142f && std::abs(c.elevation)<=1.571f &&
           radius>=1 && radius<=64) {
            unsigned shape;
            float zoom;
            if(input>>shape>>zoom && shape<=2 && zoom>=.05f && zoom<=20) {
                c.shape=shape;
                c.zoom=zoom;
            }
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
        draft.asset=asset;
        draft.layer=layer;
        tab=page==2 ? 2 : 0;
        expanded=groups;
    }
}

void ProceduralPanel::write(ImGuiTextBuffer* buffer) const {
    buffer->appendf("\nDetachedPreview=%d",int(detached));
    buffer->appendf("\nProcedural=%d %d %llu %llu %d %u",int(open),0,
        static_cast<unsigned long long>(draft.asset),static_cast<unsigned long long>(draft.layer),tab,expanded);
    const auto& sample=materialPreview::request;
    const auto& c=sample.camera;
    buffer->appendf("\nTerrainLayers=%d",int(showLayers));
    buffer->appendf("\nMaterialView=%.6f %.6f %.6f %.6f %.6f %u %.6f",
        c.yaw,c.pitch,c.azimuth,c.elevation,sample.radius,c.shape,c.zoom);
}

void ProceduralPanel::menu() {
    if(ImGui::MenuItem(layerTitle,nullptr,&showLayers)) {
        revealLayers=showLayers;
        ImGui::MarkIniSettingsDirty();
    }
    if(ImGui::MenuItem(materialTitle,nullptr,&open)) {
        reveal=open;
        ImGui::MarkIniSettingsDirty();
    }
}

void ProceduralPanel::sync() {
    if(document==mat::document() && revision==mat::revision()) return;
    restorePaintSelection=false;
    edits.clear();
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
    const auto* asset=mat::find(draft.stack,draft.asset);
    if(!asset) {
        draft.asset=draft.stack.fallback;
        asset=mat::find(draft.stack,draft.asset);
    }
    return edits.try_emplace(draft.asset,*asset).first->second;
}

ProceduralPanel::Assignment* ProceduralPanel::activeRow() {
    for(auto& row:draft.stack.layers) if(row.id==draft.layer) return &row;
    for(auto& row:draft.stack.colors) if(row.id==draft.layer) return &row;
    for(auto& row:draft.stack.surfaces) if(row.id==draft.layer) return &row;
    for(auto& row:draft.stack.distributions) if(row.id==draft.layer) return &row;
    return nullptr;
}

void ProceduralPanel::select(Id id,ViewportPanel& viewport) {
    draft.asset=id;
    notice.clear();
    viewport.workspace.inspect(DetailsKind::Material);
    ImGui::MarkIniSettingsDirty();
}

void ProceduralPanel::insert(Asset asset,ViewportPanel& viewport) {
    if(!mat::valid(asset) || draft.stack.assets.size()>=4096) {
        notice="Correct the material or check the library size.";
        return;
    }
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

void ProceduralPanel::assign(Id field,bool distribution) {
    if(distribution ? draft.stack.distributions.size()>=1024 : draft.stack.layers.size()>=mat::maxLayers) return;
    const auto& asset=*mat::find(draft.stack,draft.asset);
    draft.layer=mat::newId();
    if(distribution) {
        if(draft.stack.distributions.empty()) draft.stack.voxelPlacement=true;
        draft.stack.distributions.insert(draft.stack.distributions.begin(),Assignment{draft.layer,"Grass",0,field,0,1,true,false,mat::grassUri});
    } else draft.stack.layers.insert(draft.stack.layers.begin(),Assignment{draft.layer,asset.name,asset.id,field});
    ImGui::MarkIniSettingsDirty();
}

void ProceduralPanel::paint(const Assignment& row,TerrainPanel* terrain,ViewportPanel& viewport) {
    const auto tool=row.asset || surfaceLayer(row.id,draft.stack) ? PaintTool::Terrain : PaintTool::Colorize;
    if(!terrain || terrain->busy() || !editablePaintLayer(tool,row,core::fields::library(),draft.stack)) {
        notice="Select an enabled layer with positive weight and a visible, unlocked field.";
        return;
    }
    viewport.workspace.chooseLayer(row.id,row.field,row.channel,row.locked);
    viewport.selectPaintTool(tool);
    notice.clear();
}

void ProceduralPanel::createPaintLayer(EditorScene& scene,ViewportPanel& viewport) {
    auto& w=viewport.workspace;
    if(!viewport.isFieldMode() || (w.paintTool!=PaintTool::Colorize && !distributionTool(w.paintTool))) return;
    if(!idle || draft.stack!=mat::current() || !mat::valid(draft.stack)) {
        w.paintNotice="Finish the current edit before creating a paint layer.";
        return;
    }
    if(distributionTool(w.paintTool)) {
        auto* row=activeRow();
        if(!row || paintLayer(w.paintTool,w.selection,draft.stack)!=row ||
           paintField(w.paintTool,*row) || !row->enabled || row->locked || row->weight<=0 || row->uri.empty()) {
            w.paintNotice="Choose an enabled, unlocked distribution with an unbound field.";
            return;
        }
        auto& data=core::fields::library();
        core::fields::Desc d;
        const bool color=w.paintTool==PaintTool::VegetationColor;
        const auto stem=(row->name.size()<=200 ? row->name : std::string("Vegetation"))+(color ? " tint" : " density");
        d.name=stem;
        const auto all=data.list();
        for(unsigned n=2;std::any_of(all.begin(),all.end(),[&](const auto& f){return f.name==d.name;});++n)
            d.name=stem+" "+std::to_string(n);
        if(color) {
            d.role=core::fields::Role::Color;
            d.format=core::fields::Format::RGBA8;
        }
        const auto id=data.create(d);
        if(!id) { w.paintNotice=data.error(); return; }
        if(color) row->vegetationColor=id;
        else {
            row->field=id;
            row->channel=0;
            row->invert=false;
        }
        commit(scene);
        past.back().paintLayer=row->id;
        past.back().createdField=id;
        selectPaintLayer(w,w.paintTool,*row);
        w.paintNotice.clear();
        w.focusViewport=true;
        return;
    }
    if(draft.stack.colors.size()>=mat::maxLayers) {
        w.paintNotice="Colorization is limited to eight layers. Reuse an existing color layer.";
        return;
    }
    auto& data=core::fields::library();
    auto d=data.get(w.selection.field);
    const bool bind=d.id && paintColor(d.role) && !w.selection.references;
    if(bind && (!d.visible || d.locked)) {
        w.paintNotice="Show and unlock the selected color field before assigning it.";
        return;
    }
    if(!bind) {
        d={};
        d.role=core::fields::Role::Color;
        d.format=core::fields::Format::RGBA8;
        d.name="Paint color";
        const auto all=data.list();
        for(unsigned n=2;std::any_of(all.begin(),all.end(),[&](const auto& f){return f.name==d.name;});++n)
            d.name="Paint color "+std::to_string(n);
        d.id=data.create(d);
        if(!d.id) { w.paintNotice=data.error(); return; }
    }
    Assignment row{mat::newId(),d.name,0,d.id};
    row.blend=mat::Blend::Replace;
    row.luminance=1;
    draft.stack.colors.push_back(row);
    if(!mat::valid(draft.stack)) {
        draft.stack.colors.pop_back();
        if(!bind) data.remove(d.id);
        w.paintNotice="Unable to add this colorization layer.";
        return;
    }
    commit(scene);
    past.back().paintLayer=row.id;
    past.back().createdField=bind ? 0 : d.id;
    draft.layer=row.id;
    w.chooseLayer(row.id,d.id,0,false);
    w.paintNotice.clear();
    w.focusViewport=true;
    ImGui::MarkIniSettingsDirty();
}

void ProceduralPanel::apply(EditorScene& scene) {
    if(!mat::valid(selected())) {
        notice="Each component needs a positive occurrence weight.";
        return;
    }
    for(auto& asset:draft.stack.assets) if(asset.id==draft.asset) asset=selected();
    notice.clear();
    commit(scene);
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
    auto& transition=from.back();
    auto& data=core::fields::library();
    const auto id=transition.createdField;
    if(id) {
        if(redo) {
            if(transition.detachedField && !data.restoreEmpty(transition.detachedField)) {
                notice=data.error();
                return;
            }
            if(!data.get(id).id) {
                notice="The generated paint field was deleted.";
                return;
            }
        } else {
            // Explicit field deletion and populated or locked fields belong to
            // the field editor. Never discard authored pages on a layer undo.
            const auto field=data.get(id);
            if(field.id && !field.locked && !data.stats(id).pages &&
               !data.detachEmpty(id,transition.detachedField)) {
                notice=data.error();
                return;
            }
        }
    }
    if(transition.paintLayer) {
        restorePaintSelection=true;
        restoredLayer=redo ? transition.paintLayer : 0;
    }
    std::swap(draft.paintLayer,transition.paintLayer);
    std::swap(draft.createdField,transition.createdField);
    std::swap(draft.detachedField,transition.detachedField);
    // Keep uncommitted edits on other assets through layer history.
    for(auto it=edits.begin(); it!=edits.end();) {
        auto* next=mat::find(from.back().stack,it->first);
        auto* previous=mat::find(draft.stack,it->first);
        if(!next || !previous || *previous!=*next) it=edits.erase(it);
        else ++it;
    }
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

ProceduralPanel::Id ProceduralPanel::resolve(const std::string& uri) {
    auto* entry=catalogue->find(uri);
    if(!entry || entry->kind!=AssetKind::Geology) return 0;
    if(entry->geologyId) return mat::find(draft.stack,entry->geologyId) ? entry->geologyId : 0;
    try {
        auto asset=mat::loadAsset(core::assetInput(entry->relativePath));
        if(const auto* existing=mat::find(draft.stack,asset.id)) {
            if(*existing==asset) return existing->id;
            asset.id=mat::newId();
        }
        if(draft.stack.assets.size()>=4096) throw std::runtime_error("Material library is full.");
        draft.stack.assets.push_back(std::move(asset));
        return draft.stack.assets.back().id;
    } catch(const std::exception& e) { notice=e.what(); }
    return 0;
}

void ProceduralPanel::openRequest(const std::string& uri,ViewportPanel& viewport) {
    if(uri.empty()) return;
    open=reveal=true;
    if(uri=="new") create(viewport);
    else if(auto id=resolve(uri)) select(id,viewport);
    ImGui::MarkIniSettingsDirty();
}

bool ProceduralPanel::dropMaterial(Id& target) {
    bool changed=false;
    if(ImGui::BeginDragDropTarget()) {
        if(auto* payload=ImGui::AcceptDragDropPayload("ISOLITH_GEO_URI")) {
            if(auto id=resolve(static_cast<const char*>(payload->Data))) {
                target=id;
                changed=true;
            }
        }
        ImGui::EndDragDropTarget();
    }
    return changed;
}

bool ProceduralPanel::dropDistribution(std::string& target) {
    bool changed=false;
    if(ImGui::BeginDragDropTarget()) {
        if(auto* payload=ImGui::AcceptDragDropPayload(kAssetDragDropId)) {
            auto* entry=catalogue->find(static_cast<const char*>(payload->Data));
            if(entry && entry->kind==AssetKind::Distribution) {
                target=entry->uri;
                changed=true;
            }
        }
        ImGui::EndDragDropTarget();
    }
    return changed;
}

void ProceduralPanel::browser(ViewportPanel& viewport) {
    ImGui::SetNextItemWidth(-1);
    if(chooseAsset("##Assets",draft.asset)) select(draft.asset,viewport);
    if(ImGui::Button("New")) create(viewport);
    collection::next("Duplicate");
    if(ImGui::Button("Duplicate")) duplicate(selected(),viewport);
    auto* owner=ImGui::GetMainViewport()->PlatformHandleRaw;
    try {
        collection::next("Load...");
        if(ImGui::Button("Load...")) {
            auto path=openFileDialog(owner,"Open material",materialFilter);
            if(!path.empty()) {
                auto asset=mat::loadAsset(path);
                catalogue->remember(path);
                insert(std::move(asset),viewport);
            }
        }
        collection::next("Save Asset");
        ImGui::BeginDisabled(!mat::valid(selected()));
        const bool save=ImGui::Button("Save Asset");
        ImGui::EndDisabled();
        if(save) {
            auto path=saveFileDialog(owner,"Save material",materialFilter,"isomat","Material.isomat");
            if(!path.empty()) {
                mat::saveAsset(path,selected());
                catalogue->remember(path);
                notice="Saved to file. Apply to update the scene.";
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

    constexpr const char* titles[]={"Voronoi and rock","Fractures and deposits","Gravel and sand",
                                     "Fractal noise","Height and occlusion"};
    constexpr const char* labels[]={"Clusters","Jitter","Rock scale","Angularity","Fractures","Stratification",
        "Scree","Sediment","Gravel size","Gravel shape","Roundness","Sand","Fine detail","Noise scale",
        "Persistence","Height","Normals","AO strength","AO radius"};
    constexpr unsigned offsets[]={0,4,8,13,15,19};
    static_assert(std::size(labels)==std::size(mat::properties));
    for(unsigned group=0;group<std::size(titles);group++) {
        if(section(group+1,titles[group])) {
            if(group==2) {
                ImGui::Checkbox("Coarse gravel",&asset.deposits[0]);
                ImGui::Checkbox("Fine gravel",&asset.deposits[1]);
                ImGui::Checkbox("Sand and grains",&asset.deposits[2]);
            }
            if(group==3) {
                int octaves=int(asset.octaves);
                if(ImGui::SliderInt("Octaves",&octaves,1,20,"%d",ImGuiSliderFlags_AlwaysClamp))
                    asset.octaves=unsigned(octaves);
            }
            for(unsigned k=offsets[group];k<offsets[group+1];k++) {
                const auto p=mat::properties[k];
                slider(labels[k],asset.params.*p.member,p.minimum,p.maximum);
            }
        }
    }
}

void ProceduralPanel::colors() {
    auto& a=selected();
    constexpr const char* names[]={"Rock","Coarse gravel","Fine gravel","Sand and grains"};
    ImGui::TextDisabled("Color   /   Relative occurrence   /   Chance");
    for(unsigned i=0;i<4;i++) {
        ImGui::PushID(int(i));
        auto& palette=a.palette[i];
        if(ImGui::CollapsingHeader(names[i],i==0 ? ImGuiTreeNodeFlags_DefaultOpen : 0)) {
            float total=0;
            for(auto& m:palette) total+=m.probability;
            size_t remove=palette.size();
            for(size_t j=0;j<palette.size();j++) {
                ImGui::PushID(int(j));
                auto& m=palette[j];
                auto rgb=m.rgb;
                // The picker works in sRGB. Store the shader's linear values.
                for(auto& c:rgb) c=c<=.0031308f ? 12.92f*c : 1.055f*std::pow(c,1.f/2.4f)-.055f;
                if(ImGui::ColorEdit3("##rgb",rgb.data(),ImGuiColorEditFlags_NoInputs|ImGuiColorEditFlags_NoLabel)) {
                    for(auto& c:rgb) c=c<=.04045f ? c/12.92f : std::pow((c+.055f)/1.055f,2.4f);
                    for(auto& c:rgb) c=std::clamp(c,0.f,1.f);
                    m.rgb=rgb;
                }
                ImGui::SameLine();
                ImGui::SetNextItemWidth(-112);
                ImGui::SliderFloat("##weight",&m.probability,0,1,"%.4f",ImGuiSliderFlags_AlwaysClamp);
                ImGui::SameLine();
                ImGui::Text("%5.1f%%",total>0?100*m.probability/total:0);
                ImGui::SameLine();
                ImGui::BeginDisabled(palette.size()==1);
                if(ImGui::SmallButton("-")) remove=j;
                ImGui::EndDisabled();
                ImGui::PopID();
            }
            if(remove<palette.size()) palette.erase(palette.begin()+remove);
            ImGui::BeginDisabled(palette.size()>=mat::maxMinerals);
            if(ImGui::Button("+ Mineral")) palette.push_back({{.5f,.5f,.5f},.1f});
            ImGui::EndDisabled();
            ImGui::SameLine();
            if(ImGui::Button("Reset palette")) palette=mat::preset(a.preset).palette[i];
        }
        ImGui::PopID();
    }
}

void ProceduralPanel::assignments(ViewportPanel& viewport) {
    distributionHit=false;
    auto& stack=draft.stack;
    ImGui::SetNextItemWidth(-collection::buttonWidth("Default"));
    chooseAsset("Default",stack.fallback);
    dropMaterial(stack.fallback);
    ImGui::SetItemTooltip("Fills uncovered terrain. Drop a geological asset here to replace it.");
    auto& w=viewport.workspace;
    if(w.selection.ambiguous()) ImGui::TextWrapped("Shared mask. Choose a terrain layer to select its channel.");
    auto inspect=[&] {
        if(auto* row=activeRow()) {
            const bool tint=viewport.isFieldMode() && w.paintTool==PaintTool::VegetationColor &&
                std::any_of(stack.distributions.begin(),stack.distributions.end(),[&](const auto& item){return item.id==row->id;});
            if(tint) selectPaintLayer(w,w.paintTool,*row);
            else w.chooseLayer(row->id,row->field,row->channel,row->locked);
        }
        ImGui::MarkIniSettingsDirty();
    };
    const char* types[]={"+ Geological layer","+ Distribution layer","+ Colorization layer","+ Surface Material"};
    auto add=[&](int kind) {
        const bool distribution=kind==1,color=kind==2,surface=kind==3;
        auto& rows=surface?stack.surfaces:color?stack.colors:distribution ? stack.distributions : stack.layers;
        auto d=core::fields::library().get(w.selection.field);
        const bool rgb=d.role==core::fields::Role::Color || d.role==core::fields::Role::Colormap;
        if(surface) {
            draft.layer=mat::newId();
            rows.push_back({draft.layer,"Surface Material",0,rgb?0:d.id});
            rows.back().surfaceInput=unsigned((rows.size()-1)%2);
        } else if(color) {
            draft.layer=mat::newId();
            rows.push_back({draft.layer,"Colorization",0,rgb?d.id:0});
        } else assign(rgb || (distribution && w.details!=DetailsKind::Field) ? 0 : d.id,distribution);
        inspect();
        w.scrollLayer=true;
    };
    if(ImGui::Button("+ Add")) ImGui::OpenPopup("Layer types");
    if(ImGui::BeginPopup("Layer types")) {
        const size_t counts[]={stack.layers.size(),stack.distributions.size(),stack.colors.size(),stack.surfaces.size()};
        for(int kind=0;kind<4;++kind)
            if(ImGui::MenuItem(types[kind],nullptr,false,counts[kind]<(kind==1?1024u:mat::maxLayers)))
                add(kind);
        ImGui::EndPopup();
    }
    collection::next(collection::buttonWidth("Normalize geological weights")+ImGui::GetFrameHeight());
    ImGui::Checkbox("Normalize geological weights",&stack.normalize);
    ImGui::SetItemTooltip("Redistribute unlocked weights and default coverage on a common voxel grid. Disable for independent grids.");
    const int step=collection::replay();
    if(step==103 && !stack.distributions.empty()) {
        const auto& row=stack.distributions.back();
        draft.layer=row.id;
        w.chooseLayer(row.id,row.field,row.channel,row.locked);
    }
    if(step==119) w.scrollLayer=true;
    collection::Body list("Terrain",stack.layers.size()+stack.distributions.size()+stack.colors.size()+stack.surfaces.size(),
                          collection::key(w.selection.layer));
    if(!list) return;
    if(step==112) ImGui::SetScrollY(0);
    if(ImGui::CollapsingHeader("Palette matching")) {
        struct Candidate { mat::Stack original,matched; int method=0; unsigned count=0; bool preview=false; uint64_t cursor=0; };
        static Candidate candidate;
        static uint64_t owner=0;
        if(owner!=document) {candidate={}; owner=document;}
        if(ImGui::Combo("Method",&candidate.method,"Mean color matching\0Color distribution matching\0"))
            candidate.count=0;
        auto map=core::masks::view().colormap;
        if(!map) ImGui::TextDisabled("A source surface colormap is required.");
        ImGui::BeginDisabled(!map);
        auto& fields=core::fields::library();
        if(candidate.count && !fields.changes(candidate.cursor).empty()) {
            candidate.count=0;
            notice="Fields changed. Recalculate before applying the palette.";
        }
        if(ImGui::Button("Calculate") && map) {
            fields.changes(candidate.cursor);
            candidate.original=candidate.matched=stack;
            candidate.preview=false;
            candidate.count=0;
            try {
                mat::SourceSurface source(*map);
                candidate.count=mat::calibrate(candidate.matched,source,fields,candidate.method!=0);
                notice=source.error ? source.error :
                    candidate.count ? "" : "Insufficient covered source samples.";
            } catch(const std::exception& e) {notice=e.what();}
        }
        ImGui::EndDisabled();
        const bool ready=candidate.count && candidate.original==stack;
        ImGui::SameLine();
        ImGui::BeginDisabled(!ready);
        ImGui::Checkbox("Preview",&candidate.preview);
        if(ready && candidate.preview) {
            ImGui::TextDisabled("%u matched. Source palette / calibrated",candidate.count);
            auto compare=[&](Id id,const mat::Calibration& t,const char* name) {
                auto source=mat::find(stack,id);
                ImGui::TextUnformatted(name);
                auto swatches=[](const Asset& a) {
                    for(auto& m:a.palette.front()) {
                        ImGui::SameLine();
                        ImGui::Dummy({12,14});
                        auto c=m.rgb;
                        for(auto& v:c) v=v<=.0031308f ? 12.92f*v : 1.055f*std::pow(v,1.f/2.4f)-.055f;
                        ImGui::GetWindowDrawList()->AddRectFilled(ImGui::GetItemRectMin(),ImGui::GetItemRectMax(),
                            ImGui::GetColorU32(ImVec4(c[0],c[1],c[2],1)),2);
                    }
                };
                ImGui::TextUnformatted("A"); swatches(*source);
                ImGui::TextUnformatted("B"); swatches(mat::calibrated(*source,t));
            };
            compare(stack.fallback,candidate.matched.baseCalibration,"Default");
            for(auto& a:candidate.matched.layers) compare(a.asset,a.calibration,a.name.c_str());
        }
        if(ImGui::Button("Apply calibration") && ready) {stack=candidate.matched; candidate.count=0;}
        ImGui::EndDisabled();
        ImGui::SameLine();
        if(ImGui::Button("Reset")) {mat::resetCalibration(stack); candidate.count=0;}
        if(ImGui::Button("Bake into copies")) {
            auto bake=[&](Id& id,mat::Calibration& t) {
                if(t==mat::Calibration{} || stack.assets.size()>=4096) return;
                auto asset=mat::calibrated(*mat::find(stack,id),t);
                id=asset.id=mat::newId();
                asset.name=asset.name.substr(0,490)+" (calibrated)";
                stack.assets.push_back(std::move(asset));
                t={};
            };
            bake(stack.fallback,stack.baseCalibration);
            for(auto& row:stack.layers) bake(row.asset,row.calibration);
        }
    }
    for(int kind=0;kind<4;kind++) {
        const bool distribution=kind==1,color=kind==2,surface=kind==3;
        auto& rows=surface?stack.surfaces:color?stack.colors:distribution ? stack.distributions : stack.layers;
        ImGui::PushID(kind);
        const auto limit=distribution?1024u:mat::maxLayers;
        ImGui::BeginDisabled(rows.size()>=limit);
        if(ImGui::Button(types[kind])) add(kind);
        ImGui::EndDisabled();
        ImGui::SameLine();
        if(distribution) {
            ImGui::TextDisabled("%zu",rows.size());
            const auto meshes=std::count_if(rows.begin(),rows.end(),[](const auto& row) {
                return row.enabled && row.weight>0 && row.uri.rfind("dist://",0)==0;
            });
            if(meshes>16) ImGui::TextWrapped("Only sixteen mesh distributions fit the active draw list.");
        }
        else ImGui::TextDisabled("%zu / %u",rows.size(),limit);
        if(rows.size()>limit) ImGui::TextWrapped("Only the first eight enabled assignments are rendered.");
        for(auto& row:rows) {
            ImGui::PushID(core::uuidToString(row.id).c_str());
            ImGui::Checkbox("##enabled",&row.enabled);
            ImGui::SameLine();
            const collection::Columns columns;
            const bool linked=row.id==w.selection.layer;
            // Resolve on press, before an unbound row can look like empty
            // space to another dock. A drag must not retarget an open stroke.
            const bool materialRow=surface || (!distribution && !color);
            const bool painting=viewport.isFieldMode() &&
                ((distribution && distributionTool(w.paintTool)) || materialRow);
            const bool clicked=ImGui::Selectable(row.name.c_str(),linked,
                painting ? ImGuiSelectableFlags_SelectOnClick : ImGuiSelectableFlags_None,{columns.name,0});
            if(painting && (ImGui::IsItemHovered() || ImGui::IsItemActive())) distributionHit=true;
            list.reveal(linked,w.scrollLayer,row.id,distribution?"Distribution":color?"Color":surface?"Surface":"Geology");
            if(step==105 && distribution && rows.size()>1 && &row==&rows[rows.size()-2]) collection::rememberRow();
            if(linked) w.scrollLayer=false;
            const bool assigned=surface ? surfaceDrop(stack.surfaceGraph) : !color && (distribution ? dropDistribution(row.uri) : dropMaterial(row.asset));
            if(distribution && &row==&rows.front()) sectionReplay().widget(SectionReplay::DistributionOne);
            if(distribution && rows.size()>1 && &row==&rows[1]) sectionReplay().widget(SectionReplay::DistributionTwo);
            if(distribution && rows.size()>2 && &row==&rows[2]) sectionReplay().widget(SectionReplay::DistributionThree);
            if(clicked && linked && !assigned && !painting) {
                draft.layer=0;
                viewport.clearPrimary();
            } else if(clicked || assigned) {
                draft.layer=row.id;
                inspect();
                if(painting) {
                    if(materialRow && w.paintTool!=PaintTool::Terrain)
                        viewport.selectPaintTool(PaintTool::Terrain);
                    w.scrollLayer=true;
                    w.focusViewport=true;
                }
            }
            const auto field=core::fields::library().get(row.field);
            ImGui::SetItemTooltip("%s  /  %s  [%s]",surface?stack.surfaceGraph.c_str():color ? "Colorization" : distribution ? row.uri.c_str() :
                mat::find(stack,row.asset)->name.c_str(),field.id?field.name.c_str():"Unbound",channelNames[row.channel]);
            columns.locked(row.locked);
            ImGui::PopID();
        }
        ImGui::PopID();
    }
    if(idle && !distributionHit && Workspace::emptyClick()) viewport.clearPrimary();
}

void ProceduralPanel::layerDetails(TerrainPanel* terrain,ViewportPanel& viewport,renderer::GrassSettings& grass) {
    auto* active=activeRow();
    if(!active) {
        ImGui::TextDisabled("Select a terrain layer.");
        return;
    }
    auto& row=*active;
    const bool color=std::any_of(draft.stack.colors.begin(),draft.stack.colors.end(),[&](auto& a){return &a==active;});
    const bool surface=std::any_of(draft.stack.surfaces.begin(),draft.stack.surfaces.end(),[&](auto& a){return &a==active;});
    const bool distribution=!row.asset && !color && !surface;
    auto& rows=surface?draft.stack.surfaces:color?draft.stack.colors:distribution?draft.stack.distributions:draft.stack.layers;
    ImGui::SeparatorText(surface?"Surface Material":color?"Colorization layer":distribution?"Distribution layer":"Geological layer");
    ImGui::PushID(core::uuidToString(row.id).c_str());
    editName("Layer",row.name);
    auto isColor=[](auto role){return role==core::fields::Role::Color || role==core::fields::Role::Colormap;};
    if(surface) {
        auto& graph=draft.stack.surfaceGraph;
#ifdef ISOLITH_GRAPH_RUNTIME
        if(ImGui::BeginCombo("Graph or instance",graph.c_str())) {
            for(const auto& path:sg::assets())
                if(ImGui::Selectable(path.c_str(),path==graph)) graph=path;
            ImGui::EndCombo();
        }
        surfaceDrop(graph);
        ImGui::SetItemTooltip("Drop a graph or instance here. All surface rows share the selected program.");
#endif
        ImGui::TextWrapped("Shared graph. Each layer contributes to one mask input.");
        int lane=int(row.surfaceInput);
        if(ImGui::Combo("Graph input",&lane,"X / Soil\0Y / Rock\0")) row.surfaceInput=unsigned(lane);
        ImGui::Checkbox("Lock painting",&row.locked);
        if(ImGui::CollapsingHeader("Initialize surface band")) {
            ImGui::TextWrapped("Aim the viewport center at terrain. The tool snapshots nearby surfaces into a new mask.");
            ImGui::DragFloat("Radius (m)",&band.radius,.1f,.01f,128.f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::DragFloat("Depth per side (m)",&band.depth,.05f,.01f,64.f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::Checkbox("Both sides",&band.both);
            ImGui::SetItemTooltip("Off confines coverage to the solid side.");
            ImGui::BeginDisabled(row.locked || band.job.valid());
            if(ImGui::Button("Create band at viewport center")) band.requested=row.id;
            ImGui::EndDisabled();
        }
    } else if(color) {
        auto d=core::fields::library().get(row.field);
        if(!row.field && !core::masks::view().colormap)
            ImGui::TextWrapped("No source colormap. Assign a color field below.");
        if(ImGui::BeginCombo("Color field",d.id?d.name.c_str():(row.field?"Missing":"Source colormap"))) {
            if(ImGui::Selectable("Source colormap",!row.field)) row.field=0;
            for(auto& f:core::fields::library().list()) if(isColor(f.role))
                if(ImGui::Selectable(f.name.c_str(),row.field==f.id)) row.field=f.id;
            ImGui::EndCombo();
        }
        if(row.field && ImGui::Button("Paint color")) paint(row,terrain,viewport);
        int mode=int(row.blend);
        if(ImGui::Combo("Blend",&mode,"Multiply\0Overlay\0Transfer color\0Replace\0Low-frequency match\0")) {
            row.blend=mat::Blend(mode);
            row.luminance=mode==2?0.f:1.f;
        }
        slider("Color strength",row.chroma,0,1);
        if(mode!=2) slider("Luminance",row.luminance,0,1);
        if(!row.field) {
            slider("Depth (m)",row.reach,0,256);
            slider("Edge falloff",row.falloff,0,1);
        }
        bool materialFilterActive=row.material!=0;
        if(ImGui::Checkbox("Filter material",&materialFilterActive)) row.material=materialFilterActive?draft.stack.fallback:0;
        if(row.material) {
            chooseAsset("Material",row.material);
            ImGui::Checkbox("Exclude",&row.exclude);
        }
    } else if(distribution) {
        const auto* asset=catalogue->find(row.uri);
        const char* label=asset?asset->displayName.c_str():(row.uri.empty()?"None":row.uri.c_str());
        if(ImGui::BeginCombo("Asset",label)) {
            if(ImGui::Selectable("Grass (built-in)",row.uri==mat::grassUri)) row.uri=mat::grassUri;
            if(ImGui::Selectable("None",row.uri.empty())) row.uri.clear();
            for(auto& entry:catalogue->entries()) {
                if(entry.kind!=AssetKind::Distribution || entry.uri==mat::grassUri) continue;
                ImGui::PushID(entry.uri.c_str());
                if(ImGui::Selectable(entry.displayName.c_str(),row.uri==entry.uri)) row.uri=entry.uri;
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        dropDistribution(row.uri);
        ImGui::SetItemTooltip("Convert a static mesh in Asset Manager, then drag the Distribution Asset here.");
        ImGui::Checkbox("Voxel surfaces (all layers)",&draft.stack.voxelPlacement);
        ImGui::SetItemTooltip("Place on the composed terrain, including caves and walls. Disable for the original Mountain height seed.");
        ImGui::Checkbox("Lock painting",&row.locked);
        auto& db=core::fields::library();
        const auto tint=db.get(row.vegetationColor);
        if(ImGui::BeginCombo("Vegetation color",tint.id?tint.name.c_str():(row.vegetationColor?"Missing field":"None"))) {
            if(ImGui::Selectable("None",!row.vegetationColor)) row.vegetationColor=0;
            for(const auto& f:db.list()) if(isColor(f.role)) {
                ImGui::PushID(core::uuidToString(f.id).c_str());
                if(ImGui::Selectable(f.name.c_str(),row.vegetationColor==f.id)) row.vegetationColor=f.id;
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
    } else {
        ImGui::Checkbox("Lock weight",&row.locked);
        chooseAsset("Material",row.asset);
        dropMaterial(row.asset);
        if(ImGui::SmallButton("Edit material")) {
            select(row.asset,viewport);
            open=reveal=true;
        }
    }
    auto& maskId=color ? row.mask : row.field;
    auto mask=core::fields::library().get(maskId);
    if(ImGui::BeginCombo(distribution ? "Density mask" : "Mask",mask.id?mask.name.c_str():(maskId?"Missing field":"None"))) {
        if(ImGui::Selectable("None",!maskId)) { maskId=0; row.channel=0; row.invert=false; row.densityOverride=false; row.surfaceNormals=false; }
        for(const auto& field:core::fields::library().list()) {
            if(isColor(field.role) || (!distribution && field.role==core::fields::Role::Vegetation)) continue;
            ImGui::PushID(core::uuidToString(field.id).c_str());
            if(ImGui::Selectable(field.name.c_str(),maskId==field.id)) {
                if(maskId!=field.id) { row.densityOverride=false; row.surfaceNormals=false; }
                maskId=field.id;
                row.channel=0;
            }
            ImGui::PopID();
        }
        mask=core::fields::library().get(maskId);
        ImGui::EndCombo();
    }
    const int count=mask.id?core::fields::channels(mask.role):0;
    ImGui::BeginDisabled(count==0 || row.locked || row.densityOverride);
    int channel=int(row.channel);
    ImGui::SetNextItemWidth(60);
    if(ImGui::Combo("##Channel",&channel,channelNames,count)) {
        row.channel=unsigned(channel);
        if(channel) row.surfaceNormals=false;
    }
    ImGui::SameLine();
    ImGui::Checkbox("Invert",&row.invert);
    ImGui::SameLine();
    if(!color && !distribution) {
        if(ImGui::Button("Paint layer")) paint(row,terrain,viewport);
        ImGui::SetItemTooltip("Paint in Lit. Enable Inspect mask in Paint Brushes to see the linked channel.");
    } else if(ImGui::Button("Paint mask") && terrain) {
        viewport.workspace.chooseLayer(row.id,maskId,row.channel,row.locked);
        terrain->activateFieldMask(viewport,maskId,row.channel);
    }
    if(surface && count==4 && !row.channel) ImGui::Checkbox("GBA stores normal",&row.surfaceNormals);
    ImGui::EndDisabled();
    if((maskId || (!distribution && !color)) && (!count || int(row.channel)>=count)) ImGui::TextDisabled("Select a mask and a valid channel.");
    slider(color?"Opacity":distribution?"Density":"Weight",row.weight,0,color?1.f:16.f);
    if(distribution) {
        ImGui::BeginDisabled(!row.enabled || row.locked || row.weight<=0 || row.uri.empty());
        auto brush=[&](PaintTool tool,const char* paintLabel,const char* createLabel) {
            const bool bound=paintField(tool,row)!=0;
            if(ImGui::Button(bound ? paintLabel : createLabel)) {
                selectPaintLayer(viewport.workspace,tool,row);
                viewport.selectPaintTool(tool);
                viewport.workspace.createPaintLayer=!bound && tool!=PaintTool::Density;
            }
        };
        brush(PaintTool::Density,"Paint density","Paint density overrides");
        brush(PaintTool::VegetationColor,"Paint vegetation color","Create vegetation color field");
        ImGui::EndDisabled();
        if(!row.field || row.densityOverride)
            ImGui::TextWrapped("Paint local density overrides. Unpainted space keeps procedural density.");
        if(!viewport.workspace.paintNotice.empty()) ImGui::TextWrapped("%s",viewport.workspace.paintNotice.c_str());
        if(ImGui::CollapsingHeader("Placement and tint",ImGuiTreeNodeFlags_DefaultOpen)) {
            auto range=[](const char* label,float& lo,float& hi,float step,float floor,float ceiling) {
                ImGui::DragFloatRange2(label,&lo,&hi,step,floor,ceiling,"%.2f",nullptr,ImGuiSliderFlags_AlwaysClamp);
                lo=std::clamp(lo,floor,ceiling);
                hi=std::clamp(hi,lo,ceiling);
            };
            ImGui::PushItemWidth(-113);
            range("Scale",row.scaleMin,row.scaleMax,.01f,.01f,100.f);
            range("Yaw (deg)",row.yawMin,row.yawMax,1,-360,360);
            range("Slope (deg)",row.slopeMin,row.slopeMax,.5f,0,180);
            ImGui::SetItemTooltip("Measured from world up. Floors are 0 degrees, walls 90 and ceilings 180.");
            range("Elevation (m)",row.elevationMin,row.elevationMax,.25f,-100000,100000);
            if(draft.stack.voxelPlacement) {
                ImGui::BeginDisabled(row.locked || (row.field && !row.densityOverride));
                ImGui::Checkbox("Original exterior only",&row.exterior);
                ImGui::SetItemTooltip("Use original mask density within 1 m of its height. No base growth without a mask. "
                                      "Paint overrides and direct masks remain volumetric.");
                ImGui::EndDisabled();
                bool custom=row.surfaceAlignment>=0;
                if(ImGui::Checkbox("Override surface alignment",&custom)) row.surfaceAlignment=custom ? 1.f : -1.f;
                ImGui::SetItemTooltip("Off uses the asset setting. Built-in grass follows the surface normal by default.");
                if(custom) {
                    ImGui::SliderFloat("Alignment",&row.surfaceAlignment,0,1,"%.2f",ImGuiSliderFlags_AlwaysClamp);
                    ImGui::SetItemTooltip("0 points up in world space. 1 follows the outward surface normal.");
                }
            }
            ImGui::SliderFloat("Terrain tint",&row.inheritance,0,1,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::PopItemWidth();
        }
    }
    if(distribution && row.uri==mat::grassUri && ImGui::CollapsingHeader("Grass tint")) {
        ImGui::TextWrapped("Built-in Grass layers share the blade lattice and these material settings.");
        drawGrassControls(grass);
    }
    const auto index=size_t(&row-rows.data());
    ImGui::BeginDisabled(index==0);
    if(ImGui::Button("Up") && index) std::swap(rows[index],rows[index-1]);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(index+1>=rows.size());
    if(ImGui::Button("Down") && index+1<rows.size()) std::swap(rows[index],rows[index+1]);
    ImGui::EndDisabled();
    ImGui::SameLine();
    if(ImGui::Button("Remove")) {
        rows.erase(rows.begin()+index);
        draft.layer=0;
        ImGui::MarkIniSettingsDirty();
    }
    ImGui::PopID();
}

void ProceduralPanel::details() {
    const auto& a=selected();
    ImGui::SeparatorText("Geological material");
    ImGui::TextWrapped("%s",a.name.c_str());
    ImGui::TextDisabled("%s   /   %s",mat::preset(a.preset).name.c_str(),core::uuidToString(a.id).c_str());
    if(ImGui::Button("Edit material")) {
        open=reveal=true;
        ImGui::MarkIniSettingsDirty();
    }
    if(a!=*mat::find(draft.stack,draft.asset)) ImGui::TextDisabled("Draft pending");
    ImGui::SeparatorText("Terrain references");
    if(a.id==draft.stack.fallback) ImGui::TextDisabled("Default for uncovered terrain");
    int count=0;
    for(const auto& row:draft.stack.layers) if(row.asset==a.id) {
        ++count;
        ImGui::TextWrapped("%s",row.name.c_str());
        const auto field=core::fields::library().get(row.field);
        ImGui::TextDisabled("%s [%s]   /   %s%.2f",field.id?field.name.c_str():"Unbound",
            channelNames[row.channel],row.enabled?"":"Off   ",row.weight);
    }
    if(!count) ImGui::TextDisabled("No mask assignments");
}

void ProceduralPanel::stress(EditorScene& scene,ViewportPanel& viewport) {
    static const unsigned cycles=unsigned(core::graphicsOption("ISOLITH_MATERIAL_STRESS",0,0,2000));
    if(!cycles || frameCount<45) return;
    if(!stressStart) {
        stressStart=frameCount;
        select(draft.stack.layers.empty()?draft.stack.fallback:draft.stack.layers.front().asset,viewport);
        stressRevision=mat::revision();
        open=reveal=true;
        catalogue->showGeology();
    }
    const auto step=frameCount-stressStart;
    const unsigned cycle=unsigned(step/8);
    if(cycle>=cycles) return;
    stressOk &= mat::revision()==stressRevision;
    auto& a=selected();
    auto& c=materialPreview::request.camera;
    c.shape=cycle%3;
    c.yaw=std::remainder(.06f*float(step),6.2831853f);
    tab=(cycle%2)?2:0;
    a.params.fractures=.25f+1.6f*float(step%11)/10.f;
    a.params.rockScale=.5f+float(step%9)/8.f;
    a.palette[0][0].rgb[0]=float(step%17)/16.f;
    if(step%8==7) {
        apply(scene);
        stressOk &= mat::revision()==++stressRevision;
        if((cycle%5)==4) {
            history(false,scene);
            history(true,scene);
            stressRevision+=2;
        }
        stressOk &= mat::revision()==stressRevision && draft.stack==mat::current();
        std::printf("[MaterialStress] frame=%llu cycles=%u/%u revision=%llu status=%s\n",
            static_cast<unsigned long long>(frameCount),cycle+1,cycles,
            static_cast<unsigned long long>(stressRevision),stressOk?"ok":"failed");
        std::fflush(stdout);
    }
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
    open=true;
    const auto previous=mat::current();
    bool success=true;
    switch(replayStep) {
    case 0:
        create(viewport);
        catalogue->showGeology();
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
        viewport.workspace.inspect(DetailsKind::TerrainLayer);
        showLayers=revealLayers=true;
        break;
    case 3:
        if(auto* row=activeRow()) {
            paint(*row,terrain,viewport);
            success=notice.empty() && viewport.isFieldMode() && viewport.workspace.selection.field==masks[0];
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
        materialPreview::request.camera.shape=1;
        tab=0;
        reveal=true;
        select(draft.asset,viewport);
        break;
    }
    case 5:
        assign(masks[1]);
        materialPreview::request.camera.shape=2;
        viewport.workspace.inspect(DetailsKind::TerrainLayer);
        showLayers=revealLayers=true;
        tab=2;
        break;
    case 6: materialPreview::request.camera.shape=0; wave6::settings.generator=2; break;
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
    apply(scene);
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

void ProceduralPanel::draw(EditorScene& scene,TerrainPanel* terrain,ViewportPanel& viewport,AssetBrowser& assets,renderer::GrassSettings& grass,bool editable) {
    sync();
    catalogue=&assets;
    catalogue->refreshDocument();
    auto& w=viewport.workspace;
    if(!restorePaintSelection && (w.details==DetailsKind::Field || w.details==DetailsKind::TerrainLayer)) {
        draft.layer=w.selection.layer;
        if(w.details==DetailsKind::TerrainLayer && !activeRow()) viewport.clearPrimary();
    }
    if(++frameCount==1) {
        const bool demo=core::graphicsOption("ISOLITH_MATERIAL_DEMO",0,0,1)!=0;
        if(demo || core::graphicsOption("ISOLITH_MATERIAL_EDITOR",0,0,1)) open=reveal=true;
        if(demo) {
            std::printf("[MaterialDemo] frame=1 ImGui=%d action=open status=ok\n",ImGui::GetFrameCount());
            std::fflush(stdout);
        }
    }
    const bool before=open,beforeLayers=showLayers;
    idle=editable && !scene.fileBusy() && !(terrain && terrain->busy());
    if(w.revealTerrainLayers) {
        w.revealTerrainLayers=false;
        showLayers=revealLayers=true;
    }
    if(idle && viewport.isFieldMode() && w.paintTool==PaintTool::Density && !restorePaintSelection &&
       draft.stack==mat::current() && !ImGui::IsAnyItemActive()) {
        const auto* row=paintLayer(w.paintTool,w.selection,draft.stack);
        auto& db=core::fields::library();
        if(row && mat::canAuthorDensity(*row,db)) {
            const auto selected=row->id;
            // On a normal paint stroke even an erase-all session must isolate
            // the selected lane from other editable consumers.
            const bool all=w.eraseAllVegetation && viewport.brushOwner().paint.brush.op==core::fields::Op::Erase;
            if(!mat::prepareDensity(draft.stack,selected,all,db)) {
                w.paintNotice="Cannot prepare independent density fields. Check the field budget.";
            } else if(draft.stack!=mat::current()) {
                draft.layer=selected;
                commit(scene);
                selectPaintLayer(w,w.paintTool,*activeRow());
                w.paintNotice="Local overrides preserve procedural density outside the stroke.";
            }
        }
    }
    if(w.createPaintLayer) {
        w.createPaintLayer=false;
        createPaintLayer(scene,viewport);
    }
    if(w.paintLayerHistory) {
        const bool redo=w.paintLayerHistory>0;
        w.paintLayerHistory=0;
        auto& source=redo ? future : past;
        if(canHistory(redo) && source.back().paintLayer) {
            history(redo,scene);
            w.paintNotice=notice;
        }
    }
    if(restorePaintSelection) {
        restorePaintSelection=false;
        draft.layer=restoredLayer;
        if(auto* row=activeRow()) {
            if(distributionTool(w.paintTool) && !row->uri.empty()) selectPaintLayer(w,w.paintTool,*row);
            else w.chooseLayer(row->id,row->field,row->channel,row->locked);
        } else w.chooseField(0);
    }
    w.undoPaintLayer=canHistory(false) && past.back().paintLayer && past.back().paintLayer==w.selection.layer;
    w.redoPaintLayer=canHistory(true) && future.back().paintLayer;
    if(idle) {
        openRequest(assets.takeGeology(),viewport);
        replay(scene,terrain,viewport);
        stress(scene,viewport);
    }
    bool owns=false;
    const auto track=[&] {
        owns|=ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    };
    if(showLayers) {
        Workspace::reveal(layerTitle,revealLayers);
        if(ImGui::Begin(layerTitle,&showLayers)) {
            track();
            ImGui::BeginDisabled(!idle);
            if(w.selection.layer && w.inspectTab(DetailsKind::TerrainLayer)) w.scrollLayer=true;
            assignments(viewport);
            ImGui::EndDisabled();
        }
        ImGui::End();
    }
    const bool standalone=detached;
    if(standalone) {
        ImGui::SetNextWindowSize(ImVec2(540,480),ImGuiCond_FirstUseEver);
        if(ImGui::Begin("Material Preview",&detached)) {
            track();
            if(ImGui::Button("Embed preview")) { detached=false; open=true; }
            if(mat::valid(selected())) drawMaterialPreview(selected());
        }
        ImGui::End();
    }
    if(open) {
        Workspace::reveal(materialTitle,reveal);
        ImGui::SetNextWindowSize(ImVec2(360,720),ImGuiCond_FirstUseEver);
        if(ImGui::Begin(materialTitle,&open)) {
            track();
            ImGui::BeginDisabled(!idle);
            browser(viewport);
            const bool valid=mat::valid(selected());
            const bool dirty=selected()!=*mat::find(draft.stack,draft.asset);
            ImGui::BeginDisabled(!dirty || !valid);
            if(ImGui::Button("Apply to Terrain")) apply(scene);
            ImGui::EndDisabled();
            collection::next("Revert");
            ImGui::BeginDisabled(!dirty);
            if(ImGui::Button("Revert")) {
                edits.erase(draft.asset);
                notice.clear();
            }
            ImGui::EndDisabled();
            collection::next("Applied");
            ImGui::TextDisabled("%s",dirty?"Draft":"Applied");
            if(!notice.empty()) ImGui::TextWrapped("%s",notice.c_str());
            if(!valid) ImGui::TextWrapped("Give each component a positive occurrence weight.");
            const bool previewOpen=!standalone && section(0,"Preview") && valid;
            auto preview=[&] {
                if(ImGui::SmallButton("Detach preview")) detached=true;
                const auto& sample=materialPreview::request;
                const auto camera=sample.camera;
                const float radius=sample.radius;
                drawMaterialPreview(selected());
                if(!(camera==sample.camera) || radius!=sample.radius) ImGui::MarkIniSettingsDirty();
            };
            const bool split=previewOpen && collection::canSplit(15);
            if(split) {
                if(collection::beginUpper("Preview size",10,4)) preview();
                ImGui::EndChild();
            }
            {
                collection::Body parametersList("Material",draft.stack.assets.size(),collection::key(draft.asset));
                if(parametersList) {
                    if(previewOpen && !split) preview();
                    const char* tabs[]={"Parameters","Palette"};
                    for(int i:{0,2}) {
                        if(i) ImGui::SameLine();
                        if(tab==i) ImGui::PushStyleColor(ImGuiCol_Button,ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
                        const bool click=ImGui::Button(tabs[i/2]);
                        if(tab==i) ImGui::PopStyleColor();
                        if(click) {
                            tab=i;
                            ImGui::MarkIniSettingsDirty();
                        }
                    }
                    if(tab==0) parameters(); else colors();
                }
            }
            ImGui::EndDisabled();
        }
        ImGui::End();
    }
    if(viewport.showDetails && (w.frameDetails==DetailsKind::Material || w.frameDetails==DetailsKind::TerrainLayer)) {
        if(ImGui::Begin("Details",&viewport.showDetails)) {
            track();
            ImGui::BeginDisabled(!idle);
            if(w.frameDetails==DetailsKind::Material) details();
            else layerDetails(terrain,viewport,grass);
            if(!notice.empty() && !open) ImGui::TextWrapped("%s",notice.c_str());
            ImGui::EndDisabled();
        }
        ImGui::End();
    }
    if(w.details==DetailsKind::TerrainLayer) {
        if(auto* row=activeRow()) {
            auto& choice=w.selection;
            // Keep a directly selected colorization mask while inspecting
            // its parent. Its primary color reference is independently editable.
            const bool tint=(choice.field && choice.field==row->vegetationColor) ||
                (!row->uri.empty() && viewport.isFieldMode() && w.paintTool==PaintTool::VegetationColor);
            const auto field=tint ? row->vegetationColor :
                choice.field && choice.field==row->mask ? row->mask : row->field;
            const auto lane=tint ? 0u : row->channel;
            if(choice.layer!=row->id || choice.field!=field || choice.channel!=lane || choice.locked!=row->locked)
                w.chooseLayer(row->id,field,lane,row->locked);
            scene.clearSelection();
        } else viewport.clearPrimary();
    }
    if(before!=open || beforeLayers!=showLayers || standalone!=detached) ImGui::MarkIniSettingsDirty();
    if(!ImGui::IsPopupOpen(nullptr,ImGuiPopupFlags_AnyPopup)) focused=owns;
    // Layer gestures and library additions publish separately from working
    // asset copies. Parameter edits reach this stack only through Apply.
    if(idle && !ImGui::IsAnyItemActive()) commit(scene);
}
}
