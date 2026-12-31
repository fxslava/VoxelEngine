#ifdef VOXEL_DX12_ONLY
#include "editor/panels/collectionLayout.h"
#include "editor/panels/fieldPanel.h"
#include "editor/alphaMappingControls.h"
#include "core/geologyFields.h"
#include "material/proceduralAssets.h"
#include "material/densityAuthoring.h"
#include "editor/input/sectionReplay.h"
#include "editor/input/fieldReplay.h"
#include "editor/panels/viewportPanel.h"
#include "editor/editorScene.h"
#include "editor/editorCamera.h"
#include "editor/sceneEdits.h"
#include "editor/modelPicking.h"
#include <chrono>
#include <stdexcept>
#include "editor/sculptPath.h"
#include "scene/sceneSerializer.h"
#include <imgui_internal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <nlohmann/json.hpp>

namespace editor {
using namespace core::fields;
using namespace compute::svo;
namespace {
constexpr const char* formats[]={"R8_UNORM","R16_UNORM","RGBA8_UNORM","BC1","BC4","BC5","BC7"};
constexpr const char* roles[]={"Scalar","Two channels","Color","Four weights","Vegetation","Colormap"};
constexpr auto accent=IM_COL32(93,220,217,255);
constexpr auto clampInput=ImGuiSliderFlags_AlwaysClamp;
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

// Use the same triangle intersections as sculpt picking. Sample once at
// fine XZ cell centers. Missing columns remain holes, never infinite prisms.
HeightField sampleSheet(modeling::Ray ray,VoxelEditGrid grid,TerrainSampler source,
                        Desc desc,Value inside,int radius,float thickness,float feather,bool both) {
    ray.cast(grid,source);
    if(ray.result!=TerrainRay::Hit)
        throw std::runtime_error("Aim the viewport center at a visible terrain surface and retry.");
    HeightField sheet;
    sheet.below=thickness;
    sheet.above=both ? thickness : 0.f;
    sheet.feather=feather;
    const float step=desc.pitch();
    const int cx=int(std::floor((ray.point.x-desc.origin[0])/step));
    const int cz=int(std::floor((ray.point.z-desc.origin[2])/step));
    const float reach=grid.pitch*float(radius+1);
    const int half=4*radius;
    const unsigned count=unsigned(channels(desc.role));
    for(int z=std::max(0,cz-half);z<=cz+half;++z) {
        for(int x=std::max(0,cx-half);x<=cx+half;++x) {
            const int dx=x-cx,dz=z-cz;
            if(dx*dx+dz*dz>half*half) continue;
            const TerrainPoint top{desc.origin[0]+(x+.5f)*step,ray.point.y+reach,
                                   desc.origin[2]+(z+.5f)*step};
            TerrainHit hit{};
            const auto state=raycastTerrain(grid,source,top,{0,-1,0},2*reach,hit,true);
            if(state==TerrainRay::Pending) throw std::runtime_error("Terrain unavailable during capture. Retry.");
            // A trace starting inside a cliff can exit through its ceiling.
            // Leave these cases for explicit volume paint.
            if(state!=TerrainRay::Hit || hit.normal.y<=0) continue;
            auto& tile=sheet.tiles.try_emplace(Key{x>>4,0,z>>4},count).first->second;
            const unsigned i=unsigned((x&15)+16*(z&15));
            tile.heights[i]=hit.point.y;
            for(unsigned c=0;c<count;++c)
                tile.values[count*i+c]=uint8_t(std::clamp(inside[c],0.f,1.f)*255.f+.5f);
        }
    }
    if(sheet.tiles.empty()) throw std::runtime_error("No upward-facing surface found. Try a 3D field for walls.");
    return sheet;
}
}

std::string FieldPanel::workspaceState() const {
    using Json=nlohmann::json;
    Json bank=Json::array();
    for(const Brush* b : {&brush,&presets[0],&presets[1],&presets[2]})
        bank.push_back({int(b->op),int(b->mode),b->radius,b->strength,b->falloff,b->spacing,b->mask,b->value,
                        b->exponent,b->invert,b->alphaIndex,b->rotation,b->scale,b->invertAlpha,owner.palette.maskName(b->alpha),
                        b->mapping.world,b->mapping.offset});
    const bool colorizing=colorTool(currentTool);
    if(colorizing) {
        bank[0][0]=int(maskOperation);
        bank[0][7]=maskValue;
    }
    return Json{{"preset",preset},{"depth",depth},{"sphere",sphere},{"bank",bank},
                {"color",colorizing?brush.value:colorValue},{"colorOp",int(colorizing?brush.op:colorOperation)}}.dump();
}

void FieldPanel::restoreWorkspace(const std::string& text) {
    const auto doc=nlohmann::json::parse(text);
    Brush settings[4];
    auto number=[](const nlohmann::json& j,float lo,float hi) {
        const float value=j.get<float>();
        if(!std::isfinite(value) || value<lo || value>hi) throw std::runtime_error("paint settings");
        return value;
    };
    for(int i=0;i<4;++i) {
        const auto& s=doc.at("bank").at(i);
        auto& b=settings[i];
        b.op=Op(int(number(s.at(0),0,5)));
        b.mode=Mode(int(number(s.at(1),0,2)));
        b.radius=number(s.at(2),.000001f,2e11f);
        b.strength=number(s.at(3),0,1);
        b.falloff=number(s.at(4),0,1);
        b.spacing=number(s.at(5),.05f,2.f);
        b.mask=uint32_t(number(s.at(6),0,15));
        if(s.size()>8) {
            b.exponent=number(s.at(8),.1f,5.f);
            b.invert=s.at(9).get<bool>();
            b.alphaIndex=int(number(s.at(10),0,builtinAlphaCount-1));
            b.alpha=s.size()>14 ? owner.palette.maskNamed(s.at(14).get<std::string>()) : owner.palette.maskAt(b.alphaIndex);
            b.rotation=number(s.at(11),-6.284f,6.284f);
            b.scale=number(s.at(12),.1f,10.f);
            b.invertAlpha=s.at(13).get<bool>();
            if(s.size()>15) {
                b.mapping.world=s.at(15).get<bool>();
                b.mapping.offset=s.at(16).get<std::array<float,2>>();
                if(!b.mapping.valid()) throw std::runtime_error("Invalid alpha offset.");
            }
        }
        for(int k=0;k<4;++k) b.value[k]=number(s.at(7).at(k),0,1);
    }
    const auto selected=int(number(doc.at("preset"),0,2));
    const auto rayDepth=number(doc.at("depth"),.01f,100000.f);
    auto rgba=colorValue;
    if(doc.contains("color"))
        for(int k=0;k<4;++k) rgba[k]=number(doc.at("color").at(k),0,1);
    const auto operation=doc.contains("colorOp") ? Op(int(number(doc.at("colorOp"),0,1))) : Op::Replace;
    sphere=doc.at("sphere").get<bool>();
    depth=rayDepth;
    preset=1;
    brush=selected==1?settings[0]:settings[2];
    maskValue=brush.value;
    maskOperation=brush.op;
    colorValue=rgba;
    colorOperation=operation;
    if(colorTool(currentTool)) {
        brush.value=colorValue;
        brush.op=colorOperation;
    }
    std::copy(settings+1,settings+4,presets);
}

void FieldPanel::failed(const char* fallback) {
    message=library().error();
    if(message.empty()) message=fallback;
}

void FieldPanel::select(ViewportPanel& viewport,Id id) {
    auto& w=viewport.workspace;
    if(id) {
        w.chooseField(id);
        w.selection.linkField(isolith::materials::current());
    } else viewport.clearPrimary();
    creating=confirmLoss=false;
    draft=library().get(id);
    message.clear();
}

void FieldPanel::syncSelection(EditorScene& scene,ViewportPanel& viewport) {
    auto& w=viewport.workspace;
    auto& choice=w.selection;
    const auto& stack=isolith::materials::current();
    auto& db=library();
    auto& view=overlay();
    if(w.details==DetailsKind::Field && choice.field) {
        PrimarySelection links{0,0,choice.field};
        links.linkField(stack);
        // Keep a disambiguated selection when inspecting a shared mask.
        if(!links.ambiguous() || !choice.layer) choice=links;
    }
    const auto tool=w.paintTool;
    auto d=db.get(choice.field);
    auto chooseRow=[&](const auto& row) {
        selectPaintLayer(w,tool,row);
        d=db.get(paintField(tool,row));
    };
    bool active=viewport.isFieldMode();
    const bool activating=w.selectPaintTarget || (!visualization.active && choice.sculpt);
    if(active && activating && !busy()) {
        w.selectPaintTarget=false;
        message.clear();
        auto& retained=remembered[int(tool)];
        if(!choice.field && !choice.layer && retained.field) {
            const auto prior=db.get(retained.field);
            if(tool==PaintTool::Mask && prior.id && prior.visible && !prior.locked) {
                select(viewport,prior.id);
                d=prior;
                if(choice.ambiguous() && retained.layer) {
                    const auto restore=[&](const auto& rows) {
                        for(const auto& row:rows)
                            if(row.id==retained.layer && (row.field==d.id || row.mask==d.id))
                                w.chooseLayer(row.id,d.id,row.channel,row.locked);
                    };
                    restore(stack.layers);
                    restore(stack.surfaces);
                    restore(stack.colors);
                    restore(stack.distributions);
                }
            } else if(auto* layer=paintLayer(tool,retained,stack);
                      layer && paintField(tool,*layer)==retained.field && editablePaintLayer(tool,*layer,db)) {
                chooseRow(*layer);
            }
        }
        // Auto-pick only when activating a tool. Ordinary selection must
        // never silently transfer a gesture away from the requested row.
        if(tool==PaintTool::Mask) {
            if(!d.id || color(d.role)) {
                for(const auto& candidate:db.list()) {
                    if(candidate.locked || !candidate.visible || color(candidate.role)) continue;
                    PrimarySelection linked{0,0,candidate.id};
                    linked.linkField(stack);
                    if(linked.locked) continue;
                    select(viewport,candidate.id);
                    d=candidate;
                    break;
                }
            }
        } else if(!choice.ambiguous()) {
            auto* row=paintLayer(tool,choice,stack);
            if(row) chooseRow(*row);
            else if(!(tool==PaintTool::Colorize && d.id && color(d.role))) {
                auto chooseFirst=[&](const auto& rows) {
                    for(const auto& candidate:rows)
                        if(editablePaintLayer(tool,candidate,db) || (tool==PaintTool::Density &&
                           isolith::materials::canAuthorDensity(candidate,db))) {chooseRow(candidate); return true;}
                    return false;
                };
                if(!chooseFirst(paintRows(tool,stack)) && tool==PaintTool::Terrain) chooseFirst(stack.surfaces);
            }
        }
    }
    if(w.details==DetailsKind::Field || w.details==DetailsKind::TerrainLayer) scene.clearSelection();
    if(active && activating && tool==PaintTool::Mask && !d.id && owner.sculptEnabled()) {
        viewport.setFieldMode(false);
        active=false;
    }
    if(active && !busy()) {
        if(currentTool!=tool) {
            if(colorTool(currentTool) && !colorTool(tool)) {
                colorValue=brush.value;
                colorOperation=brush.op;
                brush.value=maskValue;
                brush.op=maskOperation;
            } else if(colorTool(tool) && !colorTool(currentTool)) {
                maskValue=brush.value;
                maskOperation=brush.op;
                brush.value=colorValue;
                brush.op=colorOperation;
            }
            currentTool=tool;
        }
        auto* row=paintLayer(tool,choice,stack);
        const bool direct=tool==PaintTool::Mask;
        const bool unboundColor=tool==PaintTool::Colorize && !choice.references && d.id &&
            color(d.role) && db.heightfield(d.id);
        const bool compatible=direct ? d.id && !color(d.role) :
            unboundColor || (row && paintField(tool,*row)==d.id && editablePaintLayer(tool,*row,db));
        const Id id=compatible ? d.id : 0;
        const unsigned channel=colorTool(tool) ? 0 : choice.channel;
        if(owner.paint.target!=id || targetLayer!=choice.layer || targetChannel!=channel || activating) {
            if(owner.paint.target!=id && !(tool==PaintTool::Terrain && targetLayer && id))
                volumePaint=false;
            if(tool==PaintTool::Terrain && targetLayer && id && !activating &&
               targetChannel<brush.value.size() && channel<brush.value.size())
                brush.value[channel]=brush.value[targetChannel];
            owner.paint.target=id;
            if(targetLayer!=choice.layer || activating) inspectMask=false;
            targetLayer=choice.layer;
            targetChannel=channel;
            brush.mask=color(d.role) ? 15u : choice.layer && channel<4 ? 1u<<channel : (1u<<channels(d.role))-1;
            if(id) brush.radius=std::clamp(brush.radius,d.pitch(),24*d.pitch());
        }
        owner.paint.locked=choice.locked || !compatible;
        if(id && !owner.paint.locked) remembered[int(tool)]=choice;
        if(colorTool(tool) && brush.op!=Op::Erase) brush.op=Op::Replace;
    }
    unsigned lane=choice.layer ? choice.channel : 4;
    if(!choice.layer && channels(d.role)>1)
        for(unsigned i=0;i<4;i++) if(brush.mask==(1u<<i)) lane=i;
    const bool returning=visualization.active && !active;
    // A layer's field is a write target. Only explicit inspection borrows
    // the raw mask view, without switching tools or changing stroke routing.
    if(!active || tool!=PaintTool::Terrain || targetLayer!=choice.layer) inspectMask=false;
    const auto displayTool=inspectMask ? PaintTool::Mask : tool;
    viewport.setRenderMode(visualization.apply(viewport.renderMode(),view,active,displayTool,d,lane));
    if(active && tool==PaintTool::Colorize && !choice.references && d.id && d.visible && db.heightfield(d.id)) {
        view.visualize(Visualization::Selected);
        view.display=Display::RGB;
        view.opacity=1;
    }
    // A manually inspected field can differ from the last brush target.
    // Keep that diagnostic until the user next changes primary selection.
    if(active || view.display==Display::Off || (!returning && lastPrimary!=d.id) ||
       (view.selected && !db.get(view.selected).id)) view.selected=d.id;
    lastPrimary=d.id;
}

void FieldPanel::history(EditorScene& scene,bool redo) {
    if(redo ? painter().redo() : painter().undo()) {
        scene.markDirty();
        message=redo ? "Field stroke redone." : "Field stroke undone.";
    } else message="No field stroke available.";
}

void FieldPanel::updateCapture(EditorScene& scene,ViewportPanel& viewport,const EditorCamera& camera,
                               const TerrainPanel::Factory& factory,bool blocked) {
    const auto current=editsOf(scene.registry());
    try {
        if(current && !capture.result.valid() && (!capture.pitch || creating)) {
            const auto& settings=core::SceneSerializer::voxelSettingsOf(scene.registry());
            capture.pitch=settings.gridX ? (settings.worldMax.x-settings.worldMin.x)/(32.f*settings.gridX) : 0.f;
        }
        if(capture.requested) {
            capture.requested=false;
            modeling::Ray ray;
            if(!creating || blocked || !factory || !current ||
               !bindEditGrid(current,core::SceneSerializer::voxelSettingsOf(scene.registry())) ||
               !ray.aim(camera,0,0,1.f))
                throw std::runtime_error("Finish the active edit and aim at the terrain.");
            const auto grid=current->terrain().grid();
            auto sample=factory(true); // TerrainPanel supplies a private composed L0 cache.
            if(!sample || !(grid.pitch>0)) throw std::runtime_error("Terrain sampler unavailable.");
            capture.field=draft;
            capture.field.origin={grid.originX,grid.originY,grid.originZ};
            capture.field.resolution=.25f*grid.pitch;
            capture.field.lod=0;
            capture.edit=scene.editVersion();
            capture.generation=current->contentGeneration();
            capture.result=std::async(std::launch::async,sampleSheet,ray,grid,std::move(sample),
                capture.field,capture.inside,capture.radius,capture.thickness,capture.feather,capture.both);
            message="Capturing frozen heights at the viewport center...";
        }
        if(!capture.result.valid() ||
           capture.result.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return;
        auto data=capture.result.get();
        if(!creating || blocked || !current || current->contentGeneration()!=capture.generation ||
           scene.editVersion()!=capture.edit)
            throw std::runtime_error("Scene changed during sampling. No field was created.");
        const auto id=library().createHeightfield(capture.field,std::move(data));
        if(!id) {failed("Cannot store this hybrid field. Check the name and page budgets.");return;}
        select(viewport,id);
        viewport.workspace.scrollField=true;
        scene.markDirty();
        message="Captured a frozen height band. Paint in Volume mode to add coverage outside it.";
    } catch(const std::exception& e) { message=e.what(); }
}

void FieldPanel::properties(EditorScene& scene,ViewportPanel& viewport,const Desc& active) {
    if(!creating && draft.id!=active.id) { draft=active; confirmLoss=false; }
    ImGui::BeginGroup();
    auto& d=draft;
    const bool create=!d.id;
    const bool hybrid=create ? capture.hybrid : bool(library().heightfield(d.id));
    const bool populated=!create && (hybrid || library().stats(d.id).pages);
    ImGui::PushItemWidth(-102);
    char name[256]{},description[4097]{};
    std::snprintf(name,sizeof(name),"%s",d.name.c_str());
    int binding=geology::preset(d);
    std::snprintf(description,sizeof(description),"%s",geology::notes(d).c_str());
    if(ImGui::InputText("Name",name,sizeof(name))) d.name=name;
    if(ImGui::InputText("Description",description,sizeof(description)))
        d.description=std::string(geology::tags[binding])+description;
    int role=int(d.role);
    ImGui::BeginDisabled(!create);
    if(ImGui::Combo("Meaning",&role,roles,IM_ARRAYSIZE(roles))) {
        geology::assign(d,0);
        binding=0;
        d.role=Role(role);
        d.format=channels(d.role)==1 ? Format::R16 : d.role==Role::Pair ? Format::BC5 :
            color(d.role) ? Format::BC7 : Format::RGBA8;
        d.srgb=false;
        d.fallback={d.role==Role::Vegetation ? .5f : 0.f,0,0,0};
    }
    ImGui::EndDisabled();
    if(d.role==Role::Scalar && !hybrid) {
        const bool compatible=!populated || geology::compatibleGrid(d);
        ImGui::BeginDisabled(!compatible && !binding);
        if(ImGui::Combo("Geology",&binding,"None\0Reddish Granite / ridge\0Talus\0Sand\0Rounded gravel\0"))
            geology::assign(d,binding);
        ImGui::EndDisabled();
        if(!compatible) ImGui::TextWrapped("Geology needs the Mountain grid. Start with an empty scalar field.");
        if(binding) {
            const auto used=geology::bindings(library())[binding-1];
            if(used && (!d.id || used<d.id))
                ImGui::TextWrapped("A lower ID takes precedence. Hide that field to use this one.");
            ImGui::TextWrapped("Trilinear support, zero outside painted cells. Hidden fields are ignored.");
        }
    }
    if(ImGui::BeginCombo("GPU format",formats[int(d.format)])) {
        for(int i=0;i<IM_ARRAYSIZE(formats);++i)
            if(compatible(d.role,Format(i)) && ImGui::Selectable(formats[i],int(d.format)==i))
                d.format=Format(i);
        ImGui::EndCombo();
    }
    if(d.format==Format::BC1) ImGui::TextDisabled("BC1 stores binary coverage.");
    if(color(d.role)) ImGui::Checkbox("sRGB storage",&d.srgb);
    ImGui::BeginDisabled(binding!=0);
    combo("Sampling",d.filter,"Nearest\0Trilinear\0");
    if(create && hybrid) {
        ImGui::SeparatorText("Frozen height band");
        ImGui::TextWrapped("Center the viewport on terrain. Capture the first upward-facing surface per XZ column in a local patch.");
        const float fine=.25f*capture.pitch;
        ImGui::SliderInt("Radius (L0)",&capture.radius,1,16,"%d voxels",clampInput);
        ImGui::TextDisabled("Radius %.4g m   Fine pitch %.5g m",capture.radius*capture.pitch,fine);
        ImGui::TextDisabled("4x finer than terrain L0 (two levels)");
        const float low=std::max(.00001f,2*fine);
        capture.thickness=std::clamp(capture.thickness,low,16*low);
        ImGui::DragFloat("Thickness",&capture.thickness,low*.02f,low,16*low,"%.4g m",clampInput);
        ImGui::Checkbox("Two-sided",&capture.both);
        ImGui::SetItemTooltip("Below only, or the same thickness above and below the captured heights.");
        capture.feather=std::clamp(capture.feather,.01f*low,capture.thickness);
        ImGui::DragFloat("Feather",&capture.feather,low*.01f,.01f*low,capture.thickness,"%.4g m",clampInput);
        valueControl("Inside",capture.inside,d.role);
        ImGui::TextWrapped("The field returns its default beyond the band. Sculpting does not move the sampled heights.");
    } else {
        ImGui::BeginDisabled(populated);
        ImGui::DragFloat3("Origin",d.origin.data(),.1f,0,0,"%.2f");
        ImGui::DragFloat("Resolution",&d.resolution,.005f,.00001f,100000.f,"%.5f m",clampInput);
        int level=int(d.lod);
        if(ImGui::SliderInt("LOD",&level,0,16,"%d",clampInput)) d.lod=uint32_t(level);
        ImGui::EndDisabled();
        if(populated) ImGui::TextDisabled("Grid fixed while the field contains data.");
        ImGui::TextDisabled("Cell pitch   %.5g m",d.pitch());
    }
    if(d.role==Role::Vegetation) ImGui::TextDisabled("Default 0.5 preserves the source mask.");
    else if(d.role==Role::Colormap) ImGui::TextDisabled("Zero alpha preserves the source color.");
    else valueControl("Default",d.fallback,d.role);
    ImGui::EndDisabled();
    ImGui::SeparatorText("Page budgets");
    ImGui::InputScalar("RAM",ImGuiDataType_U32,&d.ramPages);
    ImGui::InputScalar("GPU",ImGuiDataType_U32,&d.gpuPages);
    ImGui::InputScalar("Disk",ImGuiDataType_U32,&d.diskPages);
    ImGui::PopItemWidth();
    ImGui::EndGroup();
    if(ImGui::IsItemEdited()) confirmLoss=false;
    const bool convert=populated && (d.format!=active.format || d.srgb!=active.srgb);
    if(convert) {
        ImGui::TextDisabled("Runtime conversion can reduce precision.");
        ImGui::Checkbox("Allow lossy runtime conversion",&confirmLoss);
    }
    if(!message.empty()) ImGui::TextWrapped("%s",message.c_str());
    ImGui::BeginDisabled(d.name.empty() || (convert && !confirmLoss));
    if(create && hybrid) {
        if(ImGui::Button("Capture and create")) capture.requested=true;
    } else if(ImGui::Button(create ? "Create" : "Apply")) {
        const auto id=create ? library().create(d) : library().update(d,confirmLoss) ? d.id : 0;
        if(id) {
            if(create) select(viewport,id);
            else brush.radius=std::clamp(brush.radius,d.pitch(),24*d.pitch());
            scene.markDirty();
            message.clear();
            creating=confirmLoss=false;
        } else failed("Check field settings.");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if(ImGui::Button(create ? "Cancel" : "Revert")) {
        draft=active;
        message.clear();
        creating=confirmLoss=false;
    }
}

void FieldPanel::brushControls(const Desc& d,const EditorCamera& camera) {
    ImGui::PushItemWidth(-84);
    if(library().heightfield(d.id)) {
        ImGui::Checkbox("Volume paint",&volumePaint);
        ImGui::TextWrapped(volumePaint ? "A 3D stamp can coat cave walls or exposed rock outside the band." :
            "Paint only inside the frozen band. Enable Volume paint for caves.");
    }
    ImGui::Checkbox("Show 3D brush extent",&sphere);
    sectionReplay().widget(SectionReplay::Sphere);
    ImGui::SetItemTooltip("Draw the full spherical brush, including both sides of the section.");
    if(colorTool(currentTool)) {
        if(brush.op!=Op::Erase) brush.op=Op::Replace;
        combo("Operation",brush.op,"Replace color\0Erase coverage\0");
    } else if(currentTool==PaintTool::Density) {
        combo("Operation",brush.op,"Paint / Replace\0Erase vegetation\0Add\0Subtract\0Smooth\0Fill\0");
    } else if(currentTool==PaintTool::Terrain && surfaceLayer(targetLayer,isolith::materials::current())) {
        combo("Operation",brush.op,"Paint / Replace\0Erase coating\0Add\0Subtract\0Smooth\0Fill\0");
    } else combo("Operation",brush.op,"Paint / Replace\0Erase to default\0Add\0Subtract\0Smooth\0Fill\0");
    ImGui::DragFloat("Radius",&brush.radius,.05f*d.pitch(),d.pitch(),24*d.pitch(),"%.3f m",clampInput);
    ImGui::SliderFloat("Strength",&brush.strength,0,1,"%.2f",clampInput);
    float hardness=1-brush.falloff;
    if(ImGui::SliderFloat("Hardness",&hardness,0,1,"%.2f",clampInput)) brush.falloff=1-hardness;
    ImGui::SliderFloat("Falloff",&brush.exponent,.1f,5.f,"%.2f",clampInput);
    ImGui::Checkbox("Invert",&brush.invert);
    if(ImGui::BeginCombo("Alpha",brush.alpha?brush.alpha->name.c_str():"Solid")) {
        for(size_t i=0;i<owner.palette.maskCount();i++) {
            const auto& mask=owner.palette.maskAt(i);
            ImGui::PushID(int(i));
            if(ImGui::Selectable(mask?mask->name.c_str():"Solid",brush.alpha==mask)) {
                brush.alphaIndex=i<builtinAlphaCount ? int(i) : 0;
                brush.alpha=mask;
            }
            ImGui::PopID();
        }
        ImGui::TextDisabled("Import PNG in Sculpt Brushes");
        ImGui::EndCombo();
    }
    if(brush.alpha) {
        drawAlphaMapping(brush.mapping);
        ImGui::SliderAngle("Rotation",&brush.rotation);
        ImGui::SliderFloat("Scale",&brush.scale,.1f,10.f,brush.mapping.world?"%.2f m":"%.2f R",clampInput);
        ImGui::Checkbox("Invert alpha",&brush.invertAlpha);
    }
    ImGui::SliderFloat("Spacing",&brush.spacing,.05f,2.f,"%.2f x",clampInput);
    ImGui::SetItemTooltip("Distance between stamps in brush radii.");
    if(brush.op!=Op::Smooth && brush.op!=Op::Erase) {
        if(targetLayer && !color(d.role) && targetChannel<unsigned(channels(d.role)))
            ImGui::SliderFloat(currentTool==PaintTool::Density ? "Density" : currentTool==PaintTool::Terrain ? "Weight" : "Value",
                               &brush.value[targetChannel],0,1,"%.3f",clampInput);
        else valueControl(color(d.role) ? "Linear RGB" : "Value",brush.value,d.role);
    }
    if(channels(d.role)>1 && !color(d.role) && !targetLayer) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Channels");
        const char* labels[]={"R","G","B","A"};
        for(int i=0;i<channels(d.role);++i) {
            ImGui::SameLine();
            ImGui::CheckboxFlags(labels[i],&brush.mask,1u<<i);
        }
    }
    if(color(d.role)) {
        brush.mask=15;
        if(brush.op==Op::Replace || brush.op==Op::Fill)
            ImGui::SliderFloat("Coverage",&brush.value[3],0,1,"%.2f",clampInput);
    } else if(targetLayer && targetChannel<unsigned(channels(d.role))) {
        brush.mask=1u<<targetChannel;
        ImGui::TextDisabled("Assigned channel   %c","RGBA"[targetChannel]);
    }
    if(!(brush.mask & ((1u<<channels(d.role))-1))) {
        ImGui::TextDisabled("Select a channel to paint.");
        if(ImGui::Button("Enable all channels")) brush.mask=(1u<<channels(d.role))-1;
    }
    if(currentTool==PaintTool::Density)
        ImGui::TextWrapped("Density is multiplied by the layer setting. Erase removes vegetation even on inverted masks.");
    else if(currentTool==PaintTool::VegetationColor)
        ImGui::TextWrapped("Coverage blends vegetation color at the roots. Erase reveals the asset and terrain tint.");
    else if(d.role==Role::Vegetation) ImGui::TextWrapped("0 suppresses grass, 0.5 keeps the source and 1 adds grass.");
    else if(color(d.role)) ImGui::TextWrapped("Coverage controls how strongly the layer affects the terrain.");
    ImGui::PopItemWidth();
}

void FieldPanel::sectionControls(const Desc& d,const EditorCamera& camera) {
    auto& view=overlay();
    bool section=view.section;
    if(ImGui::Checkbox("Cross Section",&section)) toggleSection(camera);
    ImGui::SetItemTooltip("Place a section in front of the camera. Drag its cyan handle in the viewport.");
    if(!view.section) return;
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
            if(auto sheet=library().heightfield(d.id);sheet && sheet->grid) {
                const auto& g=*sheet->grid;
                view.plane=axis==1 ? g.y0+.5f*g.range : d.origin[axis]+2*d.pitch()*g.cells;
            } else if(entries.empty()) view.plane=d.origin[axis];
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
    ImGui::SameLine();
    ImGui::Checkbox("Field only",&view.fieldOnly);
    ImGui::SetItemTooltip("Inspect a raw field slice, including air and cavities. Disables terrain clipping.");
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

void FieldPanel::controls(EditorScene& scene,ViewportPanel& viewport,const EditorCamera&) {
    auto& data=library();
    auto& view=overlay();
    auto rows=data.list();
    const auto& selected=viewport.workspace.selection.field;
    const auto active=data.get(selected);
    auto inspect=[&] { viewport.workspace.inspect(DetailsKind::Field); };
    const bool plain=ImGui::Button("+ New");
    collection::next("+ Hybrid");
    const bool hybrid=ImGui::Button("+ Hybrid");
    ImGui::SetItemTooltip("Create a frozen height band with sparse 3D paint overrides.");
    if(plain || hybrid) {
        capture.hybrid=hybrid;
        capture.both=true;
        capture.thickness=std::max(1.f,capture.pitch);
        capture.feather=std::max(.01f,.25f*capture.pitch);
        capture.inside={1,1,1,1};
        viewport.workspace.chooseField(0);
        Desc d;
        d.name=std::string(hybrid ? "Height band " : "Field ")+std::to_string(rows.size()+1);
        draft=d;
        creating=true;
        confirmLoss=false;
        message.clear();
        inspect();
    }
    collection::next("Duplicate");
    ImGui::BeginDisabled(!active.id);
    if(ImGui::Button("Duplicate")) {
        std::string name=active.name+" copy";
        for(unsigned n=2;std::any_of(rows.begin(),rows.end(),[&](const auto& d){return d.name==name;});++n)
            name=active.name+" copy "+std::to_string(n);
        if(const auto id=data.duplicate(active.id,name)) {
            select(viewport,id);
            inspect();
            scene.markDirty();
        } else failed("Unable to duplicate.");
    }
    ImGui::EndDisabled();
    collection::next("Delete");
    ImGui::BeginDisabled(!active.id || active.locked);
    if(ImGui::Button("Delete")) ImGui::OpenPopup("Delete field?");
    ImGui::EndDisabled();
    if(ImGui::BeginPopupModal("Delete field?",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("Delete %s and its authored pages?",active.name.c_str());
        ImGui::TextDisabled("Stroke undo cannot recover a deleted field.");
        if(ImGui::Button("Delete")) {
            if(data.remove(active.id)) {
                if(viewport.isFieldMode()) viewport.setFieldMode(false);
                select(viewport,0);
                scene.markDirty();
            } else failed("Unable to delete.");
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if(ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    const auto d=data.get(view.selected);
    if(viewport.workspace.selection.ambiguous())
        ImGui::TextWrapped("Shared field. Choose a terrain layer to paint its assigned channel.");
    if(!viewport.isFieldMode() && view.visualization()!=Visualization::Lit) {
        ImGui::PushItemWidth(-80);
        if(view.isolate && d.id && view.display!=Display::Off) {
            int channel=int(view.display)-1;
            if(ImGui::Combo("Channel",&channel,"Grayscale (R)\0RGB\0Red\0Green\0Blue\0Alpha\0Automatic\0"))
            {
                view.display=Display(channel+1);
            }
        } else if(view.isolate) ImGui::TextDisabled("Select a visible field.");
        ImGui::SliderFloat("Opacity",&view.opacity,0,1,"%.2f",clampInput);
        ImGui::PopItemWidth();
    }
    if(Workspace::emptyClick()) select(viewport,0);
    if(!message.empty()) ImGui::TextWrapped("%s",message.c_str());
    if(rows.empty()) {
        ImGui::SeparatorText("No fields");
        ImGui::TextWrapped("Create a field to paint through terrain. Field edits leave the terrain shape intact.");
    } else {
        const int sample=collection::replay();
        // Repeat the scrolled pointer test in the narrow floating panel.
        const int step=sample>=225 && sample<=247 ? sample-178 : sample;
        if(step==47) select(viewport,rows.back().id);
        if(step==61) viewport.workspace.scrollField=true;
        collection::Body list("Fields",rows.size(),collection::key(selected));
        if(list) {
            if(step==56) ImGui::SetScrollY(0);
            for(auto& d:rows) {
                ImGui::PushID(std::to_string(d.id).c_str());
                bool changed=ImGui::Checkbox("##visible",&d.visible);
                ImGui::SetItemTooltip("Show field");
                ImGui::SameLine();
                const collection::Columns columns;
                if(ImGui::Selectable(d.name.c_str(),d.id==selected,0,{columns.name,0})) {
                    if(d.id==selected) select(viewport,0);
                    else { select(viewport,d.id); inspect(); }
                }
                if(&d==&rows.front()) sectionReplay().widget(SectionReplay::FirstMask);
                list.reveal(d.id==selected,viewport.workspace.scrollField,d.id,"Field");
                if(step==49 && rows.size()>1 && &d==&rows[rows.size()-2]) collection::rememberRow();
                if(d.id==selected) viewport.workspace.scrollField=false;
                if(d.id==selected || (!selected && &d==&rows.front())) fieldReplay().capture(FieldReplay::Row);
                if(ImGui::BeginPopupContextItem("options")) {
                    if(ImGui::MenuItem("Deselect",nullptr,false,d.id==selected)) select(viewport,0);
                    if(ImGui::MenuItem("Show Details")) { if(selected!=d.id) select(viewport,d.id); inspect(); }
                    if(ImGui::MenuItem("Paint",nullptr,false,d.visible && !d.locked)) {
                        if(selected!=d.id) select(viewport,d.id);
                        const bool distribution=paintLayer(PaintTool::Density,viewport.workspace.selection,isolith::materials::current());
                        viewport.selectPaintTool(distribution ? (color(d.role) ? PaintTool::VegetationColor : PaintTool::Density)
                                                              : (color(d.role) ? PaintTool::Colorize : PaintTool::Mask));
                    }
                    ImGui::EndPopup();
                }
                ImGui::SetItemTooltip("%s\n%s   %s   L%u\n%s",d.name.c_str(),roles[int(d.role)],
                                      formats[int(d.format)],d.lod,d.description.c_str());
                changed|=columns.locked(d.locked);
                if(changed) {
                    if(data.update(d)) scene.markDirty();
                    else failed("Unable to change field state.");
                }
                ImGui::PopID();
            }
            if(Workspace::emptyClick()) select(viewport,0);
        }
    }
}

bool FieldPanel::ready() const {
    const auto d=library().get(owner.paint.target);
    return d.id && !owner.paint.locked && !d.locked && d.visible && (brush.mask & ((1u<<channels(d.role))-1));
}

bool FieldPanel::activateMask(ViewportPanel& viewport,Id id,unsigned channel) {
    const auto d=library().get(id);
    if(!d.id || d.locked || !d.visible || channel>=unsigned(channels(d.role))) return false;
    if(viewport.workspace.selection.field!=id) select(viewport,id);
    viewport.selectPaintTool(color(d.role) ? PaintTool::Colorize : PaintTool::Mask);
    return true;
}

bool FieldPanel::busy() const {
    return painter().active() || stamping || queued.has_value() || capture.requested || capture.result.valid();
}

void FieldPanel::cancel() {
    if(painter().active()) painter().end(true);
    if(owner.painting()) owner.finish();
    stamping=false;
    previous.reset();
    previousRay.reset();
    queued.reset();
    cursor.reset();
}

void FieldPanel::shutdown() {
    cancel();
    if(query.valid()) query.wait();
    if(capture.result.valid()) capture.result.wait();
    capture.result={};
    capture.requested=false;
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
    auto& p=painter();
    if(!p.active()) return;
    if(previous) {
        const float delta=sculpt::distance(previous->point,hit.point);
        if(delta<1.e-6f) return;
        // Never paint a chord across an occlusion or a depth discontinuity.
        if(InspectionPick::capture().crossesHole(previous->point,hit.point) ||
           (brush.mode!=Mode::Section && std::abs(previous->distance-hit.distance)>2*brush.radius))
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
    const auto d=library().get(owner.paint.target);
    using Family=BrushController::Family;
    using Event=BrushController::Event;
    const auto family=distributionTool(currentTool) ? Family::Distribution : color(d.role) ? Family::Color : Family::Scalar;
    const auto input=owner.route(keys,{family,d.id,ready()});
    if(input.event==Event::Cancel) {
        cancel();
        return;
    }
    if(!busy()) {
        for(int i=0;i<(colorTool(currentTool) ? 2 : 6);++i)
            if(keys.consume(A(int(A::SelectBrush1)+i))) {
                brush.op=Op(i);
                viewport.workspace.brushes(true,false);
            }
    }
    if(const auto direction=owner.takeHistory()) {history(scene,direction>0); return;}
    if(!ready()) { owner.adjustment.finish(false); cancel(); return; }
    if(color(d.role)) brush.mask=15;
    else if(targetLayer) brush.mask=1u<<targetChannel;
    auto& hardness=owner.paint.hardness;
    if(!owner.adjustment.active()) hardness=1-brush.falloff;
    auto param=[&](A action)->BrushAdjustment::Parameter {
        if(action==A::AdjustRadius) return {&brush.radius,d.pitch(),d.pitch()*24,"Radius"," m"};
        if(action==A::AdjustStrength) return {&brush.strength,.01f,1,"Strength",""};
        if(action==A::AdjustHardness) return {&hardness,0,1,"Hardness",""};
        return {};
    };
    if(!busy()) {
        owner.adjust(keys,param(keys.modal()),ImGui::GetMousePos());
        brush.falloff=1-hardness;
    }
    if(!keys.modalActive()) {
        BrushAdjustment::steps(keys,param);
        brush.radius=std::clamp(brush.radius,d.pitch(),d.pitch()*24);
    }
    const bool press=input.event==Event::Begin;
    Op op=brush.op;
    if(input.smooth && !colorTool(currentTool)) op=Op::Smooth;
    else if(input.inverse!=brush.invert) {
        if(op==Op::Add) op=Op::Subtract;
        else if(op==Op::Subtract) op=Op::Add;
        else if(op==Op::Erase) op=Op::Replace;
        else op=Op::Erase;
    }
    // Clipped terrain raycasts include the exposed cut face. Only an
    // explicit raw field slice can place stamps in air.
    brush.mode=view.section && (view.fieldOnly || sectionReplay().sectionOnly()) ? Mode::Section :
        volumePaint && library().heightfield(d.id) ? Mode::Volume : Mode::Surface;
    if(press) {
        Brush captured=brush;
        std::vector<DensityTarget> targets;
        // Surface channels are independent coverages. Never redistribute
        // them as geological weights, including when the same field is shared.
        captured.directMask=currentTool==PaintTool::Mask;
        if(currentTool==PaintTool::Terrain) {
            const auto& stack=isolith::materials::current();
            const auto* row=paintLayer(currentTool,viewport.workspace.selection,stack);
            if(!row || row->id!=targetLayer || row->field!=d.id || row->channel!=targetChannel ||
               !editablePaintLayer(currentTool,*row,library(),stack)) { owner.finish(); return; }
            if(surfaceLayer(row->id,stack)) {
                // Paint in coverage space, including inverted assignments.
                // Raw mask editing continues to erase to the field default.
                captured.directMask=true;
                captured.density=row->invert ? DensityMask::Inverted : DensityMask::Direct;
            }
        }
        if(currentTool==PaintTool::Density) {
            const auto* row=paintLayer(currentTool,viewport.workspace.selection,isolith::materials::current());
            if(!row || row->field!=d.id) { owner.finish(); return; }
            namespace pm=isolith::materials;
            captured.density=pm::densityMode(*row);
            const bool all=viewport.workspace.eraseAllVegetation && op==Op::Erase;
            const auto& stack=pm::current();
            for(auto& r:stack.distributions) {
                if((!all && r.id!=row->id) || !pm::canAuthorDensity(r,library())) continue;
                if(pm::needsPrivateMask(stack,r,all,library())) {
                    owner.finish();
                    message="Wait for independent masks, or check the field budget.";
                    return;
                }
                if(all) targets.push_back({r.field,r.channel,pm::densityMode(r)});
            }
        }
        captured.mask&=(1u<<channels(d.role))-1;
        captured.op=op;
        if(!p.begin(d.id,captured,targets)) {
            owner.finish();
            message=currentTool==PaintTool::Terrain && !captured.directMask && isolith::materials::current().normalize
                ? "Check locked assignments, mask grid origins and voxel spacing. Disable Normalize geological weights for independent edits."
                : "Cannot start this stroke. Check the target, radius and brush settings.";
            return;
        }
        message.clear();
        previous.reset();
    }

    if(owner.adjustment.active() && owner.worldAnchor) return;
    const auto& v=viewport.state();
    const auto o=viewport.imageOrigin(),s=viewport.imageExtent();
    TerrainPoint eye{},dir{};
    const bool aim=owner.aim(camera,viewport,eye,dir);
    const Ray ray{{eye.x,eye.y,eye.z},{dir.x,dir.y,dir.z},camera.getFarPlane(),InspectionPick::capture(),op,brush.radius};
    if(hover && hover->inspection!=ray.inspection) { cursor.reset(); hover.reset(); }
    // Volume changes stamp support, not the pick ray. Keep targeting visible
    // voxel surfaces inside caves and across arbitrary overhangs.
    const bool surface=brush.mode!=Mode::Section;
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
                    if(hover) p.tool(hover->op,hover->radius);
                    if(result.gap) { p.gap(); previous.reset(); }
                    for(const auto& hit:result.path) {
                        send(scene,hit);
                        if(!p.active()) return;
                    }
                    if(result.path.empty()) send(scene,result.hit);
                    if(!p.active()) return;
                    previousRay=hover;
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
        if(p.active()) { p.gap(); previous.reset(); previousRay.reset(); }
    } else if(surface) {
        // Preserve the initial ray even when the pointer is released before
        // a hover query retires. Coalesce motion while GPU sampling catches up.
        if(press || (p.active() && keys.strokeDown() && moved && (!queued || stamping || previous)))
            queued=ray;
    } else {
        const int axis=view.axis;
        const float t=
            std::abs(ray.direction[axis])<1.e-6f ? -1.f : (view.plane-ray.origin[axis])/ray.direction[axis];
        if(t>0 && t<=ray.range) {
            Point pos{},normal{};
            for(int i=0;i<3;++i) pos[i]=ray.origin[i]+t*ray.direction[i];
            if(brush.mode==Mode::Section) {pos[axis]=view.plane; normal[axis]=1;}
            if(ray.inspection.retains(pos)) {
                cursor=Hit{terrain(pos),terrain(normal),t};
                if(p.active() && keys.strokeDown()) {
                    p.tool(op,brush.radius);
                    send(scene,*cursor);
                }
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
        // Interpolate projected rays on the worker, using exactly the sculpt
        // clipping and discontinuity rules. Painter retains sub-step carry.
        const auto step=std::max(next.radius*brush.spacing,d.pitch()*.1f);
        query=std::async(std::launch::async,[next,current,sample=sampler,step,
                          from=previous,start=previousRay,stamp=stamping]{
            Pick result{};
            result.inspection=next.inspection;
            const auto grid=current->terrain().grid();
            result.state=next.inspection.cast(grid,sample,terrain(next.origin),
                                        terrain(next.direction),next.range,result.hit,true);
            if(!stamp || !from || !start || result.state!=TerrainRay::Hit) return result;
            auto project=[](const Ray& r) {
                sculpt::Ray ray{terrain(r.origin),terrain(r.direction),r.range,false,false};
                ray.inspection=r.inspection;
                return ray;
            };
            auto trace=[&](const sculpt::Ray& r,Hit& hit) {
                return result.path.size()<256 &&
                    r.inspection.cast(grid,sample,r.origin,r.direction,r.range,hit,true)==TerrainRay::Hit;
            };
            auto visit=[&](const sculpt::Ray&,const Hit& hit) {
                result.path.push_back(hit);
                return result.path.size()<=256;
            };
            const char* gap=nullptr;
            if(start->inspection!=next.inspection ||
               !sculpt::resample(project(*start),*from,project(next),result.hit,step,gap,trace,visit)) {
                result.gap=true;
                result.path.clear();
            }
            return result;
        });
    }
    if(p.active() && !keys.strokeDown() && !queued && !stamping) {
        if(p.end()) scene.markDirty();
        owner.finish();
        previous.reset();
    }
    if(v.isVisible()) {
        auto* window=ImGui::FindWindowByName("Viewport");
        if(!window) return;
        auto* draw=window->DrawList;
        const std::string label=(view.section ? "Section   /   " : "Surface   /   ")+d.name;
        const auto size=ImGui::CalcTextSize(label.c_str());
        draw->PushClipRect(o,{o.x+s.x,o.y+s.y},true);
        const ImVec2 origin{o.x+12,o.y+s.y-size.y-26};
        draw->AddRectFilled(origin,{origin.x+size.x+20,origin.y+size.y+12},IM_COL32(19,31,34,234),5);
        draw->AddText({origin.x+10,origin.y+6},accent,label.c_str());
        draw->PopClipRect();
    }
}

void FieldPanel::toggleSection(const EditorCamera& camera) {
    auto& view=overlay();
    view.section=!view.section;
    if(view.section) SectionGizmo::recenter(camera,!explicitAxis);
}

void FieldPanel::drawDetails(EditorScene& scene,ViewportPanel& viewport,bool blocked) {
    if(viewport.workspace.frameDetails!=DetailsKind::Field || !viewport.showDetails) return;
    if(ImGui::Begin("Details",&viewport.showDetails,ImGuiWindowFlags_NoFocusOnAppearing)) {
        auto& data=library();
        auto d=data.get(viewport.workspace.selection.field);
        if(d.id && draft.id==d.id) {
            draft.visible=d.visible;
            draft.locked=d.locked;
        }
        if(d.id || creating) {
            ImGui::SeparatorText(creating ? "New voxel field" : "Voxel field");
            if(!creating && d.locked) ImGui::TextDisabled("Unlock in Voxel Fields to edit.");
            ImGui::BeginDisabled(blocked || (!creating && d.locked));
            properties(scene,viewport,d);
            ImGui::EndDisabled();
        } else ImGui::TextWrapped("Select a field or choose + New in Voxel Fields.");
        if(!creating && d.id) {
            const auto stats=data.stats(d.id);
            const auto gpu=residency(d.id);
            ImGui::TextWrapped("%s",color(d.role) ? "Linear RGB + coverage" :
                channels(d.role)==1 ? "R weight" : channels(d.role)==2 ? "R, G weights" : "Independent RGBA weights");
            if(auto sheet=data.heightfield(d.id)) {
                if(inspectedField!=d.id || inspectedRevision!=stats.revision) {
                    overrideCount=data.overrides(d.id).size();
                    inspectedField=d.id;
                    inspectedRevision=stats.revision;
                }
                ImGui::SeparatorText("Hybrid storage");
                ImGui::Text("Frozen XZ tiles   %zu    3D overrides   %zu",size_t(sheet->tileCount()),overrideCount);
                ImGui::TextDisabled("Below %.4g m   Above %.4g m   Feather %.4g m",sheet->below,sheet->above,sheet->feather);
            }
            ImGui::SeparatorText("Residency");
            ImGui::Text("GPU  %u / %u pages    %u pending",gpu.resident,d.gpuPages,gpu.pending);
            ImGui::ProgressBar(std::min(1.f,float(gpu.resident)/d.gpuPages),{-1,4},"");
            ImGui::TextDisabled("GPU %.2f   RAM %.2f   Disk %.2f MiB",gpu.gpuBytes/1048576.,stats.ramBytes/1048576.,stats.diskBytes/1048576.);
            ImGui::SetItemTooltip("%u pages, %u constant\n%llu uploads, %llu GPU evictions, %llu RAM evictions",
                stats.pages,stats.constants,static_cast<unsigned long long>(gpu.uploads),
                static_cast<unsigned long long>(gpu.evictions),static_cast<unsigned long long>(stats.evictions));
        }
    }
    ImGui::End();
}

void FieldPanel::drawBrushes(EditorScene& scene,ViewportPanel& v,const EditorCamera& camera,bool blocked) {
    if(!v.workspace.showPaint) return;
    if(ImGui::Begin("Paint Brushes",&v.workspace.showPaint,ImGuiWindowFlags_NoFocusOnAppearing)) {
        auto& w=v.workspace;
        const auto tool=w.paintTool;
        const char* name=paintToolName(tool);
        ImGui::BeginDisabled(blocked || owner.adjustment.active());
        if(!v.isFieldMode()) {
            if(ImGui::Button(name)) v.selectPaintTool(tool);
            ImGui::SetItemTooltip("Activate the last paint tool.");
        } else {
            ImGui::SeparatorText(name);
            const auto& stack=isolith::materials::current();
            const auto* row=paintLayer(tool,w.selection,stack);
            auto& data=library();
            const auto d=data.get(owner.paint.target);
            const auto selected=data.get(w.selection.field);
            const bool mask=tool==PaintTool::Mask;
            const char* prompt=mask ? "Select a mask" : distributionTool(tool) ? "Select a distribution layer" :
                tool==PaintTool::Terrain ? "Select a layer" : "Select a color layer";
            ImGui::SetNextItemWidth(-1);
            if(ImGui::BeginCombo("##paintTarget",!d.id ? prompt : row ? row->name.c_str() : d.name.c_str())) {
                if(mask) {
                    unsigned index=0;
                    for(auto& field:data.list()) {
                        if(color(field.role)) continue;
                        ImGui::PushID(std::to_string(field.id).c_str());
                        if(ImGui::Selectable(field.name.c_str(),d.id==field.id)) select(v,field.id);
                        if(++index==2) sectionReplay().widget(SectionReplay::SecondMask);
                        ImGui::PopID();
                    }
                } else {
                    auto item=[&](const auto& layer) {
                        ImGui::PushID(std::to_string(layer.id).c_str());
                        const bool unbound=distributionTool(tool) && !paintField(tool,layer) &&
                            layer.enabled && !layer.locked && layer.weight>0 && !layer.uri.empty();
                        ImGui::BeginDisabled(!unbound && !editablePaintLayer(tool,layer,data));
                        if(ImGui::Selectable(layer.name.c_str(),row==&layer)) {
                            selectPaintLayer(w,tool,layer);
                            message.clear();
                            w.paintNotice.clear();
                        }
                        if(tool==PaintTool::Terrain) {
                            if(!stack.surfaces.empty() && &layer==&stack.surfaces.front())
                                sectionReplay().widget(SectionReplay::SurfaceOne);
                            if(stack.surfaces.size()>1 && &layer==&stack.surfaces[1])
                                sectionReplay().widget(SectionReplay::SurfaceTwo);
                        }
                        ImGui::EndDisabled();
                        ImGui::PopID();
                    };
                    if(tool==PaintTool::Terrain && !stack.surfaces.empty()) {
                        ImGui::SeparatorText("Surface materials");
                        for(const auto& layer:stack.surfaces) item(layer);
                        if(!stack.layers.empty()) ImGui::SeparatorText("Geology");
                    }
                    for(const auto& layer:paintRows(tool,stack)) item(layer);
                }
                ImGui::EndCombo();
            }
            sectionReplay().widget(SectionReplay::PaintTarget);
            if(tool==PaintTool::Terrain && row && d.id) {
                ImGui::Checkbox("Inspect mask",&inspectMask);
                sectionReplay().widget(SectionReplay::SurfaceInspect);
                ImGui::SetItemTooltip("Inspect the linked channel. Turn off to paint the material in Lit.");
            }
            if(!d.id && distributionTool(tool)) {
                if(row && !paintField(tool,*row) && row->enabled && !row->locked && row->weight>0 && !row->uri.empty()) {
                    if(tool==PaintTool::Density) ImGui::TextWrapped("Preparing local density overrides...");
                    else if(ImGui::Button("Create vegetation color field")) w.createPaintLayer=true;
                } else ImGui::TextWrapped("Choose an unlocked, enabled distribution with an asset, positive density and an editable field.");
                if(ImGui::Button("Show Terrain Layers")) w.revealTerrainLayers=true;
            } else if(d.id && !row && tool==PaintTool::Colorize && !w.selection.references) {
                ImGui::TextWrapped("Editing the standalone field. Create a color layer to affect terrain.");
                if(ImGui::Button("Use selected color field")) w.createPaintLayer=true;
            } else if(!d.id && tool==PaintTool::Colorize) {
                const bool bind=selected.id && color(selected.role) && !w.selection.references;
                ImGui::TextWrapped("Choose an enabled color layer with an editable color field.");
                if(ImGui::Button(bind ? "Use selected color field" : "Create paint layer"))
                    w.createPaintLayer=true;
                sectionReplay().widget(SectionReplay::CreateColor);
            } else if(!d.id && tool==PaintTool::Terrain)
                ImGui::TextWrapped("Choose an enabled surface or geological layer with positive weight and a visible, unlocked mask.");
            else if(!d.id) ImGui::TextWrapped("Select or create a scalar or weight mask in Voxel Fields.");
            else if(w.selection.ambiguous()) ImGui::TextWrapped("Shared mask. Choose its assignment in Terrain Layers.");
            else if(d.locked || !d.visible || owner.paint.locked) ImGui::TextWrapped("Show and unlock the field and its assignment to paint.");
            else if(mask && !data.stats(d.id).pages && !data.heightfield(d.id))
                ImGui::TextWrapped("Empty mask. Showing its default value until the first stroke.");
            if(row && d.id) ImGui::TextDisabled("Field   %s",d.name.c_str());
            if(tool==PaintTool::Colorize || distributionTool(tool)) {
                if(w.undoPaintLayer) {
                    if(ImGui::SmallButton(distributionTool(tool) ? "Undo field creation" : "Undo layer creation")) w.paintLayerHistory=-1;
                    sectionReplay().widget(SectionReplay::UndoColor);
                }
                if(w.redoPaintLayer) {
                    if(ImGui::SmallButton(distributionTool(tool) ? "Redo field creation" : "Redo layer creation")) w.paintLayerHistory=1;
                    sectionReplay().widget(SectionReplay::RedoColor);
                }
                if(!w.paintNotice.empty()) ImGui::TextWrapped("%s",w.paintNotice.c_str());
            }
            if(ImGui::Button("Undo")) owner.requestHistory(false);
            ImGui::SameLine();
            if(ImGui::Button("Redo")) owner.requestHistory(true);
            if(d.id) {
                ImGui::SeparatorText("Brush");
                if(ImGui::Button("Save settings")) presets[1]=brush;
                ImGui::SameLine();
                if(ImGui::Button("Restore settings")) brush=presets[1];
                if(tool==PaintTool::Density && brush.op==Op::Erase) {
                    ImGui::Checkbox("Erase all vegetation",&w.eraseAllVegetation);
                    sectionReplay().widget(SectionReplay::EraseAll);
                    ImGui::SetItemTooltip("Erase enabled, unlocked distributions in a single undo step.");
                }
                brushControls(d,camera);
            }
        }
        if(!message.empty()) ImGui::TextWrapped("%s",message.c_str());
        ImGui::EndDisabled();
    }
    ImGui::End();
}

void FieldPanel::draw(EditorScene& scene,EditorCamera& camera,ViewportPanel& viewport,EditorShortcuts& keys,
                      const TerrainPanel::Factory& factory,bool terrainBusy) {
    auto& w=viewport.workspace;
    if(!initialized) {
        const auto* show=std::getenv("ISOLITH_FIELDS_PANEL");
        if(show && *show=='1') w.showFields=w.revealFields=true;
        initialized=true;
    }
    auto current=editsOf(scene.registry());
    if(document.lock()!=current) {
        cancel();
        document=current;
        capture.requested=false;
        capture.pitch=0;
        volumePaint=false;
        inspectedField=0;
        draft={};
        creating=confirmLoss=false;
        message.clear();
        owner.paint.target=0;
        owner.paint.locked=false;
        if(!library().get(w.selection.field).id && w.details==DetailsKind::Field)
            viewport.clearPrimary();
        visualization={};
        for(auto& selection:remembered) selection={};
        lastPrimary=0;
        w.createPaintLayer=false;
        w.paintNotice.clear();
        if(const auto configured=library().get(overlay().selected); configured.id && std::getenv("ISOLITH_MOUNTAIN_FIELDS"))
            select(viewport,configured.id);
        if(fieldReplay().enabled && !w.selection.field)
            for(const auto& row:library().list()) if(row.visible && !row.locked) { select(viewport,row.id); break; }
    }
    syncSelection(scene,viewport);
    // Removing a shared alpha keeps an in-flight stroke alive until release.
    if(!busy()) for(auto* setting:{&brush,&presets[0],&presets[1],&presets[2]})
        if(setting->alpha && owner.palette.maskName(setting->alpha)=="builtin/0") {
            setting->alpha.reset();
            setting->alphaIndex=0;
        }
    const bool blocked=scene.fileBusy() || terrainBusy;
    updateCapture(scene,viewport,camera,factory,blocked);
    const bool captured=blocked || busy() || viewport.sectionGizmo.dragging() || viewport.boxGizmo.dragging();
    ImGui::PushStyleColor(ImGuiCol_TabSelectedOverline,accent);
    ImGui::PushStyleColor(ImGuiCol_CheckMark,accent);
    ImGui::PushStyleColor(ImGuiCol_SliderGrab,accent);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{5,3});
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{5,5});
    if(w.showFields) {
        const int sample=collection::replay();
        if(sample==218 || sample==248) {
            const auto* screen=ImGui::GetMainViewport();
            ImGui::SetNextWindowDockID(0);
            ImGui::SetNextWindowPos(screen->GetWorkCenter(),ImGuiCond_Always,{.5f,.5f});
            ImGui::SetNextWindowSize(sample==218?ImVec2{13*ImGui::GetFontSize(),10*ImGui::GetFontSize()}:
                ImVec2{screen->WorkSize.x*.42f,screen->WorkSize.y*.86f});
            ImGui::SetNextWindowFocus();
        }
        if(ImGui::Begin("Voxel Fields",&w.showFields,ImGuiWindowFlags_NoFocusOnAppearing)) {
            ImGui::BeginDisabled(captured);
            if(w.selection.field && w.inspectTab(DetailsKind::Field)) w.scrollField=true;
            controls(scene,viewport,camera);
            ImGui::EndDisabled();
        }
        ImGui::End();
    }
    drawDetails(scene,viewport,captured);
    drawBrushes(scene,viewport,camera,captured);
    if(w.showInspection) {
        if(ImGui::Begin("Inspection",&w.showInspection,ImGuiWindowFlags_NoFocusOnAppearing)) {
            ImGui::BeginDisabled(captured);
            sectionControls(library().get(overlay().selected),camera);
            ImGui::Separator();
            viewport.boxGizmo.controls(camera);
            if (overlay().box.enabled && ImGui::Button("Export Isolation Box..."))
                viewport.exportBox = true;
            ImGui::EndDisabled();
        }
        ImGui::End();
    }
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(3);
    syncSelection(scene,viewport);
    if(capture.requested || capture.result.valid()) return;
    if(!viewport.isFieldMode() || blocked) {
        if(busy() || cursor) cancel();
        if(viewport.isFieldMode()) owner.adjustment.finish(false);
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
