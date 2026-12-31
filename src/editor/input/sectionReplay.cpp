#ifdef VOXEL_DX12_ONLY
#include "editor/input/sectionReplay.h"
#include "editor/input/fieldReplay.h"
#include "editor/paintTools.h"
#include "editor/editorRenderer.h"
#include "editor/panels/viewportPanel.h"
#include "editor/editorCamera.h"
#include "core/fields.h"
#include <algorithm>
#include <imgui_internal.h>
#include <cstdlib>
#include <chrono>
#include <stdexcept>

namespace editor {
SectionReplay& sectionReplay() {
    static SectionReplay replay;
    return replay;
}
void SectionReplay::start() {
    const auto* path=std::getenv("ISOLITH_BOX_INPUT_TRACE");
    boxRoute=path && *path;
    if(!boxRoute) path=std::getenv("ISOLITH_SECTION_INPUT_TRACE");
    workspaceRoute=std::getenv("ISOLITH_WORKSPACE_INPUT")!=nullptr;
    if(!path || !*path) return;
    trace.open(path);
    if(!trace) throw std::runtime_error("Cannot open section replay trace");
    trace.precision(9);
    reloadRoute=std::getenv("ISOLITH_MATERIAL_RELOAD")!=nullptr;
    materialRoute=std::getenv("ISOLITH_MATERIAL_DEMO")!=nullptr;
    brushRoute=std::getenv("ISOLITH_BRUSH_INPUT")!=nullptr;
    placerRoute=std::getenv("ISOLITH_PLACER_INPUT")!=nullptr;
    paintRoute=std::getenv("ISOLITH_PAINT_INPUT")!=nullptr;
    vegetationRoute=std::getenv("ISOLITH_VEGETATION_INPUT")!=nullptr;
    layerRoute=std::getenv("ISOLITH_LAYER_INPUT")!=nullptr;
    surfaceRoute=std::getenv("ISOLITH_SURFACE_PAINT_INPUT")!=nullptr;
    if(surfaceRoute) {
        if(auto* offset=std::getenv("ISOLITH_SURFACE_PAINT_START"))
            surfaceStart=std::clamp(std::atoi(offset),0,20000);
        trace<<"frame,step,paint,tool,layer,target,assigned,channel,mask,view,visualization,display,stroke,"
               "operation,radius,strength,falloff,spacing,first,second,firstRev,secondRev,firstHash,secondHash,hover,focus,left\n";
        return;
    }
    if(vegetationRoute) {
        if(layerRoute) trace<<"all,firstRev,secondRev,thirdRev,";
        trace<<"frame,paint,tool,layer,density,color,target,field,channel,display,stroke,operation,mask,"
               "densityRevision,densityPages,colorRevision,colorPages,hover,focus,left,inputUs,sampleUs,renderReturnUs\n";
        return;
    }
    if(paintRoute) {
        trace<<"frame,paint,tool,field,target,layer,channel,display,visualization,view,section,box,stroke,revision,"
               "pages,operation,materialRevision,colors,assigned,hover,focus,paintEnabled,locked,role,mask,undoLayer,redoLayer\n";
        return;
    }
    if(placerRoute || brushRoute || materialRoute) {
        trace<<"frame,sculpt,paint,hover,field,stroke,revision,operation,radius,strength,hardness,adjusting,phase,mode,operationId,section,box,view,x,y,z,yaw,focused,sculpt_enabled,paint_enabled,paint_target,anchor_valid,anchor_x,anchor_y,anchor_z,visualization\n";
        return;
    }
    if(workspaceRoute && fieldReplay().enabled) {
        trace<<"frame,field,visualization,mode,paint,section,box,stroke,revision,associated,ambiguous\n";
        return;
    }
    if(workspaceRoute) {
        trace<<"frame,sculpt,paint,sculptPanel,paintPanel,sculptTab,paintTab,focus,section,field,details,stroke,revision,sdock,pdock,sculpt_enabled,paint_enabled,paint_target\n";
        return;
    }
    if(boxRoute) {
        trace<<"frame,mx,my,left,hover,captured,face,enabled,inverted,x0,x1,y0,y1,z0,z1,"
               "eye_x,eye_y,eye_z,yaw,pitch,stroke,revision\n";
        return;
    }
    trace<<"frame,mx,my,left,right,hover,captured,drag,section,axis,offset,anchor_x,anchor_y,anchor_z,"
           "eye_x,eye_y,eye_z,yaw,pitch,armed,stroke,revision,pages\n";
}
void SectionReplay::widget(Widget id) {
    if(!enabled()) return;
    const auto a=ImGui::GetItemRectMin(),b=ImGui::GetItemRectMax();
    targets[id]={(a.x+b.x)*.5f,(a.y+b.y)*.5f};
}

static int64_t replayTimeUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool SectionReplay::vegetationShot(uint64_t frame) const {
    if(!vegetationRoute) return false;
    for(int shot:{39,52,66,87,98,112,122,136,155,169,181,195})
        if(frame==uint64_t(shot)) return true;
    return false;
}

void SectionReplay::finishVegetationFrame() {
    if(!awaitingPresent) return;
    trace<<','<<replayTimeUs()<<'\n';
    awaitingPresent=false;
}

void SectionReplay::enqueueBrush(ImGuiIO& io) {
    if(surfaceRoute) {
        io.AddKeyEvent(ImGuiKey_2,brushFrame==85);
        io.AddKeyEvent(ImGuiMod_Ctrl,brushFrame==121 || brushFrame==137);
        io.AddKeyEvent(ImGuiKey_Z,brushFrame==121);
        io.AddKeyEvent(ImGuiKey_Y,brushFrame==137);
        return;
    }
    if(vegetationRoute) {
        const int f=brushFrame;
        if(layerRoute) {
            io.AddKeyEvent(ImGuiMod_Ctrl,f==184 || f==200);
            io.AddKeyEvent(ImGuiKey_Z,f==184);
            io.AddKeyEvent(ImGuiKey_Y,f==200);
            io.AddKeyEvent(ImGuiKey_2,f==57 || f==140);
            io.AddKeyEvent(ImGuiKey_1,f==94);
            return;
        }
        const bool undo=f==104 || f==129 || f==174;
        const bool redo=f==116 || f==187;
        io.AddKeyEvent(ImGuiMod_Ctrl,undo || redo);
        io.AddKeyEvent(ImGuiKey_Z,undo);
        io.AddKeyEvent(ImGuiKey_Y,redo);
        io.AddKeyEvent(ImGuiKey_2,f==73);
        return;
    }
    if(paintRoute) {
        const int f=brushFrame;
        const bool undo=f==79 || f==168 || f==244 || f==304;
        io.AddKeyEvent(ImGuiMod_Ctrl,undo || f==259);
        io.AddKeyEvent(ImGuiKey_Z,undo);
        io.AddKeyEvent(ImGuiKey_Y,f==259);
        io.AddKeyEvent(ImGuiKey_P,f==94 || f==110 || f==320);
        io.AddKeyEvent(ImGuiKey_2,f==274);
        return;
    }
    if(placerRoute) {
        io.AddKeyEvent(ImGuiKey_Escape,brushFrame==129);
        io.AddKeyEvent(ImGuiMod_Ctrl,brushFrame==136 || brushFrame==143);
        io.AddKeyEvent(ImGuiKey_Z,brushFrame==136);
        io.AddKeyEvent(ImGuiKey_Y,brushFrame==143);
        io.AddKeyEvent(ImGuiKey_W,brushFrame==151);
        return;
    }
    if(!brushRoute) return;
    const int f=brushFrame;
    io.AddKeyEvent(ImGuiMod_Shift,(f>=46 && f<=50) || f==78 || f==86 || f==152 || (f>=103 && f<108));
    io.AddKeyEvent(ImGuiMod_Ctrl,(f>=56 && f<=60) || f==82 || f==134 || f==140 || f==146 || f==152);
    io.AddKeyEvent(ImGuiKey_F,f==37 || f==47 || f==57 || f==67);
    io.AddKeyEvent(ImGuiKey_Enter,f==43 || f==53 || f==63);
    io.AddKeyEvent(ImGuiKey_Escape,f==72 || f==96 || f==184);
    io.AddKeyEvent(ImGuiKey_RightBracket,f==75);
    io.AddKeyEvent(ImGuiKey_LeftBracket,f==78);
    if(f==82 || f==86) io.AddMouseWheelEvent(0,1);
    io.AddKeyEvent(ImGuiKey_3,f==89);
    io.AddKeyEvent(ImGuiKey_Z,f==134 || f==146 || f==152);
    io.AddKeyEvent(ImGuiKey_Y,f==140);
    io.AddKeyEvent(ImGuiKey_W,f==94 || f==158 || (f>=189 && f<=192));
    io.AddKeyEvent(ImGuiKey_E,f==163 || (f>=194 && f<=196));
    io.AddKeyEvent(ImGuiKey_Q,f==198);
    io.AddKeyEvent(ImGuiKey_R,f==168);
    io.AddKeyEvent(ImGuiKey_S,f==173 || f==196);
    io.AddKeyEvent(ImGuiKey_B,f==178 || f==187 || f==252);
    io.AddKeyEvent(ImGuiKey_P,f==258 || f==261);
}

void SectionReplay::input(uint64_t n,EditorRenderer& renderer,ViewportPanel& viewport) {
    if(reloadRoute) {
        renderer.replayMouse({1,1},false,false,false,false);
        return;
    }
    if(n==1) viewport.showFields=true;
    const int f=int(n);
    if(!surfaceRoute && !boxRoute && !paintRoute && !vegetationRoute && !brushRoute && !materialRoute && !placerRoute && f==106) viewport.workspace.revealInspection=true;
    const auto o=viewport.imageOrigin(), s=viewport.imageExtent();
    ImVec2 pos{o.x+s.x*.5f,o.y+s.y*.5f};
    bool left=false,right=false;
    if(surfaceRoute) {
        // Navigate the real toolbar, layer picker and explicit mask switch.
        // No test-only target assignment or direct painter calls.
        brushFrame=f-surfaceStart;
        struct Click { int at; Widget widget; };
        constexpr Click clicks[]={{22,LayerBrush},{35,PaintTarget},{43,SurfaceTwo},
                                  {148,PaintTarget},{156,SurfaceOne},{195,SurfaceInspect},
                                  {211,SurfaceInspect},{224,Paint}};
        for(auto c:clicks) if(std::abs(brushFrame-c.at)<=2) {
            renderer.replayMouse(targets[c.widget],brushFrame==c.at);
            return;
        }
        for(int first:{55,92,168}) if(brushFrame>=first-4 && brushFrame<=first+18) {
            pos.x+=s.x*.008f*(std::clamp(brushFrame-first,0,15)-7.5f);
            left=brushFrame>=first && brushFrame<first+16;
        }
        renderer.replayMouse(pos,left);
        return;
    }
    if(vegetationRoute) {
        brushFrame=f;
        if(layerRoute) {
            struct Click { int frame; Widget widget; };
            for(auto c:{Click{25,DensityBrush},Click{64,DistributionTwo},Click{97,DistributionThree},
                        Click{150,EraseAll}}) {
                if(std::abs(f-c.frame)<=2) {
                    inputUs=replayTimeUs();
                    if(f==c.frame) {
                        auto* win=ImGui::GetCurrentContext()->HoveredWindow;
                        std::printf("[LayerRoute] frame=%d target=%d at=%.1f,%.1f window=%s\n",f,int(c.widget),
                            targets[c.widget].x,targets[c.widget].y,win ? win->Name : "none");
                        std::fflush(stdout);
                    }
                    renderer.replayMouse(targets[c.widget],f==c.frame);
                    return;
                }
            }
            for(int start:{40,77,110,160}) if(f>=start-3 && f<=start+16) {
                pos.y+=s.y*.085f;
                pos.x+=s.x*.012f*(std::clamp(f-start,0,13)-6.5f);
                left=f>=start && f<start+14;
            }
            inputUs=replayTimeUs();
            renderer.replayMouse(pos,left);
            return;
        }
        // The toolbar resolves real targets. Erase retraces the middle of
        // the first drag. Undo the erase before painting the same strip.
        if(f>=23 && f<=27) { pos=targets[DensityBrush]; left=f==25; }
        else if(f>=139 && f<=143) { pos=targets[VegetationColorBrush]; left=f==141; }
        else {
            const int start=f<72 ? 44 : f<110 ? 80 : 148;
            const int length=start==80 ? 12 : 18;
            pos.y+=s.y*.085f;
            pos.x+=s.x*.012f*(std::clamp(f-start,0,length-1)-.5f*(length-1));
            left=f>=start && f<start+length;
        }
        inputUs=replayTimeUs();
        renderer.replayMouse(pos,left);
        return;
    }
    if(paintRoute) {
        // Use the preceding frame's on-screen widget bounds. Nothing in
        // this route selects a target, edits fields or changes brush state.
        brushFrame=f;
        struct Click { int frame; Widget id; };
        constexpr Click clicks[]={{21,FirstMask},{36,Paint},{49,PaintTarget},{55,SecondMask},
            {123,LayerBrush},{184,ColorBrush},{198,CreateColor},{212,UndoColor},{218,RedoColor}};
        for(auto point:clicks) if(f>=point.frame-2 && f<=point.frame+2) {
            pos=targets[point.id];
            left=f==point.frame;
        }
        for(int start:{63,139,224,278}) if(f>=start && f<start+8) {
            pos.x+=(f-start-3)*6.f;
            left=true;
        }
        renderer.replayMouse(pos,left);
        return;
    }
    if(placerRoute) {
        brushFrame=f;
        if(f<26) { pos=targets[Placer]; left=f==21; }
        else if(f<57) { pos.x-=s.x*.15f; left=f==49; }
        else if(f<65) { pos=targets[PlaceRotate]; left=f==61; }
        else {
            pos.x+=s.x*.05f+std::clamp(f-82,0,20)*4.f;
            left=f==79 || f==104 || f==118;
        }
        renderer.replayMouse(pos,left);
        return;
    }
    if(materialRoute) {
        left=f>=150 && f<=181;
        pos.x+=std::clamp(f-166,-16,16)*5.f;
    } else if(brushRoute) {
        brushFrame=f;
        if(f<33) { pos=targets[Paint]; left=f==28; }
        if(f>=37 && f<74 && (f-37)%10>=3)
            pos.x+=(f<47 || f>=67)?60.f:-60.f;
        left=left || (f>=93 && f<=98) || (f>=103 && f<108) || (f>=113 && f<=122);
        if(f>=113) pos.x+=float(std::clamp(f-116,-3,6))*9.f;
        right=f>=189 && f<=198;
        if(right) pos.x+=float(f-189)*3;
        if(f==202) viewport.setRenderMode(renderer::ViewportRenderMode::Normals);
        if(f>=204 && f<249) {
            constexpr Widget order[]={Toggle,Selection,Move,Rotate,Scale,Brushes,Selection,Sculpt,Move};
            pos=targets[order[(f-204)/5]];
            left=(f-204)%5==2;
        }
        if(f==257) viewport.setRenderMode(renderer::ViewportRenderMode::Lit);
    } else if(workspaceRoute && fieldReplay().enabled) {
        if(f<10) viewport.workspace.showFields=viewport.workspace.revealFields=true;
        const auto& ui=fieldReplay().targets;
        if(f<31) pos=ui[FieldReplay::Row];
        else if(f<39 || (f>=48 && f<55) || (f>=75 && f<81)) pos=ui[FieldReplay::View];
        else if(f<48) pos=ui[FieldReplay::Selected];
        else if(f<66) pos=ui[FieldReplay::Composite];
        else if(f<75 || (f>=89 && f<95)) pos=targets[Toggle];
        else if(f<89) pos=ui[FieldReplay::Lit];
        else if(f<104) pos=targets[LayerBrush];
        else pos.x+=float(std::clamp(f-116,-6,9))*8.f;
        left=f==17 || f==26 || f==34 || f==41 || f==50 || f==58 ||
             f==70 || f==77 || f==84 || f==91 || f==98 || (f>=111 && f<125);
    } else if(workspaceRoute) {
        if(f==48) viewport.workspace.showPaint=false;
        if(f==73) viewport.workspace.showSculpt=false;
        Widget target=f<26 ? Sculpt : f<48 ? Sculpt : f<73 ? Paint : f<91 ? Sculpt : Toggle;
        if(f>=110) target=((f-110)/3)%2 ? Sculpt : Paint;
        pos=targets[target];
        left=f==29 || f==51 || f==76 || f==96 || (f>=110 && (f-110)%3==1);
    } else if(boxRoute) {
        if(f<26 || f>=117) {
            pos=targets[Box];
            left=f==20 || f==120;
        } else if(f<86) {
            const int face=(f-26)/10, phase=(f-26)%10;
            if(phase<=2) {
                anchorMouse=viewport.boxGizmo.center(face);
                axis=viewport.boxGizmo.direction(face);
            }
            const float distance=(face%2 ? 1.f : -1.f)*std::clamp(phase-2,0,5)*3.f;
            pos={anchorMouse.x+axis.x*distance,anchorMouse.y+axis.y*distance};
            left=phase>=2 && phase<=7;
        } else if(f<106) {
            pos=targets[InvertBox];
            left=f==89 || f==102;
        } else {
            pos.x+=(f-106)*4.f;
            right=f>=106 && f<115;
        }
    } else if(f<24 || (f>=117 && f<=123)) {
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
    if(surfaceRoute) {
        // Only inspect changed overrides, with no GPU synchronization. A
        // digest distinguishes undo of an erasure from an unrelated edit.
        struct Stamp { Id id=0; uint64_t revision=0,hash=0; };
        static Stamp stamp[2];
        const auto& stack=isolith::materials::current();
        const auto& w=viewport.workspace;
        const auto& p=viewport.brushOwner().paint;
        for(unsigned i=0;i<2;++i) {
            const Id id=i<stack.surfaces.size()?stack.surfaces[i].field:0;
            const auto revision=library().stats(id).revision;
            auto& value=stamp[i];
            if(value.id==id && value.revision==revision) continue;
            value={id,revision,14695981039346656037ull};
            auto hash=[&](const auto& data) {
                const auto* bytes=reinterpret_cast<const unsigned char*>(&data);
                for(size_t j=0;j<sizeof(data);++j)
                    value.hash=(value.hash^bytes[j])*1099511628211ull;
            };
            for(const auto& entry:library().overrides(id)) {
                Page page{};
                if(!library().readRevision(id,entry,page)) throw std::runtime_error("Stale surface replay page");
                hash(entry.key);
                hash(page);
            }
        }
        const auto* row=paintLayer(PaintTool::Terrain,w.selection,stack);
        trace<<n<<','<<brushFrame<<','<<viewport.isFieldMode()<<','<<int(w.paintTool)<<','<<w.selection.layer
             <<','<<p.target<<','<<(row?row->field:0)<<','<<w.selection.channel<<','<<p.brush.mask
             <<','<<int(viewport.renderMode())<<','<<int(view.visualization())<<','<<int(view.display)
             <<','<<painter().active()<<','<<int(p.brush.op)<<','<<p.brush.radius<<','<<p.brush.strength
             <<','<<p.brush.falloff<<','<<p.brush.spacing<<','<<stamp[0].id<<','<<stamp[1].id
             <<','<<stamp[0].revision<<','<<stamp[1].revision<<','<<stamp[0].hash<<','<<stamp[1].hash
             <<','<<state.hovered<<','<<state.focused<<','<<io.MouseDown[0]<<'\n';
        return;
    }
    if(vegetationRoute) {
        const auto& w=viewport.workspace;
        const auto& p=viewport.brushOwner().paint;
        const auto* row=paintLayer(PaintTool::Density,w.selection,isolith::materials::current());
        const auto density=row ? row->field : 0;
        const auto color=row ? row->vegetationColor : 0;
        const auto a=library().stats(density),b=library().stats(color);
        if(layerRoute) {
            const auto& rows=isolith::materials::current().distributions;
            trace<<w.eraseAllVegetation<<',';
            for(unsigned i=0;i<3;++i) trace<<(i<rows.size()?library().stats(rows[i].field).revision:0)<<',';
        }
        trace<<n<<','<<viewport.isFieldMode()<<','<<int(w.paintTool)<<','<<w.selection.layer
             <<','<<density<<','<<color<<','<<p.target<<','<<view.selected<<','<<w.selection.channel
             <<','<<int(view.display)<<','<<painter().active()<<','<<int(p.brush.op)<<','<<p.brush.mask
             <<','<<a.revision<<','<<a.pages<<','<<b.revision<<','<<b.pages<<','<<state.hovered
             <<','<<state.focused<<','<<io.MouseDown[0]<<','<<inputUs<<','<<replayTimeUs();
        awaitingPresent=true;
        return;
    }
    if(paintRoute) {
        const auto& w=viewport.workspace;
        const auto& paint=viewport.brushOwner().paint;
        const auto& stack=isolith::materials::current();
        auto* row=paintLayer(w.paintTool,w.selection,stack);
        trace<<n<<','<<viewport.isFieldMode()<<','<<int(w.paintTool)<<','<<view.selected<<','<<paint.target
             <<','<<w.selection.layer<<','<<w.selection.channel<<','<<int(view.display)<<','<<int(view.visualization())
             <<','<<int(viewport.renderMode())<<','<<view.section<<','<<view.box.enabled<<','<<painter().active()
             <<','<<stats.revision<<','<<stats.pages<<','<<int(paint.brush.op)<<','<<isolith::materials::revision()
             <<','<<stack.colors.size()<<','<<(row?row->field:0)<<','<<state.hovered<<','<<state.focused
             <<','<<viewport.paintEnabled()<<','<<paint.locked<<','<<int(library().get(paint.target).role)
             <<','<<paint.brush.mask<<','<<w.undoPaintLayer<<','<<w.redoPaintLayer<<'\n';
        return;
    }
    if(placerRoute || brushRoute || materialRoute) {
        const auto& c=viewport.brushOwner();
        const auto& b=c.paint.brush;
        trace<<n<<','<<(viewport.isSculptMode() && !viewport.isFieldMode())<<','<<viewport.isFieldMode()
             <<','<<state.hovered<<','<<view.selected<<','<<painter().active()<<','<<stats.revision
             <<','<<int(b.op)<<','<<b.radius<<','<<b.strength<<','<<1-b.falloff
             <<','<<c.adjustment.active()<<','<<int(c.lifecycle())<<','<<int(c.mode())<<','<<c.operation()
             <<','<<view.section<<','<<view.box.enabled<<','<<int(viewport.renderMode())<<','
             <<eye.x<<','<<eye.y<<','<<eye.z<<','<<camera.getYaw()<<','<<state.focused
             <<','<<c.sculptEnabled()<<','<<c.paintEnabled()<<','<<c.paint.target
             <<','<<(c.adjustment.active() && c.worldAnchor)<<','<<(c.worldAnchor?c.worldAnchor->point.x:0)
             <<','<<(c.worldAnchor?c.worldAnchor->point.y:0)<<','<<(c.worldAnchor?c.worldAnchor->point.z:0)<<','<<int(view.visualization())<<'\n';
        return;
    }
    if(workspaceRoute && fieldReplay().enabled) {
        trace<<n<<','<<view.selected<<','<<int(view.visualization())<<','<<int(viewport.brushOwner().mode())
             <<','<<viewport.isFieldMode()<<','<<view.section<<','<<view.box.enabled
             <<','<<painter().active()<<','<<stats.revision<<','<<viewport.workspace.selection.references
             <<','<<viewport.workspace.selection.ambiguous()<<'\n';
        return;
    }
    if(workspaceRoute) {
        auto* sculpt=ImGui::FindWindowByName("Sculpt Brushes");
        auto* paint=ImGui::FindWindowByName("Paint Brushes");
        const auto& w=viewport.workspace;
        trace<<n<<','<<(viewport.isSculptMode() && !viewport.isFieldMode())<<','<<viewport.isFieldMode()
             <<','<<w.showSculpt<<','<<w.showPaint<<','<<(sculpt && !sculpt->Hidden)<<','<<(paint && !paint->Hidden)
             <<','<<state.focused<<','<<view.section<<','<<view.selected<<','<<int(w.details)
             <<','<<painter().active()<<','<<stats.revision<<','<<(sculpt?sculpt->DockId:0)<<','<<(paint?paint->DockId:0)
             <<','<<viewport.sculptEnabled()<<','<<viewport.paintEnabled()<<','<<viewport.brushOwner().paint.target<<'\n';
        return;
    }
    if(boxRoute) {
        trace<<n<<','<<io.MousePos.x<<','<<io.MousePos.y<<','<<io.MouseDown[0]
             <<','<<state.hovered<<','<<state.gizmoActive<<','<<viewport.boxGizmo.activeFace()
             <<','<<view.box.enabled<<','<<view.box.inverted;
        for(int i=0;i<3;++i) trace<<','<<view.box.bounds.lo[i]<<','<<view.box.bounds.hi[i];
        trace<<','<<eye.x<<','<<eye.y<<','<<eye.z<<','<<camera.getYaw()<<','<<camera.getPitch()
             <<','<<painter().active()<<','<<stats.revision<<'\n';
        trace.flush();
        return;
    }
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
