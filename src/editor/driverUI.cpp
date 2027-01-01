#include "editor/driverUI.h"
#include "editor/editorCamera.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <imgui_internal.h>

namespace editor {
namespace {
using namespace DirectX;
using physics::Double3;
using physics::Float3;
using A = DriveAction;
constexpr const char* modes[] = {"Chase", "Cockpit", "Hood", "Front wheel"};
constexpr ImU32 mint = IM_COL32(97,231,173,255);
constexpr ImU32 amber = IM_COL32(255,190,85,255);
constexpr ImU32 cyan = IM_COL32(104,206,255,255);
constexpr ImU32 red = IM_COL32(255,103,87,255);

static_assert(DriverUI::shortcut(ImGuiKey_F5,false,false)==A::Play);
static_assert(DriverUI::shortcut(ImGuiKey_F5,true,false)==A::None);
static_assert(DriverUI::shortcut(ImGuiMod_Alt|ImGuiKey_S,false,false)==A::Simulate);
static_assert(DriverUI::shortcut(ImGuiKey_F9,true,false)==A::Pause);
static_assert(DriverUI::shortcut(ImGuiKey_F6,true,true)==A::None);
static_assert(DriverUI::shortcut(ImGuiKey_F7,true,true)==A::Step);
static_assert(DriverUI::shortcut(ImGuiKey_F7,true,false)==A::None);
static_assert(DriverUI::shortcut(ImGuiKey_F8,true,false)==A::Eject);
static_assert(DriverUI::shortcut(ImGuiMod_Ctrl|ImGuiKey_F5,true,false)==A::Restart);
static_assert(DriverUI::shortcut(ImGuiMod_Shift|ImGuiKey_F5,true,true)==A::Stop);

Float3 f3(Double3 p) { return {float(p.x), float(p.y), float(p.z)}; }
Float3 add(Float3 a,Float3 b,float scale=1) { return {a.x+b.x*scale,a.y+b.y*scale,a.z+b.z*scale}; }
Float3 rotate(const physics::BodyState& body, Float3 offset) {
    Float3 result;
    XMStoreFloat3(&result,XMVector3Rotate(XMLoadFloat3(&offset),XMLoadFloat4(&body.rotation)));
    return result;
}
Float3 local(const physics::BodyState& body, Float3 offset) {
    return add(f3(body.position),rotate(body,offset));
}

bool blocked() {
    const auto& io=ImGui::GetIO();
    return io.WantTextInput || io.AppFocusLost || ImGui::IsPopupOpen(nullptr,ImGuiPopupFlags_AnyPopup);
}
bool pressed(ImGuiKey key) { return ImGui::IsKeyPressed(key,false); }
}

void DriverUI::reset(bool capture) {
    interactive=hasMouse=capture;
    smooth=false;
    cameraMode=0;
    orbit=elevation=0;
    distance=6;
}

physics::DriveInput DriverUI::input() {
    if (!hasMouse || blocked() || ImGui::GetIO().KeyCtrl || ImGui::GetIO().KeyAlt) return {};
    auto key=[](ImGuiKey k){ return ImGui::IsKeyDown(k)?1.f:0.f; };
    return {key(ImGuiKey_W)-key(ImGuiKey_S),key(ImGuiKey_D)-key(ImGuiKey_A),
            key(ImGuiKey_Space),pressed(ImGuiKey_R)};
}

void DriverUI::camera(EditorCamera& view,const DriveFrame& frame,float dt,const Clip& clip) {
    if (!frame.possessed) return;
    if (hasMouse && !blocked()) {
        const auto& io=ImGui::GetIO();
        if (pressed(ImGuiKey_C)) {
            cameraMode=(cameraMode+1)%4;
            orbit=elevation=0;
            smooth=false;
        }
        if (smooth) {
            orbit=std::remainder(orbit+io.MouseDelta.x*.005f,XM_2PI);
            elevation=std::clamp(elevation+io.MouseDelta.y*.004f,-.8f,1.1f);
            if (!cameraMode) distance=std::clamp(distance-.6f*io.MouseWheel,3.8f,11.f);
            if (pressed(ImGuiKey_Home)) orbit=elevation=0;
        }
        // Avoid a hard stop when orbiting past a screen edge. Only warp the
        // interactive viewport, never an unattended route or a background app.
        if (!replayKeys && size.x>100 && size.y>100 && ImGui::IsMousePosValid() &&
            (io.BackendFlags&ImGuiBackendFlags_HasSetMousePos) &&
            (io.MousePos.x<topLeft.x+12 || io.MousePos.x>topLeft.x+size.x-12 ||
             io.MousePos.y<topLeft.y+12 || io.MousePos.y>topLeft.y+size.y-12))
            ImGui::TeleportMousePos({topLeft.x+size.x*.5f,topLeft.y+size.y*.5f});
    }
    const auto& body=frame.vehicle.chassis;
    const auto forward=rotate(body,{0,0,1});
    float yaw=std::atan2(forward.x,forward.z);
    const float slope=-std::asin(std::clamp(forward.y,-1.f,1.f));
    const bool inside=cameraMode==1 || cameraMode==2;
    const float ease=smooth?1-std::exp(-std::clamp(dt,0.f,.1f)*(inside?28.f:10.f)):1;
    heading+=std::remainder(yaw-heading,XM_2PI)*ease;
    pitch+=(slope-pitch)*ease;
    smooth=true;
    yaw=heading+orbit;
    if (inside) {
        const auto socket=cameraMode==1?Float3{-.36f,.58f,.08f}:Float3{0,.29f,1.5f};
        view.setPose(local(body,socket),yaw,pitch+elevation,6);
        return;
    }
    Float3 pivot=add(f3(body.position),{0,.54f,0});
    float arm=distance;
    float tilt=std::clamp(.31f+pitch*.7f+elevation,-.4f,1.35f);
    if (cameraMode==3) {
        pivot=f3(frame.vehicle.wheels[0].pose.position);
        arm=1.65f;
        tilt=.18f+elevation;
        yaw+=1.17f;
    }
    const Float3 axis{std::sin(yaw)*std::cos(tilt),-std::sin(tilt),std::cos(yaw)*std::cos(tilt)};
    auto eye=add(pivot,axis,-arm);
    if (clip) eye=f3(clip({pivot.x,pivot.y,pivot.z},{eye.x,eye.y,eye.z}));
    const auto ray=add(pivot,eye,-1);
    const float horizontal=std::hypot(ray.x,ray.z);
    if (horizontal>.001f) {
        yaw=std::atan2(ray.x,ray.z);
        tilt=std::atan2(-ray.y,horizontal);
    }
    view.setPose(eye,yaw,tilt,std::hypot(horizontal,ray.y));
}

DriveAction DriverUI::draw(DriveSettings& s,const DriveFrame& f,const EditorCamera& view) {
    if (!interactive) return A::None;
    A action=A::None;
    if (!blocked()) {
        for (auto k:{ImGuiKey_F5,ImGuiKey_F7,ImGuiKey_F8,ImGuiKey_F9,ImGuiKey_S})
            if (pressed(k)) {
                const auto cmd=shortcut(ImGui::GetIO().KeyMods|k,f.running,f.paused);
                if (cmd!=A::None) action=cmd;
            }
    }
    if (!f.possessed || blocked() || pressed(ImGuiKey_Escape)) hasMouse=false;
    else if (!hasMouse && overImage && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        hasMouse=true;
        smooth=false;
    }
    if (!replayKeys && hasMouse) ImGui::SetMouseCursor(ImGuiMouseCursor_None);
    auto* viewportWindow=ImGui::FindWindowByName("Viewport");
    if (viewportWindow && viewportWindow->Active && !viewportWindow->Hidden && size.x>0 && size.y>0) {
        overlay(s,f,view);
        const auto flags=ImGuiWindowFlags_AlwaysAutoResize|ImGuiWindowFlags_NoDecoration|
            ImGuiWindowFlags_NoDocking|ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_NoNav|
            ImGuiWindowFlags_NoFocusOnAppearing|ImGuiWindowFlags_NoMove;
        ImGui::SetNextWindowPos({topLeft.x+.5f*size.x,topLeft.y+size.y-12},ImGuiCond_Always,{.5f,1});
        ImGui::SetNextWindowBgAlpha(.94f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,{6,6});
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{5,4});
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding,6.f);
        if (ImGui::Begin("##DriveControls",nullptr,flags)) {
            auto button=[&](const char* title,A cmd,const char* help,ImU32 tint=0) {
                if (tint) ImGui::PushStyleColor(ImGuiCol_Button,tint);
                if (ImGui::Button(title)) action=cmd;
                if (tint) ImGui::PopStyleColor();
                ImGui::SetItemTooltip("%s",help);
                ImGui::SameLine();
            };
            if (!f.running) {
                button("Play",A::Play,"F5    Drive the buggy",IM_COL32(23,115,81,255));
                button("Simulate",A::Simulate,"Alt+S    Keep the editor camera");
            } else {
                button(f.paused?"Resume":"Pause",A::Pause,"F9    Toggle pause");
                ImGui::BeginDisabled(!f.paused);
                button("Step",A::Step,"F7    One physics tick");
                ImGui::EndDisabled();
                button("Stop",A::Stop,"Shift+F5    Return to Edit",IM_COL32(145,53,51,255));
                if (size.x<500) ImGui::NewLine();
                button("Restart",A::Restart,"Ctrl+F5    Restart simulation");
                button(f.possessed?"Eject":"Possess",A::Eject,"F8    Switch driver and free camera");
            }
            if (ImGui::Button("Physics")) visible=!visible;
            ImGui::SetItemTooltip("Physics & Vehicle");
        }
        ImGui::End();
        ImGui::PopStyleVar(3);
    }
    if (visible) diagnostics(s,f,view,action);
    return action;
}


namespace {
void setup(DriveSettings& s,const EditorCamera& camera,Double3& terrainSpawn,float& terrainYaw) {
    auto& b=s.car;
    constexpr auto clamp=ImGuiSliderFlags_AlwaysClamp;
    ImGui::SeparatorText("Spawn");
    if (ImGui::Checkbox("Physics test track",&s.track)) {
        if (s.track) {
            terrainSpawn=s.spawn;
            terrainYaw=s.yaw;
            s.spawn={0,301.1,0};
            s.yaw=0;
        } else {
            s.spawn=terrainSpawn;
            s.yaw=terrainYaw;
        }
    }
    if (ImGui::Button("Use camera position")) {
        const auto p=camera.getPosition();
        s.spawn={p.x,p.y,p.z};
        s.yaw=std::remainder(camera.getYaw(),XM_2PI);
    }
    ImGui::SetItemTooltip("Place the chassis at the eye. Leave about 1 m above the surface.");
    ImGui::DragScalarN("Position",ImGuiDataType_Double,&s.spawn.x,3,.1f,nullptr,nullptr,"%.2f");
    ImGui::SliderAngle("Heading",&s.yaw,-180,180,"%.1f deg",clamp);
    ImGui::SeparatorText("Chassis and AWD");
    ImGui::SliderFloat("Mass",&b.mass,400,2000,"%.0f kg",clamp);
    ImGui::DragFloat3("Mass centre",&b.com.x,.005f,-.35f,.35f,"%.3f",clamp);
    ImGui::SliderFloat("Peak torque",&b.torque,100,600,"%.0f Nm",clamp);
    ImGui::SliderFloat("Final drive",&b.finalDrive,2,7.5f,"%.2f",clamp);
    ImGui::SliderFloat("Steering",&b.steerDegrees,10,50,"%.0f deg",clamp);
    ImGui::SliderFloat("Tire friction",&b.friction,.2f,3,"%.2f",clamp);
    ImGui::Combo("Wheel test",&b.tester,"Ray\0Sphere\0Cylinder\0");
    ImGui::SeparatorText("Suspension");
    ImGui::SliderFloat("Spring rate",&b.springHz,.8f,4,"%.2f Hz",clamp);
    ImGui::SliderFloat("Damping ratio",&b.damping,.1f,1.5f,"%.2f",clamp);
    ImGui::SliderFloat("Wheel travel",&b.travel,.12f,.60f,"%.2f m",clamp);
    ImGui::SliderFloat("Anti-roll",&b.antiRoll,0,15000,"%.0f N/m",clamp);
    ImGui::SeparatorText("Fixed clock and terrain");
    ImGui::SliderInt("Frequency",&s.hz,60,240,"%d Hz",clamp);
    ImGui::SliderInt("Catch-up limit",&s.catchUp,1,32,"%d steps",clamp);
    auto& p=s.budget;
    ImGui::SliderFloat("Detailed",&p.detail,4,std::min(p.prepared,32.f),"%.0f m",clamp);
    ImGui::SliderFloat("Prepared",&p.prepared,p.detail,std::min(p.predictive,96.f),"%.0f m",clamp);
    ImGui::SliderFloat("Predictive",&p.predictive,p.prepared,256,"%.0f m",clamp);
    ImGui::SliderInt("Memory",&p.memoryMB,32,512,"%d MiB",clamp);
    ImGui::SliderInt("Pages",&p.pages,256,1024,"%d",clamp);
}

void telemetry(const DriveFrame& f) {
    const auto& v=f.vehicle;
    const auto& c=f.collision;
    const auto p=v.chassis.position;
    auto vector=[](const char* label,Float3 xyz,const char* unit) {
        ImGui::Text("%-14s  %6.2f  %6.2f  %6.2f %s",label,xyz.x,xyz.y,xyz.z,unit);
    };
    ImGui::SeparatorText("Chassis");
    ImGui::Text("%.1f km/h     %.0f rpm     Gear %d",3.6*v.speed,v.rpm,v.gear);
    ImGui::Text("Position       %.2f   %.2f   %.2f m",p.x,p.y,p.z);
    vector("Velocity",v.chassis.linearVelocity,"m/s");
    vector("Angular",v.chassis.angularVelocity,"rad/s");
    vector("Acceleration",v.acceleration,"m/s^2");
    ImGui::SeparatorText("Simulation");
    ImGui::Text("Tick %llu      Active bodies %u",static_cast<unsigned long long>(f.tick),f.activeBodies);
    ImGui::Text("Physics %.3f ms     Vehicle %.3f ms",f.physicsMs,f.vehicleMs);
    ImGui::Text("Runtime CPU %.3f ms",f.frameCpuMs);
    ImGui::SeparatorText("Collision cache");
    ImGui::Text("%.2f MiB    %u resident    %u pending",double(c.bytes)/1048576,c.resident,c.pending);
    ImGui::Text("Missing %u    Stale %u    Rejected %llu",c.missing,c.stale,static_cast<unsigned long long>(c.rejected));
    ImGui::Text("Hits %llu    Evictions %llu",static_cast<unsigned long long>(c.hits),static_cast<unsigned long long>(c.evictions));
    ImGui::Text("Queue %.2f   Cook %.2f   Install %.2f ms",c.queueMs,c.generateMs,c.insertMs);
}

void wheelTable(const physics::BuggyState& v) {
    if (!ImGui::BeginTable("Wheel data",5,ImGuiTableFlags_RowBg|ImGuiTableFlags_SizingStretchSame)) return;
    ImGui::TableSetupColumn("Wheel",ImGuiTableColumnFlags_WidthFixed,ImGui::CalcTextSize("Compression m ").x);
    for (auto title:{"FL","FR","RL","RR"}) ImGui::TableSetupColumn(title);
    ImGui::TableHeadersRow();
    auto row=[&](const char* name,auto display) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(name);
        for (auto& w:v.wheels) {
            ImGui::TableNextColumn();
            display(w);
        }
    };
    row("Contact",[](auto& w){ ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(w.contact?mint:amber),"%s",w.contact?"Ground":"Air"); });
    row("Compression m",[](auto& w){ ImGui::Text("%.3f",w.compression); });
    row("Rate m/s",[](auto& w){ ImGui::Text("%.2f",w.velocity); });
    row("Load N",[](auto& w){ ImGui::Text("%.0f",w.load); });
    row("Spin rad/s",[](auto& w){ ImGui::Text("%.1f",w.omega); });
    row("Slip ratio",[](auto& w){ ImGui::Text("%.3f",w.longitudinal); });
    row("Slip angle deg",[](auto& w){ ImGui::Text("%.2f",XMConvertToDegrees(w.lateral)); });
    row("Normal X",[](auto& w){ ImGui::Text("%.2f",w.normal.x); });
    row("Normal Y",[](auto& w){ ImGui::Text("%.2f",w.normal.y); });
    row("Normal Z",[](auto& w){ ImGui::Text("%.2f",w.normal.z); });
    row("Surface ID",[](auto& w){
        if (w.contact && w.surface!=physics::BodyHandle::kInvalid) ImGui::Text("%08x",w.surface);
        else ImGui::TextDisabled("-");
    });
    ImGui::EndTable();
}
}

void DriverUI::diagnostics(DriveSettings& s,const DriveFrame& f,const EditorCamera& view,A& action) {
    const auto* main=ImGui::GetMainViewport();
    ImGui::SetNextWindowSize({std::min(460.f,.9f*main->WorkSize.x),std::min(665.f,.88f*main->WorkSize.y)},ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowPos({main->WorkPos.x+main->WorkSize.x-16,main->WorkPos.y+46},ImGuiCond_FirstUseEver,{1,0});
    if (ImGui::Begin("Physics & Vehicle",&visible)) {
        const bool waiting=f.running && !f.collision.ready;
        const char* status=!f.running?"Edit":f.paused?"Paused":waiting?"Preparing collision":f.possessed?"Play":"Simulate";
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(waiting || f.paused?amber:mint),"%s",status);
        ImGui::SameLine();
        ImGui::TextDisabled("%d Hz   /   %s",s.hz,f.possessed?modes[cameraMode]:"Free camera");
        if (f.parked) ImGui::TextDisabled("Parking brake on    W, S or Space releases it");
        if (!f.message.empty()) ImGui::TextWrapped("%s",f.message.c_str());
        if (ImGui::BeginTabBar("DriveTabs")) {
            if (ImGui::BeginTabItem("Live")) {
                telemetry(f);
                ImGui::SeparatorText("Input tape");
                if (ImGui::Button(f.recording?"Finish recording":"Record")) action=A::Record;
                ImGui::SetItemTooltip("Start from spawn and replace vehicle-replay.jsonl");
                ImGui::SameLine();
                if (ImGui::Button("Replay")) action=A::Replay;
                ImGui::SetItemTooltip("Restart from the saved input tape");
                if (f.replaying || f.divergence>0) ImGui::Text("Peak position error %.4f m",f.divergence);
                ImGui::SeparatorText("Controls");
                ImGui::TextWrapped("W accelerate   S brake or reverse   A/D steer   Space handbrake   R recover");
                ImGui::TextWrapped("C camera   Mouse orbit   Home centre   Wheel zoom   Esc release   Click viewport to drive");
                ImGui::TextWrapped("F5 Play   Alt+S Simulate   F9 Pause   F7 Step   F8 Eject or possess   Shift+F5 Stop   Ctrl+F5 Restart");
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Wheels")) {
                wheelTable(f.vehicle);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Setup")) {
                if (f.running) ImGui::TextDisabled("Stop to edit the next run.");
                ImGui::BeginDisabled(f.running);
                setup(s,view,terrainSpawn,terrainYaw);
                ImGui::EndDisabled();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Overlays")) {
                ImGui::SeparatorText("Vehicle");
                ImGui::Checkbox("Body bounds",&debug.bounds);
                ImGui::Checkbox("Wheel contacts",&debug.contacts);
                ImGui::Checkbox("Contact normals",&debug.normals);
                ImGui::Checkbox("Suspension travel",&debug.travel);
                ImGui::Checkbox("Normal load (1 m per 5 kN)",&debug.forces);
                ImGui::Checkbox("Centre of mass",&debug.centre);
                ImGui::SeparatorText("Terrain");
                ImGui::Checkbox("Collision geometry",&debug.geometry);
                ImGui::Checkbox("Physics interest",&debug.interest);
                ImGui::Checkbox("Chunk boundaries",&debug.grid);
                ImGui::Checkbox("Readiness and invalidation",&debug.readiness);
                ImGui::TextDisabled("Green ready    Amber pending    Red stale");
                if (ImGui::Button("Clear overlays")) debug={};
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
    }
    ImGui::End();
}


void DriverUI::overlay(const DriveSettings& settings,const DriveFrame& f,const EditorCamera& camera) const {
    if (!f.running) return;
    auto* pen=ImGui::FindWindowByName("Viewport")->DrawList;
    pen->PushClipRect(topLeft,{topLeft.x+size.x,topLeft.y+size.y},true);
    const auto& v=f.vehicle;
    const auto& body=v.chassis;
    const auto vp=camera.getViewMatrix()*camera.getProjectionMatrix();
    auto projection=[&](Float3 p) { return XMVector3Transform(XMLoadFloat3(&p),vp); };
    auto pixel=[&](FXMVECTOR p) {
        const float iw=1/XMVectorGetW(p);
        return ImVec2(topLeft.x+.5f*size.x*(1+XMVectorGetX(p)*iw),topLeft.y+.5f*size.y*(1-XMVectorGetY(p)*iw));
    };
    auto line=[&](Float3 from,Float3 to,ImU32 color,float width=1.f) {
        auto a=projection(from),b=projection(to);
        const auto n=camera.getNearPlane();
        const float wa=XMVectorGetW(a),wb=XMVectorGetW(b);
        if (wa<n && wb<n) return;
        if (wa<n) a=XMVectorLerp(a,b,(n-wa)/(wb-wa));
        else if (wb<n) b=XMVectorLerp(b,a,(n-wb)/(wa-wb));
        pen->AddLine(pixel(a),pixel(b),color,width);
    };
    auto dot=[&](Float3 at,ImU32 color,float r) {
        const auto p=projection(at);
        if (XMVectorGetW(p)>=camera.getNearPlane()) pen->AddCircleFilled(pixel(p),r,color);
    };
    auto box=[&](Float3 a,Float3 b,bool oriented,ImU32 color) {
        Float3 corners[8];
        for (int i=0;i<8;i++) {
            const Float3 p{i&1?b.x:a.x,i&2?b.y:a.y,i&4?b.z:a.z};
            corners[i]=oriented?local(body,p):p;
            for (int bit:{1,2,4}) if (i&bit) line(corners[i^bit],corners[i],color);
        }
    };
    if (debug.geometry) for (auto& edge:f.triangles) line(edge.a,edge.b,IM_COL32(83,189,233,150));
    if (debug.grid || debug.readiness) {
        for (auto& p:f.pages) {
            const auto code=p.stale?red:p.ready?mint:amber;
            if (debug.grid) box(f3(p.low),f3(p.high),false,debug.readiness?code:IM_COL32(123,189,255,140));
            if (debug.readiness) dot(f3(p.low),code,3);
        }
    }
    if (debug.interest) {
        const auto c=f3(body.position);
        auto ring=[&](float r,ImU32 color) {
            Float3 prev=add(c,{r,0,0});
            for (int i=1;i<=80;i++) {
                const float t=i*XM_2PI/80;
                const auto p=add(c,{std::cos(t)*r,0,std::sin(t)*r});
                line(prev,p,color);
                prev=p;
            }
        };
        ring(settings.budget.detail,mint);
        ring(settings.budget.prepared,cyan);
        ring(settings.budget.predictive,amber);
        line(c,add(c,body.linearVelocity),amber,2);
    }
    if (debug.bounds) box({-1.025f,-.75f,-1.9f},{1.025f,.90f,1.9f},true,cyan);
    if (debug.centre) dot(local(body,settings.car.com),amber,6);
    for (const auto& w:v.wheels) {
        if (debug.travel) {
            const auto hub=f3(w.pose.position);
            const auto low=add(hub,rotate(body,{0,-w.compression,0}));
            line(low,add(low,rotate(body,{0,settings.car.travel,0})),amber,3);
            dot(hub,cyan,4);
        }
        if (!w.contact) continue;
        if (debug.normals) line(w.point,add(w.point,w.normal,.65f),mint,2);
        if (debug.forces) line(w.point,add(w.point,w.normal,w.load/5000),red,3);
        if (debug.contacts) dot(w.point,mint,4);
    }
    char info[160];
    const char* state=f.paused?"PAUSED":!f.collision.ready?"PREPARING":f.recording?"REC":f.replaying?"REPLAY":f.parked?"PARK":f.possessed?"PLAY":"SIM";
    std::snprintf(info,sizeof(info),"%s    %.0f km/h    G%d    %.0f rpm    %s",state,std::abs(v.speed)*3.6,v.gear,v.rpm,
                  f.possessed?modes[cameraMode]:"Free camera");
    auto badge=[&](const char* text,float y,ImU32 color) {
        const auto extent=ImGui::CalcTextSize(text);
        float x=topLeft.x+size.x-extent.x-20;
        if(visible && size.x>700) x-=145;
        pen->AddRectFilled({x-8,y-5},{x+extent.x+8,y+extent.y+5},IM_COL32(10,15,20,225),4);
        pen->AddText({x,y},color,text);
    };
    badge(info,topLeft.y+(size.x>600?14:94),f.paused||!f.collision.ready?amber:mint);
    if (f.possessed && size.y>300)
        badge(hasMouse?"C camera    R recover    Esc release":"Click the viewport to drive",topLeft.y+size.y-(size.x<500?108:75),IM_COL32_WHITE);
    pen->PopClipRect();
}
}
