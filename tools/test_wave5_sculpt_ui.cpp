// Device-free smoke test for the actual ImGui controls in both sculpt modes.
// Run tools/test_wave5_sculpt_ui.ps1 after a release build.
#include "editor/sculptPalette.h"
#include <imgui.h>
#include <cstdio>
#include <stdexcept>

int main() {
    using Tool = editor::SculptPalette::Tool;
    auto require = [](bool ok,const char* message) {
        if(!ok) throw std::runtime_error(message);
    };
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.DisplaySize = {640,800};
    io.IniFilename = nullptr;
    io.Fonts->AddFontFromFileTTF("C:/Windows/Fonts/segoeui.ttf",16);
    io.Fonts->Build();
    ImGui::GetStyle().FramePadding = {5,3};
    ImGui::GetStyle().ItemSpacing = {4,4};

    editor::EditorShortcuts keys;
    const auto profile=std::filesystem::absolute("palette-test/presets.json");
    std::filesystem::remove(profile);
    editor::SculptPalette panel(profile);
    auto frame = [&](float x,float y,bool down) {
        io.AddMousePosEvent(x,y);
        io.AddMouseButtonEvent(0,down);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0,0});
        ImGui::SetNextWindowSize({352,700});
        ImGui::Begin("Sculpt",nullptr,ImGuiWindowFlags_NoTitleBar);
        panel.draw(keys);
        ImGui::End();
        ImGui::Render();
        require(ImGui::GetDrawData()->TotalVtxCount>0,"No palette draw data");
    };
    auto click = [&](float x,float y) {
        frame(x,y,false);
        frame(x,y,true);
        frame(x,y,false);
        frame(x,y,false);
    };
    const Tool expected[2][8] = {
        {Tool::Raise, Tool::Lower, Tool::Smooth, Tool::Flatten, Tool::Level, Tool::Noise,
         Tool::Terrace, Tool::Stamp},
        {Tool::Add, Tool::Subtract, Tool::Smooth, Tool::Flatten, Tool::Inflate, Tool::Deflate,
         Tool::Noise, Tool::Stamp}
    };
    frame(0,0,false);
    for(int mode=0; mode<2; ++mode) {
        click(mode?250.f:90.f,19);
        require(panel.voxel==bool(mode),"Mode selection");
        for(int i=0; i<8; ++i) {
            click(48.f+85.f*(i%4),59.f+59.f*(i/4));
            require(panel.brush.tool==expected[mode][i],"Brush button");
        }
    }

    click(135,164);
    require(panel.brush.tool==Tool::ClayBuild,"Clay Build button");
    click(303,118);
    require(panel.brush.tool==Tool::Stamp,"Voxel Stamp button");
    panel.brush.radius = 13;
    panel.brush.invert = true;
    click(320,190); // Save Voxel Stamp Standard
    click(48,190);  // Detail
    require(panel.brush.radius==1 && !panel.brush.invert,"Detail defaults");
    click(142,190); // Standard
    require(panel.brush.radius==13 && panel.brush.invert,"Saved settings");
    click(90,19);
    require(!panel.voxel && panel.brush.radius==5 && panel.brush.tool==Tool::Stamp,"Separate height settings");
    click(250,19);
    require(panel.voxel && panel.brush.radius==13,"Voxel preset retained");
    panel.layers[1]=panel.layers[0];
    require(!panel.validTarget(),"Duplicated layer ID");
    std::filesystem::remove(profile);
    ImGui::DestroyContext();
    std::puts("PASS 17 tool selections, 2 modes, save/recall, mode isolation, layer guard");
}
