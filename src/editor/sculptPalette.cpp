#include "editor/sculptPalette.h"
#include <imgui.h>
#include <algorithm>
#include <cmath>

namespace editor {
namespace {
using Tool = SculptPalette::Tool;
using Action = EditorAction;
constexpr const char* normalModes[] = {
    "Hit normal", "Averaged surface normal", "View direction", "World X", "World Y", "World Z", "Custom direction"
};
constexpr Action brushSlot(int index) {
    return Action(int(Action::SelectBrush1) + index);
}
static_assert(brushSlot(7) == Action::SelectBrush8);
struct Choice {
    Tool tool;
    const char* id;
    const char* name;
    const char* hint;
};
constexpr Choice smooth{Tool::Smooth, "Sculpt.Smooth", "Smooth", "Soften sharp edges by blending neighbouring samples."};
constexpr Choice flatten{Tool::Flatten, "Sculpt.Flatten", "Flatten", "Pull the surface towards a fixed world height."};
constexpr Choice noise{Tool::Noise, "Sculpt.Noise", "Noise", "Add surface texture. Increase frequency for finer detail."};
constexpr Choice tools[2][8] = {
    {
        {Tool::Raise, "Sculpt.Raise", "Raise", "Lift the heightfield to build peaks and ridges."},
        {Tool::Lower, "Sculpt.Lower", "Lower", "Push the heightfield down to carve channels."},
        smooth, flatten,
        {Tool::Level, "Sculpt.Level", "Level", "Match the height under the cursor as you move."},
        noise,
        {Tool::Terrace, "Sculpt.Terrace", "Terrace", "Form steps at regular heights above and below Reference Y."},
        {Tool::Stamp, "Sculpt.Stamp", "Stamp", "Place a single rounded imprint at the press point."}
    }, {
        {Tool::Add, "Sculpt.Add", "Add", "Build solid volume around the hit point."},
        {Tool::Subtract, "Sculpt.Subtract", "Subtract", "Carve into solid volume to open tunnels and caves."},
        smooth, flatten,
        {Tool::Inflate, "Sculpt.Inflate", "Inflate", "Expand the existing surface along its boundary."},
        {Tool::Deflate, "Sculpt.Deflate", "Deflate", "Shrink the existing surface along its boundary."},
        noise,
        {Tool::Stamp, "Sculpt.Stamp", "Stamp", "Place a single textured volume at the press point."}
    }
};

constexpr ImU32 orange = IM_COL32(241, 113, 30, 255);
constexpr ImU32 ember = IM_COL32(255, 156, 80, 255);
constexpr ImU32 slate = IM_COL32(40, 43, 49, 255);

// Each glyph lives in a 32 x 28 design box. Layered contour strokes echo
// the mountain mark. The warm stroke describes the operation or direction.
void pictogram(Tool tool, ImVec2 origin, float s, bool on) {
    auto* pen = ImGui::GetWindowDrawList();
    const auto ink = ImGui::GetColorU32(on ? IM_COL32(255,247,233,255) : IM_COL32(211,217,225,255));
    const auto dim = ImGui::GetColorU32(on ? IM_COL32(218,161,120,255) : IM_COL32(117,131,149,255));
    const auto cue = ImGui::GetColorU32(on ? ember : orange);
    auto p = [&](float x, float y) { return ImVec2(origin.x + x*s, origin.y + y*s); };
    auto line = [&](ImU32 color, std::initializer_list<ImVec2> points) {
        for(auto point : points) pen->PathLineTo(point);
        pen->PathStroke(color, 0, 1.8f*s);
    };
    auto curve = [&](ImU32 color, ImVec2 a, ImVec2 b, ImVec2 c, ImVec2 d) {
        pen->AddBezierCubic(a,b,c,d,color,1.9f*s);
    };
    switch(tool) {
    case Tool::Raise:
    case Tool::Lower: {
        const bool up = tool == Tool::Raise;
        auto at = [&](float x, float y) { return p(x,up ? y : 28-y); };
        curve(ink,at(2,21),at(13,20),at(11,8),at(19,15));
        curve(ink,at(19,15),at(22,18),at(23,21),at(30,21));
        curve(dim,at(4,25),at(15,24),at(13,15),at(27,25));
        line(cue,{at(11,7),at(16,2),at(21,7)});
        line(cue,{at(16,2),at(16,10)});
        break;
    }
    case Tool::Smooth:
        line(dim,{p(2,12),p(8,5),p(13,10),p(18,4),p(24,12),p(30,8)});
        curve(ink,p(2,18),p(12,4),p(20,25),p(30,14));
        curve(cue,p(2,24),p(12,16),p(20,27),p(30,21));
        break;
    case Tool::Flatten:
        line(ink,{p(2,23),p(9,14),p(23,14),p(30,23)});
        line(dim,{p(9,24),p(13,20),p(20,20),p(24,24)});
        line(cue,{p(2,10),p(30,10)});
        line(cue,{p(12,3),p(16,7),p(20,3)});
        break;
    case Tool::Level:
        pen->AddRect(p(2,7),p(30,21),ink,2*s,0,1.8f*s);
        for(float x : {10.f,22.f}) line(dim,{p(x,8),p(x,20)});
        pen->AddCircle(p(16,14),3.3f*s,cue,16,2*s);
        line(dim,{p(5,25),p(27,25)});
        break;
    case Tool::Noise:
        line(ink,{p(2,19),p(8,12),p(12,17),p(16,8),p(22,18),p(26,12),p(30,19)});
        line(dim,{p(5,24),p(12,22),p(17,19),p(23,24),p(28,22)});
        for(auto dot : {p(4,7),p(10,4),p(22,6),p(28,4)})
            pen->AddCircleFilled(dot,1.6f*s,cue);
        break;
    case Tool::Terrace:
        line(ink,{p(2,24),p(7,24),p(7,17),p(14,17),p(14,10),p(21,10),p(21,4),p(30,4)});
        line(cue,{p(13,23),p(20,23),p(20,16),p(27,16),p(27,10),p(30,10)});
        break;
    case Tool::Stamp:
        curve(ink,p(13,13),p(13,8),p(6,2),p(16,2));
        curve(ink,p(16,2),p(26,2),p(19,8),p(19,13));
        line(ink,{p(19,13),p(26,14),p(28,20),p(4,20),p(6,14),p(13,13)});
        line(cue,{p(5,25),p(27,25)});
        break;
    case Tool::Add:
    case Tool::Subtract:
        line(ink,{p(17,4),p(13,2),p(2,8),p(2,20),p(13,26),p(24,20),p(24,16)});
        line(dim,{p(2,8),p(13,14),p(19,11)});
        line(dim,{p(13,14),p(13,25)});
        line(cue,{p(19,7),p(31,7)});
        if(tool == Tool::Add) line(cue,{p(25,1),p(25,13)});
        break;
    case Tool::Inflate:
    case Tool::Deflate: {
        const bool grow = tool == Tool::Inflate;
        pen->AddCircle(p(16,14), (grow ? 8.f : 6.f)*s,ink,24,1.8f*s);
        curve(dim,p(13,14),p(13,12),p(14,11),p(16,11));
        for(float side : {-1.f,1.f}) {
            float tip = grow ? 15.f : 9.f, base = grow ? 11.f : 13.f;
            line(cue,{p(16+side*base,9),p(16+side*tip,14),p(16+side*base,19)});
        }
        break;
    }
    }
}

bool tile(const Choice& item, float width, bool on, const char* shortcut) {
    const float s = std::min(ImGui::GetFontSize()/16, width/36);
    const bool caption = width >= ImGui::CalcTextSize("Subtract").x + 6*s;
    const float height = s*36 + (caption ? ImGui::GetTextLineHeight()+3*s : 0);
    const bool click = ImGui::InvisibleButton(item.name,{width,height},ImGuiButtonFlags_EnableNav);
    const auto a = ImGui::GetItemRectMin();
    const auto b = ImGui::GetItemRectMax();
    const bool hover = ImGui::IsItemHovered();
    auto* draw = ImGui::GetWindowDrawList();
    const auto bg = on ? IM_COL32(81,48,30,255) : hover ? IM_COL32(55,60,69,255) : slate;
    draw->AddRectFilled(a,b,ImGui::GetColorU32(bg),4*s);
    if(on || hover || ImGui::IsItemFocused())
        draw->AddRect(a,b,ImGui::GetColorU32(on ? orange : ember),4*s,0,on ? 2*s : s);
    const float cx = (a.x+b.x)*.5f;
    pictogram(item.tool,{cx-16*s,a.y+4*s},s,on);
    if(caption)
        draw->AddText({std::round(cx-ImGui::CalcTextSize(item.name).x*.5f),a.y+34*s},
                      on ? ImGui::GetColorU32(ember) : ImGui::GetColorU32(ImGuiCol_Text),item.name);
    ImGui::SetItemTooltip("%s    %s\n%s",item.name,shortcut,item.hint);
    return click;
}

bool segment(const char* label, bool selected, float width) {
    if(selected) {
        ImGui::PushStyleColor(ImGuiCol_Button,orange);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,ember);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive,ember);
        ImGui::PushStyleColor(ImGuiCol_Text,IM_COL32(22,20,19,255));
    }
    const bool pressed = ImGui::Button(label,{width,0});
    if(selected) ImGui::PopStyleColor(4);
    return pressed;
}
}

SculptPalette::Bank::Bank() {
    slots[0].dab.radius = 1;
    slots[0].dab.strength = .25f;
    slots[0].dab.hardness = .8f;
    slots[2].dab.radius = 24;
    slots[2].dab.hardness = 0;
}

void SculptPalette::load(int slot) {
    auto& bank = banks[voxel][selected[voxel]];
    bank.selected = slot;
    brush = bank.slots[slot].dab;
    brush.tool = tools[voxel][selected[voxel]].tool;
    spacing = bank.slots[slot].spacing;
}

void SculptPalette::choose(bool volume, int index) {
    if(volume == voxel && index == selected[voxel]) return;
    banks[voxel][selected[voxel]].current = {brush,spacing};
    voxel = volume;
    selected[voxel] = index;
    const auto& current = banks[volume][index].current;
    brush = current.dab;
    brush.tool = tools[volume][index].tool;
    spacing = current.spacing;
}

void SculptPalette::setMode(bool volume) {
    choose(volume,selected[volume]);
}

std::string SculptPalette::toolId() const {
    return tools[voxel][selected[voxel]].id;
}

const char* SculptPalette::normalModeName() const { return normalModes[normalMode]; }

void SculptPalette::handleCommands(EditorShortcuts& keys) {
    if(keys.consume(Action::ToggleRepresentation)) setMode(!voxel);
    for(int i=0; i<8; ++i)
        if(keys.consume(brushSlot(i))) choose(voxel,i);
    if(keys.consume(Action::PreviousBrush)) choose(voxel,(selected[voxel]+7)%8);
    if(keys.consume(Action::NextBrush)) choose(voxel,(selected[voxel]+1)%8);
    if(keys.consume(Action::ToggleNormalLock)) lockNormal = !lockNormal;
    if(keys.consume(Action::CycleNormalMode)) normalMode = (normalMode+1)%IM_ARRAYSIZE(normalModes);

    auto amount = [&](Action action) {
        const float delta = keys.value(action);
        return keys.consume(action) ? delta : 0.f;
    };
    const float radius = amount(Action::IncreaseRadius) - amount(Action::DecreaseRadius) + amount(Action::WheelRadius);
    const float strength = amount(Action::IncreaseStrength) - amount(Action::DecreaseStrength) + amount(Action::WheelStrength);
    if(radius) BrushAdjustment::step(Action::AdjustRadius,brush,voxel,radius);
    if(strength) BrushAdjustment::step(Action::AdjustStrength,brush,voxel,strength);
}

void SculptPalette::draw(const EditorShortcuts& keys) {
    auto label = [&](Action action) { return keys.labelFor(action); };
    const auto gap = ImGui::GetStyle().ItemSpacing.x;
    const float width = ImGui::GetContentRegionAvail().x;
    const float half = std::max(1.f,std::floor((width-gap)/2));
    if(segment("Heightfield", !voxel, half)) setMode(false);
    ImGui::SetItemTooltip("Edit the top surface of an imported heightfield layer.\nSwitch mode    %s",label(Action::ToggleRepresentation));
    ImGui::SameLine();
    if(segment("Voxel", voxel, -1)) setMode(true);
    ImGui::SetItemTooltip("Sculpt volumes, overhangs and caves on a separate voxel layer.\nSwitch mode    %s",label(Action::ToggleRepresentation));

    const int columns = width < ImGui::GetFontSize()*10 ? 2 : 4;
    const float cell = std::max(1.f,std::floor((width-(columns-1)*gap)/columns));
    for(int i=0; i<8; ++i) {
        if(i%columns) ImGui::SameLine();
        if(tile(tools[voxel][i],cell,i==selected[voxel],label(brushSlot(i)))) choose(voxel,i);
    }

    auto& bank = banks[voxel][selected[voxel]];
    constexpr const char* presets[] = {"Detail","Standard","Broad"};
    const auto& choice = tools[voxel][selected[voxel]];
    const float saveWidth = ImGui::CalcTextSize("Save").x + ImGui::GetStyle().FramePadding.x*2;
    const bool narrow = width < (ImGui::CalcTextSize("Standard").x+10)*3 + saveWidth + 3*gap;
    const float presetWidth = std::max(1.f,std::floor((width-saveWidth-3*gap)/3));
    if(narrow) {
        ImGui::SetNextItemWidth(-saveWidth-gap);
        if(ImGui::BeginCombo("##preset",presets[bank.selected])) {
            for(int i=0; i<3; ++i)
                if(ImGui::Selectable(presets[i],i==bank.selected)) load(i);
            ImGui::EndCombo();
        }
        ImGui::SameLine();
    } else {
        for(int i=0; i<3; ++i) {
            if(segment(presets[i],i==bank.selected,presetWidth)) load(i);
            ImGui::SetItemTooltip("Recall %s settings for %s.",presets[i],choice.name);
            ImGui::SameLine();
        }
    }
    if(ImGui::Button("Save",{-1,0})) bank.slots[bank.selected] = {brush,spacing};
    ImGui::SetItemTooltip("Save current %s settings to %s for this session.",choice.name,presets[bank.selected]);

    const bool stamp = brush.tool==Tool::Stamp;
    const auto flags = ImGuiSliderFlags_AlwaysClamp;
    const float labelWidth = ImGui::CalcTextSize("Reference Y").x + gap;
    auto field = [&](const char* title) {
        const float x = ImGui::GetCursorPosX();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(title);
        ImGui::SameLine(x+labelWidth);
        ImGui::SetNextItemWidth(-1);
    };
    const auto radius = BrushAdjustment::parameter(Action::AdjustRadius,brush,voxel);
    const auto strength = BrushAdjustment::parameter(Action::AdjustStrength,brush,voxel);
    const auto hardness = BrushAdjustment::parameter(Action::AdjustHardness,brush,voxel);
    field(radius.name);
    ImGui::DragFloat("##radius",radius.value,.1f,radius.minimum,radius.maximum,"%.2f m",flags);
    ImGui::SetItemTooltip("Adjust radius    %s\nDecrease    %s    Increase    %s\nScroll    %s",
        label(Action::AdjustRadius),label(Action::DecreaseRadius),label(Action::IncreaseRadius),label(Action::WheelRadius));
    field(strength.name);
    const auto unit = std::string("%.2f") + strength.unit;
    ImGui::SliderFloat("##strength",strength.value,strength.minimum,strength.maximum,unit.c_str(),flags);
    ImGui::SetItemTooltip("%s\nAdjust strength    %s\nDecrease    %s    Increase    %s\nScroll    %s",
        stamp ? "Strength of one imprint." : "Rate of change while the brush is held.",
        label(Action::AdjustStrength),label(Action::DecreaseStrength),label(Action::IncreaseStrength),label(Action::WheelStrength));
    if(brush.tool==Tool::Flatten || brush.tool==Tool::Terrace) {
        field("Reference Y");
        ImGui::DragFloat("##y",&brush.reference,.1f,0,0,"%.2f m");
    }
    if(brush.tool==Tool::Noise || brush.tool==Tool::Terrace) {
        const bool step = brush.tool==Tool::Terrace;
        field(step ? "Step" : "Frequency");
        ImGui::DragFloat("##frequency",&brush.frequency,.05f,.001f,100.f,step?"%.3f m":"%.3f",flags);
    }
    field(hardness.name);
    ImGui::SliderFloat("##hardness",hardness.value,hardness.minimum,hardness.maximum,"%.2f",flags);
    ImGui::SetItemTooltip("Fraction of the radius at full strength.\nAdjust hardness    %s",label(Action::AdjustHardness));
    field("Falloff");
    ImGui::SliderFloat("##falloff",&brush.falloff,.1f,5.f,"%.2f",flags);
    ImGui::SetItemTooltip("Higher values fade the outer edge faster.");
    if(!stamp) {
        field("Spacing");
        ImGui::SliderFloat("##spacing",&spacing,.05f,1.f,"%.2f R",flags);
        ImGui::SetItemTooltip("Interpolation distance during motion, in multiples of the radius.");
    }
    ImGui::Checkbox(voxel?"Box":"Square",&brush.square);
    ImGui::SameLine(half);
    ImGui::Checkbox("Invert",&brush.invert);
    ImGui::SetItemTooltip("Invert for one stroke    %s",label(Action::Invert));
    field("Normal");
    ImGui::Combo("##normal",&normalMode,normalModes,IM_ARRAYSIZE(normalModes));
    ImGui::SetItemTooltip("Cycle normal mode    %s",label(Action::CycleNormalMode));
    ImGui::Checkbox("Lock normal",&lockNormal);
    ImGui::SetItemTooltip("Toggle normal lock    %s",label(Action::ToggleNormalLock));
    ImGui::TextDisabled("These normal settings do not yet affect strokes.");
    field("Layer ID");
    ImGui::InputScalar("##layer",ImGuiDataType_U64,&layers[voxel]);
    ImGui::SetItemTooltip("%s",voxel ? "Target voxel layer." : "Choose an imported heightfield layer.");
    if(voxel) {
        field("Order");
        ImGui::InputInt("##order",&orders[1]);
    }
    if(!validTarget()) ImGui::TextWrapped("Choose separate nonzero height and voxel layer IDs.");
    ImGui::TextWrapped("%s %s    %s invert    %s smooth    %s cancel",
        label(Action::Stroke), stamp ? "stamp" : "sculpt", label(Action::Invert),
        label(Action::TemporarySmooth), label(Action::Cancel));
    ImGui::TextDisabled("Previous    %s    Next    %s",label(Action::PreviousBrush),label(Action::NextBrush));
}
}
