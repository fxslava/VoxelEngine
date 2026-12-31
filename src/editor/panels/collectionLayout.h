#pragma once

#include <imgui_internal.h>
#include <algorithm>
#include <cstdlib>
#include <cfloat>
#include <cstdint>
#include <fstream>

namespace editor::collection {
// Wrap controls using the actual label and current style, including DPI.
inline void next(float width) {
    const float remaining=ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x
                         -ImGui::GetItemRectMax().x-ImGui::GetStyle().ItemSpacing.x;
    if(remaining>=width) ImGui::SameLine();
}
inline float buttonWidth(const char* label) {
    return ImGui::CalcTextSize(label,nullptr,true).x+2*ImGui::GetStyle().FramePadding.x;
}
inline void next(const char* label) { next(buttonWidth(label)); }

// A split is useful only if both panes can keep a few rows in view.
// Persist the draggable edge through ImGui, constraining it again on resize.
inline bool canSplit(float rows) {
    return ImGui::GetContentRegionAvail().y>=rows*ImGui::GetFrameHeightWithSpacing();
}
inline bool beginUpper(const char* id,float minimumRows,float lowerRows,float fraction=.55f,
                       ImGuiWindowFlags flags=0) {
    const float unit=ImGui::GetFrameHeightWithSpacing();
    const float low=minimumRows*unit;
    const float available=ImGui::GetContentRegionAvail().y;
    const float high=(std::max)(low,available-lowerRows*unit);
    ImGui::SetNextWindowSizeConstraints({0,low},{FLT_MAX,high});
    return ImGui::BeginChild(id,{0,std::clamp(fraction*available,low,high)},
        ImGuiChildFlags_ResizeY|ImGuiChildFlags_Borders,flags);
}

// The leading toggle is one frame wide. Align the trailing lock across
// all rows, dropping only its text when the name column becomes narrow.
struct Columns {
    float name;
    const char* lock;
    Columns() {
        const float space=ImGui::GetContentRegionAvail().x-ImGui::GetStyle().ItemSpacing.x-ImGui::GetFrameHeight();
        const float text=ImGui::GetStyle().ItemInnerSpacing.x+ImGui::CalcTextSize("Lock").x;
        const bool compact=space<text+6*ImGui::GetFontSize();
        name=(std::max)(1.f,space-(compact?0.f:text));
        lock=compact?"##lock":"Lock";
        ImGui::AlignTextToFramePadding();
    }
    bool locked(bool& value) const {
        ImGui::SameLine();
        const bool changed=ImGui::Checkbox(lock,&value);
        ImGui::SetItemTooltip("Lock editing");
        return changed;
    }
};

inline bool testing() {
    static const bool enabled=[] {
        const auto* path=std::getenv("ISOLITH_REPLAY_LAYOUT");
        const auto* trace=std::getenv("ISOLITH_COLLECTION_TRACE");
        return path && *path && trace && *trace && std::getenv("ISOLITH_COLLECTION_REPLAY");
    }();
    return enabled;
}
inline int replay() {
    if(!testing()) return 0;
    // Loading draws its own ImGui frames before the first editor render.
    static const int origin=ImGui::GetFrameCount()-1;
    return ImGui::GetFrameCount()-origin;
}

// The private replay uses the second-last row reached by a linked
// selection. This exercises actual hit testing inside scrolled children.
inline ImVec2 clickAt{-1,-1};
inline void rememberRow() {
    if(ImGui::IsItemVisible()) {
        const auto a=ImGui::GetItemRectMin(),b=ImGui::GetItemRectMax();
        clickAt={(a.x+b.x)*.5f,(a.y+b.y)*.5f};
    }
}
template<class Renderer>
inline void replayInput(Renderer& renderer,int frame) {
    if(frame==47 || frame==103 || frame==225) clickAt={-1,-1};
    for(int press : {52,108,230}) if(frame>=press-2 && frame<=press+2) {
        renderer.replayMouse(clickAt,frame==press);
        return;
    }
    renderer.replayMouse({-1,-1},false);
}

// The body is the last item below fixed controls. In a collapsed dock
// too small for one row, use the parent scroll range instead of nesting.
class Body {
    bool child, visible=true, changed;
    const char* title;
    size_t count;
    uint64_t selectedId=0;
    const char* selectedType="";
    bool selectionVisible=false;
public:
    Body(const char* label,size_t rows,ImGuiID selection=0):title(label),count(rows) {
        child=ImGui::GetContentRegionAvail().y>=ImGui::GetFrameHeight();
        if(child) visible=ImGui::BeginChild(label,{0,0});
        const auto key=ImGui::GetID("##lastChoice");
        auto* storage=ImGui::GetStateStorage();
        changed=ImGuiID(storage->GetInt(key))!=selection;
        if(visible) storage->SetInt(key,int(selection));
    }
    explicit operator bool() const { return visible; }
    bool newSelection() const { return changed; }
    void reveal(bool selected,bool requested=false,uint64_t id=0,const char* type="") {
        if(!selected) return;
        if(changed || requested) revealItem();
        if(replay()) {
            selectedId=id;
            selectedType=type;
            const auto clip=ImGui::GetCurrentWindow()->ClipRect;
            selectionVisible=ImGui::GetItemRectMin().y>=clip.Min.y && ImGui::GetItemRectMax().y<=clip.Max.y;
        }
    }
    static void revealItem() {
        const auto clip=ImGui::GetCurrentWindow()->ClipRect;
        if(ImGui::GetItemRectMin().y<clip.Min.y || ImGui::GetItemRectMax().y>clip.Max.y)
            ImGui::SetScrollHereY(.5f);
    }
    ~Body() {
        if(replay()) {
            static std::ofstream trace(std::getenv("ISOLITH_COLLECTION_TRACE"));
            if(trace.tellp()==std::streampos(0))
                trace<<"frame,panel,rows,docked,child,panelWidth,panelHeight,bodyWidth,bodyHeight,contentHeight,scrollY,maxScroll,parentScroll,selectedId,selectedType,selectionVisible\n";
            const auto* window=ImGui::GetCurrentWindow();
            const auto* parent=child?window->ParentWindow:window;
            trace<<replay()<<','<<title<<','<<count<<','<<bool(parent->DockId)<<','<<child
                 <<','<<parent->Size.x<<','<<parent->Size.y<<','<<window->Size.x<<','<<window->Size.y
                 <<','<<window->ContentSize.y<<','<<window->Scroll.y<<','<<window->ScrollMax.y<<','<<parent->ScrollMax.y
                 <<','<<selectedId<<','<<selectedType<<','<<selectionVisible<<'\n';
        }
        if(child) ImGui::EndChild();
    }
};
inline ImGuiID key(uint64_t id) { return ImHashData(&id,sizeof id); }
} // namespace editor::collection
