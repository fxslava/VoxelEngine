#pragma once
#include "material/proceduralAssets.h"
#include <imgui.h>

namespace editor {
class EditorScene;
class TerrainPanel;
class ViewportPanel;

class ProceduralPanel {
    using Id=isolith::materials::Id;
    using Stack=isolith::materials::Stack;
    using Asset=isolith::materials::Asset;
    using Assignment=isolith::materials::Assignment;
    struct Snapshot {
        Stack stack;
        Id asset=0, layer=0;
    };
    Snapshot draft;
    std::vector<Snapshot> past, future;
    uint64_t document=0, revision=0;
    bool live=true, reveal=false, focused=false, idle=true;
    unsigned expanded=5;
    int tab=0;
    std::string notice;
    unsigned replayStep=0;

    void sync();
    void select(Id,ViewportPanel&);
    void insert(Asset,ViewportPanel&);
    void assign(Id);
    void paint(const Assignment&,TerrainPanel*,ViewportPanel&);
    Asset& selected();
    Assignment* activeRow();
    void commit(EditorScene&);
    void replay(TerrainPanel*,ViewportPanel&);
    bool section(unsigned,const char*);
    void browser(ViewportPanel&);
    void assignments(TerrainPanel*,ViewportPanel&);
    void parameters();
    void colors();
    void details();
    bool chooseAsset(const char*,Id&);
public:
    bool open=false;
    void read(const char*);
    void write(ImGuiTextBuffer*) const;
    void menu();
    void draw(EditorScene&,TerrainPanel*,ViewportPanel&,bool editable);
    bool ownsHistory() const { return focused; }
    bool canHistory(bool redo) const;
    void history(bool redo,EditorScene&);
};
}
