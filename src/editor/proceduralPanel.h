#pragma once
#include "material/proceduralAssets.h"
#include "editor/surfaceAuthoring.h"
#include "core/grassSettings.h"
#include "core/fields.h"
#include <imgui.h>
#include <map>

namespace editor {
class AssetBrowser;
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
        // These describe the transition to the adjacent stack snapshot.
        Id paintLayer=0, createdField=0;
        core::fields::Library::EmptyField detachedField;
    };
    Snapshot draft;
    bool restorePaintSelection=false;
    Id restoredLayer=0;
    std::vector<Snapshot> past, future;
    uint64_t document=0, revision=0;
    // Published assets and terrain edits share transaction history. Working
    // asset copies stay separate, even when a layer is edited mid-draft.
    std::map<Id,Asset> edits;
    AssetBrowser* catalogue=nullptr;
    bool detached=false;
    bool reveal=false, revealLayers=false, focused=false, idle=true;
    uint64_t stressStart=0,stressRevision=0;
    bool stressOk=true;
    unsigned expanded=5;
    int tab=0;
    std::string notice;
    unsigned replayStep=0;
    uint64_t frameCount=0;
    Id replayGranite=0;

    void sync();
    void select(Id,ViewportPanel&);
    void insert(Asset,ViewportPanel&);
    void create(ViewportPanel&);
    void duplicate(Asset,ViewportPanel&);
    void assign(Id,bool distribution=false);
    void openRequest(const std::string&,ViewportPanel&);
    Id resolve(const std::string&);
    bool dropMaterial(Id&);
    bool dropDistribution(std::string&);
    void apply(EditorScene&);
    bool distributionHit=false;
    void createPaintLayer(EditorScene&,ViewportPanel&);
    void stress(EditorScene&,ViewportPanel&);
    void removeRow(size_t);
    void paint(const Assignment&,TerrainPanel*,ViewportPanel&);
    Asset& selected();
    Assignment* activeRow();
    void commit(EditorScene&);
    void replay(EditorScene&,TerrainPanel*,ViewportPanel&);
    bool section(unsigned,const char*);
    void browser(ViewportPanel&);
    void assignments(ViewportPanel&);
    void layerDetails(TerrainPanel*,ViewportPanel&,renderer::GrassSettings&);
    void parameters();
    void colors();
    void details();
    bool chooseAsset(const char*,Id&);
public:
    SurfaceAuthoring band;
    template<class Factory>
    void updateBand(EditorScene& scene,const EditorCamera& camera,const Factory& capture) {
        if(!band.requested && !band.job.valid()) return;
        band.update(scene,camera,capture,draft.stack,idle,notice);
        if(idle && !band.job.valid() && draft.stack!=isolith::materials::current() &&
           !ImGui::IsAnyItemActive()) commit(scene);
    }
    bool open=false,showLayers=true;
    void read(const char*);
    void write(ImGuiTextBuffer*) const;
    void menu();
    void draw(EditorScene&,TerrainPanel*,ViewportPanel&,AssetBrowser&,renderer::GrassSettings&,bool editable);
    // Do not publish over an unfinished property edit or an asset draft.
    bool applyStack(EditorScene& scene,Stack stack) {
        sync();
        if(!idle || draft.stack!=isolith::materials::current() ||
           !isolith::materials::valid(stack)) return false;
        for(auto& [id,asset]:edits) {
            auto* before=isolith::materials::find(draft.stack,id);
            auto* after=isolith::materials::find(stack,id);
            if(!before || !after || (*before!=*after && *before!=asset)) return false;
        }
        for(auto& [id,asset]:edits)
            if(asset==*isolith::materials::find(draft.stack,id))
                asset=*isolith::materials::find(stack,id);
        draft.stack=std::move(stack);
        commit(scene);
        return true;
    }
    bool ownsHistory() const { return focused; }
    bool canHistory(bool redo) const;
    void history(bool redo,EditorScene&);
};
}
