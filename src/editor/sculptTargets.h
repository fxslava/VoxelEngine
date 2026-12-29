#pragma once
#include "compute/svo/terrainStore.h"

namespace editor {
// A pending target is an explicitly new layer. Once it owns pages, losing
// those pages (including undo) cannot turn it back into an implicit create.
struct SculptTarget {
    uint64_t id=0;
    int32_t order=0;
    bool pending=false;
    std::string label;
    const char* blocked=nullptr;
    bool ready() const { return id && !blocked; }
};

inline std::string layerLabel(const compute::svo::TerrainLayerInfo& layer) {
    if(!layer.settings.name.empty()) return layer.settings.name;
    return std::string(layer.kind==compute::svo::TerrainKind::Voxel ? "Sculpt " : "Heightfield ")+
        std::to_string(layer.order);
}

class SculptTargets {
    using Row=compute::svo::TerrainLayerInfo;
    using Kind=compute::svo::TerrainKind;
    SculptTarget choices[2];
    bool initialized=false;
public:
    const SculptTarget& get(bool volume) const { return choices[volume]; }
    void select(bool volume,uint64_t id,int32_t order,bool pending=false) {
        choices[volume]={id,order,pending,{},nullptr};
    }
    void resolve(const std::vector<Row>& rows) {
        for(int i=0;i<2;++i) {
            const auto kind=i ? Kind::Voxel : Kind::Height;
            auto& target=choices[i];
            if(!initialized && !target.id) {
                // Rows arrive in descending composition order. Choose only
                // once, before the document has an explicit selection.
                for(auto& row:rows) {
                    if(row.kind==kind && row.settings.visible && !row.settings.locked) {
                        select(i!=0,row.id,row.order);
                        break;
                    }
                }
                if(i && !target.id && std::none_of(rows.begin(),rows.end(),[](auto& row) {
                    return row.kind==Kind::Voxel || row.id==2;
                }) && (rows.empty() || rows.front().order<INT32_MAX)) {
                    select(true,2,rows.empty()?1:std::max(1,rows.front().order+1),true);
                }
            }
            auto row=std::find_if(rows.begin(),rows.end(),[&](const auto& r){ return r.id==target.id; });
            target.blocked=nullptr;
            if(row==rows.end()) {
                if(target.pending) target.label="New sculpt layer";
                else if(target.id) target.blocked="Layer removed. Undo or select a layer.";
                else target.blocked=i ? "Choose or create a sculpt layer." : "Import a heightfield or switch to Voxel.";
                continue;
            }
            target.pending=false;
            target.order=row->order;
            target.label=layerLabel(*row);
            if(row->kind!=kind) target.blocked="Incompatible layer. Choose another layer.";
            else if(row->settings.locked) target.blocked="Unlock in Sculpt Layers.";
            else if(!row->settings.visible) target.blocked="Show in Sculpt Layers.";
        }
        initialized=true;
    }
};
}
