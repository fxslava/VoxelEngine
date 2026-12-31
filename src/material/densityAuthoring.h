#pragma once
#include "core/fields.h"
#include "material/proceduralAssets.h"
#include <set>

namespace isolith::materials {
inline bool canAuthorDensity(const Assignment& row,const core::fields::Library& db) {
    using namespace core::fields;
    if(!row.enabled || row.locked || row.asset || row.weight<=0 || row.uri.empty()) return false;
    if(!row.field) return true;
    const auto d=db.get(row.field);
    return d.id && d.visible && !d.locked && d.role!=Role::Color && d.role!=Role::Colormap &&
        row.channel<unsigned(channels(d.role)) &&
        (!row.densityOverride || (row.channel==0 && !row.invert && d.role==Role::Pair));
}
inline core::fields::DensityMask densityMode(const Assignment& row) {
    using M=core::fields::DensityMask;
    return row.densityOverride ? M::Override : row.invert ? M::Inverted : M::Direct;
}
// Editing a distribution never grants permission to edit a geological
// consumer, a color gate or an unselected or locked plant. Compatible shared
// erase targets remain shared. The painter groups them by grid and lane.
inline bool needsPrivateMask(const Stack& s,const Assignment& row,bool all,const core::fields::Library& db) {
    if(!row.field) return true;
    for(auto& r:s.surfaces) if(r.field==row.field) return true;
    for(auto& r:s.layers) if(r.field==row.field) return true;
    for(auto& r:s.colors) if(r.mask==row.field || r.field==row.field) return true;
    for(auto& r:s.distributions) {
        if(r.vegetationColor==row.field) return true;
        if(r.id==row.id || r.field!=row.field) continue;
        if(!all || !canAuthorDensity(r,db) || r.densityOverride!=row.densityOverride ||
           (r.channel==row.channel && r.invert!=row.invert)) return true;
    }
    return false;
}
inline bool prepareDensity(Stack& s,Id selected,bool all,core::fields::Library& db) {
    using namespace core::fields;
    bool needed=false;
    for(auto& row:s.distributions) {
        if((all || row.id==selected) && canAuthorDensity(row,db) && needsPrivateMask(s,row,all,db)) {
            needed=true;
            break;
        }
    }
    if(!needed) return true;
    auto draft=s.distributions;
    std::vector<Id> created;
    std::set<std::string> names;
    for(auto& d:db.list()) names.insert(d.name);
    std::map<std::pair<Id,DensityMask>,Id> copies;
    for(auto& r:draft) {
        if((r.id!=selected && !all) || !canAuthorDensity(r,db) ||
            !needsPrivateMask(s,r,all,db)) continue;
        const auto stem=(r.name.size()>200 ? std::string("Vegetation") : r.name)+" density";
        auto name=stem;
        for(int n=2;!names.insert(name).second;++n) name=stem+" "+std::to_string(n);
        if(r.field) {
            auto& copy=copies[{r.field,densityMode(r)}];
            if(copy) { r.field=copy; continue; }
            copy=db.duplicate(r.field,name);
            r.field=copy;
        } else {
            Desc d;
            d.name=name;
            d.description="R = painted density times coverage, G = coverage. Unpainted voxels retain procedural density.";
            d.role=Role::Pair;
            d.format=Format::RGBA8;
            r.field=db.create(d);
            r.channel=0;
            r.invert=false;
            r.densityOverride=true;
        }
        if(!r.field) {
            for(auto id:created) db.remove(id);
            return false;
        }
        created.push_back(r.field);
    }
    if(!created.empty()) s.distributions=std::move(draft);
    return true;
}
}
