#pragma once
#include "compute/svo/terrainAuthoring.h"
#include "core/fields.h"
#include <algorithm>
#include <cmath>

namespace editor {
// Snapshot on the UI thread. A queued ray must never consult mutable overlay
// state while reading terrain on an asynchronous brush or selection worker.
struct InspectionPick {
    core::fields::IsolationBox box;
    int axis=-1;
    float plane=0;
    bool positive=true;

    static InspectionPick capture() {
#ifdef VOXEL_DX12_ONLY
        const auto& view=core::fields::overlay();
        return {view.box,view.clips() ? view.axis : -1,view.plane,view.keepPositive};
#else
        return {};
#endif
    }

    bool operator!=(const InspectionPick& b) const {
        return axis!=b.axis || (axis>=0 && (plane!=b.plane || positive!=b.positive)) ||
               box.enabled!=b.box.enabled || (box.enabled && (box.inverted!=b.box.inverted ||
               box.bounds.lo!=b.box.bounds.lo || box.bounds.hi!=b.box.bounds.hi));
    }

    bool retains(core::fields::Point p) const {
        return box.retains(p) && (axis<0 || (positive ? p[axis]>=plane : p[axis]<=plane));
    }

    // No interpolation through a clipped-away interval, even if a long
    // pointer move reaches another visible face without an intervening miss.
    bool crossesHole(compute::svo::TerrainPoint a,compute::svo::TerrainPoint b) const {
        if(!box.enabled || !box.inverted) return false;
        const double start[]={a.x,a.y,a.z},end[]={b.x,b.y,b.z};
        double first=0,last=1;
        for(int i=0;i<3;++i) {
            const double d=end[i]-start[i];
            const auto lo=box.bounds.lo[i],hi=box.bounds.hi[i];
            if(!d) {
                if(start[i]<=lo || start[i]>=hi) return false;
                continue;
            }
            double nearT=(lo-start[i])/d,farT=(hi-start[i])/d;
            if(nearT>farT) std::swap(nearT,farT);
            first=std::max(first,nearT);
            last=std::min(last,farT);
        }
        return last>first;
    }

    compute::svo::TerrainRay cast(const compute::svo::VoxelEditGrid& grid,
                                  const compute::svo::TerrainSampler& sampler,
                                  compute::svo::TerrainPoint origin,compute::svo::TerrainPoint direction,
                                  float range,compute::svo::TerrainHit& hit,bool normal=true) const {
        using namespace compute::svo;
        if(!box.enabled && axis<0)
            return raycastTerrain(grid,sampler,origin,direction,range,hit,normal);
        const double o[]={origin.x,origin.y,origin.z},v[]={direction.x,direction.y,direction.z};
        const double length=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
        if(!(length>0) || !std::isfinite(length)) return TerrainRay::Miss;
        TerrainSegment visible{0,range};
        auto halfSpace=[&](TerrainSegment& s,int k,float limit,bool keepGreater) {
            if(!v[k]) return keepGreater ? o[k]>=limit : o[k]<=limit;
            const double t=(limit-o[k])*length/v[k];
            const float sign=keepGreater ? -1.f : 1.f;
            const TerrainPoint face{k==0 ? sign : 0,k==1 ? sign : 0,k==2 ? sign : 0};
            if((v[k]>0)==keepGreater) {
                if(t>s.first) { s.first=t; s.entry=face; }
            } else if(t<s.last) { s.last=t; s.exit=face; }
            return s.first<s.last;
        };
        if(axis>=0 && (axis>=3 || !halfSpace(visible,axis,plane,positive))) return TerrainRay::Miss;
        auto trace=[&](TerrainSegment s) {
            return raycastTerrainSegment(grid,sampler,origin,direction,s,hit,normal);
        };
        if(!box.enabled) return trace(visible);
        TerrainSegment inside=visible;
        for(int k=0;k<3;++k)
            if(!halfSpace(inside,k,box.bounds.lo[k],true) || !halfSpace(inside,k,box.bounds.hi[k],false))
                return box.inverted ? trace(visible) : TerrainRay::Miss;
        if(!box.inverted) return trace(inside);

        // A hole in the middle splits visibility in two. A missing page in
        // the nearer interval must block the farther hit until it is known.
        auto flip=[](TerrainPoint n){return TerrainPoint{-n.x,-n.y,-n.z};};
        if(inside.first>visible.first) {
            const auto result=trace({visible.first,inside.first,visible.entry,flip(inside.entry)});
            if(result!=TerrainRay::Miss) return result;
        }
        if(visible.last>inside.last)
            return trace({inside.last,visible.last,flip(inside.exit),visible.exit});
        return TerrainRay::Miss;
    }
};
}
