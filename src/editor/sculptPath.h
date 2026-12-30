#pragma once
#include "compute/svo/brushInfluence.h"
#include "editor/inspectionPick.h"

namespace editor::sculpt {
    using namespace compute::svo;
    using Tool = TerrainTool;
    struct Ray {
        TerrainPoint origin, direction;
        float range;
        bool invert, smooth;
        int64_t inputUs=0;
        uint64_t frame=0;
        float seconds=0;
        TerrainRay availability=TerrainRay::Hit;
        float radius=0;
        InspectionPick inspection{};
    };
    inline float distance(TerrainPoint a,TerrainPoint b) {
        const float x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
        return std::sqrt(x*x+y*y+z*z);
    }
    inline TerrainPoint mid(TerrainPoint a,TerrainPoint b) {
        return {(a.x+b.x)*.5f,(a.y+b.y)*.5f,(a.z+b.z)*.5f};
    }

    // Subdivide actual viewport rays. A segment that crosses empty space or a
    // discontinuity must never stamp the straight chord between its endpoints.
    template<class Trace,class Visit>
    bool resample(const Ray& a,const TerrainHit& from,const Ray& b,const TerrainHit& to,
                  float step,const char*& gap,Trace& trace,Visit& visit,int depth=0) {
        if(b.inspection.crossesHole(from.point,to.point)) { gap="clipped"; return false; }
        if(distance(from.point,to.point)<=step) return visit(b,to);
        if(depth>=14) { gap="discontinuity"; return false; }
        Ray m=b;
        m.direction=mid(a.direction,b.direction);
        m.origin=mid(a.origin,b.origin);
        const auto norm=distance(m.direction,{});
        if(norm<=1.e-6f) { gap="direction"; return false; }
        m.direction={m.direction.x/norm,m.direction.y/norm,m.direction.z/norm};
        TerrainHit p;
        return trace(m,p) &&
            resample(a,from,m,p,step,gap,trace,visit,depth+1) &&
            resample(m,p,b,to,step,gap,trace,visit,depth+1);
    }

    struct Path {
        VoxelEditGrid grid;
        const TerrainSampler& sample;
        TerrainProgress& progress;
        TerrainStroke stroke;
        TerrainDab brush;
        float step;
        size_t totalDabs=0;
        Ray previous{};
        bool havePrevious=false;

        BrushFrame frame;
        bool projected=false;
        const char* gap=nullptr;
        bool computeNormal() const { return projected || brush.tool!=Tool::ClayBuild; }
        bool trace(const Ray& r,TerrainHit& h) {
            if (progress.cancel) return false;
            const auto result=r.inspection.cast(grid,sample,r.origin,r.direction,r.range,h,computeNormal());
            if (result==TerrainRay::Hit) return true;
            gap=result==TerrainRay::Pending ? "pending" : "miss";
            return false;
        }
        bool dab(const Ray& r,const TerrainHit& hit) {
            if (totalDabs>=65536) return false;
            ++totalDabs;
            auto next=brush;
            next.center=hit.point;
            if(projected && !frame.align(next.projection,hit,next.radius,grid,sample)) {
                gap="normal";
                return false;
            }
            next.invert^=r.invert;
            if (r.smooth) {
                next.tool=Tool::Smooth;
                next.invert=false;
            }
            stroke.dabs.push_back(next);
            return true;
        }
        bool segment(const Ray& a,const TerrainHit& from,const Ray& b,const TerrainHit& to) {
            auto sampleAt=[&](const Ray& r,TerrainHit& h){return trace(r,h);};
            auto emit=[&](const Ray& r,const TerrainHit& h){return dab(r,h);};
            return resample(a,from,b,to,step,gap,sampleAt,emit);
        }
        bool extend(const Ray& r,TerrainHit& tip,bool voxel) {
            stroke.dabs.clear();
            projected=voxel && brush.projection.oriented();
            const bool resuming=gap!=nullptr;
            gap=nullptr;
            const auto savedFrame=frame;
            const auto savedCount=totalDabs;
            auto suspend=[&] {
                // Pending probes and partial subdivision must never mutate
                // the gesture's locked frame, time budget or dab count.
                stroke.dabs.clear();
                frame=savedFrame;
                totalDabs=savedCount;
                havePrevious=false;
                return gap!=nullptr && !progress.cancel;
            };
            if(r.availability!=TerrainRay::Hit) {
                gap=r.availability==TerrainRay::Pending ? "pending" : "miss";
                return suspend();
            }
            if(!trace(r,tip)) return suspend();
            // Trace endpoints on the same revision. A displaced surface under
            // an unchanged cursor is not mouse travel. Every frame owns the
            // endpoint even if the spatial step never fires.
            TerrainHit a;
            const bool moving=havePrevious && (distance(previous.direction,r.direction)>0 ||
                                                distance(previous.origin,r.origin)>0);
            if(moving) {
                if(!trace(previous,a) || !segment(previous,a,r,tip)) return suspend();
            } else if(!dab(r,tip)) return suspend();
            previous=r;
            havePrevious=true;
            if(projected) tip.normal=stroke.dabs.back().projection.normal;
            // The interval before reacquisition belongs to a suspended
            // gesture. Use at most one nominal sample on the first new hit.
            const float seconds=resuming ? (std::min)(r.seconds,1.f/60) : r.seconds;
            const bool clay=voxel && stroke.dabs.front().tool==Tool::ClayBuild;
            // A stall must not discharge several seconds of clay in one hit.
            // Split the exposure, not the strength of the saved brush. At two
            // pitches per unit a step then moves at most half a sample, below
            // the 3-D upwind stability bound of 1/sqrt(3).
            const float dt=(clay ? std::clamp(seconds,0.f,.125f) : seconds)/float(stroke.dabs.size());
            const int steps=clay ? int(std::ceil(std::clamp(4.f*std::abs(brush.strength)*dt,1.f,5.f))) : 1;
            for(auto& d:stroke.dabs) {
                d.surfaceClay=clay;
                d.strength=frameStrength(d,voxel,dt/steps);
            }
            if(steps>1) {
                auto dabs=std::move(stroke.dabs);
                totalDabs+=(steps-1)*dabs.size();
                if(totalDabs>65536) return false;
                stroke.dabs.clear();
                for(const auto& d:dabs) stroke.dabs.insert(stroke.dabs.end(),steps,d);
            }
            return true;
        }
    };

} // namespace editor::sculpt
