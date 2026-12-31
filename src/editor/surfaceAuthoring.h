#pragma once
#include "material/surfaceBand.h"
#include "compute/svo/terrainNearest.h"
#include "editor/modelPicking.h"
#include "editor/editorScene.h"
#include "editor/sceneEdits.h"
#include "editor/terrainPanel.h"
#include <future>

namespace editor {
// A capture uses only the composed L0 sampler, including CSG. The bounded
// brush volume is centered at the viewport hit, never on a Y projection.
struct SurfaceAuthoring {
    using Band=isolith::materials::SurfaceBand;
    uint64_t requested=0,layer=0,document=0,serial=0,generation=0;
    float radius=5,depth=1;
    bool both=true;
    std::future<Band> job;
    void shutdown() {
        if(job.valid()) job.wait();
        job={};
    }

    static Band generate(modeling::Ray ray,const compute::svo::VoxelEditGrid& grid,
                         compute::svo::TerrainSampler source,float range,float thickness,bool twoSided) {
        using namespace compute::svo;
        ray.cast(grid,source);
        if(ray.result!=TerrainRay::Hit) throw std::runtime_error("Center the viewport on a visible voxel surface.");
        const float pitch=grid.pitch;
        if(range>16*pitch || thickness>6*pitch || thickness<.5f*pitch)
            throw std::runtime_error("Use radius up to 16 voxels and depth of 0.5 to 6 voxels.");
        Band band({ray.point.x-.5f*pitch,ray.point.y-.5f*pitch,ray.point.z-.5f*pitch},pitch,"Surface band");
        const int cells=int(std::ceil(range/pitch));
        for(int y=-cells;y<=cells;++y) for(int z=-cells;z<=cells;++z) for(int x=-cells;x<=cells;++x) {
            float r=pitch*std::sqrt(float(x*x+y*y+z*z));
            if(r>range) continue;
            TerrainPoint p{ray.point.x+x*pitch,ray.point.y+y*pitch,ray.point.z+z*pitch};
            TerrainHit hit{};
            const auto state=nearestTerrain(grid,source,p,thickness+.5f*pitch,hit);
            if(state==TerrainRay::Pending) throw std::runtime_error("Terrain changed or its samples are not ready.");
            if(state!=TerrainRay::Hit) continue;
            auto n=hit.normal;
            const float sign=(p.x-hit.point.x)*n.x+(p.y-hit.point.y)*n.y+(p.z-hit.point.z)*n.z;
            if(!twoSided && sign>1.e-5f*pitch) continue;
            float w=.5f+(thickness-hit.distance)/pitch;
            band.set(x,y,z,w,{n.x,n.y,n.z});
        }
        return band;
    }

    template<class Factory>
    void update(EditorScene& scene,const EditorCamera& camera,const Factory& capture,
                isolith::materials::Stack& draft,bool idle,std::string& notice) {
        namespace pm=isolith::materials;
        auto edits=editsOf(scene.registry());
        try {
            if(requested) {
                layer=requested;
                requested=0;
                modeling::Ray ray;
                if(!idle || !edits || !capture || !ray.aim(camera,0,0,radius))
                    throw std::runtime_error("Finish the current edit and activate the viewport.");
                auto source=TerrainPanel::cacheSurface(scene,capture());
                const auto grid=edits->terrain().grid();
                if(!source || !(grid.pitch>0)) throw std::runtime_error("Terrain sampler unavailable.");
                document=pm::document();
                serial=scene.editVersion();
                generation=edits->contentGeneration();
                job=std::async(std::launch::async,generate,ray,grid,std::move(source),radius,depth,both);
                notice="Sampling the composed surface...";
            }
            if(!job.valid() || job.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return;
            auto band=job.get();
            if(!idle || !edits || document!=pm::document() || serial!=scene.editVersion() ||
               generation!=edits->contentGeneration() || draft!=pm::current())
                throw std::runtime_error("Scene changed during sampling. The band was discarded.");
            for(auto& row:draft.surfaces) if(row.id==layer && !row.locked) {
                auto id=band.publish(core::fields::library());
                if(!id) throw std::runtime_error("Empty band or insufficient field storage.");
                row.field=id;
                row.channel=0;
                row.invert=false;
                row.surfaceNormals=true;
                notice="Created a separate world-space mask. Paint R to adjust coverage.";
                return;
            }
            throw std::runtime_error("Target layer was removed or locked.");
        } catch(const std::exception& e) { notice=e.what(); }
    }
};
}
