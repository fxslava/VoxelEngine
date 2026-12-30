#pragma once
#include "compute/svo/terrainStore.h"
#include "compute/svo/meshEdit.h"
#include "renderer/passes/grassZones.h"
#include "renderer/passes/renderContext.h"
#include <algorithm>
#include <cmath>
#include <memory>

namespace renderer::grass {
// Called before GrassZones::plan. TerrainStore keeps a sparse stamp per XZ
// column and Y interval, including removals and preview withdrawals. Every
// changed stamp uses the publishing view generation, so a single watermark
// suffices even when camera motion changes the queried set of columns.
class GrassEdits {
    using Provider=compute::svo::VoxelDataProvider;
    std::weak_ptr<Provider> source_;
    uint64_t generation_=0, meshSerial_=0;
    bool bound_=false;
public:
    void update(const RenderContext& ctx, GrassZones& zones,float x,float z,float spacing=.24f) {
        const auto* mesh=ctx.registry ? ctx.registry->ctx().find<compute::svo::MeshEdit>() : nullptr;
        const auto serial=mesh ? mesh->serial : 0;
        if (serial!=meshSerial_) {
            // If grass was hidden for several edits only the most recent
            // batch survives. Withdraw all retained candidates then.
            if (!mesh || serial!=meshSerial_+1) zones.reset();
            else for (const auto& box : mesh->regions)
                zones.invalidate(box.min.x,box.min.y,box.min.z,box.max.x,box.max.y,box.max.z);
            meshSerial_=serial;
        }
        const auto* handle=ctx.registry ? ctx.registry->ctx().find<std::shared_ptr<Provider>>() : nullptr;
        if(!handle || !*handle) {
            if(bound_) {
                zones.reset();
                source_.reset();
                bound_=false;
            }
            return;
        }
        const auto& terrain=(*handle)->terrain();
        const uint64_t view=terrain.viewGeneration();
        if(source_.lock()!=*handle || view<generation_) {
            // Different scenes may publish the same revision and lattice IDs.
            zones.reset();
            source_=*handle;
            generation_=view;
            bound_=true;
            return;
        }
        if(view==generation_ || !std::isfinite(x) || !std::isfinite(z)) return;

        // SurfaceDensity withdraws changed L0 pages, including withdrawals
        // of previews and the seven positive halo owners. Their revision is
        // the cube cache dependency. The XZ scan below is only for height seeds.
        if(zones.isVolume()) {
            generation_=view;
            return;
        }
        const auto grid=terrain.grid();
        const float edge=32.f*grid.pitch; // Mountain L0 is 15.625 m, with 20 pages along Y.
        if(!(edge>0.f)) return;
        // Match the upcoming torus, including partial rows and snapped edges.
        // Changing spacing or capacity also forces every candidate to refresh.
        const float halo=2.f*grid.pitch;
        const float reach=zones.scanRadius(spacing)+halo;
        if(!std::isfinite(reach) || !(spacing>0.f)) return;
        const auto page=[edge](float pos,float origin,uint32_t count) {
            return int(std::clamp(std::floor((pos-origin)/edge),-1.f,float(count)));
        };
        const int x0=std::max(0,page(x-reach,grid.originX,grid.x));
        const int z0=std::max(0,page(z-reach,grid.originZ,grid.z));
        const int x1=std::min(int(grid.x)-1,page(x+reach,grid.originX,grid.x));
        const int z1=std::min(int(grid.z)-1,page(z+reach,grid.originZ,grid.z));
        const auto preview=terrain.capturePreview();
        for(int pz=z0;pz<=z1;++pz) for(int px=x0;px<=x1;++px) {
            for(int py=0;py<int(grid.y);++py) {
                if(terrain.revision({0,px,py,pz},preview.get())<=generation_) continue;
                const float left=grid.originX+float(px)*edge;
                const float top=grid.originZ+float(pz)*edge;
                zones.invalidate(left-halo,top-halo,left+edge+halo,top+edge+halo);
                break; // One invalidation covers all Y intervals of this column.
            }
        }
        // A concurrent publication must trigger another scan next frame.
        generation_=view;
    }
};
}
