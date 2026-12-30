#pragma once

#include "compute/svo/terrainRepresentation.h"
#include "compute/svo/csgTree.h"
#ifdef VOXEL_DX12_ONLY
#include "dxcompute/density.h"
#endif
#include "editor/editorCamera.h"
#include "editor/editorScene.h"
#include "editor/sceneEdits.h"
#include "editor/panels/viewportPanel.h"
#include <imgui_internal.h>
#include <future>
#include <map>

namespace editor::chunks {
using namespace compute::svo;
using Kind=ChunkRepresentation;
using Columns=std::map<std::pair<int,int>,ChunkDiagnostic>;

// Copy only value data while on the scene thread. CSG and immutable sources
// continue composing over the editable layers, so never flatten them here.
inline HeightGuard guard(EditorScene& scene,const SceneEdits& current,
                         const std::vector<TerrainLayerInfo>& rows) {
    auto grid=current->terrain().grid();
    HeightGuard result;
    result.mixed=std::any_of(rows.begin(),rows.end(),[](const auto& r) {
        return r.kind==TerrainKind::Voxel && r.settings.visible;
    });
    scene.refreshCsgTree();
    const auto& tree=scene.csgTree();
    const bool global=tree.stackMaskSignature() || !scene.registry().view<core::VoxelLayerComponent>().empty();
    std::vector<WorldBounds> bounds;
    for(auto id:tree.layerStack()) {
        auto* n=tree.find(id);
        if(n && !n->isLayer && n->effectiveEnabled) bounds.push_back(tree.influenceBounds(id));
    }
    const bool legacy=current->stats().indexedChunks!=0;
    result.external=[grid,global,bounds=std::move(bounds),current,legacy](int x,int z) {
        if(global) return true;
        const float span=32*grid.pitch;
        const float loX=grid.originX+x*span, loZ=grid.originZ+z*span;
        for(const auto& b:bounds)
            if(!b.isEmpty() && b.max.x>=loX && b.min.x<=loX+span &&
               b.max.z>=loZ && b.min.z<=loZ+span) return true;
        if(legacy) {
            if(grid.y>512) return true;
            for(unsigned y=0;y<grid.y;++y) if(current->contains({0,x,int(y),z})) return true;
        }
        return false;
    };
    return result;
}

inline void overlay(const Columns& columns,const VoxelEditGrid& grid,
                    const ViewportPanel& viewport,const EditorCamera& camera) {
    using namespace DirectX;
    auto* window=ImGui::FindWindowByName("Viewport");
    if(!window || !viewport.state().isVisible()) return;
    auto* draw=window->DrawList;
    const auto o=viewport.imageOrigin(),s=viewport.imageExtent();
    const auto matrix=camera.getViewMatrix()*camera.getProjectionMatrix();
    draw->PushClipRect(o,{o.x+s.x,o.y+s.y},true);
    constexpr ImU32 colors[]={0,IM_COL32(92,230,149,255),IM_COL32(87,158,255,255),
        IM_COL32(255,201,65,255),IM_COL32(255,91,108,255),IM_COL32(105,243,250,255)};
    for(const auto& [key,chunk]:columns) {
        if(chunk.kind==Kind::Missing) continue;
        const float span=grid.pitch*32.f;
        const float x=grid.originX+chunk.x*span,z=grid.originZ+chunk.z*span;
        ImVec2 points[4];
        bool visible=true;
        for(int i=0;i<4;++i) {
            auto p=XMVectorSet(x+(i==1 || i==2 ? span : 0),chunk.heights[i],z+(i>=2 ? span : 0),1);
            auto v=XMVector3Transform(p,matrix);
            const float w=XMVectorGetW(v);
            if(w<camera.getNearPlane()) { visible=false; break; }
            points[i]={o.x+s.x*.5f*(1+XMVectorGetX(v)/w),o.y+s.y*.5f*(1-XMVectorGetY(v)/w)};
        }
        if(!visible) continue;
        auto color=colors[int(chunk.kind)];
        auto fill=(color&~IM_COL32_A_MASK)|IM_COL32(0,0,0,42);
        draw->AddTriangleFilled(points[0],points[1],points[2],fill);
        draw->AddTriangleFilled(points[0],points[2],points[3],fill);
        for(int i=0;i<4;++i) draw->AddLine(points[i],points[(i+1)%4],color,1.3f);
        if(chunk.kind==Kind::Protected || chunk.kind==Kind::Converted)
            draw->AddLine(points[0],points[2],color,2);
    }
    const char* labels[]={"Heightfield","Voxel only","Convertible","Protected","Converted"};
    const float h=ImGui::GetTextLineHeight()+4;
    const ImVec2 a{o.x+12,o.y+s.y-h*5-24};
    draw->AddRectFilled(a,{a.x+132,a.y+h*5+10},IM_COL32(15,21,28,232),5);
    for(int i=0;i<5;++i) {
        const float y=a.y+5+h*i;
        draw->AddRectFilled({a.x+8,y+3},{a.x+18,y+13},colors[i+1],2);
        draw->AddText({a.x+25,y},IM_COL32(241,246,249,255),labels[i]);
    }
    draw->PopClipRect();
}

// Bounded CPU diagnostics. Never launch GPU picking or read terrain files
// on the editor thread. Gesture classifications supersede cached columns.
struct Inspector {
    struct Result {
        std::weak_ptr<VoxelDataProvider> source;
        uint64_t revision=0,edit=0,height=0;
        int x=0,z=0;
        Columns columns;
    };
    std::future<Result> pending;
    Result last;
    void draw(EditorScene& scene,const SceneEdits& current,const std::vector<TerrainLayerInfo>& rows,
              uint64_t height,const ViewportPanel& viewport,const EditorCamera& camera,
              const TerrainHit* focus,const Columns& active) {
        if(pending.valid() && pending.wait_for(std::chrono::seconds(0))==std::future_status::ready) {
            try { last=pending.get(); }
            catch(const std::exception&) { last={}; }
        }
        if(!current || scene.fileBusy() || !viewport.state().isVisible()) return;
        auto grid=current->terrain().grid();
        if(!(grid.pitch>0)) return;
        auto point=camera.getPivot();
        if(focus) point={focus->point.x,focus->point.y,focus->point.z};
        auto cell=[&](float v,float o) {
            return int(std::clamp(std::floor((double(v)-o)/(32.*grid.pitch)),-1000000.,1000000.));
        };
        const int x=cell(point.x,grid.originX),z=cell(point.z,grid.originZ);
        auto revision=current->terrain().viewGeneration();
        const auto edit=scene.editVersion();
        const bool valid=last.source.lock()==current && last.edit==edit && last.height==height;
        if(!pending.valid() && (!valid || revision!=last.revision ||
           std::abs(last.x-x)>2 || std::abs(last.z-z)>2)) {
            auto rules=guard(scene,current,rows);
            std::function<bool(int,int,ChunkDiagnostic&)> frozen;
#ifdef VOXEL_DX12_ONLY
            // The immutable file index reports mixed occupancy including
            // halo owners without reading any payloads on the scene thread.
            auto sources=dxcompute::Density::sources(scene.registry(),true);
            if(!sources.empty()) frozen=[sources=std::move(sources),grid](int u,int v,ChunkDiagnostic& out) {
                if(u<0 || v<0 || unsigned(u)>=grid.x || unsigned(v)>=grid.z) return false;
                for(auto& asset:sources) {
                    auto& src=*asset->source;
                    auto& h=src.header();
                    if(h.minCy>h.maxCy || h.maxCy>=grid.y || h.maxCy-h.minCy>=1024) continue;
                    for(int y=int(h.maxCy);y>=int(h.minCy);--y) {
                        if(!src.occupied({u,y,v,0,0,0})) continue;
                        out={u,v,Kind::Voxel};
                        out.heights.fill(grid.originY+(32.f*y+16.f)*grid.pitch);
                        return true;
                    }
                }
                return false;
            };
#endif
            pending=std::async(std::launch::async,[rules,current,revision,edit,height,x,z,frozen] {
                Result next{current,revision,edit,height,x,z};
                auto& store=current->terrain();
                for(int dz=-5;dz<=5;++dz) for(int dx=-5;dx<=5;++dx) {
                    const int u=x+dx,v=z+dz;
                    representation::Column column;
                    auto kind=column.inspect(store,store,height,u,v,rules.external(u,v));
                    if(kind!=Kind::Missing || (frozen && frozen(u,v,column.diagnostic)))
                        next.columns[{u,v}]=column.diagnostic;
                }
                return next;
            });
        }
        Columns visible;
        if(valid && (last.revision==revision || !active.empty())) visible=last.columns;
        for(const auto& [key,value]:active) visible[key]=value;
        overlay(visible,grid,viewport,camera);
    }
};
} // namespace editor::chunks
