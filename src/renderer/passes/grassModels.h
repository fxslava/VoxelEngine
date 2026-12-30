#pragma once
#include "material/vegetation.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace renderer::grass {
// One 256-byte upload record per layer. Its last 64 bytes initialize four
// D3D12_DRAW_ARGUMENTS. MeshVisibility appends only the instance counts.
struct MeshParams {
    using U=uint32_t;
    U vertex[4]{},texture[4]{},width[4]{},height[4]{};
    U rule=0,seed=1,mode=0,views=1;
    float scaleLo=1,scaleHi=1,yawMin=0,yawMax=0;
    float align=1,tint=1,radius=1,cutoff=.45f;
    U normal=0,reserved[19]{};
    U draws[4][4]{};
};
static_assert(sizeof(MeshParams)==256 && offsetof(MeshParams,draws)==192);

// Only called when a model snapshot changes. All offsets are relative to one
// immutable upload resource. Missing LODs alias the preceding stream.
inline bool packModel(const isolith::vegetation::Asset& asset,uint32_t budget,
                      MeshParams& params,std::vector<uint8_t>& bytes) {
    using U=uint32_t;
    if(asset.lod[0].vertices.empty()) return false;
    auto append=[&](U& offset,const auto& values) {
        size_t count=values.size()*sizeof(values.front());
        if(count>budget-bytes.size()) return false;
        offset=U(bytes.size());
        bytes.resize(offset+count);
        std::memcpy(bytes.data()+offset,values.data(),count);
        return true;
    };
    bytes.clear();
    params={};
    params.seed=asset.seed;
    params.scaleLo=asset.scaleMin;
    params.scaleHi=asset.scaleMax;
    params.align=asset.align;
    params.tint=asset.inheritance;
    params.radius=asset.radius;
    params.cutoff=asset.cutoff;
    constexpr float radians=.01745329252f;
    params.yawMin=asset.yawMin*radians;
    params.yawMax=asset.yawMax*radians;
    for(U i=0;i<4;i++) {
        const auto& model=i==3 ? asset.billboard : asset.lod[i];
        if(i==3) {
            if(!asset.mode || model.vertices.empty()) break;
            params.mode=asset.mode;
            params.views=asset.mode==3 ? asset.views : 1;
            if(!params.views || model.width%params.views) return false;
        }
        if(model.vertices.empty()) {
            params.vertex[i]=params.vertex[i-1];
            params.texture[i]=params.texture[i-1];
            params.width[i]=params.width[i-1];
            params.height[i]=params.height[i-1];
            params.draws[i][0]=params.draws[i-1][0];
            continue;
        }
        if(!model.width || !model.height || uint64_t(model.width)*model.height!=model.albedo.size() ||
           model.vertices.size()%3 || !append(params.vertex[i],model.vertices) ||
           !append(params.texture[i],model.albedo)) return false;
        if(i==3 && !model.normalTint.empty() &&
            (model.normalTint.size()!=model.albedo.size() || !append(params.normal,model.normalTint))) return false;
        params.width[i]=model.width;
        params.height[i]=model.height;
        params.draws[i][0]=U(model.vertices.size());
    }
    return true;
}
}
