#pragma once
#include "material/vegetation.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cstddef>

namespace renderer::grass {
// One 256-byte upload record per layer. Its last 64 bytes initialize four
// D3D12_DRAW_ARGUMENTS. MeshVisibility appends only the instance counts.
struct MeshParams {
    using U=uint32_t;
    U vertex[4]{},texture[4]{},width[4]{},height[4]{};
    U rule=0,seed=1,mode=0,views=1;
    float scaleLo=1,scaleHi=1,yawMin=0,yawMax=0;
    float align=1,tint=1,radius=1,cutoff=.45f;
    U normal=0,pad[3]{};
    U mipTable[4]{},mipCount[4]{},reserved[8]{};
    U draws[4][4]{};
};
static_assert(sizeof(MeshParams)==256 && offsetof(MeshParams,draws)==192);
static_assert(offsetof(MeshParams,mipTable)==128 && offsetof(MeshParams,mipCount)==144);

// This pyramid is for cutout rasterization, separate from the reusable
// top-down material channel. Filter the area that passes the source cutoff.
// RGB and normal/tint channels are averaged only over covered samples.
struct CutoutLevel {
    uint32_t color,normal,tile,height;
};
inline void appendCutouts(const isolith::vegetation::Asset& asset,uint32_t budget,
                          MeshParams& params,std::vector<uint8_t>& bytes) {
    using U=uint32_t;
    const size_t limit=bytes.size()+budget;
    const auto append=[&](const auto& values) {
        U start=U(bytes.size());
        bytes.resize(bytes.size()+sizeof(values.front())*values.size());
        std::memcpy(bytes.data()+start,values.data(),bytes.size()-start);
        return start;
    };
    for(U i=0;i<4;++i) {
        if(!params.draws[i][0]) continue;
        const auto& model=i==3 ? asset.billboard : asset.lod[i];
        if(model.vertices.empty() && i>0) {
            params.mipTable[i]=params.mipTable[i-1];
            params.mipCount[i]=params.mipCount[i-1];
            continue;
        }
        const U columns=i==3 ? params.views : 1;
        U width=model.width/columns,height=model.height;
        const bool normal=i==3 && params.normal;
        std::vector<U> colors,normals;
        std::vector<CutoutLevel> levels;
        while(width>1 || height>1) {
            const U w=(std::max)(width/2,1u),h=(std::max)(height/2,1u);
            size_t pixels=size_t(w)*h*columns;
            if(bytes.size()+pixels*(normal?8:4)+(levels.size()+1)*sizeof(CutoutLevel)>limit) break;
            const auto& src=colors.empty() ? model.albedo : colors;
            const auto& nt=normals.empty() ? model.normalTint : normals;
            std::vector<U> next(pixels),nextNormals(normal ? pixels : 0);
            // Integral overlap lengths in units of 1/w and 1/h handle
            // non-power-of-two meshes without dropping a row or mixing views.
            for(U view=0;view<columns;++view) for(U y=0;y<h;++y) for(U x=0;x<w;++x) {
                const U left=x*width,right=left+width,top=y*height,bottom=top+height;
                float total=0,rgb[3]{},baked[4]{};
                for(U sy=top/h;sy*h<bottom;++sy) for(U sx=left/w;sx*w<right;++sx) {
                    U k=(sy*columns+view)*width+sx;
                    U texel=src[k];
                    float a=float(texel>>24)/255.f;
                    if(levels.empty()) a=a>=asset.cutoff ? 1.f : 0.f;
                    if(!a) continue;
                    U dx=(std::min)(right,(sx+1)*w)-(std::max)(left,sx*w);
                    U dy=(std::min)(bottom,(sy+1)*h)-(std::max)(top,sy*h);
                    float weight=a*float(dx*dy);
                    total+=weight;
                    for(U c=0;c<3;++c) rgb[c]+=weight*((texel>>(8*c))&255u);
                    if(normal) for(U c=0;c<4;++c) baked[c]+=weight*((nt[k]>>(8*c))&255u);
                }
                if(!total) continue;
                const U k=(y*columns+view)*w+x;
                next[k]=(std::min)(255u,U(total*255.f/(width*height)+.5f))<<24;
                for(U c=0;c<3;++c) next[k]|=U(rgb[c]/total+.5f)<<(8*c);
                if(normal) for(U c=0;c<4;++c) nextNormals[k]|=U(baked[c]/total+.5f)<<(8*c);
            }
            levels.push_back({append(next),normal ? append(nextNormals) : 0u,w,h});
            colors.swap(next);
            normals.swap(nextNormals);
            width=w; height=h;
        }
        if(!levels.empty()) {
            params.mipTable[i]=append(levels);
            params.mipCount[i]=U(levels.size());
        }
    }
}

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
