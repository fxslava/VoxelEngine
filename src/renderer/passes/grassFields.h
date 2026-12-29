#pragma once
#include "core/fields.h"
#include "renderer/passes/grassZones.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace renderer::grass {
// Independent of the selected diagnostic field. One optional sparse correction
// per consumer, using the first visible matching field in stable ID order.
struct Correction {
    float origin[3]{}, pitch=1;
    uint32_t offset=0, buckets=0, linear=0, pad=0;
};
static_assert(sizeof(Correction)==32);
class GrassFields {
    using U=uint32_t;
    using Key=core::fields::Key;
    struct Bucket { Key key; U offset; };
    static_assert(sizeof(Bucket)==16);
    uint64_t cursor=0;
    float eyeX=0,eyeZ=0;
    bool limited=false,limitedMask=false;
    std::vector<U> tintRevisions;
    std::vector<core::fields::Change> tintChanges;
    U serial=0;
    void append(Correction& out,const core::fields::Desc& d) {
        auto& db=core::fields::library();
        auto pages=db.directory(d.id);
        if(pages.empty()) return;
        const auto limit=std::min(d.gpuPages,16384u);
        if(pages.size()>limit) {
            limited=true;
            if(d.role==core::fields::Role::Vegetation) limitedMask=true;
            auto distance=[&](Key k) {
                const float x=d.origin[0]+(4*k.x+2.f)*d.pitch()-eyeX;
                const float z=d.origin[2]+(4*k.z+2.f)*d.pitch()-eyeZ;
                return x*x+z*z;
            };
            std::partial_sort(pages.begin(),pages.begin()+limit,pages.end(),
                [&](const auto& a,const auto& b){return distance(a.key)<distance(b.key);});
            pages.resize(limit);
        }
        std::copy_n(d.origin.data(),3,out.origin);
        out.pitch=d.pitch();
        out.linear=d.filter==core::fields::Filter::Linear;
        out.offset=U(bytes.size());
        out.buckets=2;
        while(out.buckets<2*pages.size()) out.buckets*=2;
        bytes.resize(bytes.size()+sizeof(Bucket)*out.buckets);
        for(auto& page:pages) {
            Key k=page.key;
            U slot=(U(k.x)*73856093u ^ U(k.y)*19349663u ^ U(k.z)*83492791u)&(out.buckets-1);
            while(bytes[out.offset+slot*16+12]) slot=(slot+1)&(out.buckets-1);
            core::fields::Page payload;
            if(!db.read(d.id,k,payload)) continue;
            const Bucket entry{k,U(bytes.size())};
            std::memcpy(bytes.data()+out.offset+slot*16,&entry,sizeof(entry));
            // Four UNORM8 channels. Encode signed density relative to neutral
            // using a symmetric scale so the midpoint stays exact.
            for(auto& value:payload) {
                if(d.role==core::fields::Role::Vegetation) value[0]*=254.f/255.f;
                for(float v:value) bytes.push_back(uint8_t(v*255+.5f));
            }
        }
    }
public:
    Correction vegetation,color;
    std::vector<uint8_t> bytes;
    bool update(GrassZones& zones,float x,float z) {
        using namespace core::fields;
        auto& db=library();
        bool rebuild=limited && (std::abs(eyeX-x)>2 || std::abs(eyeZ-z)>2);
        if(rebuild) {
            if(limitedMask) zones.reset();
            tintChanges.push_back({0,Role::Colormap,0,{-1.e30f,0,-1.e30f},{1.e30f,0,1.e30f}});
        }
        for(const auto& edit:db.changes(cursor)) {
            if(edit.role==Role::Vegetation)
                zones.invalidate(edit.lo[0],edit.lo[2],edit.hi[0],edit.hi[2]);
            else if(edit.role==Role::Colormap) tintChanges.push_back(edit);
            else continue;
            rebuild=true;
        }
        if(!rebuild) return false;
        limited=limitedMask=false;
        eyeX=x; eyeZ=z;
        bytes.clear();
        vegetation={}; color={};
        for(auto& d:db.list()) if(d.visible) {
            if(d.role==Role::Vegetation && !vegetation.buckets) append(vegetation,d);
            if(d.role==Role::Colormap && !color.buckets) append(color,d);
        }
        return true;
    }
    void tag(std::vector<Chunk>& chunks,float edge) {
        if(tintRevisions.empty() && tintChanges.empty()) return;
        tintRevisions.resize(chunks.size());
        if(!tintChanges.empty()) ++serial;
        for(size_t i=0;i<chunks.size();++i) {
            auto& c=chunks[i];
            for(auto& edit:tintChanges) {
                if(c.x*edge<=edit.hi[0]+.25f && (c.x+1)*edge>=edit.lo[0]-.25f &&
                   c.z*edge<=edit.hi[2]+.25f && (c.z+1)*edge>=edit.lo[2]-.25f) {
                    tintRevisions[i]=serial;
                    break;
                }
            }
            c.reserved=tintRevisions[i];
        }
        tintChanges.clear();
    }
};
}
