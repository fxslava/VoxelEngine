#pragma once
#include "core/geologyFields.h"
#include "material/contract.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace wave6 {
// One synchronous packed snapshot of the four editable fields. The render
// thread cannot publish a job until all authored dependencies have been read.
// A hash miss therefore means absent support, never a pending field upload.
class GeologySource {
    using Id=core::fields::Id;
    using PageKey=core::fields::Key;
    std::array<Id,4> bound{};
    std::map<PageKey,U> pages;
    uint64_t cursor=0;
    U scene=0,source=0,capacity=0;
    static constexpr U header=20;
    static U hash(PageKey k) {
        return U(k.x)*73856093u ^ U(k.y)*19349663u ^ U(k.z)*83492791u;
    }
    void directory(U size) {
        capacity=size;
        std::fill_n(words.begin()+header,size*4,0u);
        for(auto [key,address]:pages) {
            U i=hash(key)&(size-1);
            while(words[header+i*4+3]) i=(i+1)&(size-1);
            U* entry=words.data()+header+i*4;
            entry[0]=key.x; entry[1]=key.y; entry[2]=key.z; entry[3]=address;
        }
    }
    void write(Id id,int lane,PageKey key) {
        core::fields::Page page;
        if(!core::fields::library().read(id,key,page))
            throw std::runtime_error("Unable to read bound geological field");
        if(!pages.count(key) && std::none_of(page.begin(),page.end(),
            [](const auto& value){return value[0]>0.f;})) return;
        auto [it,inserted]=pages.try_emplace(key,U(words.size()));
        if(inserted) words.resize(words.size()+64);
        U* dst=words.data()+it->second;
        const U shift=8*lane;
        for(int i=0;i<64;i++)
            dst[i]=(dst[i]&~(255u<<shift))|(U(std::clamp(page[i][0],0.f,1.f)*255.f+.5f)<<shift);
    }
    void rebuild() {
        auto& db=core::fields::library();
        size_t count=0;
        for(Id id:bound) if(id) count+=db.stats(id).pages;
        U size=16;
        while(size<2*count) size*=2;
        pages.clear();
        words.assign(header+size*4,0);
        for(int i=0;i<4;i++) if(bound[i])
            for(auto& e:db.directory(bound[i])) write(bound[i],i,e.key);
        directory(size);
    }
public:
    std::vector<U> words;
    uint64_t generation=0;
    void sync(Settings& s) {
        using namespace core::fields;
        auto& db=library();
        const auto ids=geology::bindings(db);
        auto changes=db.changes(cursor);
        bool full=words.empty() || scene!=s.scene || ids!=bound;
        bool upload=source!=s.source;
        bool added=false;
        for(auto& event:changes) {
            if(full) break;
            auto it=std::find(ids.begin(),ids.end(),event.id);
            if(event.id && it==ids.end()) continue;
            if(!event.id || event.hi[0]-event.lo[0]>512) { full=true; break; }
            std::array<float,6> region;
            int lo[3],hi[3];
            for(int j=0;j<3;j++) {
                // Change already contains one linear-filter radius. Add
                // the maximum stable anchor reach and coarsest AO footprint.
                const float halo=48.f+std::ldexp(32.f*s.step,s.refinement);
                region[j]=event.lo[j]-halo;
                region[j+3]=event.hi[j]+halo;
                lo[j]=int(std::floor((event.lo[j]-geology::origin[j])/(4*geology::pitch)));
                hi[j]=int(std::floor((event.hi[j]-geology::origin[j])/(4*geology::pitch)));
            }
            if(double(hi[0]-lo[0]+1)*(hi[1]-lo[1]+1)*(hi[2]-lo[2]+1)>4096) {full=true;break;}
            s.dirty.push_back(region);
            auto count=pages.size();
            for(int z=lo[2];z<=hi[2];z++)
            for(int y=lo[1];y<=hi[1];y++)
            for(int x=lo[0];x<=hi[0];x++) write(*it,int(it-ids.begin()),{x,y,z});
            added|=count!=pages.size();
            upload=true;
        }
        if(full || pages.size()*2>=capacity) {
            if(full && scene==s.scene) ++s.source;
            scene=s.scene;
            bound=ids;
            rebuild();
            upload=true;
        } else if(added) directory(capacity);
        if(!upload) return;
        source=s.source;
        words[0]=pages.empty()?0:capacity-1;
        words[1]=s.granite;
        words[2]=s.octaves;
        words[3]=s.preset;
        memcpy(words.data()+4,s.params.data(),16);
        memcpy(words.data()+8,s.support.data(),16);
        memcpy(words.data()+12,geology::origin.data(),12);
        memcpy(words.data()+15,&geology::pitch,4);
        ++generation;
    }
};
}
