#pragma once
#include "core/geologyFields.h"
#include "material/contract.h"
#include "material/geologySupport.h"
#include "material/stackUpload.h"
#include "material/surfaceUpload.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <limits>
#include <set>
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
    uint64_t cursor=0,supportVersion=0;
    GeologySupport activeSupport;
    float anchorReach=0,aoReach=0;
    void updateSupport(const Settings& s) {
        namespace pm=isolith::materials;
        const auto previous=activeSupport;
        if(supportVersion!=pm::revision()) {
            activeSupport=GeologySupport::measure(pm::current());
            supportVersion=pm::revision();
        }
        // A shrinking or removed layer must also retire its old support.
        anchorReach=std::max(previous.anchorReach(s),activeSupport.anchorReach(s));
        aoReach=s.aoQuality ? s.aoRadius*std::max(previous.ao,activeSupport.ao) : 0.f;
        // Allow for fp32 normalization of weights at an exact AO threshold.
        aoReach*=1.00001f;
    }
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
    struct Bounds {
        core::fields::Point lo,hi;
    };
    void write(Id id,int lane,PageKey key,Bounds* changed=nullptr) {
        core::fields::Page page;
        if(!core::fields::library().read(id,key,page))
            throw std::runtime_error("Unable to read bound geological field");
        if(!pages.count(key) && std::none_of(page.begin(),page.end(),
            [](const auto& value){return value[0]>0.f;})) return;
        auto [it,inserted]=pages.try_emplace(key,U(words.size()));
        if(inserted) words.resize(words.size()+64);
        U* dst=words.data()+it->second;
        const U shift=8*lane;
        for(int i=0;i<64;i++) {
            const U packed=(dst[i]&~(255u<<shift))|(U(std::clamp(page[i][0],0.f,1.f)*255.f+.5f)<<shift);
            if(changed && packed!=dst[i]) {
                // Capture actual UNORM changes, including erasure. A trilinear
                // sample can depend on this cell one pitch either side of center.
                const int cell[]={4*key.x+(i&3),4*key.y+(i>>4),4*key.z+((i>>2)&3)};
                for(int axis=0;axis<3;++axis) {
                    const float pitch=core::fields::geology::pitch;
                    const float center=core::fields::geology::origin[axis]+(cell[axis]+.5f)*pitch;
                    changed->lo[axis]=std::min(changed->lo[axis],center-pitch);
                    changed->hi[axis]=std::max(changed->hi[axis],center+pitch);
                }
            }
            dst[i]=packed;
        }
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
    StackUpload stack;
    SurfaceUpload surface;
    std::vector<U> words;
    uint64_t generation=0;
    // Fresh regions for this sync only. The frame ring owns a copy when
    // recorded. Stale owners persist on the device until rebuilt or evicted.
    std::vector<EditRegion> regions;
    void invalidate(Settings& s,const core::fields::Point& lo,const core::fields::Point& hi) {
        queueRegion(s,lo,hi,anchorReach,aoReach);
    }
    // A coating reads the mask at the actual page site. It cannot change a
    // remote geological palette anchor or the underlying substance's AO.
    // The field dirty box includes its own halo. geoSupportRadius adds the
    // per-LOD lighting interpolation and page support used by both planners.
    void invalidateSurface(Settings& s,const core::fields::Point& lo,const core::fields::Point& hi) {
        // Four AO taps and one filtering tap on every signed level.
        queueRegion(s,lo,hi,0,std::numeric_limits<float>::max());
    }
private:
    void queueRegion(Settings& s,const core::fields::Point& lo,const core::fields::Point& hi,
                     float palette,float ao) {
        EditRegion region{lo[0],lo[1],lo[2],hi[0],hi[1],hi[2],palette,ao};
        if(regions.size()<64) {
            regions.push_back(region);
            s.dirty.push_back(region);
        } else {
            // Keep the frame upload bounded without dropping any stroke tail.
            for(int i=0;i<3;i++) {
                regions.back()[i]=std::min(regions.back()[i],lo[i]);
                regions.back()[i+3]=std::max(regions.back()[i+3],hi[i]);
            }
            regions.back()[6]=std::max(regions.back()[6],palette);
            regions.back()[7]=std::max(regions.back()[7],ao);
            s.dirty.back()=regions.back();
        }
    }
public:
    void sync(Settings& s,uint64_t program=0) {
        regions.clear();
        // The editor queues CSG footprints before this sync. Geometry changes
        // have zero palette and AO reach because they do not move field sites.
        // Both planners still include derivative and lighting interpolation
        // support. GPU residency consumes regions, while CPU consumes s.dirty.
        for (const auto& area : s.dirty)
            if (area[6]==0 && area[7]==0 && regions.size()<32) regions.push_back(area);
        updateSupport(s);
        using namespace core::fields;
        auto& db=library();
        const auto ids=geology::bindings(db);
        auto changes=db.changes(cursor);
        bool full=words.empty() || scene!=s.scene || ids!=bound;
        bool upload=source!=s.source;
        upload|=stack.sync(ids,s.granite,changes,[&](const Point& lo,const Point& hi) {
            invalidate(s,lo,hi);
        });
        upload|=surface.sync(program,changes,[&](const Point& lo,const Point& hi) {
            invalidateSurface(s,lo,hi);
        },s.surfacesOn());
        bool added=false;
        for(auto& event:changes) {
            if(full) break;
            auto it=std::find(ids.begin(),ids.end(),event.id);
            if(event.id && it==ids.end()) continue;
            if(!event.id || !std::isfinite(event.hi[0]-event.lo[0])) { full=true; break; }
            int lo[3],hi[3];
            for(int j=0;j<3;j++) {
                lo[j]=int(std::floor((event.lo[j]-geology::origin[j])/(4*geology::pitch)));
                hi[j]=int(std::floor((event.hi[j]-geology::origin[j])/(4*geology::pitch)));
            }
            const int lane=int(it-ids.begin());
            auto count=pages.size();
            if(double(hi[0]-lo[0]+1)*(hi[1]-lo[1]+1)*(hi[2]-lo[2]+1)>4096) {
                // Undo or cancel may span a whole long stroke with mostly
                // empty space. Visit sparse owners, including erased pages,
                // instead of replacing all unrelated residency.
                std::set<PageKey> candidates;
                auto include=[&](PageKey k) {
                    if(k.x>=lo[0] && k.y>=lo[1] && k.z>=lo[2] &&
                       k.x<=hi[0] && k.y<=hi[1] && k.z<=hi[2]) candidates.insert(k);
                };
                for(const auto& item:pages) include(item.first);
                for(const auto& entry:db.directory(*it)) include(entry.key);
                for(const auto& owner:candidates) {
                    Bounds changed{event.hi,event.lo};
                    write(*it,lane,owner,&changed);
                    if(changed.lo[0]<=changed.hi[0]) {
                        invalidate(s,changed.lo,changed.hi);
                        upload=true;
                    }
                }
                added|=count!=pages.size();
                continue;
            }
            Bounds changed{event.hi,event.lo};
            for(int z=lo[2];z<=hi[2];z++)
            for(int y=lo[1];y<=hi[1];y++)
            for(int x=lo[0];x<=hi[0];x++) write(*it,lane,{x,y,z},&changed);
            added|=count!=pages.size();
            if(changed.lo[0]<=changed.hi[0]) {
                invalidate(s,changed.lo,changed.hi);
                upload=true;
            }
        }
        if(full || pages.size()*2>=capacity) {
            if(full && scene==s.scene) ++s.source;
            scene=s.scene;
            bound=ids;
            rebuild();
            upload=true;
        } else if(added) {
            directory(capacity);
            upload=true;
        }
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
        words[16]=stack.active()?U(words.size()):0;
        words[17]=surface.words.empty()?0:U(words.size()+stack.words.size());
        ++generation;
    }
};
}
