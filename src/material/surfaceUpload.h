#pragma once
#include "material/stackUpload.h"

namespace wave6 {
// Independent of the authored geology switch. This tail uses the same
// immutable sparse 4^3 field snapshots as StackUpload, in a separate address
// space so that adding a coating cannot change the geological generator.
class SurfaceUpload {
    using Row=isolith::materials::Assignment;
    using Id=core::fields::Id;
    using Point=core::fields::Point;
    // The immutable XZ base precedes the small mutable brick directories.
    // Never expand the implicit Y interval into 4^3 pages for this consumer.
    using Mask=StackUpload::Mask;
    std::map<Id,Mask> masks;
    size_t prefix=0;
    std::vector<Row> prior;
    uint64_t document=0,program=0;
    std::string path;
    static U bits(float f) { U u; std::memcpy(&u,&f,4); return u; }
public:
    std::vector<U> words;
    // Only re-snapshot when a quantized window changes. Re-bake entering
    // strips so a cached coarse page cannot hide the newly resident detail.
    template<class Invalidate>
    bool stream(float eyeX,float eyeZ,Invalidate dirty) {
        if(words.empty()) return false;
        bool changed=false;
        for(auto& [id,m]:masks) {
            if(!m.tiles || !m.base || !m.base->grid) continue;
            auto* h=words.data()+m.tiles;
            const int width=int(h[10]),last=int(h[3])-width;
            const float pitch=m.desc.pitch()*4;
            auto origin=[&](float eye,float start) {
                float q=std::clamp((eye-start)/pitch,0.f,float(last+width));
                return std::clamp(int(q+64-width/2)/128*128,0,last);
            };
            const int x=origin(eyeX,m.desc.origin[0]),z=origin(eyeZ,m.desc.origin[2]);
            const int oldX=int(h[8]),oldZ=int(h[9]);
            if(x==oldX && z==oldZ) continue;
            auto strip=[&](int a,int b,int c,int d) {
                if(a>=c || b>=d) return;
                dirty(Point{m.desc.origin[0]+a*pitch-pitch,m.lo[1],m.desc.origin[2]+b*pitch-pitch},
                      Point{m.desc.origin[0]+c*pitch+pitch,m.hi[1],m.desc.origin[2]+d*pitch+pitch});
            };
            strip(x,z,std::min(x+width,oldX),z+width);
            strip(std::max(x,oldX+width),z,x+width,z+width);
            strip(x,z,x+width,std::min(z+width,oldZ));
            strip(x,std::max(z,oldZ+width),x+width,z+width);
            m.stream(words,x,z);
            changed=true;
        }
        return changed;
    }
    template<class Invalidate>
    bool sync(uint64_t revision,const std::vector<core::fields::Change>& changes,Invalidate dirty,bool enabled=true) {
        namespace pm=isolith::materials;
        auto& db=core::fields::library();
        const auto& stack=pm::current();
        static const std::vector<Row> none;
        const auto& rows=enabled ? stack.surfaces : none;
        const bool replaced=document!=pm::document();
        const bool shader=revision!=program || stack.surfaceGraph!=path;
        const bool edited=rows!=prior;
        bool upload=replaced || edited;
        if(replaced) masks.clear();
        if(!replaced && (shader || edited)) {
            // Invalidate both endpoints of a mask reassignment, including
            // removed, inverted and non-zero-default masks.
            auto include=[&](const auto& a,const auto& b){
                for(const auto& r:a)
                    if(shader || std::find(b.begin(),b.end(),r)==b.end())
                        StackUpload::invalidateLayer(r,dirty);
            };
            if(edited) include(prior,rows);
            include(rows,prior);
        }
        std::set<Id> refresh;
        for(const auto& change:changes) {
            if(!change.id) {
                masks.clear();
                upload=true;
                continue;
            }
            for(const auto& r:rows) if(r.enabled && r.weight>0 && r.field==change.id) {
                // A newly generated field reports creation as a global
                // change. Rebinding already covers its entire sparse support.
                if(!edited || std::find(prior.begin(),prior.end(),r)!=prior.end())
                    dirty(change.lo,change.hi);
                refresh.insert(r.field);
                upload=true;
                break;
            }
        }
        // Runtime parameter, texture and code revisions change results, not
        // the sparse mask payload. Keep all retired ring uploads reusable.
        program=revision;
        path=stack.surfaceGraph;
        if(!upload) return false;
        document=pm::document();
        prior=rows;
        const bool was=!words.empty();
        bool rebuild=!was || replaced || edited;
        std::vector<const Row*> active;
        std::set<Id> required;
        Point lo{1e20f,1e20f,1e20f},hi{-1e20f,-1e20f,-1e20f};
        for(const auto& r:rows) {
            if(!r.enabled || !r.field || r.weight<=0) continue;
            auto d=db.get(r.field);
            if(!d.id || !d.visible || r.channel>=unsigned(core::fields::channels(d.role))) continue;
            auto [it,inserted]=masks.try_emplace(r.field);
            auto& m=it->second;
            if(required.insert(r.field).second) {
                const auto base=db.heightfield(d.id);
                if(inserted || base!=m.base || m.desc.pitch()!=d.pitch() || m.desc.origin!=d.origin) {
                    rebuild=true;
                    m.base=base;
                    m.bounds=false;
                    if(base) StackUpload::heightBounds(d,*base,[&](const Point& a,const Point& b){
                        m.lo=a; m.hi=b; m.bounds=true;
                    });
                }
                m.desc=d;
                if(inserted || edited || refresh.count(r.field)) m.refresh(true);
            }
            const float fallback=d.fallback[r.channel];
            if((r.invert?1-fallback:fallback)>0) {
                lo.fill(-1e20f);
                hi.fill(1e20f);
            } else {
                if(m.pages.empty() && !m.bounds) continue;
                if(m.bounds) for(int i=0;i<3;i++) {
                    lo[i]=std::min(lo[i],m.lo[i]);
                    hi[i]=std::max(hi[i],m.hi[i]);
                }
                for(const auto& item:m.pages) {
                    const auto& k=item.first;
                    const int xyz[]={k.x,k.y,k.z};
                    for(int i=0;i<3;i++) {
                        lo[i]=std::min(lo[i],d.origin[i]+(4.f*xyz[i]-1)*d.pitch());
                        hi[i]=std::max(hi[i],d.origin[i]+(4.f*xyz[i]+5)*d.pitch());
                    }
                }
            }
            active.push_back(&r);
        }
        for(auto it=masks.begin();it!=masks.end();)
            if(!required.count(it->first)) { it=masks.erase(it); rebuild=true; } else ++it;
        if(active.empty()) { words.clear(); return was; }
        if(rebuild) {
            words.clear();
            words.resize(8+4*rows.size());
            std::map<const core::fields::BandGrid*,U> grids;
            for(auto& [id,m]:masks) {
                const auto* grid=m.base?m.base->grid.get():nullptr;
                if(grid && grids.count(grid)) {
                    m.tiles=grids.at(grid);
                    m.tileMask=0x80000000u | U(m.base->secondary);
                } else {
                    m.appendTiles(words);
                    if(grid) grids.emplace(grid,m.tiles);
                }
            }
            prefix=words.size();
        } else words.resize(prefix);
        for(int i=0;i<3;i++) {
            words[i]=bits(lo[i]);
            words[4+i]=bits(hi[i]);
        }
        words[3]=U(active.size());
        for(auto& [id,m]:masks) {
            m.appendHybrid(words);
        }
        // Only an unmodified complementary pair on the same immutable
        // exterior can use receiver-tested coarse sheets. Exclude the local
        // footprint of every explicit brick, including erased overrides.
        words[7]=0;
        if(active.size()==2) {
            auto& a=masks.at(active[0]->field);
            auto& b=masks.at(active[1]->field);
            auto eligible=[](const Mask& m,const Row& r,unsigned input){
                return m.base && m.base->grid && m.base->secondary==bool(input) &&
                    m.desc.filter==core::fields::Filter::Linear && r.surfaceInput==input &&
                    r.channel==0 && r.weight==1 && r.surfaceNormals && !r.invert;
            };
            if(eligible(a,*active[0],0) && eligible(b,*active[1],1) && a.tiles==b.tiles) {
                const U side=a.base->grid->cells/32;
                const U first=U(words.size());
                words[7]=first;
                words.resize(first+side*side);
                for(const auto* m:{&a,&b}) for(const auto& [key,page]:m->pages) {
                    if(key.x>=0 && key.z>=0 && U(key.x/32)<side && U(key.z/32)<side)
                        words[first+U(key.x/32)+side*U(key.z/32)]=1;
                }
            }
        }
        size_t dst=8;
        for(const auto* r:active) {
            auto& m=masks.at(r->field);
            words[dst++]=m.location;
            words[dst++]=r->channel;
            words[dst++]=bits(r->weight);
            words[dst++]=r->surfaceInput | (U(r->invert)<<8) |
                (U(r->surfaceNormals && m.desc.role==core::fields::Role::Weights)<<9);
        }
        return true;
    }
};
}
