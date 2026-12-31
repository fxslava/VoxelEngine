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
    template<class Invalidate>
    bool sync(uint64_t revision,const std::vector<core::fields::Change>& changes,Invalidate dirty) {
        namespace pm=isolith::materials;
        auto& db=core::fields::library();
        const auto& stack=pm::current();
        const auto& rows=stack.surfaces;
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
            for(auto& [id,m]:masks) m.appendTiles(words);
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
