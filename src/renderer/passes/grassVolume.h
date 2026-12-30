#pragma once
#include "shaders/grassContracts.hlsli"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>

namespace renderer::grass {
struct VolumeStats {
    uint32_t resident=0, generated=0, evicted=0, deferred=0, empty=0, pressure=0;
};

// One GPU group per cube. Only the ready L0 density pages supply candidates.
// Delayed negative feedback is independent of layer masks, LOD and visibility.
class GrassVolume {
    using U=uint32_t;
    using Key=std::array<int,3>;
    using Point=std::array<float,3>;
    static constexpr U missing=~0u;
    struct Page {
        U slot=0, revision=0, empty=0;
        bool current=false;
        std::vector<U> rows; // bit x set unless the GPU proved this cube empty
    };
    struct Entry {
        Key key{};
        U revision=0, identity=0, dirty=0;
        bool retained=false;
    };
    struct Request {
        Key key;
        U pageSlot, revision, slot;
        float distance;
        bool operator<(const Request& b) const noexcept {
            return distance!=b.distance ? distance<b.distance : key<b.key;
        }
    };
    std::map<Key,Page> pages_;
    std::vector<std::map<Key,Page>::const_iterator> nearFirst_;
    std::vector<Entry> cache_;
    std::vector<Request> requests_;
    std::vector<U> free_, index_;
    Point origin_{}, center_{}, brush_{}, brushLo_{}, brushHi_{};
    bool recovering_=false;
    U feedbackTail_=0;
    int n_=0;
    float pitch_=0, range_=0;
    U serial_=0;
    bool changed_=true, clipped_=false;
    VolumeStats stats_{};
    U rowMask() const noexcept { return ~0u>>(32-n_); }

    // Accept a rejection only for the exact allocation that produced it.
    // A subsequent page replacement discards the old negative cache as well.
    void feedback(const U* votes) {
        if(!votes) return;
        for(size_t i=0;i<cache_.size();++i) {
            const auto& c=cache_[i];
            if(!c.identity || (c.dirty&1) || c.identity!=votes[4*i] || !(votes[4*i+1]&0x80000000u))
                continue;
            const auto [x,y,z]=c.key;
            auto& p=pages_.at({x/n_,y/n_,z/n_});
            auto& row=p.rows[(z%n_)*n_+y%n_];
            const U bit=1u<<(x%n_);
            if(row&bit) {
                row&=~bit;
                ++p.empty;
                changed_=true;
            }
        }
    }

    // Bounded selection in cube units. Clip the search as the nearest set
    // fills. The deterministic tie breaker is spatial, never a pool slot.
    void rank() {
        requests_.clear();
        clipped_=false;
        const size_t capacity=cache_.size();
        const float radius=range_*n_/pitch_+.25f;
        float limit=radius*radius;
        const auto trim=[&] {
            std::nth_element(requests_.begin(),requests_.begin()+capacity,requests_.end());
            requests_.resize(capacity);
            clipped_=true;
        };
        const auto gap=[](float x,float width) {
            const float d=std::max({0.f,-x,x-width});
            return d*d;
        };
        // SurfaceDensity publishes nearest pages first. Start with those to
        // tighten the distance cutoff before visiting distant page interiors.
        for(auto it:nearFirst_) {
            const auto& [k,p]=*it;
            if(p.empty==U(n_*n_*n_)) continue;
            const int x=k[0]*n_,y=k[1]*n_,z=k[2]*n_;
            const float a=center_[0]-x,b=center_[1]-y,c=center_[2]-z;
            const float dx=gap(a,float(n_)),dy=gap(b,float(n_));
            if(dx+dy+gap(c,float(n_))>limit) continue;
            for(int iz=0;iz<n_;++iz) {
                const float dz=gap(c-iz,1);
                if(dx+dy+dz>limit) continue;
                for(int iy=0;iy<n_;++iy) {
                    const U row=p.rows[iz*n_+iy];
                    if(!row) continue;
                    const float yz=dz+gap(b-iy,1);
                    if(dx+yz>limit) continue;
                    for(int ix=0;ix<n_;++ix) {
                        if(!(row&(1u<<ix))) continue;
                        const float d=yz+gap(a-ix,1);
                        if(d>limit) continue;
                        requests_.push_back({{x+ix,y+iy,z+iz},p.slot,p.revision,missing,d});
                        if(requests_.size()==2*capacity) {
                            trim();
                            limit=std::max_element(requests_.begin(),requests_.end())->distance;
                        }
                    }
                }
            }
        }
        if(requests_.size()>capacity) trim();
        std::sort(requests_.begin(),requests_.end());
        // Reuse a flat table with at least twice as many buckets as slots.
        // A full world key match is required even when the hash collides.
        U size=2;
        while(size<2*capacity) size*=2;
        index_.assign(size,missing);
        const auto bucket=[&](const Key& k) {
            U hash=(U(k[0])*73856093u) ^ (U(k[1])*19349663u) ^ (U(k[2])*83492791u);
            U b=hash&(size-1);
            while(index_[b]!=missing && cache_[index_[b]].key!=k) b=(b+1)&(size-1);
            return b;
        };
        for(U i=0;i<capacity;++i) {
            auto& c=cache_[i];
            c.retained=false;
            if(c.identity) index_[bucket(c.key)]=i;
        }
        // Keep the same physical index for surviving roots. Never render
        // withdrawn or changed pages while waiting for a new generation grant.
        for(auto& r:requests_) {
            const U i=index_[bucket(r.key)];
            if(i==missing) continue;
            auto& c=cache_[i];
            if(c.revision!=r.revision || ((c.dirty&1) && !recovering_)) continue;
            r.slot=i;
            c.retained=true;
        }
        free_.clear();
        for(U i=U(capacity);i>0;--i) {
            auto& c=cache_[i-1];
            if(c.retained) continue;
            if(c.identity) ++stats_.evicted;
            c={};
            free_.push_back(i-1);
        }
        changed_=false;
    }
public:
    static U subdivisions(float pagePitch,float spacing) noexcept {
        if(!std::isfinite(pagePitch) || !std::isfinite(spacing) || !(spacing>0)) return 1;
        return U(std::clamp(std::round(pagePitch/(16*spacing)),1.f,32.f));
    }
    bool active() const noexcept { return n_!=0; }
    const VolumeStats& stats() const noexcept { return stats_; }
    void reset() noexcept {
        nearFirst_.clear();
        pages_.clear();
        cache_.clear();
        requests_.clear();
        free_.clear();
        n_=0;
        recovering_=false;
        feedbackTail_=0;
        stats_={};
        changed_=true;
        // Do not reset serial_ while previous frame feedback can still arrive.
    }
    void invalidate(Point lo,Point hi,U flags) noexcept {
        if(!active()) return;
        const float halo=(flags&1) ? pitch_/16 : 0; // two density samples
        for(int a=0;a<3;++a) {
            lo[a]=(lo[a]-origin_[a]-halo)*n_/pitch_;
            hi[a]=(hi[a]-origin_[a]+halo)*n_/pitch_;
        }
        const auto overlaps=[&](Key k,int size) {
            for(int a=0;a<3;++a)
                if(float(k[a]*size)>hi[a] || float((k[a]+1)*size)<lo[a]) return false;
            return true;
        };
        for(auto& c:cache_) if(c.identity && overlaps(c.key,1)) {
            c.dirty|=flags;
            if(flags&1) changed_=true;
        }
        // Rechecking density admission does not change physical occupancy.
        if(!(flags&1)) return;
        for(auto& [k,p]:pages_) if(p.empty && overlaps(k,n_)) {
            // Reopen only the cells touched by the halo. A replacement
            // publication without exact bounds clears the complete page.
            U mask=0;
            for(int x=0;x<n_;++x) {
                const float cx=float(k[0]*n_+x);
                if(cx<=hi[0] && cx+1>=lo[0]) mask|=1u<<x;
            }
            for(int z=0;z<n_;++z) {
                const float cz=float(k[2]*n_+z);
                if(cz>hi[2] || cz+1<lo[2]) continue;
                for(int y=0;y<n_;++y) {
                    const float cy=float(k[1]*n_+y);
                    if(cy>hi[1] || cy+1<lo[1]) continue;
                    auto& row=p.rows[z*n_+y];
                    const U restore=mask&~row;
                    if(restore) changed_=true;
                    for(U bits=restore;bits;bits&=bits-1) --p.empty;
                    row|=mask;
                }
            }
        }
    }

    // A consecutive, exactly bounded L0 edit cannot affect any other
    // cube. Keep the unaffected roots and empty masks on republished pages.
    // invalidate() already includes two samples for interpolation and normals.
    template<class Surface>
    void revise(const Surface& source,Point lo,Point hi) {
        if(!active()) return;
        invalidate(lo,hi,15);
        recovering_=true;
        changed_=true;
        for(int a=0;a<3;++a) {
            brush_[a]=(.5f*(lo[a]+hi[a])-origin_[a])*n_/pitch_;
            brushLo_[a]=(lo[a]-origin_[a]-pitch_/16)*n_/pitch_;
            brushHi_[a]=(hi[a]-origin_[a]+pitch_/16)*n_/pitch_;
        }
        for(const auto& src:source.pages) {
            const Key k={src.x,src.y,src.z};
            auto it=pages_.find(k);
            if(it==pages_.end() || it->second.revision==src.revision) continue;
            it->second.revision=src.revision;
            changed_=true;
        }
        for(auto& c:cache_) if(c.identity) {
            const auto [x,y,z]=c.key;
            c.revision=pages_.at({x/n_,y/n_,z/n_}).revision;
        }
    }

    template<class Surface>
    std::vector<Chunk> plan(U count,Point eye,float spacing,float range,U budget,
                            const Surface& source,const U* votes,U brushBudget=~0u) {
        std::vector<Chunk> chunks(count,Chunk{0,0,0,0,{missing,missing,missing},0});
        const Point origin={source.worldMin.x,source.worldMin.y,source.worldMin.z};
        const int n=int(subdivisions(source.pagePitch,spacing));
        const float pitch=source.pagePitch;
        if(!(pitch>0) || !std::isfinite(pitch) || !(spacing>0) || !std::isfinite(spacing) ||
           !(range>0) || !std::isfinite(range) || !count) {
            reset();
            return chunks;
        }
        Point center{};
        for(int a=0;a<3;++a) {
            // A quarter-cube snap bounds replanning work during slow motion.
            center[a]=std::round((eye[a]-origin[a])*(4*n)/pitch)*.25f;
            if(!std::isfinite(center[a])) {
                reset();
                return chunks;
            }
        }
        if(n_!=n || origin_!=origin || pitch_!=pitch || cache_.size()!=count) {
            reset();
            cache_.resize(count);
            origin_=origin;
            pitch_=pitch;
            n_=n;
        }
        stats_={};
        feedback(votes);
        nearFirst_.clear();
        for(const auto& src:source.pages) {
            const Key k={src.x,src.y,src.z};
            // Density pages are nonnegative and relative to worldMin.
            if(std::any_of(k.begin(),k.end(),[n](int i){return i<0 || i>=INT32_MAX/n;})) continue;
            const auto it=pages_.try_emplace(k).first;
            auto& p=it->second;
            if(p.current) continue;
            nearFirst_.push_back(it);
            if(p.rows.empty() || p.revision!=src.revision) {
                p.rows.assign(n*n,rowMask());
                p.revision=src.revision;
                p.empty=0;
                changed_=true;
            }
            if(p.slot!=src.slot) changed_=true;
            p.slot=src.slot;
            p.current=true;
        }
        for(auto it=pages_.begin();it!=pages_.end();) {
            if(!it->second.current) {
                it=pages_.erase(it);
                changed_=true;
            } else {
                stats_.empty+=it->second.empty;
                it->second.current=false;
                ++it;
            }
        }
        const auto priority=[&](const Request& r) {
            if(!recovering_) return false;
            if(r.slot!=missing && (cache_[r.slot].dirty&1)) return true;
            for(int a=0;a<3;++a)
                if(r.key[a]>brushHi_[a] || r.key[a]+1<brushLo_[a]) return false;
            return true;
        };
        const bool cameraChanged=center_!=center || range_!=range;
        if(cameraChanged || changed_) {
            center_=center;
            range_=range;
            rank();
            // Preserve the exact camera working set. Change only grant order.
            if(recovering_) {
                auto distance=[&](const Request& r) {
                    float d=0;
                    for(int a=0;a<3;++a) {
                        const float delta=r.key[a]+.5f-brush_[a];
                        d+=delta*delta;
                    }
                    return d;
                };
                std::sort(requests_.begin(),requests_.end(),[&](const Request& a,const Request& b) {
                    const bool xFirst=priority(a),yFirst=priority(b);
                    if(xFirst!=yFirst) return xFirst;
                    if(!xFirst) return a<b;
                    const float x=distance(a),y=distance(b);
                    return x!=y ? x<y : a<b;
                });
            }
        }
        // A newly nominated halo page can introduce work outside the
        // sample box. Include that churn and the two-frame vacancy feedback
        // in the edit limit. Moving the camera releases unrelated backlog.
        if(recovering_) feedbackTail_=3;
        if(feedbackTail_) {
            budget=std::min(budget,brushBudget);
            if(cameraChanged || !recovering_) --feedbackTail_;
        }
        bool pendingBrush=false;
        stats_.pressure=U(clipped_);
        for(auto& r:requests_) {
            U previous=0;
            if(r.slot==missing || (cache_[r.slot].dirty&1)) {
                // Never expose old geometry when a grant was deferred.
                const bool local=priority(r);
                if(r.pageSlot==missing || stats_.generated>=budget) {
                    pendingBrush|=local;
                    // Retain only the reservation. Zero identity suppresses
                    // projection, all draws and delayed feedback.
                    if(r.slot!=missing) chunks[r.slot].pad0=cache_[r.slot].identity;
                    ++stats_.deferred;
                    continue;
                }
                if(r.slot==missing) {
                    r.slot=free_.back();
                    free_.pop_back();
                } else {
                    previous=cache_[r.slot].identity;
                }
                if(++serial_==0) ++serial_;
                cache_[r.slot]={r.key,r.revision,serial_,15};
                ++stats_.generated;
            }
            auto& c=cache_[r.slot];
            auto& chunk=chunks[r.slot];
            chunk.x=r.key[0];
            chunk.y=r.key[1];
            chunk.z=r.key[2];
            chunk.pageSlot=r.pageSlot;
            chunk.identity=c.identity;
            chunk.pad0=previous; // CPU only, same world cube and physical index
            chunk.dirty=c.dirty;
            c.dirty=0;
            ++stats_.resident;
        }
        if(!pendingBrush && (cameraChanged || !stats_.deferred)) recovering_=false;
        if(!cameraChanged && feedbackTail_ && stats_.generated) feedbackTail_=3;
        return chunks;
    }
};
}
