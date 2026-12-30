#pragma once
#include "contract.h"
#include "shaders/geoSupport.hlsli"
#include <cmath>
#include "core/virtualResidency.h"
#include <tuple>

namespace wave6 {
inline U mix(U v) { v ^= v>>16; v*=0x7feb352du; v^=v>>15; v*=0x846ca68bu; return v^(v>>16); }
struct Hash {
    U operator()(Key k) const { return mix(U(k.x)*73856093u ^ U(k.y)*19349663u ^ U(k.z)*83492791u ^ U(k.lod)*2654435761u); }
};
inline int divFloor(int p,int n) { return p/n - (p%n<0); }
inline bool operator<(Key a,Key b) {
    return std::tie(a.lod,a.z,a.y,a.x)<std::tie(b.lod,b.z,b.y,b.x);
}
struct MaterialCamera {
    float x,y,z;
    const core::virtualPages::Vista* bootstrap = nullptr;
    std::array<float,3> direction{};
    bool remember=false, recall=false;
    U frame=0, feedbackFrame=0;
    bool continuous=false, retain=false;
    U scheduler=0; // 0 production, 1 proximity, 2 hybrid
};
// The GPU stores level codes as lod+4. The editor halves step for each
// refinement. Extend the coarse end equally so Vista and fallback retain
// their physical footprint, including on an unrefined legacy layout.
inline int rootLod(const Settings& s) {
    return 3+(s.geology ? s.refinement : 0);
}
inline bool supported(Key k,const Settings& s) {
    return k.lod>=-4 && k.lod<=rootLod(s);
}
inline float span(const Settings& s, int lod) {
    return (s.step/16.f)*float(4 << (lod+4));
}
inline bool overlaps(Key k,const Settings& s,const EditRegion& box) {
    const float pitch=.25f*span(s,k.lod);
    const float radius=geoSupportRadius(pitch,box[6],box[7]);
    const int key[]={k.x,k.y,k.z};
    const float grid[]={s.ox,s.oy,s.oz};
    for(int i=0;i<3;++i) {
        const float lo=grid[i]+key[i]*(4.f*pitch);
        const float hi=lo+3.f*pitch;
        const float pad=.00001f*(1.f+std::abs(grid[i])+std::abs(lo)+radius);
        if(hi+radius+pad<box[i] || lo-radius-pad>box[i+3]) return false;
    }
    return true;
}

// The low sample of a filter can land anywhere in this 4^3 brick. At the
// parent level the upper tap may cross a face even when both child taps
// were local. Map the entire half-open interval, including negative axes.
template<class Visit>
void coverTaps(Key child, int level, Visit visit) {
    const int ratio=1 << (level-child.lod);
    const auto lo=[ratio](int x){return divFloor(x,ratio);};
    const auto hi=[ratio](int x){return divFloor(4*x+4+ratio-1,4*ratio);};
    for (int z=lo(child.z);z<=hi(child.z);++z)
        for (int y=lo(child.y);y<=hi(child.y);++y)
            for (int x=lo(child.x);x<=hi(child.x);++x)
                visit(Key{x,y,z,level});
}

class MaterialFrontier {
    struct Request {
        Key key;
        float distSq;
        bool guaranteed;
        bool exact;
        U first=0, last=0;
    };
    // GPU feedback is unordered. Build a reusable, open-addressed CPU
    // frontier instead of allocating a map node for every support tap.
    std::vector<U> slots;
    std::vector<Request> entries, deferred;
    U bucket(Key key) const {
        U mask=U(slots.size()-1);
        U i=Hash{}(key)&mask;
        while (slots[i] && !(entries[slots[i]-1].key==key)) i=(i+1)&mask;
        return i;
    }
    U note(Key key,float distance,bool root,bool direct) {
        if ((entries.size()+1)*2>slots.size()) {
            slots.assign(slots.size()*2,0u);
            for (U j=0;j<entries.size();++j) slots[bucket(entries[j].key)]=j+1;
        }
        auto& i=slots[bucket(key)];
        if (i) {
            auto& e=entries[i-1];
            core::virtualPages::merge(e,distance,root);
            e.exact|=direct;
        } else {
            entries.push_back({key,distance,root,direct});
            i=U(entries.size());
        }
        return i-1;
    }

    void bootstrap(const MaterialCamera& eye,const Settings& s) {
        const int root=rootLod(s);
        const auto w=span(s,root);
        const float origin[]={s.ox,s.oy,s.oz};
        const float camera[]={eye.x,eye.y,eye.z};
        for (const auto& region:*eye.bootstrap) {
            int lo[3],hi[3];
            for (int i=0;i<3;++i) {
                // Clip before converting. An occupied coarse geometry
                // root can span the whole material grid.
                const float a=std::max(camera[i]-2*w,region[i]);
                const float b=std::min(camera[i]+2*w,region[i+3]);
                lo[i]=int(std::floor((a-origin[i])/w));
                hi[i]=a>b ? lo[i]-1 : int(std::floor((b-origin[i])/w+.25f));
            }
            for (int z=lo[2];z<=hi[2];++z)
                for (int y=lo[1];y<=hi[1];++y)
                    for (int x=lo[0];x<=hi[0];++x) {
                        auto dx=(x+.5f)*w+s.ox-eye.x;
                        auto dy=(y+.5f)*w+s.oy-eye.y;
                        auto dz=(z+.5f)*w+s.oz-eye.z;
                        note({x,y,z,root},dx*dx+dy*dy+dz*dz,true,false);
                    }
        }
    }

    // Keep requests only. A revisit never resurrects a payload or slot.
    // Four settled views, at most 256 KiB of signed keys. New source
    // mappings clear the history and clipped views bypass it.
    struct ViewRoots {
        float x=0,y=0,z=0;
        std::array<float,3> direction{};
        uint64_t stamp=0;
        std::vector<Key> keys;
    };
    std::array<ViewRoots,4> history{};
    void revisit(const MaterialCamera& eye,const Settings& s,uint64_t epoch) {
        const float width=span(s,rootLod(s));
        auto* oldest=&history.front();
        for (auto& h:history) {
            if (h.stamp<oldest->stamp) oldest=&h;
            if (!h.stamp || core::virtualPages::cut(eye.x-h.x,eye.y-h.y,eye.z-h.z,width/16)) continue;
            const auto& d=eye.direction;
            if (core::virtualPages::cut(d[0]-h.direction[0],d[1]-h.direction[1],d[2]-h.direction[2],.01f)) continue;
            if (eye.recall) {
                for (auto k:h.keys) {
                    const float x=(k.x+.5f)*width+s.ox-eye.x;
                    const float y=(k.y+.5f)*width+s.oy-eye.y;
                    const float z=(k.z+.5f)*width+s.oz-eye.z;
                    note(k,x*x+y*y+z*z,true,false);
                }
                return;
            }
            if (epoch-h.stamp<8) return;
            oldest=&h;
            break;
        }
        if (!eye.remember || entries.empty()) return;
        auto& dst=*oldest;
        dst.keys.clear();
        dst.stamp=0;
        for (const auto& entry:entries) if (entry.guaranteed) {
            // Never retain an arbitrary prefix of an unordered GPU set.
            if (dst.keys.size()==4096) {dst.keys.clear(); return;}
            dst.keys.push_back(entry.key);
        }
        dst.x=eye.x; dst.y=eye.y; dst.z=eye.z;
        dst.direction=eye.direction;
        dst.stamp=epoch;
    }
    std::vector<unsigned char> chainState;
    template<class Cache>
    void pyramids(const Settings&, const MaterialCamera&, Cache&, uint64_t, U, std::vector<Key>&);
public:
    U completeChains=0, readyChains=0;
    template<class Cache>
    void measureChains(const std::vector<Key>&, const Settings&, const Cache&, const std::vector<Job>&);
    size_t metadataBytes()const {
        size_t bytes=chainState.capacity()+slots.capacity()*sizeof(U)+(entries.capacity()+deferred.capacity())*sizeof(Request);
        for (const auto& h:history) bytes+=h.keys.capacity()*sizeof(Key);
        return bytes;
    }
    void resetHistory() { deferred.clear(); for(auto& h:history) h.stamp=0; }
    U direct=0, retained=0, maxLatency=0;
    uint64_t latencySum=0;
    U backlog()const { return U(deferred.size()); }
    U exact=0, exactHits=0, roots=0, unfunded=0, total=0;
    template<class Cache>
    void plan(const std::vector<Key>& input,const Settings& s,const MaterialCamera& eye,
              Cache& cache,uint64_t epoch,U limit,std::vector<Key>& need) {
        exact=exactHits=roots=unfunded=direct=retained=maxLatency=0;
        completeChains=readyChains=0;
        latencySum=0;
        entries.clear();
        if (slots.empty()) slots.resize(1024);
        std::fill(slots.begin(),slots.end(),0u);
        if (eye.bootstrap) bootstrap(eye,s);
        const int root=rootLod(s);
        for (auto k:input) {
            if (!supported(k,s)) continue;
            const auto w=span(s,k.lod);
            float dx=(k.x+.5f)*w+s.ox-eye.x;
            float dy=(k.y+.5f)*w+s.oy-eye.y;
            float dz=(k.z+.5f)*w+s.oz-eye.z;
            float d=dx*dx+dy*dy+dz*dz;
            note(k,d,k.lod==root,true);
            if (k.lod<root) coverTaps(k,root,[&](Key parent){note(parent,d,true,false);});
        }

        if (eye.remember || eye.recall) revisit(eye,s,epoch);

        // A missed trilinear tap may disappear for a full jitter cycle.
        // Match outstanding requests while the dedup table still indexes
        // entries. Never extrapolate, or carry work across view/scene cuts.
        if (!eye.continuous || !eye.feedbackFrame || !limit || !s.geology) deferred.clear();
        U waiting=0;
        for (auto r:deferred) {
            U i=slots[bucket(r.key)];
            if (i) entries[i-1].first=r.first;
            else if (eye.retain && eye.feedbackFrame-r.last<16)
                deferred[waiting++]=r;
        }
        deferred.resize(waiting);
        if (s.geology && eye.scheduler) {
            pyramids(s,eye,cache,epoch,limit,need);
            return;
        }

        // Fund a deterministic partition BEFORE pinning hits. Pinning the
        // previous screen's entire budget can otherwise permanently block
        // a missed parent. A bounded cache must converge even at rest.
        auto before=[](const Request& a,const Request& b) {
            return core::virtualPages::before(a.key.lod,a.guaranteed,a.distSq,a.key,
                                              b.key.lod,b.guaranteed,b.distSq,b.key);
        };
        total=U(entries.size());
        auto funded=std::min(total,cache.capacity());
        unfunded=total-funded;
        if (unfunded)
            std::nth_element(entries.begin(),entries.begin()+funded,entries.end(),before);
        U missing=0;
        for (U i=0;i<entries.size();++i) {
            const auto r=entries[i];
            exact+=r.exact;
            roots+=r.guaranteed;
            if (i>=funded) continue;
            if (cache.touch(r.key,epoch,r.exact)) exactHits+=r.exact;
            else entries[missing++]=r;
        }
        entries.resize(missing);
        auto count=core::virtualPages::grants(missing,limit,cache.capacity()-cache.size(),cache.size());
        if (count) {
            if (count<512) std::partial_sort(entries.begin(),entries.begin()+count,entries.end(),before);
            else {
                if (count<missing) std::nth_element(entries.begin(),entries.begin()+count,entries.end(),before);
                std::sort(entries.begin(),entries.begin()+count,before);
            }
        }
        for (U i=0;i<count;++i) need.push_back(entries[i].key);

        // Retired feedback always wins. Only use unspent grants and empty
        // physical slots for previously observed taps, never evict for them.
        const U spare=std::min(limit,cache.capacity()-cache.size());
        if (count<spare && !deferred.empty()) {
            const U n=std::min(spare-count,waiting);
            if (n<waiting) std::nth_element(deferred.begin(),deferred.begin()+n,deferred.end(),before);
            std::sort(deferred.begin(),deferred.begin()+n,before);
            for (U i=0;i<n;++i) {
                const auto& r=deferred[i];
                if (!cache.ready(r.key)) {
                    need.push_back(r.key);
                    ++retained;
                }
            }
            deferred.erase(deferred.begin(),deferred.begin()+n);
        }
        if (s.geology && eye.feedbackFrame && limit) {
            // Reserve room for the current funded misses. Stale taps can
            // only borrow the unused part of the bounded CPU queue.
            const U room=cache.capacity()-(missing-count);
            if (deferred.size()>room) {
                std::nth_element(deferred.begin(),deferred.begin()+room,deferred.end(),before);
                deferred.resize(room);
            }
            for (U i=count;i<missing;++i) if (entries[i].exact) {
                auto r=entries[i];
                if (!r.first) r.first=eye.feedbackFrame;
                r.last=eye.feedbackFrame;
                deferred.push_back(r);
            }
        }
        if (count<=cache.capacity()-cache.size()) return;

        // A ready intermediate level may be sharper than the bootstrap.
        // Keep its complete filter footprint while refinement is pending.
        for (const auto& r:entries) {
            if (r.key.lod>=root-1) continue;
            core::virtualPages::ancestors(r.key.lod,[root](int l){return l<root-1;},
                [](int l){return l+1;},[&](int level){
                    bool complete=true;
                    coverTaps(r.key,level,[&](Key k){complete &= cache.ready(k);});
                    if (complete) coverTaps(r.key,level,[&](Key k){cache.touch(k,epoch,true);});
                    return !complete;
                });
        }
        cache.pressure(epoch,count);
    }
    void publishedLatency(U generated,const MaterialCamera& eye) {
        for (U i=0;i<std::min(generated,U(entries.size()));++i) if (entries[i].exact) {
            ++direct;
            const auto first=entries[i].first;
            const U delay=eye.frame-(first?first:eye.feedbackFrame);
            latencySum+=delay;
            maxLatency=std::max(maxLatency,delay);
        }
    }
    U misses() const { return U(entries.size())+unfunded; }
};
} // namespace wave6

#include "material/pyramid.inl"
