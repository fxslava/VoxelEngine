#pragma once
#include "frontier.h"
#include <DirectXPackedVector.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <unordered_map>
#include <stdexcept>
#include <tuple>

namespace wave6 {
struct Ticket { U slot, generation; };
// Count the actual index allocation requests, including buckets and links.
// The owning cache cannot move while its allocator holds this counter.
template<class T>
struct IndexAllocator {
    using value_type=T;
    size_t* bytes;
    explicit IndexAllocator(size_t* counter):bytes(counter){}
    template<class V> IndexAllocator(const IndexAllocator<V>& other):bytes(other.bytes){}
    T* allocate(size_t n) {
        auto* p=std::allocator<T>{}.allocate(n);
        *bytes+=n*sizeof(T);
        return p;
    }
    void deallocate(T* p,size_t n) noexcept {
        *bytes-=n*sizeof(T);
        std::allocator<T>{}.deallocate(p,n);
    }
    template<class V> bool operator==(const IndexAllocator<V>& other)const noexcept { return bytes==other.bytes; }
    template<class V> bool operator!=(const IndexAllocator<V>& other)const noexcept { return !(*this==other); }
};
class Cache {
    static constexpr U invalid=~0u, blockSize=256;
    struct Node {
        Key key;
        U gen,older,newer;
        bool ready,dirty;
        uint64_t use,visible;
    };
    using Allocator=IndexAllocator<std::pair<const Key,U>>;
    using Index=std::unordered_map<Key,U,Hash,std::equal_to<Key>,Allocator>;
    size_t indexBytes=0;
    Index map;
    // Dense slot IDs grow by demand. Adding an owner never moves its
    // neighbors, rebuilds an intrusive list, or walks the configured cap.
    std::vector<std::unique_ptr<Node[]>> blocks;
    std::vector<U> victims;
    const U limit;
    U first=invalid,last=invalid,serial=0,pinned=0;
    bool ranked=false;
    Node& node(U slot) { return blocks[slot/blockSize][slot%blockSize]; }
    const Node& node(U slot)const { return blocks[slot/blockSize][slot%blockSize]; }
    void unlink(U slot) {
        const auto& n=node(slot);
        if(n.older==invalid) first=n.newer;
        else node(n.older).newer=n.newer;
        if(n.newer==invalid) last=n.older;
        else node(n.newer).older=n.older;
    }
    void append(U slot) {
        auto& n=node(slot);
        n.older=last; n.newer=invalid;
        if(last==invalid) first=slot;
        else node(last).newer=slot;
        last=slot;
    }
    void touchLast(U slot) {
        if(last==slot) return;
        unlink(slot);
        append(slot);
    }
public:
    using Observer = void(*)(const char*, Key, U, U);
    Observer observe = nullptr;
    explicit Cache(U capacity):map(Allocator{&indexBytes}),limit(capacity) {
        if(!limit) throw std::invalid_argument("Empty material cache");
    }
    Cache(const Cache&)=delete;
    Cache& operator=(const Cache&)=delete;
    void clear(){
        if(observe) for(U i=0;i<size();++i) observe("reset",node(i).key,i,node(i).gen);
        // Keep the generation serial across resets. Clearing a short-lived
        // scene cannot accidentally validate the previous scene's tickets.
        map.clear();
        blocks.clear();
        first=last=invalid;
        begin();
    }
    U capacity()const{return limit;}
    U size()const{return U(map.size());}
    size_t metadataBytes()const {
        return indexBytes+blocks.capacity()*sizeof(std::unique_ptr<Node[]>)
            +blocks.size()*blockSize*sizeof(Node)+victims.capacity()*sizeof(U);
    }
    Ticket find(Key k,uint64_t epoch) {
        auto it=map.find(k);
        if(it==map.end())return {invalid,0};
        U s=it->second;
        node(s).use=epoch;
        touchLast(s);
        return {s,node(s).gen};
    }
    U slotOf(Key k)const {
        auto i=map.find(k);
        return i!=map.end() && node(i->second).ready ? i->second : ~0u;
    }
    bool ready(Key k)const { return slotOf(k)!=~0u; }
    bool touch(Key k,uint64_t epoch,bool visible) {
        auto i=map.find(k);
        if (i==map.end()) return false;
        auto& n=node(i->second);
        if (n.use!=epoch) ++pinned;
        n.use=epoch;
        if (visible) {
            n.visible=epoch;
            touchLast(i->second);
        }
        return n.ready;
    }
    U evictions=0, refreshes=0, pressureVisits=0;
    void begin() { ranked=false; victims.clear(); pinned=evictions=refreshes=pressureVisits=0; }
    void pressure(uint64_t epoch,U grants,bool hierarchical=false) {
        ranked=true;
        const auto since=core::virtualPages::retainSince(epoch,true);
        // The control bounds candidate count by dispatch size. Hierarchical
        // modes consider all unpinned owners for dependency-safe eviction.
        auto consider=[&](U i) {
            ++pressureVisits;
            const auto& n=node(i);
            if (n.use!=epoch && (n.ready || n.dirty)) victims.push_back(i);
        };
        if(hierarchical) {
            // Ranking is total. Scan contiguous blocks instead of following
            // the entire LRU chain in last frame's camera order.
            for(U i=0,end=size();i<end;++i) consider(i);
        } else {
            const auto wanted=std::min<size_t>(size()-std::min(size(),pinned),size_t(grants)+32);
            for(U i=first;i!=invalid && victims.size()<wanted;i=node(i).newer) consider(i);
        }
        // Unpublished work is not supply. With no spare slots, prefer
        // replacing an invalidated or cold page over recent coverage.
        auto priority=[since](const Node& n) {
            return n.dirty ? 2u : unsigned(core::virtualPages::cold(n.visible,since));
        };
        auto count=std::min<size_t>(grants,victims.size());
        auto earlier=[&](U i,U j){
            const auto& a=node(i); const auto& b=node(j);
            // All funded keys pin every parent. Unfunded children must
            // leave before a ready parent, even for a short reservation.
            if(hierarchical && a.key.lod!=b.key.lod) return a.key.lod<b.key.lod;
            return core::virtualPages::evictFirst(priority(a),a.visible,a.key,
                                                  priority(b),b.visible,b.key);
        };
        if(hierarchical) {
            if(count<victims.size())
                std::nth_element(victims.begin(),victims.begin()+count,victims.end(),earlier);
            std::sort(victims.begin(),victims.begin()+count,earlier);
        } else std::partial_sort(victims.begin(),victims.begin()+count,victims.end(),earlier);
        victims.resize(count);
        std::reverse(victims.begin(),victims.end());
    }
    U invalidate(const Settings& s, std::vector<Key>& withdrawn, bool hierarchical=false) {
        U count=0;
        auto mark=[&](Key key,U slot) {
            auto& n=node(slot);
            if (n.ready) withdrawn.push_back(key);
            n.ready=false; n.dirty=true; n.gen=++serial; ++count;
            if (first!=slot) {
                unlink(slot);
                n.older=invalid; n.newer=first;
                node(first).older=slot;
                first=slot;
            }
            if (observe) observe("dirty",key,slot,n.gen);
        };
        core::virtualPages::refresh(map,[&](Key key) {
            return std::any_of(s.dirty.begin(),s.dirty.end(),[&](const auto& region) {
                return overlaps(key,s,region);
            });
        },mark);
        // Reverse of coverTaps at a single step. A dirty parent also
        // withdraws children whose interpolation support reaches it.
        if(hierarchical) for(size_t i=0;i<withdrawn.size();++i) {
            const Key p=withdrawn[i];
            if(p.lod<=-4) continue;
            for(int z=-1;z<=1;++z) for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x) {
                const Key child{2*p.x+x,2*p.y+y,2*p.z+z,p.lod-1};
                const U slot=slotOf(child);
                if(slot!=invalid) mark(child,slot);
            }
        }
        return count;
    }
    Ticket reserve(Key k,uint64_t epoch,std::vector<Key>* removed=nullptr) {
        if (const auto i=map.find(k); i!=map.end()) {
            auto& n=node(i->second);
            if (!n.dirty) return {~0u,0};
            n.dirty=false; ++refreshes;
            if (observe) observe("refresh",k,i->second,n.gen);
            return find(k,epoch);
        }
        // Only the oldest unpinned slot can be reused. GPU consumers retire
        // in direct queue order, host input is copied to a fenced frame ring.
        U slot=size();
        if (slot==capacity()) {
            slot=first;
            if (ranked) {
                if (victims.empty()) return {invalid,0};
                slot=victims.back(); victims.pop_back();
            }
            const auto& old=node(slot);
            if(old.use==epoch) {
                if(observe) observe("pinned",k,slot,old.gen);
                return {invalid,0};
            }
            if(observe) observe("evict",old.key,slot,old.gen);
            if (removed && old.ready) removed->push_back(old.key);
            map.erase(old.key);
            unlink(slot);
            ++evictions;
        } else if (slot%blockSize==0) blocks.emplace_back(std::make_unique<Node[]>(blockSize));
        auto& n=node(slot);
        n={k,++serial,invalid,invalid,false,false,epoch,0};
        map.emplace(k,slot);
        append(slot);
        if(observe) observe("reserve",k,slot,n.gen);
        return {slot,n.gen};
    }
    bool publish(Ticket t) {
        if(t.slot>=size() || node(t.slot).gen!=t.generation || !node(t.slot).use || node(t.slot).dirty)return false;
        node(t.slot).ready=true;return true;
    }
    template<class F> void resident(F&& f)const{
        for(auto& [key,slot]:map) if(node(slot).ready)f(key,slot);
    }
};
class Atlas {
    Cache surface,solid;
    U stride=0, side=0;
    Settings prev;
    uint64_t epoch=0;
    std::vector<uint16_t> field;
    float palette[8][3]{};
    std::vector<Ticket> tickets;
    std::vector<Key> withdrawn;
    static float noise(Key k,U seed){return float(mix(Hash{}(k)^seed)>>8)*(1.f/16777216.f);}
    void load(const Settings& s){
        side=0; field.clear();
        if(s.field.empty())return;
        std::ifstream in(s.field,std::ios::binary);
        U magic=0;in.read(reinterpret_cast<char*>(&magic),4);
        in.read(reinterpret_cast<char*>(palette),sizeof palette);
        if(!in || magic!=0x31463657)throw std::runtime_error("Invalid Mountain W6F1 latent field: "+s.field);
        for(int i=5;i<s.lod;++i){int n=1+(4096>>i);in.seekg(n*n*64,std::ios::cur);}
        side=1+(4096>>s.lod);field.resize(side*side*32);
        in.read(reinterpret_cast<char*>(field.data()),field.size()*2);
        if(!in)throw std::runtime_error("Truncated W6F1 tensor");
    }
    U vectorAt(int x,int y,int z,bool flat){
        Key k{divFloor(x,4),divFloor(y,4),divFloor(z,4),prev.lod};
        auto& c=flat?surface:solid;
        auto t=c.find(k,epoch);
        U count=flat?16:64, base=flat?0:surface.capacity()*16;
        if(t.slot==~0u){
            t=c.reserve(k,epoch); if(t.slot==~0u)return ~0u;
            U first=(base+t.slot*count)*stride;
            for(U i=0;i<count;++i){
                int a=4*k.x+int(i&3), b=4*k.y+(flat?0:int((i>>2)&3)), d=4*k.z+int(i/(flat?4:16));
                auto* v=features.data()+first+i*stride;
                std::fill_n(v,stride,uint16_t(0));
                if(flat && side){
                    U j=std::clamp(a,0,int(side)-1)+side*std::clamp(d,0,int(side)-1);
                    std::copy_n(field.data()+j*32,32,v);
                    // Reconstruct from measured palette weights with a residual
                    // for spatially important hues between adjacent clusters.
                    for(int ch=0;ch<3;++ch){
                        float rgb=0;
                        for(int m=0;m<8;++m)rgb+=DirectX::PackedVector::XMConvertHalfToFloat(v[m])*palette[m][ch];
                        v[8+ch]=DirectX::PackedVector::XMConvertFloatToHalf(.32f*rgb+.68f*DirectX::PackedVector::XMConvertHalfToFloat(v[8+ch]));
                    }
                } else {
                    Key p{a,b,d,prev.lod};
                    float u=noise(p,prev.seed), f=noise(p,prev.seed+7919);
                    float rock[]={.085f+.21f*u,.065f+.18f*f,.052f+.12f*f,.48f+.37f*u,
                                  .025f+.14f*f,.26f+.63f*u,.24f+.61f*f,f};
                    if(!side) {rock[0]=.04f+.3f*u;rock[1]=.055f+.37f*f;rock[2]=.44f-.33f*u;rock[5]=.94f;}
                    for(int m=0;m<8;++m)v[8+m]=DirectX::PackedVector::XMConvertFloatToHalf(rock[m]);
                }
            }
            c.publish(t);
            if(!updates.empty() && updates.back().first+updates.back().count==first)updates.back().count+=stride*count;
            else updates.push_back({first,stride*count});
        }
        return base+t.slot*count+(U(x)&3)+4*((flat?U(z):U(y))&3)+(flat?0:16*(U(z)&3));
    }
public:
    Cache decoded;
    MaterialFrontier frontier;
    // Previously published neighbors needing halo repair. A full reset
    // discards all pages, so no dependent survivors need a repair.
    std::vector<Key> removed;
    U invalidated=0, admitted=0;
    bool hierarchical=false;
    U invalidate(Settings& s) {
        invalidated=s.dirty.empty() ? 0u : decoded.invalidate(s,withdrawn,hierarchical);
        s.dirty.clear();
        return invalidated;
    }
    std::vector<Job> jobs;
    std::vector<Update> updates;
    std::vector<uint16_t> features;
    std::vector<U> preview;
    explicit Atlas(U bricks=65536,U pages=1024):surface(pages),solid(pages),decoded(bricks){}
    // Dynamic CPU storage only. Excludes GPU pools, Upload/Readback rings,
    // serialized source bytes and the separately reported latent features.
    size_t metadataBytes()const {
        return decoded.metadataBytes()+surface.metadataBytes()+solid.metadataBytes()
            +frontier.metadataBytes()+preview.capacity()*sizeof(U)
            +jobs.capacity()*sizeof(Job)+updates.capacity()*sizeof(Update)
            +tickets.capacity()*sizeof(Ticket)+(removed.capacity()+withdrawn.capacity())*sizeof(Key);
    }
    void observeResidency(Cache::Observer surfaceEvents, Cache::Observer solidEvents, Cache::Observer decodedEvents) {
        surface.observe=surfaceEvents;
        solid.observe=solidEvents;
        decoded.observe=decodedEvents;
    }
    bool configure(const Settings& s) {
        if(s.lod<5||s.lod>7||(s.components!=32&&s.components!=256)||!(s.step>0))throw std::invalid_argument("Wave6 layout");
        if(s.geology && (s.refinement<0 || s.refinement>5))
            throw std::invalid_argument("Invalid geology refinement");
        const bool changed=!stride || rootLod(s)!=rootLod(prev) ||
            std::tie(s.scene,s.source,s.geology,s.field,s.lod,s.components,s.seed,s.ox,s.oy,s.oz,s.step)!=
            std::tie(prev.scene,prev.source,prev.geology,prev.field,prev.lod,prev.components,prev.seed,prev.ox,prev.oy,prev.oz,prev.step);
        if(changed){
            frontier.resetHistory();
            stride=s.components;
            if (s.geology) {
                // Geology has no latent input. A four-byte sentinel keeps
                // the shared raw descriptor valid across layout switches.
                side=0;
                field.clear();
                features.assign(2,0);
            } else {
                load(s);
                features.resize((surface.capacity()*16+solid.capacity()*64)*stride);
            }
            surface.clear();solid.clear();
        }
        bool reset=changed || s.gain!=prev.gain;
        if(reset)decoded.clear();
        // Geometry edits change the feedback support. Intrinsic samples have
        // no live density dependency. The renderer applies the current normal.
        prev=s; return reset;
    }
    Batch plan(const std::vector<Key>& demand, Settings& s, U limit, const MaterialCamera* eye=nullptr){
        configure(s); ++epoch;
        hierarchical=s.geology && eye && eye->scheduler;
        jobs.clear();updates.clear();tickets.clear();
        removed.swap(withdrawn);
        withdrawn.clear();
        decoded.begin();
        if (s.geology && s.geoBatch>0) limit=std::min(limit,U(s.geoBatch));
        std::vector<Key> need;
        if (eye) {
            frontier.plan(demand,s,*eye,decoded,epoch,s.decode?limit:0u,need);
            s.requested=frontier.total;
            s.hits=s.requested-frontier.misses();
        } else {
            // Ordered explicit requests used by the standalone W6 oracle.
            s.requested=0;s.hits=0;
            for(auto k:demand) {
                if(!supported(k,s)) continue;
                ++s.requested;
                if(decoded.find(k,epoch).slot!=~0u && decoded.ready(k))++s.hits;
                else if(s.decode && need.size()<limit)need.push_back(k);
            }
        }
        admitted=U(need.size());
        for(auto k:need){
            if(!supported(k,s))continue;
            Job j{};j.key=k;j.seed=s.seed;j.latentLod=s.lod;j.components=stride;
            j.ox=s.ox;j.oy=s.oy;j.oz=s.oz;j.step=s.step;j.gain=s.gain;j.layer=1;
            if (s.geology) {
                auto t=decoded.reserve(k,epoch,&removed);if(t.slot==~0u)break;
                j.slot=t.slot; tickets.push_back(t);jobs.push_back(j);
                if (j.slot>=preview.size()) preview.resize(j.slot+1);
                preview[j.slot]=0;
                continue;
            }
            // Only the latent path uses the 5..7 control grid. A refined
            // geology root may exceed that grid's LOD entirely.
            const int n=1<<(s.lod-k.lod-2);
            const int x=divFloor(k.x,n),y=divFloor(k.y,n),z=divFloor(k.z,n);
            j.flags=side&&x>=0&&z>=0&&x<int(side)-1&&z<int(side)-1;
            bool valid=true;
            for(int i=0;i<4;++i) valid&=(j.surface[i]=vectorAt(x+(i&1),0,z+(i>>1),true))!=~0u;
            for(int i=0;i<8;++i) valid&=(j.solid[i]=vectorAt(x+(i&1),y+((i>>1)&1),z+(i>>2),false))!=~0u;
            if(!valid)break;
            auto t=decoded.reserve(k,epoch,&removed);if(t.slot==~0u)break;
            j.slot=t.slot; tickets.push_back(t);jobs.push_back(j);
            auto v=features.data()+stride*(j.flags?j.surface[0]:j.solid[0]);
            U rgb=0;
            for(U i=0;i<3;i++)rgb|=U(255*std::clamp(DirectX::PackedVector::XMConvertHalfToFloat(v[8+i]),0.f,1.f))<<(8*i);
            if (j.slot>=preview.size()) preview.resize(j.slot+1);
            preview[j.slot]=rgb;
        }
        if (eye) {
            frontier.publishedLatency(U(jobs.size()),*eye);
            s.requested+=frontier.retained;
        }
        s.generated=U(jobs.size());s.pending=s.requested-s.hits-s.generated;s.active=decoded.size();
        return {jobs.data(),U(jobs.size()),features.data(),U(features.size()),updates.data(),U(updates.size())};
    }
    void publish(){for(auto t:tickets)if(!decoded.publish(t))throw std::logic_error("Stale Wave 6 publication");}
};
}
