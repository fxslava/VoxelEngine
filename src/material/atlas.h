#pragma once
#include "contract.h"
#include <DirectXPackedVector.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <list>
#include <unordered_map>
#include <stdexcept>
#include <tuple>

namespace wave6 {
inline U mix(U v) { v ^= v>>16; v*=0x7feb352du; v^=v>>15; v*=0x846ca68bu; return v^(v>>16); }
struct Hash {
    U operator()(Key k) const { return mix(U(k.x)*73856093u ^ U(k.y)*19349663u ^ U(k.z)*83492791u ^ U(k.lod)*2654435761u); }
};
inline int divFloor(int p,int n) { return p/n - (p%n<0); }
struct Ticket { U slot, generation; };
class Cache {
    struct Node { Key key; U gen=0; uint64_t use=0; bool ready=false; };
    std::vector<Node> nodes;
    std::list<U> lru;
    std::vector<std::list<U>::iterator> links;
    std::unordered_map<Key,U,Hash> map;
public:
    // Diagnostics observe ownership only. An allocation still needs publish().
    using Observer = void(*)(const char*, Key, U, U);
    Observer observe = nullptr;
    explicit Cache(U capacity):nodes(capacity),links(capacity){ clear(); }
    void clear(){
        map.clear(); lru.clear();
        for(U i=0;i<nodes.size();++i) {
            if(observe && nodes[i].use) observe("reset",nodes[i].key,i,nodes[i].gen);
            ++nodes[i].gen; nodes[i].use=0; nodes[i].ready=false;
            links[i]=lru.insert(lru.end(),i);
        }
    }
    U capacity()const{return U(nodes.size());}
    U size()const{return U(map.size());}
    Ticket find(Key k,uint64_t epoch) {
        auto it=map.find(k);
        if(it==map.end())return {~0u,0};
        U s=it->second;
        nodes[s].use=epoch;
        lru.splice(lru.end(),lru,links[s]);
        return {s,nodes[s].gen};
    }
    Ticket reserve(Key k,uint64_t epoch) {
        // Only the oldest unpinned slot can be reused. GPU consumers retire
        // in direct queue order, host input is copied to a fenced frame ring.
        U s=lru.front(); auto& n=nodes[s];
        if(n.use==epoch) {
            if(observe) observe("pinned",k,s,n.gen);
            return {~0u,0};
        }
        if(n.use) {
            if(observe) observe("evict",n.key,s,n.gen);
            map.erase(n.key);
        }
        n={k,n.gen+1,epoch,false}; map[k]=s;
        if(observe) observe("reserve",k,s,n.gen);
        return find(k,epoch);
    }
    bool publish(Ticket t) {
        if(t.slot>=nodes.size() || nodes[t.slot].gen!=t.generation)return false;
        nodes[t.slot].ready=true;return true;
    }
    template<class F> void resident(F&& f)const{
        for(auto& [key,slot]:map) if(nodes[slot].ready)f(key,slot);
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
    std::vector<Job> jobs;
    std::vector<Update> updates;
    std::vector<uint16_t> features;
    std::vector<U> preview;
    explicit Atlas(U bricks=65536,U pages=1024):surface(pages),solid(pages),decoded(bricks),preview(bricks){}
    void observeResidency(Cache::Observer surfaceEvents, Cache::Observer solidEvents, Cache::Observer decodedEvents) {
        surface.observe=surfaceEvents;
        solid.observe=solidEvents;
        decoded.observe=decodedEvents;
    }
    bool configure(const Settings& s) {
        if(s.lod<5||s.lod>7||(s.components!=32&&s.components!=256)||!(s.step>0))throw std::invalid_argument("Wave6 layout");
        bool changed=!stride || std::tie(s.scene,s.source,s.field,s.lod,s.components,s.seed,s.ox,s.oy,s.oz,s.step)!=
            std::tie(prev.scene,prev.source,prev.field,prev.lod,prev.components,prev.seed,prev.ox,prev.oy,prev.oz,prev.step);
        if(changed){
            load(s);stride=s.components;
            features.resize((surface.capacity()*16+solid.capacity()*64)*stride);
            surface.clear();solid.clear();
        }
        bool reset=changed || s.gain!=prev.gain;
        if(reset)decoded.clear();
        // Geometry edits change the feedback support. Intrinsic samples have
        // no live density dependency. The renderer applies the current normal.
        prev=s; return reset;
    }
    Batch plan(const std::vector<Key>& demand, Settings& s, U limit){
        configure(s); ++epoch;
        jobs.clear();updates.clear();tickets.clear();
        s.requested=U(demand.size());s.hits=0;
        std::vector<Key> need;
        for(auto k:demand) {
            if(decoded.find(k,epoch).slot!=~0u)++s.hits;
            else if(s.decode && need.size()<limit)need.push_back(k);
        }
        for(auto k:need){
            if(k.lod<-4||k.lod>3)continue;
            int n=1<<(s.lod-k.lod-2);
            int x=divFloor(k.x,n),y=divFloor(k.y,n),z=divFloor(k.z,n);
            Job j{};j.key=k;j.seed=s.seed;j.latentLod=s.lod;j.components=stride;
            j.ox=s.ox;j.oy=s.oy;j.oz=s.oz;j.step=s.step;j.gain=s.gain;j.layer=1;
            j.flags=side&&x>=0&&z>=0&&x<int(side)-1&&z<int(side)-1;
            bool valid=true;
            for(int i=0;i<4;++i) valid&=(j.surface[i]=vectorAt(x+(i&1),0,z+(i>>1),true))!=~0u;
            for(int i=0;i<8;++i) valid&=(j.solid[i]=vectorAt(x+(i&1),y+((i>>1)&1),z+(i>>2),false))!=~0u;
            if(!valid)break;
            auto t=decoded.reserve(k,epoch);if(t.slot==~0u)break;
            j.slot=t.slot; tickets.push_back(t);jobs.push_back(j);
            auto v=features.data()+stride*(j.flags?j.surface[0]:j.solid[0]);
            U rgb=0;
            for(U i=0;i<3;i++)rgb|=U(255*std::clamp(DirectX::PackedVector::XMConvertHalfToFloat(v[8+i]),0.f,1.f))<<(8*i);
            preview[j.slot]=rgb;
        }
        s.generated=U(jobs.size());s.pending=s.requested-s.hits-s.generated;s.active=decoded.size();
        return {jobs.data(),U(jobs.size()),features.data(),U(features.size()),updates.data(),U(updates.size())};
    }
    void publish(){for(auto t:tickets)if(!decoded.publish(t))throw std::logic_error("Stale Wave 6 publication");}
};
}
