// CPU policy tests. Build standalone with /std:c++20 /EHsc /I src.
#include "material/atlas.h"
#include <iostream>
#include <array>
#include <set>

namespace {
using namespace wave6;
constexpr Key a{0,0,0,0},b{32,32,32,0},c{64,64,64,0};
void check(bool value,const char* why) {
    if(!value) throw std::runtime_error(why);
}
bool ready(const Cache& cache,Key key) {
    bool found=false;
    cache.resident([&](Key k,U){found|=k==key;});
    return found;
}
void tickets() {
    Cache cache(1);
    static std::vector<std::string> observations;
    cache.observe=[](const char* action,Key,U,U){ observations.emplace_back(action); };
    auto old=cache.reserve(a,1);
    check(!ready(cache,a),"unpublished slot visible");
    check(cache.reserve(b,1).slot==~0u,"reused pinned slot");
    auto next=cache.reserve(b,2);
    check(old.slot==next.slot && old.generation!=next.generation,"recycle ticket");
    check(!cache.publish(old) && !ready(cache,b),"late publish reused slot");
    check(cache.publish(next) && ready(cache,b),"publish");
    cache.clear();
    check(!cache.publish(next) && !ready(cache,b),"late publish after withdrawal");
    check(observations==std::vector<std::string>{"reserve","pinned","evict","reserve","reset"},
          "material ownership trace");
    std::cout<<"PASS generation guards on reuse, pin and withdrawal\n";
}
void eviction() {
    Settings s;
    Atlas tiny(2,1);
    auto batch=tiny.plan({a,b},s,2);
    check(batch.count==1 && s.pending==1,"latent pinning");
    auto initial=tiny.features;
    tiny.publish();
    batch=tiny.plan({a,b},s,2);
    check(s.hits==1 && batch.count==1 && batch.updateCount>0,"independent latent replacement");
    check(initial!=tiny.features,"expected latent slot overwrite");
    tiny.publish();
    s.decode=false;
    tiny.plan({a,b,c},s,3);
    check(s.hits==2 && !s.generated && s.pending==1 && tiny.updates.empty(),"decode freeze");
    check(ready(tiny.decoded,a) && ready(tiny.decoded,b),"freeze lost material");
    s.decode=true;
    for(int i=0;i<32;++i) {
        tiny.plan({},s,4);
        check(!s.requested && !s.generated && !s.hits && s.active==2 && tiny.updates.empty(),"empty demand");
    }
    tiny.plan({c},s,1);
    tiny.publish();
    check(!ready(tiny.decoded,a) && ready(tiny.decoded,b) && ready(tiny.decoded,c),"empty feedback changed LRU victim");
    tiny.plan({a},s,1);
    check(initial==tiny.features,"regenerated latent payload differs");
    tiny.publish();
    Atlas small(1,2);
    for(auto key:{a,b,a}) {
        check(small.plan({key},s,1).count==1,"decoded replacement");
        small.publish();
    }
    check(small.updates.empty() && ready(small.decoded,a) && !ready(small.decoded,b),"decoded eviction invalidated latent");
    std::cout<<"PASS independent forced latent/decoded replacement, freeze, regeneration, 32 empty frames and LRU victim\n";
}
void edits() {
    Settings s;
    Atlas atlas(8,16);
    auto begin=[&](){check(atlas.plan({a},s,1).count==1,"expected cold request");};
    auto cancel=[&](){
        check(atlas.configure(s),"expected material reset");
        bool rejected=false;
        try {atlas.publish();} catch (const std::logic_error&) {rejected=true;}
        check(rejected && !ready(atlas.decoded,a),"stale publication after revision");
    };
    begin();
    const auto original=atlas.features;
    auto geometry=s.geometry;
    s.gain=.45f; cancel(); begin();
    check(s.geometry==geometry && atlas.jobs.at(0).gain==s.gain && atlas.updates.empty(),"material-only edit");
    ++s.source; cancel(); begin();
    check(!atlas.updates.empty() && original==atlas.features,"source reload");
    ++s.scene; cancel(); begin();
    check(!atlas.updates.empty(),"scene switch");
    ++s.seed; cancel(); begin();
    check(original!=atlas.features,"seed ignored");
    ++s.lod; cancel(); begin();
    check(atlas.jobs.at(0).latentLod==6 && !atlas.updates.empty(),"LOD edit");
    atlas.publish();
    ++s.geometry;
    atlas.plan({a},s,1);
    check(s.hits==1 && !s.generated,"geometry-only revision invalidated geometry-independent material");
    std::cout<<"PASS late rejection on gain, source, scene, seed and LOD changes, geometry independence\n";
}
void sourceSwitch(const char* field) {
    if(!field) return;
    Settings s;
    Atlas atlas(4,4);
    auto first=atlas.plan({a},s,1);
    check(first.count==1 && !first.jobs[0].flags,"solid fixture input");
    auto solid=first.jobs[0].solid[0]*s.components;
    std::vector<uint16_t> reference(first.features+solid,first.features+solid+s.components);
    atlas.publish();
    s.decode=false;
    s.field=field; ++s.source;
    auto frozen=atlas.plan({a},s,1);
    check(!frozen.count && !ready(atlas.decoded,a) && s.pending==1,"source edit during freeze");
    s.decode=true;
    auto mountain=atlas.plan({a},s,1);
    check(mountain.count==1 && mountain.jobs[0].flags && mountain.updateCount,"source activation");
    solid=mountain.jobs[0].solid[0]*s.components;
    check(!std::equal(reference.begin(),reference.end(),mountain.features+solid),"source-dependent mineral recipe");
    auto surface=mountain.jobs[0].surface[0]*s.components;
    check(std::any_of(mountain.features+surface,mountain.features+surface+8,
                      [](uint16_t weight){return weight!=0;}),"missing palette weights");
    atlas.publish();
    auto regenerated=atlas.features;
    atlas.decoded.clear();
    auto restored=atlas.plan({a},s,1);
    check(restored.count && !restored.updateCount && regenerated==atlas.features,"lost source after decoded clear");
    atlas.publish();
    std::cout<<"PASS Mountain activation while frozen and decoded regeneration without latent updates\n";
}
void boundaries(const char* field) {
    Settings s;
    if(field) s.field=field;
    Atlas atlas(12,16);
    size_t jobs=0,samples=0;
    for(int stride:{32,256}) for(int lod:{5,6,7}) for(int l=-4;l<=3;++l) {
        s.components=stride; s.lod=lod;
        int n=1<<(lod-l-2);
        // Straddle positive/negative 4-vector page boundaries in all axes.
        for(int edge:{-4,0,4}) {
            int k=edge*n;
            Key low{k-1,k-1,k-1,l},high{k,k,k,l},stack{k,k+4*n,k,l};
            ++s.scene;
            auto batch=atlas.plan({low,high,stack},s,3);
            check(batch.count==3,"corner support admission");
            auto& m=batch.jobs[0]; auto& p=batch.jobs[1]; auto& q=batch.jobs[2];
            check(m.solid[7]==p.solid[0] && m.surface[3]==p.surface[0],"neighbor continuity");
            check(p.solid[0]!=q.solid[0] && p.surface[0]==q.surface[0],"stacked local support");
            check(p.slot!=q.slot,"stacked alias");
            check(p.flags==U(field && edge>=0) && m.flags==U(field && edge>0),"native surface bounds");
            for(U job=0;job<batch.count;++job) {
                auto& j=batch.jobs[job];
                for(int t=0;t<64;++t) {
                    auto node=[&](int brick,int shift){
                        return int(std::floor(std::ldexp(double(brick*4+((t>>shift)&3)),l-lod)));
                    };
                    int x=node(j.key.x,0), y=node(j.key.y,2), z=node(j.key.z,4);
                    for(int i=0;i<8;++i) {
                        U dx=U(x+(i&1))&3u,dy=U(y+((i>>1)&1))&3u,dz=U(z+(i>>2))&3u;
                        check(j.solid[i]%64==dx+4*dy+16*dz,"3D support");
                        check(j.surface[(i&1)+2*(i>>2)]%16==dx+4*dz,"2D support");
                    }
                    ++samples;
                }
                ++jobs;
            }
            atlas.publish();
            check(ready(atlas.decoded,low) && ready(atlas.decoded,high) && ready(atlas.decoded,stack),"stacked publication");
        }
    }
    std::cout<<"PASS address and stacked support jobs="<<jobs<<" samples="<<samples
             <<" decoded=-4..3 latent=5..7 components=32,256 Mountain="<<(field!=nullptr)<<"\n";
}
}

int main(int argc,char** argv) {
    try {
        tickets(); eviction(); edits(); if(argc>1) sourceSwitch(argv[1]); boundaries(argc>1 ? argv[1] : nullptr);
    } catch (const std::exception& e) {std::cerr<<"FAIL "<<e.what()<<"\n"; return 1;}
}
