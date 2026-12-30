#pragma once
#include "scene/uuid.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// The material stack belongs to the terrain document, independent of the
// rendering variant. Scalar values multiply the accepted preset constants.
namespace isolith::materials {
using Id=uint64_t;
struct Parameters {
    float clusters=1, jitter=1, rockScale=1, angularity=1;
    float fractures=1, stratification=1, scree=1, sediment=1;
    float gravelScale=1, gravelShape=1, roundness=1, sand=1, fineDetail=1;
    float noiseScale=1, persistence=1, height=1, normals=1, ao=1, aoRadius=1;
};

struct Property {
    const char* key;
    float Parameters::*member;
    float minimum=0;
};
inline constexpr Property properties[]={
    {"clusters",&Parameters::clusters}, {"jitter",&Parameters::jitter},
    {"rockScale",&Parameters::rockScale,.25f}, {"angularity",&Parameters::angularity},
    {"fractures",&Parameters::fractures}, {"stratification",&Parameters::stratification},
    {"scree",&Parameters::scree}, {"sediment",&Parameters::sediment},
    {"gravelScale",&Parameters::gravelScale,.25f}, {"gravelShape",&Parameters::gravelShape},
    {"roundness",&Parameters::roundness}, {"sand",&Parameters::sand},
    {"fineDetail",&Parameters::fineDetail}, {"noiseScale",&Parameters::noiseScale,.25f},
    {"persistence",&Parameters::persistence}, {"height",&Parameters::height},
    {"normals",&Parameters::normals}, {"ao",&Parameters::ao}, {"aoRadius",&Parameters::aoRadius}
};
inline bool operator==(const Parameters& a,const Parameters& b) {
    for(auto p:properties) if(a.*p.member!=b.*p.member) return false;
    return true;
}
inline bool operator!=(const Parameters& a,const Parameters& b) { return !(a==b); }

struct Asset {
    Id id=0;
    std::string name;
    unsigned preset=0;
    Parameters params;
    std::array<unsigned,4> palette{};
    std::array<float,4> probability{1,1,1,1};
    auto values() const { return std::tie(id,name,preset,params,palette,probability); }
};
struct Assignment {
    Id id=0;
    std::string name;
    Id asset=0,field=0;
    unsigned channel=0;
    float weight=1;
    bool enabled=true,invert=false;
    auto values() const { return std::tie(id,name,asset,field,channel,weight,enabled,invert); }
};
struct Stack {
    std::vector<Asset> assets;
    std::vector<Assignment> layers;
    Id fallback=0;
    auto values() const { return std::tie(assets,layers,fallback); }
};
inline bool operator==(const Asset& a,const Asset& b) {return a.values()==b.values();}
inline bool operator!=(const Asset& a,const Asset& b) {return !(a==b);}
inline bool operator==(const Assignment& a,const Assignment& b) {return a.values()==b.values();}
inline bool operator!=(const Assignment& a,const Assignment& b) {return !(a==b);}
inline bool operator==(const Stack& a,const Stack& b) {return a.values()==b.values();}
inline bool operator!=(const Stack& a,const Stack& b) {return !(a==b);}

inline Id newId() { return core::makeUUID(); }
inline Asset preset(unsigned index) {
    constexpr const char* names[]={"Bedrock","Sandstone","Talus","Sand","Rounded gravel","Reddish Granite"};
    if(index>=6) throw std::invalid_argument("Unknown geological preset");
    Asset asset;
    asset.id=index+1;
    asset.name=names[index];
    asset.preset=index;
    asset.palette.fill(index);
    return asset;
}
inline const Asset* find(const Stack& stack,Id id) {
    for(const auto& a:stack.assets) if(a.id==id) return &a;
    return nullptr;
}
inline bool valid(const Asset& a) {
    if(!a.id || a.name.empty() || a.name.size()>512 || a.preset>=6) return false;
    for(auto p:properties) {
        const float value=a.params.*p.member;
        if(!(value>=p.minimum && value<=2)) return false;
    }
    for(auto p:a.palette) if(p>=6) return false;
    for(float p:a.probability) if(!(p>=0 && p<=2)) return false;
    return true;
}
inline bool valid(const Stack& stack) {
    if(stack.layers.size()>1024 || stack.assets.size()>4096) return false;
    std::set<Id> assets,rows;
    for(const auto& a:stack.assets)
        if(!valid(a) || !assets.insert(a.id).second) return false;
    if(!assets.count(stack.fallback)) return false;
    for(const auto& row:stack.layers)
        if(!row.id || !rows.insert(row.id).second || !assets.count(row.asset) ||
           row.name.empty() || row.name.size()>512 || row.channel>=4 ||
           !(row.weight>=0 && row.weight<=16)) return false;
    return true;
}

// Legacy tag bindings map directly to the four accepted mask lanes. No
// new fields are created for the residual bedrock or an absent lane.
inline Stack migrate(const std::array<Id,4>& bound={},bool granite=true) {
    Stack result;
    for(unsigned i=0;i<6;i++) result.assets.push_back(preset(i));
    result.fallback=result.assets.front().id;
    for(unsigned i=0;i<4;i++) {
        if(!bound[i]) continue;
        const auto& a=result.assets[i==0 && granite?5:i+1];
        result.layers.push_back({i+1,a.name,a.id,bound[i]});
    }
    return result;
}

// Only the editor/render thread publishes. File workers parse candidates
// off-thread, with no access to the active document or its history.
namespace detail {
struct State {
    Stack stack=migrate();
    uint64_t revision=1,document=1;
};
inline State& state() {static State state; return state;}
}
inline const Stack& current() {return detail::state().stack;}
inline uint64_t revision() {return detail::state().revision;}
inline uint64_t document() {return detail::state().document;}
inline void publish(Stack stack) {
    if(!valid(stack)) throw std::invalid_argument("Invalid procedural material or assignment");
    auto& state=detail::state();
    state.stack=std::move(stack);
    ++state.revision;
}
inline void replaceDocument(Stack stack) {
    publish(std::move(stack));
    ++detail::state().document;
}

inline void saveAsset(const std::filesystem::path&,const Asset&);
inline Asset loadAsset(const std::filesystem::path&);
}


// Headless source-packing checks use only the model and have no JSON include path.
#if __has_include(<nlohmann/json.hpp>)
#include "material/proceduralAssetIO.h"
#endif
