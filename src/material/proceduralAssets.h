#pragma once
#include "scene/uuid.h"
#include "material/stockMinerals.h"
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
    float minimum=0, maximum=2;
};
inline constexpr Property properties[]={
    {"clusters",&Parameters::clusters,0,10}, {"jitter",&Parameters::jitter},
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

// Four independent mineral lists, in linear RGB. They are edited and saved
// as weights, never as indices into another document's color table.
inline constexpr unsigned maxMinerals=16, maxLayers=8;
struct Mineral {
    std::array<float,3> rgb{};
    float probability=1;
    bool operator==(const Mineral& b) const {return rgb==b.rgb && probability==b.probability;}
};
using Component=std::vector<Mineral>;
inline Component stockComponent(unsigned mode,unsigned component,float multiplier=1) {
    if(mode>=6 || component>=4 || !(multiplier>=0 && multiplier<=2))
        throw std::invalid_argument("Invalid legacy palette");
    Component list;
    for(const auto& item:stock::modes[mode][component])
        if(item.probability) list.push_back({stock::colors[item.index],item.probability});
    if(multiplier!=1) {
        const float total=1+(multiplier-1)*list.front().probability;
        list.front().probability*=multiplier;
        for(auto& entry:list) entry.probability/=total;
    }
    return list;
}
struct Asset {
    Id id=0;
    std::string name;
    unsigned preset=0;
    Parameters params;
    std::array<Component,4> palette;
    unsigned octaves=20;
    std::array<bool,3> deposits{true,true,true};
    auto values() const { return std::tie(id,name,preset,params,palette,octaves,deposits); }
};
struct Calibration {
    std::array<float,3> gain{1,1,1},bias{};
    bool operator==(const Calibration& b) const {return gain==b.gain && bias==b.bias;}
    bool operator!=(const Calibration& b) const {return !(*this==b);}
};
inline Asset calibrated(Asset a,const Calibration& t) {
    for(auto& list:a.palette) for(auto& m:list) for(int j=0;j<3;j++)
        m.rgb[j]=std::clamp(m.rgb[j]*t.gain[j]+t.bias[j],0.f,1.f);
    return a;
}
inline constexpr char grassUri[]="builtin://Grass";
enum class Blend : unsigned { Multiply, Overlay, Transfer, Replace, LowFrequency };
struct Assignment {
    Id id=0;
    std::string name;
    Id asset=0,field=0;
    unsigned channel=0;
    float weight=1;
    bool enabled=true,invert=false;
    std::string uri;  // Placeable asset on distribution layers only.
    bool locked=false;
    Calibration calibration;
    Id mask=0,material=0;
    Blend blend=Blend::Transfer;
    float chroma=1,luminance=0,reach=4,falloff=1;
    bool exclude=false;
    Id vegetationColor=0;
    float scaleMin=1,scaleMax=1,yawMin=0,yawMax=0;
    float slopeMin=0,slopeMax=90,elevationMin=-100000,elevationMax=100000,inheritance=1;
    float surfaceAlignment=-1; // -1 follows the asset, otherwise 0 is upright and 1 follows the normal.
    bool densityOverride=false; // Pair: premultiplied density and coverage over procedural suitability.
    // Restrict only the procedural base of this distribution. Explicit
    // direct fields and painted override contributions stay volumetric.
    bool exterior=false;
    unsigned surfaceInput=0; // Index in MaterialContext.mask
    bool surfaceNormals=false; // GBA stores the signed outward normal remapped to [0,1].
    auto values() const { return std::tie(id,name,asset,field,channel,weight,enabled,invert,uri,
        locked,calibration,mask,material,blend,chroma,luminance,reach,falloff,exclude,
        vegetationColor,scaleMin,scaleMax,yawMin,yawMax,slopeMin,slopeMax,elevationMin,elevationMax,inheritance,surfaceAlignment,densityOverride,exterior,surfaceInput,surfaceNormals); }
};
struct Stack {
    std::vector<Asset> assets;
    std::vector<Assignment> layers;
    Id fallback=0;
    std::vector<Assignment> distributions;
    std::vector<Assignment> colors;
    Calibration baseCalibration;
    bool normalize=true;
    bool voxelPlacement=false; // Existing scenes use Mountain's outdoor sampling.
    // One bounded program per stack. Surface rows accumulate its mask lanes.
    std::vector<Assignment> surfaces;
    std::string surfaceGraph="assets/materials/Mountain.isograph";
    auto values() const { return std::tie(assets,layers,fallback,distributions,colors,baseCalibration,normalize,voxelPlacement,surfaces,surfaceGraph); }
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
    for(unsigned i=0;i<4;i++) asset.palette[i]=stockComponent(index,i);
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
        if(!(value>=p.minimum && value<=p.maximum)) return false;
    }
    if(!a.octaves || a.octaves>20) return false;
    for(const auto& list:a.palette) {
        if(list.empty() || list.size()>maxMinerals) return false;
        bool present=false;
        for(const auto& item:list) {
            for(float c:item.rgb) if(!(c>=0 && c<=1)) return false;
            if(!(item.probability>=0 && item.probability<=1)) return false;
            present|=item.probability>0;
        }
        if(!present) return false;
    }
    return true;
}
inline bool valid(const Stack& stack) {
    if(stack.layers.size()>1024 || stack.assets.size()>4096) return false;
    std::set<Id> assets,rows;
    for(const auto& a:stack.assets)
        if(!valid(a) || !assets.insert(a.id).second) return false;
    if(!assets.count(stack.fallback)) return false;
    auto validTransform=[](const Calibration& t) {
        for(int i=0;i<3;i++) if(!(t.gain[i]>=0 && t.gain[i]<=8 && t.bias[i]>=-8 && t.bias[i]<=8)) return false;
        return true;
    };
    if(!validTransform(stack.baseCalibration) || stack.colors.size()>maxLayers) return false;
    auto validRow=[&](const Assignment& row) {
        return validTransform(row.calibration) && row.id && rows.insert(row.id).second && !row.name.empty() && row.name.size()<=512 &&
            row.channel<4 && row.weight>=0 && row.weight<=16;
    };
    for(const auto& row:stack.layers)
        if(!validRow(row) || !assets.count(row.asset) || !row.uri.empty()) return false;
    for(const auto& row:stack.colors)
        if(!validRow(row) || row.asset || row.weight>1 || unsigned(row.blend)>4 ||
           (row.material && !assets.count(row.material)) || !(row.chroma>=0 && row.chroma<=1 &&
           row.luminance>=0 && row.luminance<=1 && row.reach>=0 && row.reach<=256 &&
           row.falloff>=0 && row.falloff<=1)) return false;
    const auto& graph=stack.surfaceGraph;
    if(stack.surfaces.size()>maxLayers || graph.size()>4096 ||
       graph.compare(0,17,"assets/materials/")!=0 || graph.find("..")!=std::string::npos ||
       graph.find_first_of("\\:")!=std::string::npos || graph.find('\0')!=std::string::npos ||
       (std::filesystem::path(graph).extension()!=".isograph" &&
        std::filesystem::path(graph).extension()!=".isoinstance")) return false;
    for(const auto& row:stack.surfaces)
        if(!validRow(row) || row.asset || !row.uri.empty() || row.surfaceInput>1 ||
           (row.surfaceNormals && row.channel)) return false;
    if(stack.distributions.size()>1024) return false;
    for(const auto& row:stack.distributions)
        if(!validRow(row) || row.asset || !(row.scaleMin>0 && row.scaleMin<=row.scaleMax && row.scaleMax<=100 &&
            row.yawMin>=-360 && row.yawMin<=row.yawMax && row.yawMax<=360 &&
            row.slopeMin>=0 && row.slopeMin<=row.slopeMax && row.slopeMax<=180 &&
            (row.surfaceAlignment==-1 || (row.surfaceAlignment>=0 && row.surfaceAlignment<=1)) &&
            row.elevationMin>=-100000 && row.elevationMin<=row.elevationMax && row.elevationMax<=100000 &&
            row.inheritance>=0 && row.inheritance<=1) || row.uri.size()>4096 || row.uri.find('\0')!=std::string::npos) return false;
    return true;
}

// Compile sparse inclusive CDFs once, outside the per-voxel hot path.
// Keep local ordering (and separate equal-color intervals) to avoid changing
// mineral identities at existing sites when a neighboring weight is edited.
template<class Emit>
inline void forMinerals(const Component& list,Emit emit) {
    double total=0;
    for(const auto& item:list) total+=item.probability;
    double sum=0;
    for(const auto& item:list) if(item.probability>0) {
        sum+=item.probability;
        emit(item.rgb,float(sum/total));
    }
}
struct PreviewPalette {
    std::array<unsigned,4> count{};
    std::array<std::array<float,4>,4*maxMinerals> colors{};
};
inline PreviewPalette previewPalette(const Asset& asset) {
    PreviewPalette result;
    for(unsigned i=0;i<4;i++) {
        forMinerals(asset.palette[i],[&](const auto& rgb,float cdf) {
            if(result.count[i]<maxMinerals)
                result.colors[i*maxMinerals+result.count[i]++]={rgb[0],rgb[1],rgb[2],cdf};
        });
    }
    return result;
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
