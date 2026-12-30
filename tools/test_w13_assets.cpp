#include "material/proceduralAssetIO.h"
#include "material/compiledMinerals.h"
#include <iostream>
#include <limits>
#include <stdexcept>

namespace m=isolith::materials;
namespace fs=std::filesystem;
static void verify(bool present,int line) {
    if(!present) throw std::runtime_error("Procedural material assertion failed at "+std::to_string(line));
}
#define check(expr) verify((expr),__LINE__)
template<typename F> void reject(F attempt) {
    try { attempt(); }
    catch(const std::exception&) { return; }
    throw std::runtime_error("Invalid material accepted");
}
int main(int argc,char** argv) try {
    if(argc!=2) return 2;
    const auto root=fs::path(argv[1]);
    if(!fs::create_directories(root/"materials")) return 2;
    auto stack=m::migrate({101,102,103,104},true);
    check(stack.assets.size()==6 && stack.layers.size()==4 && stack.fallback==1);
    check(stack.layers.front().asset==6 && m::migrate({101},false).layers.front().asset==2);
    check(m::valid(m::migrate()) && m::migrate().layers.empty());
    auto granite=m::preset(5);
    granite.name="Granite / split";
    granite.id=m::newId();
    granite.params.fractures=1.5f;
    granite.params.stratification=.625f;
    granite.params.sediment=.25f;
    auto legacy=m::io::encode(granite);
    legacy["version"]=1;
    legacy["palette"]={5,5,5,3};
    legacy["probability"]={1.f,.375f,0.f,1.f};
    legacy.erase("octaves");
    auto imported=m::io::decode(legacy);
    check(imported.palette[3]==m::preset(3).palette[3]);
    const auto sample=m::previewPalette(imported);
    check(sample.count[2]==6 && sample.colors[32][0]==granite.palette[2][1].rgb[0]);
    check(std::abs(sample.colors[16][3]-.18f*.375f/(1-.18f*.625f))<.000001f);
    legacy["probability"][0]=3;
    reject([&]{m::io::decode(legacy);});
    granite.id=m::newId(); // A second library entry, distinct from the imported asset.
    granite.octaves=12;
    granite.palette[3]=imported.palette[3];
    granite.palette[1][0].probability=.375f;
    granite.palette[0][0].rgb={.234f,.124f,.078f};
    const auto saved=m::io::encode(granite);
    check(saved.size()==9 && saved.at("deposits")==granite.deposits && saved.at("version")==2 && !saved.contains("layers") &&
          !saved.contains("field") && !saved.contains("probability"));
    m::CompiledMinerals runtime;
    auto spans=runtime.add(imported);
    const auto count=runtime.cdf.size();
    check(runtime.add(imported)==spans && runtime.cdf.size()==count);
    check((spans[2]&255)==6 && runtime.colors.size()==13);
    const auto more=runtime.add(granite);
    check(runtime.colors.size()==14);
    check(runtime.cdf.at(spans[0]>>8).color!=runtime.cdf.at(more[0]>>8).color);
    check(runtime.cdf.at(spans[1]>>8).color==runtime.cdf.at(more[1]>>8).color);
    check(runtime.cdf.at((more[3]>>8)+(more[3]&255)-1).cumulative==1);
    auto invalidPalette=granite;
    for(auto& color:invalidPalette.palette[1]) color.probability=0;
    check(!m::valid(invalidPalette));
    invalidPalette.palette[1].resize(m::maxMinerals+1);
    check(!m::valid(invalidPalette));
    auto legacyStack=m::io::encode(stack);
    legacyStack["version"]=1;
    legacyStack.erase("distributions");
    check(m::io::readStack(legacyStack,{})==stack);
    stack.distributions.push_back({m::newId(),"Forest",0,103,0,.4f,true,false,"technical://cube"});
    auto previous=m::io::encode(stack);
    previous.erase("voxelPlacement");
    for(const char* key:{"vegetationColor","scale","yaw","slope","elevation","inheritance","surfaceAlignment"})
        previous["distributions"][0].erase(key);
    check(m::io::readStack(previous,{})==stack);
    auto& forest=stack.distributions.front();
    forest.uri="dist://wild";
    forest.vegetationColor=999;
    forest.scaleMin=.3f; forest.scaleMax=1.5f;
    forest.yawMin=-170; forest.yawMax=90;
    stack.voxelPlacement=true;
    forest.surfaceAlignment=.75f;
    forest.slopeMin=115; forest.slopeMax=180;
    forest.elevationMin=-12; forest.elevationMax=230;
    forest.inheritance=.7f;
    auto malformed=m::io::encode(stack);
    malformed["distributions"][0]["surfaceAlignment"]=-.5;
    reject([&]{m::io::readStack(malformed,{});});
    malformed["distributions"][0]["surfaceAlignment"]=1.01;
    reject([&]{m::io::readStack(malformed,{});});
    malformed["distributions"][0]["surfaceAlignment"]=1;
    malformed["distributions"][0]["slope"]={0,181};
    reject([&]{m::io::readStack(malformed,{});});
    malformed["distributions"][0]["slope"]={8};
    reject([&]{m::io::readStack(malformed,{});});
    stack.assets.push_back(granite);
    stack.layers[0].asset=stack.layers[1].asset=granite.id;
    stack.layers.push_back({m::newId(),"Reuse",granite.id,101,2,.75f,true,true});
    const auto scene=root/"saved.scene";
    const auto file=root/"materials"/"granite.isomat";
    m::saveAsset(file,m::preset(5));
    m::saveAsset(file,granite);
    check(m::loadAsset(file)==granite);
    auto embedded=m::io::encode(stack);
    check(m::io::readStack(embedded,scene)==stack);
    auto external=embedded;
    auto& import=external["assets"].back();
    import={{"id",core::uuidToString(granite.id)},{"ref","materials/granite.isomat"}};
    check(m::io::readStack(external,scene)==stack);
    import["id"]=core::uuidToString(m::newId());
    reject([&]{m::io::readStack(external,scene);});
    import["ref"]="../escape.isomat";
    reject([&]{m::io::readStack(external,scene);});
    m::replaceDocument(stack);
    const auto revision=m::revision(),document=m::document();
    auto without=stack;
    without.layers.clear();
    m::publish(without);
    check(m::revision()==revision+1 && m::document()==document && m::current()==without);
    m::publish(stack);
    check(m::revision()==revision+2 && m::current()==stack);
    auto invalid=stack;
    invalid.assets.back().params.noiseScale=std::numeric_limits<float>::quiet_NaN();
    reject([&]{m::publish(invalid);});
    reject([&]{m::saveAsset(file,invalid.assets.back());});
    check(m::loadAsset(file)==granite && m::current()==stack && m::revision()==revision+2);
    invalid=stack;
    invalid.layers.push_back(stack.layers.front());
    check(!m::valid(invalid));
    embedded["layers"][0]["asset"]="ffffffffffffffff";
    reject([&]{m::io::readStack(embedded,scene);});
    embedded["version"]=3;
    reject([&]{m::io::readStack(embedded,scene);});
    m::replaceDocument(m::migrate());
    check(m::document()==document+1 && m::current().layers.empty());
    std::cout<<"Asset migration, file and stack round trips, shared assignments, revisions and invalid-input checks passed.\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
