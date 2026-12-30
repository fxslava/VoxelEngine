// Standalone, no renderer or graphics device required. Compile together
// with src/core/fields.cpp and /I src under C++17 or later.
#include "material/geologySource.h"
#include <iostream>

#define CHECK(condition) do { if(!(condition)) throw std::runtime_error(#condition); } while(false)

int main() try {
    using namespace core::fields;
    namespace pm=isolith::materials;
    auto& db=library();
    Desc ridge;
    ridge.name="Ridge";
    geology::assign(ridge,1);
    auto id=db.create(ridge);
    Write dab{};
    dab.key={-3,1,7};
    dab.data[51][0]=1;
    CHECK(id && db.apply(id,{dab}));

    Write distant=dab;
    distant.key.x=300;
    CHECK(db.apply(id,{distant}));
    wave6::Settings settings;
    wave6::GeologySource src;
    const auto original=pm::migrate(geology::bindings(db));
    pm::replaceDocument(original);
    src.sync(settings);
    const auto revision=settings.source;
    CHECK(!src.stack.active() && !src.words[16]);

    auto stack=original;
    stack.assets[5].params.fractures=1.5f;
    pm::publish(stack);
    stack.assets[5].params.fractures=.25f;
    pm::publish(stack);
    const auto before=src.generation;
    src.sync(settings);
    const auto& tail=src.stack.words;
    CHECK(src.generation==before+1 && src.regions.size()==2);
    CHECK(src.regions.at(0)[3]<src.regions.at(1)[0]);
    CHECK(src.words[16]==src.words.size() && tail.at(0)==1);
    constexpr size_t fallback=4,first=fallback+32,second=first+32,third=second+32;
    CHECK(tail.at(first+4)==0x3e800000 && tail.at(first+19)==5);
    CHECK(!tail.at(first+28) && !tail.at(first+29));
    src.sync(settings);
    CHECK(src.generation==before+1 && src.regions.empty());
    stack.assets[2].name="Unused";
    pm::publish(stack);
    src.sync(settings);
    CHECK(src.regions.empty());

    Desc mask;
    mask.name="RGBA";
    mask.role=Role::Color;
    mask.format=Format::RGBA8;
    mask.filter=Filter::Nearest;
    auto rgba=db.create(mask);
    dab.data[51]={1.f,0.f,.5f,1.f};
    CHECK(rgba && db.apply(rgba,{dab}));
    src.sync(settings);
    CHECK(src.regions.empty());
    stack.layers.push_back({2,"Blue",6,rgba,2,.75f,true,false});
    stack.layers.push_back({3,"Alpha",6,rgba,3,1,true,true});
    pm::publish(stack);
    src.sync(settings);
    CHECK(tail.at(0)==3);
    CHECK(tail.at(first+20)==tail.at(second+20) && tail.at(first+20)==tail.at(third+20));
    CHECK((tail.at(first+20)&255)==7 && tail.at(first+24)==20);
    const auto firstCDF=tail.at(2)+2*(tail.at(first+20)>>8);
    CHECK(tail.at(firstCDF+2*6+1)==0x3f800000);
    const auto colorAddress=tail.at(1)+4*tail.at(firstCDF);
    float red=0;
    std::memcpy(&red,&tail.at(colorAddress),4);
    CHECK(red==stack.assets[5].palette[0][0].rgb[0]);
    const auto header=tail.at(second+28);
    CHECK(header && header==tail.at(third+28));
    CHECK(!tail.at(header+5) && tail.at(second+29)==2 && tail.at(third+29)==3);
    CHECK(tail.at(second+30)==0x3f400000 && !tail.at(second+31) && tail.at(third+31));
    const auto bucket=header+12+4*((uint32_t(-3)*73856093u ^ 19349663u ^ 7u*83492791u)&tail.at(header+4));
    const auto address=tail.at(bucket+3);
    CHECK(address && tail.at(address+51)==0xff8000ff);
    dab.data[51][2]=1;
    CHECK(db.apply(rgba,{dab}));
    src.sync(settings);
    CHECK(tail.at(address+51)==0xffff00ff && src.regions.size()==1);

    stack.assets[5].params.sediment=2;
    pm::publish(stack);
    src.sync(settings);
    for(auto offset:{first,second,third}) CHECK(tail.at(offset+7)==0x40000000);
    CHECK(settings.source==revision && !src.regions.empty());
    stack.layers[1].enabled=false;
    stack.layers[2].field=0;
    pm::publish(stack);
    src.sync(settings);
    CHECK(tail.at(0)==1 && tail.at(1)==second && tail.size()>tail.at(2));

    auto oversized=stack;
    for(unsigned i=4;i<14;++i) oversized.layers.push_back({i,"Reuse",6,id});
    pm::publish(oversized);
    src.sync(settings);
    CHECK(tail.at(0)==8 && tail.at(1)==4+9*32);
    pm::publish(stack);
    src.sync(settings);
    stack.assets[5].palette[0][0].rgb[0]=.62f;
    stack.assets[5].octaves=9;
    pm::publish(stack);
    src.sync(settings);
    CHECK(src.regions.size()==2 && tail.at(first+24)==9);
    stack.layers.clear();
    stack.fallback=6;
    pm::publish(stack);
    src.sync(settings);
    CHECK(!tail.at(0) && tail.at(fallback+19)==5 && tail.at(1)==first && tail.size()>tail.at(2));
    CHECK(src.regions.size()==1 && src.regions[0][0]<-1e10f);
    pm::publish(original);
    src.sync(settings);
    CHECK(!src.stack.active() && !src.words[16] && settings.source==revision);
    std::cout<<"PASS: unmodified migration, revision coalescing, RGBA masks, shared assets, fallback and undo\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"FAIL: "<<e.what()<<'\n';
    return 1;
}
