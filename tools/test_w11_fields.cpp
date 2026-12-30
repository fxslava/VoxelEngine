#include "core/fieldCodec.h"
#include "compute/svo/terrainAuthoring.h"
#include "core/voxelMasks.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace core::fields;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
#define CHECK(expr) do { if(!(expr)) throw std::runtime_error(std::to_string(__LINE__) + " " #expr); } while(0)

// Little-endian bit-by-bit reader, intentionally independent of the encoder.
int bits(const uint8_t* bytes,int pos,int count) {
    int value=0;
    for(int i=0;i<count;++i) value+=((bytes[(pos+i)/8]>>((pos+i)%8))&1)<<i;
    return value;
}
float decode(const uint8_t* bytes,Format format,int i,int channel) {
    if(format==Format::R8) return bytes[i]/255.f;
    if(format==Format::R16) return bits(bytes,16*i,16)/65535.f;
    if(format==Format::RGBA8) return bytes[i*4+channel]/255.f;
    const int block=i/16;
    i%=16;
    if(format==Format::BC1) {
        auto p=bytes+8*block;
        int a=bits(p,0,16), b=bits(p,16,16), index=bits(p,32+2*i,2);
        if(channel==3) return a<=b && index==3 ? 0.f : 1.f;
        auto component=[&](int w) {
            if(channel==1) return ((w>>5)&63)/63.f;
            return ((w>>(channel ? 0 : 11))&31)/31.f;
        };
        float x=component(a), y=component(b);
        if(index<2) return index ? y : x;
        if(a<=b) return index==2 ? (x+y)/2 : 0;
        return index==2 ? (2*x+y)/3 : (x+2*y)/3;
    }
    if(format==Format::BC7) {
        auto p=bytes+16*block;
        CHECK(bits(p,0,7)==64);
        int a=2*bits(p,7+14*channel,7)+bits(p,63,1);
        int b=2*bits(p,14+14*channel,7)+bits(p,64,1);
        int j=i ? bits(p,64+i*4,4) : bits(p,65,3);
        constexpr int t[]={0,4,9,13,17,21,26,30,34,38,43,47,51,55,60,64};
        return std::round((a+(b-a)*t[j]/64.f))/255.f;
    }
    auto p=bytes+(format==Format::BC4 ? 8 : 16)*block+channel*8;
    int a=p[0], b=p[1], j=bits(p,16+3*i,3);
    if(j<2) return p[j]/255.f;
    if(a<=b && j>=6) return float(j-6);
    int steps=a>b ? 7 : 5;
    return (a+float(b-a)*(j-1)/steps)/255.f;
}
void formats() {
    struct Test { Format format; const char* name; int bytes, channels; float limit; };
    const Test tests[]={
        {Format::R8,"R8",64,1,.002f}, {Format::R16,"R16",128,1,.000008f},
        {Format::RGBA8,"RGBA8",256,4,.002f}, {Format::BC1,"BC1",32,4,.09f},
        {Format::BC4,"BC4",32,1,.04f}, {Format::BC5,"BC5",64,2,.04f},
        {Format::BC7,"BC7",64,4,.009f}};
    for(auto test:tests) {
        Desc d;
        d.format=test.format;
        CHECK(pageBytes(d.format)==uint32_t(test.bytes));
        Page input;
        for(int i=0;i<64;++i) {
            float x=float((i+7)%16)/15;
            input[i]={x,1-x,float(i/16)/4,d.format==Format::BC1 ? float(i>=32 || (i%3)!=0) : .6f};
            if(test.format==Format::R8 || test.format==Format::R16) input[i][0]=float(i)/63;
        }
        uint8_t bytes[257]{};
        bytes[test.bytes]=137;
        encodePage(d,input,bytes);
        CHECK(bytes[test.bytes]==137);
        double total=0;
        int n=0;
        for(int i=0;i<64;++i) for(int c=0;c<test.channels;++c) {
            float v=decode(bytes,d.format,i,c);
            if(d.format==Format::BC1) {
                if(c==3) CHECK(v==input[i][3]);
                if(input[i][3]==0) continue;
            }
            total+=std::abs(v-input[i][c]);
            ++n;
        }
        std::cout<<test.name<<" ramp_mae="<<total/n<<" bytes="<<test.bytes<<"\n";
        CHECK(total/n<test.limit);
    }
    Desc srgb;
    srgb.format=Format::RGBA8;
    srgb.srgb=true;
    Page p{};
    p[0]={.5f,.003f,0,.5f};
    uint8_t out[256];
    encodePage(srgb,p,out);
    CHECK(out[0]==188 && out[1]==10 && out[2]==0 && out[3]==128);
}

void storage(const fs::path& out) {
    Library db;
    Desc d;
    d.name="density";
    d.ramPages=1;
    d.diskPages=8;
    d.resolution=.5f;
    d.lod=1;
    const auto id=db.create(d);
    CHECK(id);
    std::vector<Write> edits;
    for(int i=0;i<8;++i) {
        Write w{{(i&1)-1,((i>>1)&1)-1,(i>>2)-1},{}};
        w.data.fill({(i+1)/8.f});
        edits.push_back(w);
    }
    CHECK(db.apply(id,edits));
    CHECK(db.stats(id).constants==8 && db.stats(id).diskBytes==0);
    CHECK(db.sample(id,{0,0,0})[0]==.5625f);
    CHECK(db.sample(id,{-1,-1,-1})[0]==.125f);
    CHECK(db.sample(id,{5,5,5})[0]==0);
    for(auto& edit:edits) edit.data[13][0]=.12345678f;
    CHECK(db.apply(id,edits));
    CHECK(db.stats(id).diskBytes==8*sizeof(Page) && db.stats(id).evictions>=7);
    CHECK(!db.apply(id,{{{1,1,1},edits[0].data}}));
    d=db.get(id);
    d.filter=Filter::Nearest;
    CHECK(db.update(d));
    CHECK(db.sample(id,{0,0,0})[0]==1);
    d.format=Format::BC4;
    CHECK(!db.update(d) && db.update(d,true));
    d.format=Format::BC5;
    CHECK(!db.update(d,true));
    const auto path=out/"precision.vvf";
    for(int n=0;n<4;++n) {
        CHECK(db.save(path));
        Library reopened;
        CHECK(reopened.load(path));
        db=reopened;
        CHECK(db.get(id).format==Format::BC4);
        for(auto& edit:edits) {
            Page p{};
            CHECK(db.read(id,edit.key,p) && p==edit.data);
        }
    }
    fs::resize_file(path,fs::file_size(path)-1);
    CHECK(!db.load(path) && db.stats(id).pages==8);
    const auto copy=db.duplicate(id,"density copy");
    CHECK(copy && db.remove(copy) && db.stats(id).pages==8);
    d=db.get(id);
    d.locked=true;
    CHECK(db.update(d) && !db.apply(id,edits) && !db.remove(id));
    std::cout<<"field_ram_bytes="<<db.stats(id).ramBytes<<" field_disk_bytes="<<db.stats(id).diskBytes
             <<" evictions="<<db.stats(id).evictions<<"\n";
}

void mapping() {
    using compute::svo::AlphaMask;
    for(bool world:{false,true}) {
        Library db;
        Desc desc;
        desc.name="mapping";
        desc.resolution=1;
        const Id id=db.create(desc);
        Painter tool(db);
        Brush b;
        b.radius=2;
        b.mode=Mode::Volume;
        b.mapping.world=world;
        b.mapping.offset={.5f,0};
        b.alpha=std::make_shared<AlphaMask>(AlphaMask{"ramp",2,1,{0,65535}});
        b.falloff=0;
        b.spacing=.5f;
        CHECK(tool.begin(id,b));
        Point c{.5f,.5f,.5f};
        CHECK(tool.move(c));
        CHECK(std::abs(db.sample(id,c)[0]-.5f)<1.e-5f);
        CHECK(tool.move({1.5f,.5f,.5f}) && tool.end());
        CHECK(std::abs(db.sample(id,c)[0]-(world?.75f:.625f))<1.e-5f);
        CHECK(tool.undo() && db.sample(id,c)[0]==0 && tool.redo());
    }
}

void sphericalSection() {
    const auto saved=overlay();
    for(int axis=0;axis<3;++axis) {
        Library db;
        Desc desc;
        desc.name="section";
        desc.resolution=1;
        desc.ramPages=2;
        const Id id=db.create(desc);
        Painter tool(db);
        Brush b;
        b.mode=Mode::Section;
        b.radius=3;
        b.falloff=1;
        b.value[0]=.8f;
        const Point c{.5f,.5f,.5f};
        auto sample=[&](float normal,float lateral=0) {
            Point p=c;
            p[axis]+=normal;
            p[(axis+1)%3]+=lateral;
            return db.sample(id,p)[0];
        };
        auto dab=[&](Op op) {
            overlay().axis=axis;
            overlay().plane=.5f;
            b.op=op;
            CHECK(tool.begin(id,b));
            overlay().plane=20; // the captured plane, even if changed during a stroke
            Point hit=c;
            hit[axis]=100;
            CHECK(tool.move(hit) && tool.end());
            CHECK(std::abs(sample(-1)-sample(1))<1e-6f && std::abs(sample(1)-sample(0,1))<1e-6f);
            CHECK(sample(3,1)==0 && sample(-3,1)==0);
        };
        dab(Op::Replace);
        CHECK(std::abs(sample(1)-.8f*20/27)<1e-6f && sample(2)>0 && sample(2)<sample(1));
        CHECK(tool.undo() && db.stats(id).pages==0 && tool.redo());
        const float side=sample(1);
        dab(Op::Subtract);
        CHECK(sample(1)==0);
        dab(Op::Add);
        CHECK(sample(1)==side);
        dab(Op::Smooth);
        CHECK(sample(1)>0 && sample(1)<side);
        const float smoothed=sample(1);
        dab(Op::Erase);
        CHECK(sample(1)<smoothed);
        dab(Op::Fill);
        CHECK(sample(0)==.8f && sample(-2)==.8f && sample(2)==.8f);
        overlay().plane=.5f;
        Point end=c;
        end[(axis+1)%3]+=12;
        end[axis]=-70;
        CHECK(tool.begin(id,b) && tool.move(c) && tool.move(end) && tool.end());
        for(int i=1;i<12;++i) CHECK(sample(-2,float(i))==.8f && sample(2,float(i))==.8f);
        CHECK(tool.undo() && sample(1,6)==0 && tool.redo() && sample(1,6)==.8f);
    }
    overlay()=saved;
}

void brushes() {
    Library db;
    Desc d;
    d.name="pigment";
    d.role=Role::Color;
    d.format=Format::BC7;
    d.resolution=1;
    const auto id=db.create(d);
    CHECK(id);
    Brush brush;
    brush.radius=1.5f;
    brush.mask=2;
    brush.value={.3f,.6f,.2f,1};
    brush.mode=Mode::Surface;
    Painter tool(db);
    const Point center{-.5f,.5f,.5f};
    auto stroke=[&](Op op) {
        brush.op=op;
        CHECK(tool.begin(id,brush) && tool.move(center) && tool.end());
        return db.sample(id,center)[1];
    };
    uint64_t cursor=0;
    db.changes(cursor);
    CHECK(stroke(Op::Fill)==.6f);
    auto changes=db.changes(cursor);
    CHECK(changes.size()==1 && changes[0].id==id && changes[0].lo[0]<0 && changes[0].hi[0]>0);
    CHECK(db.sample(id,center)[0]==0 && db.sample(id,{-.5f,1.5f,.5f})[1]==0);
    CHECK(tool.undo() && db.stats(id).pages==0 && tool.redo());
    CHECK(stroke(Op::Add)==1);
    CHECK(std::abs(stroke(Op::Subtract)-.4f)<1e-6f);
    CHECK(stroke(Op::Erase)==0);
    brush.mode=Mode::Section;
    overlay().axis=2;
    overlay().plane=-1.5f;
    CHECK(stroke(Op::Replace)==0 && db.sample(id,{-.5f,.5f,-1.5f})[1]==.6f);
    brush.mode=Mode::Volume;
    brush.radius=.55f;
    brush.value[1]=1;
    CHECK(stroke(Op::Replace)==1);
    float neighbor=db.sample(id,{.5f,.5f,.5f})[1];
    // The preceding spherical section also reached the negative Z neighbour.
    const float zMinus=db.sample(id,{-.5f,.5f,-.5f})[1];
    CHECK(zMinus>neighbor && neighbor>0 && std::abs(stroke(Op::Smooth)-(3*neighbor+zMinus)/6)<1.e-6f);
    brush.radius=1;
    brush.op=Op::Replace;
    CHECK(tool.begin(id,brush) && tool.move(center) && tool.move({5.5f,.5f,.5f}));
    CHECK(db.sample(id,{3.5f,.5f,.5f})[1]==1);
    tool.end(true);
    CHECK(!tool.active() && db.sample(id,{3.5f,.5f,.5f})[1]==0);
    Desc tiny=d;
    tiny.name="one page";
    tiny.diskPages=1;
    auto single=db.create(tiny);
    brush.radius=3;
    CHECK(single && tool.begin(single,brush) && !tool.move({0,0,0}));
    tool.end(true);
    CHECK(!tool.active() && !db.stats(single).pages);
    brush.radius=.9f;
    CHECK(tool.begin(single,brush) && tool.move({1.5f,1.5f,1.5f}) && tool.end());
    CHECK(db.remove(single) && tool.undo() && tool.redo());
    Desc overrideMask;
    overrideMask.name="Density";
    overrideMask.role=Role::Vegetation;
    overrideMask.fallback[0]=.5f;
    db.changes(cursor);
    auto mask=db.create(overrideMask);
    CHECK(mask && db.changes(cursor).empty());
    brush.mask=1;
    CHECK(tool.begin(mask,brush) && tool.move(center) && tool.end());
    changes=db.changes(cursor);
    CHECK(changes.size()==1 && changes[0].lo[0]>-4 && changes[0].hi[0]<4);
    brush.mask=2;
    std::vector<double> times;
    brush.radius=4;
    for(int i=0;i<200;++i) {
        brush.value[1]=(i&1) ? .65f : .45f;
        auto start=Clock::now();
        stroke(Op::Replace);
        times.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
    }
    std::sort(times.begin(),times.end());
    std::cout<<"CPU 200 one-dab volume gestures radius=4 cells p50_us="<<times[99]
             <<" p95_us="<<times[189]<<" max_us="<<times.back()<<"\n";
}

void demo(const fs::path& out) {
    CHECK(mountainDemo({-105.47f,30.58f,19.53f}));
    auto& db=library();
    CHECK(db.list().size()==2);
    auto id=overlay().selected;
    const Point vein{-105.07f,26.68f,19.53f};
    auto tint=db.sample(id,vein);
    CHECK(tint[1]>.6f && tint[3]>.9f);
    CHECK(painter().undo() && db.sample(id,vein)!=tint && painter().redo());
    CHECK(db.sample(id,vein)==tint && db.save(out/"demo.vvf"));
    Library reopened;
    CHECK(reopened.load(out/"demo.vvf"));
    for(auto d:db.list()) {
        d.ramPages=1;
        CHECK(reopened.update(d));
        for(auto& row:db.directory(d.id)) {
            Page a,b;
            CHECK(db.read(d.id,row.key,a) && reopened.read(d.id,row.key,b) && a==b);
        }
        CHECK(reopened.stats(d.id).evictions>0);
        std::cout<<d.name<<" pages="<<db.stats(d.id).pages<<" evictions="<<reopened.stats(d.id).evictions<<"\n";
    }
    CHECK(reopened.sample(id,vein)==tint);
}

// Independently reconstruct the Wave 11.1 scripted gesture, then compare
// editable page values in the actual DX12 Save As after excavation.
void checkSectionSnapshot(const fs::path& snapshot) {
    auto& expected=library(); // initialized by demo()
    const auto id=overlay().selected;
    Brush brush;
    brush.mode=Mode::Section;
    brush.radius=2.4f;
    brush.spacing=.22f;
    brush.falloff=.75f;
    brush.strength=.85f;
    brush.value={.49f,.08f,.82f,1};
    CHECK(painter().begin(id,brush));
    const Point path[]={{-112,26,0},{-108,27,0},{-103,26,0},{-99,27,0}};
    for(auto p:path) CHECK(painter().move(p));
    CHECK(painter().end());
    Library actual;
    CHECK(actual.load(snapshot));
    CHECK(actual.list().size()==expected.list().size());
    for(const auto& d:expected.list()) {
        CHECK(expected.directory(d.id).size()==actual.directory(d.id).size());
        for(const auto& entry:expected.directory(d.id)) {
            Page a,b;
            CHECK(expected.read(d.id,entry.key,a) && actual.read(d.id,entry.key,b) && a==b);
        }
        std::cout<<"DX12 snapshot "<<d.name<<" matched_pages="<<actual.directory(d.id).size()<<"\n";
    }
}

// Read the complete migrated legacy index using the shipped reader. Compare
// support and attachment at each key with its uncompressed reference.
void migration(const fs::path& root) {
    for(bool color:{false,true}) for(int lod:{2,3}) {
        core::masks::Store encoded,reference;
        const auto stem=std::string(color?"Mountain.Color.L":"Mountain.L")+std::to_string(lod);
        auto open=[&](auto& store,std::string suffix) {
            auto path=root/(stem+suffix+(color?".vvc":".vvm"));
            return color ? store.openColor(path,4) : store.open(path,4);
        };
        CHECK(open(encoded,"") && open(reference,".rgba8"));
        CHECK(encoded.index().size()==reference.index().size() && !encoded.index().empty());
        for(auto& row:encoded.index()) {
            core::masks::Page a,b;
            CHECK(encoded.read(row.key,a) && reference.read(row.key,b));
            CHECK(a.support==b.support && !std::memcmp(a.height,b.height,sizeof(a.height)));
        }
        CHECK(encoded.stats().evictions && !encoded.stats().errors && !reference.stats().errors);
        std::cout<<stem<<" checked_pages="<<encoded.index().size()<<"\n";
    }
}
}
int main(int argc,char** argv) try {
    CHECK(argc>=2 && argc<=4);
    formats();
    storage(argv[1]);
    mapping();
    sphericalSection();
    brushes();
    demo(argv[1]);
    if(argc>=3) migration(argv[2]);
    if(argc==4) checkSectionSnapshot(argv[3]);
    std::cout<<"PASS\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"FAIL line "<<e.what()<<"\n";
    return 1;
}
