#include "core/geologyFields.h"
#include <iostream>
#include <stdexcept>
using namespace core::fields;

#define CHECK(test) do { if(!(test)) throw std::runtime_error(#test); } while(false)

int main(int argc,char** argv) try {
    CHECK(argc==3);
    Library db;
    CHECK(geology::loadSeed(db,argv[1]));
    auto ids=geology::bindings(db);
    const auto ridge=ids[0];
    CHECK(db.get(ridge).name=="Reddish Granite / ridge");
    uint64_t cursor=0;
    CHECK(!db.changes(cursor).empty());
    uint64_t pages=0, active=0;
    for(auto id:ids) {
        const auto desc=db.get(id);
        CHECK(desc.role==Role::Scalar && desc.pitch()==geology::pitch);
        CHECK(db.sample(id,{0,-30,0})==Value{});
        CHECK(db.sample(id,{-100,-60,10})==Value{});
        for(const auto& entry:db.directory(id)) {
            Page page;
            CHECK(db.read(id,entry.key,page));
            ++pages;
            bool found=false;
            for(int i=0;i<64;++i) {
                const auto& v=page[i];
                CHECK(!v[1] && !v[2] && !v[3]);
                if(!v[0]) continue;
                ++active;
                if(!found) {
                    const auto k=entry.key;
                    Point p{desc.origin[0]+(4*k.x+i%4+.5f)*desc.pitch(),
                            desc.origin[1]+(4*k.y+i/16+.5f)*desc.pitch(),
                            desc.origin[2]+(4*k.z+(i/4)%4+.5f)*desc.pitch()};
                    CHECK(db.sample(id,p)==v);
                    found=true;
                }
            }
            CHECK(found);
        }
    }
    std::cout << pages << " pages and " << active << " nonzero cells, sampled all page owners\n";
    auto d=db.get(ridge);
    d.name="Interior rock";
    CHECK(db.update(d) && geology::bindings(db)==ids);
    d.visible=false;
    CHECK(db.update(d) && !geology::bindings(db)[0]);
    d.visible=true;
    CHECK(db.update(d) && geology::bindings(db)==ids);
    Desc grass;
    grass.name="Existing vegetation";
    grass.role=Role::Vegetation;
    grass.fallback[0]=.5f;
    const auto plant=db.create(grass);
    CHECK(plant && !geology::loadSeed(db,argv[1]));
    CHECK(geology::bindings(db)==ids);
    db.changes(cursor);
    // Cross both X and Z page boundaries in the mountain interior.
    Painter painter(db);
    Brush brush;
    brush.mode=Mode::Volume;
    brush.op=Op::Fill;
    brush.radius=2*geology::pitch;
    brush.value[0]=.75f;
    Point center{0,-18.75f,0};
    CHECK(db.sample(ridge,center)[0]==0);
    CHECK(painter.begin(ridge,brush) && painter.move(center) && painter.end());
    CHECK(db.sample(ridge,center)[0]==.75f);
    auto changes=db.changes(cursor);
    CHECK(changes.size()==1 && changes.front().id==ridge);
    for(int i=0;i<3;++i) {
        CHECK(changes[0].lo[i]<=center[i]-5*geology::pitch);
        CHECK(changes[0].hi[i]>=center[i]+5*geology::pitch);
    }
    CHECK(painter.undo() && db.sample(ridge,center)[0]==0);
    CHECK(painter.redo() && db.sample(ridge,center)[0]==.75f);
    CHECK(db.changes(cursor).size()==2);
    CHECK(db.save(argv[2]));
    Library copy;
    CHECK(copy.load(argv[2]));
    CHECK(geology::bindings(copy)==ids);
    CHECK(copy.sample(ridge,center)[0]==.75f);
    CHECK(copy.sample(plant,center)[0]==.5f);
    std::cout << "PASS: interior default, paint, filter halo, undo/redo, VVF1 reload, vegetation isolation\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
