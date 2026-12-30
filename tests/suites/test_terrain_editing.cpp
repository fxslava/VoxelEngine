#include "core/fields.h"
#include "material/proceduralAssets.h"
#include <gtest/gtest.h>

namespace {
using namespace core::fields;
namespace pm=isolith::materials;
struct Editing : testing::Test {
    Library db;
    Painter tool{db};
    Point p{.125f,.125f,.125f};
    Desc d;
    Id create(const char* name,Value v={}) {
        d.name=name;
        d.fallback=v;
        return db.create(d);
    }
    void TearDown() override { pm::replaceDocument(pm::migrate()); }
    Brush brush;
    void stamp(Id id) {
        ASSERT_TRUE(tool.begin(id,brush));
        ASSERT_TRUE(tool.move(p));
        ASSERT_TRUE(tool.end());
    }
};
TEST_F(Editing, NormalizedMasksOneUndoAcrossNegativePageBoundary) {
    auto a=create("A",{.2f}), b=create("B",{.4f}), c=create("C",{.2f});
    auto stack=pm::migrate({a,b,c,0});
    pm::replaceDocument(stack);
    brush.value={.6f};
    brush.falloff=0;
    stamp(a);
    for(float x:{-.125f,.125f}) {
        p[0]=x;
        EXPECT_FLOAT_EQ(db.sample(a,p)[0],.6f);
        EXPECT_FLOAT_EQ(db.sample(b,p)[0],.2f);
        EXPECT_FLOAT_EQ(db.sample(c,p)[0],.1f);
    }
    ASSERT_TRUE(tool.undo());
    for(Id id:{a,b,c}) EXPECT_EQ(db.stats(id).pages,0u);
    ASSERT_TRUE(tool.redo());
    EXPECT_FLOAT_EQ(db.sample(b,p)[0],.2f);
    ASSERT_TRUE(tool.begin(a,brush));
    ASSERT_TRUE(tool.move({.875f,0,0}));
    EXPECT_FALSE(tool.end(true));
    EXPECT_FLOAT_EQ(db.sample(c,p)[0],.1f);
}
TEST_F(Editing, LockedMassChannelsAndAtomicReject) {
    d.role=Role::Weights;
    d.format=Format::RGBA8;
    auto a=create("A",{.1f,.2f,.3f,.4f}), b=create("B",{.25f});
    auto stack=pm::migrate({a,b,a,0});
    stack.layers[0].channel=1;
    stack.layers[1].locked=true;
    stack.layers[2].channel=3;
    pm::replaceDocument(stack);
    brush.mask=2;
    stamp(a);
    EXPECT_EQ(db.sample(a,p),Value({.1f,.75f,.3f,0}));
    EXPECT_FALSE(tool.begin(b,brush=Brush{}));
    auto before=db.stats(a).revision;
    EXPECT_FALSE(db.applyBatch({{a,{{{},Page{}}}},{999,{{{},Page{}}}}}));
    EXPECT_EQ(db.stats(a).revision,before);
    EXPECT_EQ(db.sample(a,p)[1],.75f);
}
TEST_F(Editing, SoftColorDoesNotDarkenOrPaintSingleSlice) {
    d.role=Role::Colormap;
    d.format=Format::RGBA8;
    auto a=create("Color");
    brush.value={.9f,.6f,.2f,1};
    brush.strength=.5f;
    stamp(a);
    p[1]+=.5f;
    EXPECT_FLOAT_EQ(db.sample(a,p)[0],.9f);
    EXPECT_FLOAT_EQ(db.sample(a,p)[3],.5f);
    brush.strength=1;
    brush.op=Op::Erase;
    stamp(a);
    EXPECT_EQ(db.sample(a,p),Value{});
}
TEST_F(Editing, LocalOverridesRoundTrip) {
    auto stack=pm::migrate({44,0,0,0});
    stack.assets[0].params.clusters=10;
    stack.baseCalibration.bias[1]=.05f;
    stack.layers.front().locked=true;
    stack.colors.push_back({99,"Weathering",0,7});
    stack.colors.front().mask=44;
    stack.colors.front().blend=pm::Blend::LowFrequency;
    stack.distributions.push_back({32,"Grass",0,6,0,.4f,true,false,pm::grassUri});
    EXPECT_EQ(pm::io::readStack(pm::io::encode(stack),{}),stack);
}
}
