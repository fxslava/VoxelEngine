#include "editor/panels/parameterHandle.h"
#include <gtest/gtest.h>

namespace {
using namespace editor::parameter;
using namespace DirectX;
Projection oblique() {
    Projection p{};
    const auto world=XMMatrixRotationY(.67f)*XMMatrixScaling(2,.75f,1.1f)*
        XMMatrixRotationX(-.31f)*XMMatrixTranslation(4,1,35);
    XMStoreFloat4x4(&p.objectToWorld,world);
    XMStoreFloat4x4(&p.worldToObject,XMMatrixInverse(nullptr,world));
    XMStoreFloat4x4(&p.clip,world*XMMatrixPerspectiveFovLH(.9f,1.5f,.1f,1000));
    p.origin={44,72};
    p.size={1200,800};
    return p;
}

TEST(ParameterHandle, PerspectiveDragInShearedParent) {
    const auto p=oblique();
    Handle h;
    h.local={-4,1,2};
    for(const Vec axes : {Vec{-1,0,0},Vec{1,1,0},Vec{0,1,0}}) {
        h.axes=axes;
        Pixel a,b;
        float w;
        ASSERT_TRUE(p.project(h.local,a,w));
        ASSERT_TRUE(p.project(add(h.local,mul(axes,3)),b,w));
        const auto d=p.displacement(h,{b.x-a.x,b.y-a.y},0,true);
        for(int i=0;i<3;i++) EXPECT_NEAR(get(d,i),get(axes,i)*3,.0001f);
    }
}

TEST(ParameterHandle, SnapAndInvisibleAxis) {
    auto p=oblique();
    Handle h;
    h.axes={1,0,0};
    const auto d=p.displacement(h,{23,3},.25f,true);
    EXPECT_GT(d.x,0);
    EXPECT_EQ(std::remainder(d.x,.25f),0);
    h.axes={1,1,1};
    auto free=p.displacement(h,{17,-23},0,true);
    Pixel a,b;
    float w;
    ASSERT_TRUE(p.project(h.local,a,w));
    ASSERT_TRUE(p.project(free,b,w));
    EXPECT_NEAR(b.x-a.x,17,.01f);
    EXPECT_NEAR(b.y-a.y,-23,.01f);
    h.kind=Kind::Point;
    free=direction(p.displacement(h,{17,-23},.25f,false),p.objectToWorld);
    for(int i=0;i<3;++i) EXPECT_NEAR(std::remainder(get(free,i),.25f),0,.0001f);
    h.axes={0,0,1};
    XMStoreFloat4x4(&p.clip,XMMatrixTranslation(0,0,3)*XMMatrixPerspectiveFovLH(.9f,1,.1f,100));
    EXPECT_EQ(p.displacement(h,{100,100},0,true).z,0);
}
}
