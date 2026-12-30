#include "editor/panels/primitiveHandles.h"
#include "editor/commands/editorUndo.h"
#include "scene/sceneSerializer.h"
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

namespace {
Handle handle(const Value& v, Field field,unsigned index=0,Bounds mesh={}) {
    for(auto& h:describe(17,v,mesh)) if(h.field==field && h.index==index) return h;
    ADD_FAILURE() << "No such handle";
    return {};
}
TEST(ParameterHandle, AllFacesEdgesCornersAndOffsetLimits) {
    core::VoxelBoxComponent box;
    box.centreOffset={-1,99,-8};
    box.extents={8,12,5};
    int counts[4]{};
    for(const auto& h:describe(42,box)) {
        if(h.field!=Field::Bounds) continue;
        const auto s=h.axes;
        ++counts[(s.x!=0)+(s.y!=0)+(s.z!=0)];
        for(float k:{4.f,-800.f}) {
            const auto out=std::get<core::VoxelBoxComponent>(edit(box,h,{mul(s,k)}));
            for(int i=0;i<3;++i) {
                const auto q=get(s,i);
                EXPECT_NEAR(get(box.centreOffset,i)-.5f*q*get(box.extents,i),
                            get(out.centreOffset,i)-.5f*q*get(out.extents,i),.0001f);
                EXPECT_LE(std::abs(get(out.centreOffset,i)),100.f);
                EXPECT_GE(get(out.extents,i),.09999f);
            }
        }
    }
    EXPECT_EQ(counts[1],6);
    EXPECT_EQ(counts[2],12);
    EXPECT_EQ(counts[3],8);
    const auto h=handle(box,Field::Bounds,14);
    const auto out=std::get<core::VoxelBoxComponent>(edit(box,h,{{4,0,0},true,true}));
    EXPECT_TRUE(same(out.extents,{16,24,10}));
    EXPECT_TRUE(same(out.centreOffset,box.centreOffset));
    EXPECT_FALSE(different(box,edit(box,h,{})));
}

TEST(ParameterHandle, ProfilesAndHeightLimits) {
    core::VoxelCylinderComponent cylinder;
    auto bottom=handle(cylinder,Field::Height);
    auto c=std::get<core::VoxelCylinderComponent>(edit(cylinder,bottom,{{0,-6,0}}));
    EXPECT_EQ(c.height,22.f);
    EXPECT_EQ(c.centreOffset.y,-3.f);
    core::VoxelCapsuleComponent capsule;
    auto top=handle(capsule,Field::Height,1);
    auto e=std::get<core::VoxelCapsuleComponent>(edit(capsule,top,{{0,-20,0}}));
    EXPECT_EQ(e.height,0.f);
    EXPECT_EQ(e.centreOffset.y,-6.f);
    core::VoxelConeComponent cone;
    auto upper=handle(cone,Field::Upper,1);
    auto k=std::get<core::VoxelConeComponent>(edit(cone,upper,{{2,0,0}}));
    EXPECT_EQ(k.upperRadius,2.f);
    EXPECT_EQ(k.lowerRadius,cone.lowerRadius);
    core::VoxelTorusComponent torus;
    auto tube=handle(torus,Field::Tube);
    auto t=std::get<core::VoxelTorusComponent>(edit(torus,tube,{{0,20,0}}));
    EXPECT_LT(t.minorRadius,t.majorRadius);
}

TEST(ParameterHandle, NonCentredRotatedMeshKeepsOppositeFaceFixed) {
    core::transform instance;
    instance.rotation={.1f,.4f,.2f};
    instance.scale={1.9f,1,3};
    Bounds b{{1,3,2},{8,4,3}};
    const auto h=handle(instance,Field::Bounds,14,b);
    const auto out=std::get<core::transform>(edit(instance,h,{{2,0,0}},b));
    EXPECT_FLOAT_EQ(out.scale.x,instance.scale.x*1.25f);
    EXPECT_EQ(out.scale.z,instance.scale.z);
    const auto p=XMVectorSet(-3,0,0,1);
    auto diff=XMVectorSubtract(XMVector3Transform(p,out.getMatrix()),XMVector3Transform(p,instance.getMatrix()));
    EXPECT_LT(XMVectorGetX(XMVector3Length(diff)),1.e-5f);
}

TEST(ParameterHandle, NoOpsAndStableTargetKeys) {
    const Value values[]={core::VoxelRockComponent{},core::VoxelSphereComponent{},core::VoxelCaveComponent{},
        core::VoxelCylinderComponent{},core::VoxelCapsuleComponent{},core::VoxelTorusComponent{},
        core::VoxelConeComponent{},core::VoxelBoxComponent{}};
    for(const auto& v:values) {
        auto list=describe(92,v);
        ASSERT_FALSE(list.empty());
        for(const auto& h:list) {
            EXPECT_EQ(1,std::count_if(list.begin(),list.end(),[&](const Handle& k){return h.matches(k);}));
            EXPECT_FALSE(different(v,edit(v,h,{})));
            EXPECT_TRUE(different(v,edit(v,h,{mul(h.axes,.25f)})));
        }
    }
}
}

namespace {
TEST(ParameterHandle, AngularProfileAndDirectionConstraints) {
    EXPECT_EQ(profileDrag(Kind::Angle,2,19,15),17);
    EXPECT_EQ(profileDrag(Kind::Profile,2,.23f,.25f),2.5f);
    EXPECT_EQ(profileDrag(Kind::Radius,2,-1.5f,0),.01f);
    EXPECT_TRUE(same(pointDrag(Kind::Direction,{1,2,3},{1,0,0},3),{4,2,3}));
}

TEST(ParameterHandle, DistinctTransactionsDuplicationAndSceneReload) {
    editor::EditorScene scene;
    editor::EditorUndo history;
    history.initialize(&scene);
    auto e=scene.instantiateCsgPrimitive(core::VoxelPrimitiveKind::Box,"Cutter",{1,2,3});
    ASSERT_NE(e,entt::entity(entt::null));
    auto id=scene.uuidOf(e);
    auto layer=scene.instantiateProceduralLayer(core::VoxelBlendMode::Subtract,"Cut",id);
    ASSERT_NE(layer,entt::entity(entt::null));
    auto& r=scene.registry();
    using Box=core::VoxelBoxComponent;
    const auto initial=r.get<Box>(e);
    for(int i=0;i<2;++i) {
        const auto prior=r.get<Box>(e);
        const auto h=handle(prior,Field::Bounds,14);
        for(float d:{.1f,.3f,.5f,1.f}) r.get<Box>(e)=std::get<Box>(edit(prior,h,{{d,0,0}}));
        history.recordChangeById(id,prior,r.get<Box>(e),h.label);
    }
    EXPECT_EQ(history.depth(),2u);
    ASSERT_TRUE(history.undo());
    EXPECT_EQ(r.get<Box>(e).extents.x,initial.extents.x+1);
    ASSERT_TRUE(history.undo());
    EXPECT_FALSE(different(r.get<Box>(e),initial));
    ASSERT_TRUE(history.redo());
    ASSERT_TRUE(history.redo());
    const auto expected=r.get<Box>(e);
    EXPECT_EQ(expected.centreOffset.x,1);
    auto copy=scene.duplicate(e);
    ASSERT_NE(copy,entt::entity(entt::null));
    EXPECT_FALSE(different(r.get<Box>(copy),expected));
    entt::registry restored;
    ASSERT_TRUE(core::SceneSerializer::fromJson(restored,core::SceneSerializer::toJson(r,"Parameters")));
    ASSERT_EQ(restored.view<Box>().size(),2u);
    for(auto entity:restored.view<Box>()) EXPECT_FALSE(different(restored.get<Box>(entity),expected));
    ASSERT_EQ(restored.view<core::ProceduralLayerComponent>().size(),1u);
    const auto& cut=restored.get<core::ProceduralLayerComponent>(restored.view<core::ProceduralLayerComponent>().front());
    EXPECT_EQ(cut.content,id);
    EXPECT_EQ(cut.blendMode,core::VoxelBlendMode::Subtract);
}
}
