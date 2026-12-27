#include <gtest/gtest.h>

#include "editor/editorCamera.h"
#include "editor/modelPicking.h"

#include <DirectXMath.h>
#include <cmath>

using namespace DirectX;

namespace {
    XMVECTOR normalized(const XMFLOAT3& v) {
        return XMVector3Normalize(XMLoadFloat3(&v));
    }

    XMVECTOR forwardOf(const editor::EditorCamera& camera) {
        const XMMATRIX view = camera.getViewMatrix();
        return XMVectorSet(XMVectorGetZ(view.r[0]),
                           XMVectorGetZ(view.r[1]),
                           XMVectorGetZ(view.r[2]), 0.0f);
    }
}

TEST(EditorCameraRayTest, CentreRayIsTheForwardAxis) {
    editor::EditorCamera camera;
    camera.setViewportSize(1280, 720);

    XMFLOAT3 origin{};
    XMFLOAT3 direction{};
    ASSERT_TRUE(camera.screenPointToRay(0.0f, 0.0f, origin, direction));

    const float dot = XMVectorGetX(XMVector3Dot(normalized(direction), forwardOf(camera)));
    EXPECT_NEAR(dot, 1.0f, 1e-4f);
}

TEST(EditorCameraRayTest, OriginIsOnTheNearPlaneAndInFront) {
    editor::EditorCamera camera;
    camera.setViewportSize(1280, 720);

    XMFLOAT3 origin{};
    XMFLOAT3 direction{};
    ASSERT_TRUE(camera.screenPointToRay(0.0f, 0.0f, origin, direction));

    const XMFLOAT3 eye = camera.getPosition();
    const XMVECTOR toOrigin = XMVectorSubtract(XMLoadFloat3(&origin), XMLoadFloat3(&eye));

    EXPECT_GT(XMVectorGetX(XMVector3Dot(toOrigin, forwardOf(camera))), 0.0f);
    EXPECT_NEAR(XMVectorGetX(XMVector3Length(toOrigin)), camera.getNearPlane(), 1e-3f);
}

TEST(EditorCameraRayTest, SpansNearToFarUnnormalised) {
    editor::EditorCamera camera;
    camera.setViewportSize(1280, 720);

    XMFLOAT3 origin{};
    XMFLOAT3 direction{};
    ASSERT_TRUE(camera.screenPointToRay(0.0f, 0.0f, origin, direction));

    const float length = XMVectorGetX(XMVector3Length(XMLoadFloat3(&direction)));
    const float span   = camera.getFarPlane() - camera.getNearPlane();
    EXPECT_NEAR(length, span, span * 0.005f);
}

TEST(EditorCameraRayTest, CornersLandOnTheCorrectSidesOfTheFrustum) {
    editor::EditorCamera camera;
    camera.setViewportSize(1280, 720);

    const XMMATRIX view = camera.getViewMatrix();
    const XMVECTOR right = XMVectorSet(XMVectorGetX(view.r[0]),
                                       XMVectorGetX(view.r[1]),
                                       XMVectorGetX(view.r[2]), 0.0f);
    const XMVECTOR up = XMVectorSet(XMVectorGetY(view.r[0]),
                                    XMVectorGetY(view.r[1]),
                                    XMVectorGetY(view.r[2]), 0.0f);

    const struct { float ndcX, ndcY, expectRight, expectUp; } corners[] = {
        { -1.0f,  1.0f, -1.0f,  1.0f },
        {  1.0f,  1.0f,  1.0f,  1.0f },
        { -1.0f, -1.0f, -1.0f, -1.0f },
        {  1.0f, -1.0f,  1.0f, -1.0f },
    };

    for (const auto& corner : corners) {
        XMFLOAT3 origin{};
        XMFLOAT3 direction{};
        ASSERT_TRUE(camera.screenPointToRay(corner.ndcX, corner.ndcY, origin, direction))
            << "ndc (" << corner.ndcX << ", " << corner.ndcY << ")";

        const XMVECTOR ray = normalized(direction);
        EXPECT_GT(XMVectorGetX(XMVector3Dot(ray, right)) * corner.expectRight, 0.0f)
            << "horizontal side, ndc (" << corner.ndcX << ", " << corner.ndcY << ")";
        EXPECT_GT(XMVectorGetX(XMVector3Dot(ray, up)) * corner.expectUp, 0.0f)
            << "vertical side, ndc (" << corner.ndcX << ", " << corner.ndcY << ")";
    }
}

TEST(EditorCameraRayTest, AZeroSizedViewportReportIsIgnored) {
    editor::EditorCamera camera;
    camera.setViewportSize(1280, 720);

    XMFLOAT3 before{};
    XMFLOAT3 beforeDir{};
    ASSERT_TRUE(camera.screenPointToRay(0.5f, -0.25f, before, beforeDir));

    camera.setViewportSize(0, 0);

    XMFLOAT3 after{};
    XMFLOAT3 afterDir{};
    ASSERT_TRUE(camera.screenPointToRay(0.5f, -0.25f, after, afterDir));

    EXPECT_FLOAT_EQ(before.x, after.x);
    EXPECT_FLOAT_EQ(before.y, after.y);
    EXPECT_FLOAT_EQ(before.z, after.z);
    EXPECT_TRUE(std::isfinite(afterDir.x) && std::isfinite(afterDir.y) && std::isfinite(afterDir.z));
}

TEST(EditorCameraRayTest, ModelSpawnPrefersClosestTriangleAndOnlyFallsBackOnMiss) {
    using namespace compute::svo;
    editor::EditorCamera camera;
    camera.setPose({16,16,-4},0,0,20);
    const VoxelEditGrid grid{1,1,1,0,0,0,1};
    editor::modeling::Ray ray;
    ASSERT_TRUE(ray.aim(camera,0,0,23));
    ray.cast(grid,[](VoxelChunkKey key, uint8_t* density) {
        if (key.lod || key.x || key.y || key.z) return false;
        for (int i=0;i<32768;++i) {
            const int z=i/32%32;
            density[i]=((z>=6 && z<=11) || z>=19) ? 254 : 0;
        }
        return true;
    });
    ASSERT_EQ(ray.result,TerrainRay::Hit);
    EXPECT_NEAR(ray.point.z,5.5f,.001f);
    ASSERT_TRUE(ray.aim(camera,0,0,23));
    ray.cast(grid,[](auto,uint8_t* density) { std::fill_n(density,32768,0); return true; });
    ASSERT_EQ(ray.result,TerrainRay::Miss);
    EXPECT_NEAR(ray.point.z,19.f,.001f);
    ray.cast(grid,[](auto,uint8_t*) { return false; });
    EXPECT_EQ(ray.result,TerrainRay::Pending);
}

TEST(EditorCameraRayTest, VisibleCutterAndExplicitOverlapCycleRespectParentsAndLocks) {
    using namespace compute::svo;
    entt::registry scene;
    auto create=[&](uint64_t id,float z) {
        const auto e=scene.create();
        scene.emplace<core::UUIDComponent>(e,core::UUIDComponent{id});
        scene.emplace<core::VoxelNodeComponent>(e);
        scene.emplace<core::transform>(e).position={0,0,z};
        return e;
    };
    const auto cutter=create(1,1);
    scene.emplace<core::VoxelPrimitiveComponent>(cutter);
    scene.emplace<core::VoxelSphereComponent>(cutter).radius=2;
    const auto layer=create(2,10);
    scene.get<core::transform>(layer).scale={1,1,2};
    auto& operation=scene.emplace<core::ProceduralLayerComponent>(layer);
    operation.blendMode=core::VoxelBlendMode::Subtract;
    operation.content=1;
    const auto back=create(3,19);
    scene.emplace<core::VoxelPrimitiveComponent>(back);
    scene.emplace<core::VoxelSphereComponent>(back).radius=2;
    CsgTree tree;
    tree.rebuild(scene,{});
    editor::modeling::Ray ray;
    ray.origin={0,0,0};
    ray.direction={0,0,1};
    ray.range=100;
    ray.pitch=.5f;
    ray.point={0,0,16}; // back wall of the transformed cavity
    ray.result=TerrainRay::Hit;
    auto unlocked=[](auto) { return false; };
    EXPECT_EQ(editor::modeling::pick(tree,ray,false,0,unlocked),1u);
    EXPECT_EQ(editor::modeling::pick(tree,ray,true,1,unlocked),3u);
    EXPECT_EQ(editor::modeling::pick(tree,ray,true,3,unlocked),1u);
    EXPECT_EQ(editor::modeling::pick(tree,ray,false,0,[&](auto e){return e==cutter;}),0u);
    ray.point.z=2; // foreground terrain occludes both
    EXPECT_EQ(editor::modeling::pick(tree,ray,false,0,unlocked),0u);
    scene.get<core::VoxelNodeComponent>(layer).enabled=false;
    tree.rebuild(scene,{});
    EXPECT_EQ(editor::modeling::pick(tree,ray,true,0,unlocked),3u);
}
