#include <gtest/gtest.h>

#include "editor/editorCamera.h"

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
