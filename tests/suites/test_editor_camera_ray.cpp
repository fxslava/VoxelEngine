/**
 * @file test_editor_camera_ray.cpp
 * @brief EditorCamera::screenPointToRay -- the viewport unprojection.
 *
 * Device-free: a view matrix, a projection matrix and an inverse.
 *
 * The sculpt brush is the one caller. The panel reports a point on the image
 * and this turns it into the ray the terrain canvas marches, so an error here
 * does not fail -- it puts the dab somewhere else, which reads as a brush that
 * misses rather than as a bug in the camera. Three properties pin it:
 *
 *   1. The ray through the centre of the image is the camera's forward axis.
 *   2. z = 0 is the NEAR plane. D3D's NDC depth runs [0, 1], not OpenGL's
 *      [-1, 1]; unprojecting the near point at -1 puts the origin BEHIND the
 *      eye and flips the direction, which still marches and still hits things.
 *   3. The NDC corners map to the correct sides of the frustum, so a dab in the
 *      top-left of the image is not applied to the bottom-right of the world.
 *
 * The degenerate-projection guard inside screenPointToRay() is not reachable
 * through this interface -- setViewportSize() drops a zero-sized report before
 * it can reach the aspect ratio -- so what is pinned here is that behaviour
 * instead.
 */

#include <gtest/gtest.h>

#include "editor/editorCamera.h"

#include <DirectXMath.h>
#include <cmath>

using namespace DirectX;

namespace {

    XMVECTOR normalized(const XMFLOAT3& v) {
        return XMVector3Normalize(XMLoadFloat3(&v));
    }

    /// The camera's forward axis, taken from the view matrix rather than
    /// re-derived from yaw/pitch -- the point is to check the ray against the
    /// same basis the projection was built on.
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

    // Ahead of the eye, at exactly the near distance. Unprojecting z = -1
    // instead lands it a whole near plane BEHIND the camera, so the sign is the
    // assertion that matters and the distance is what names the plane.
    EXPECT_GT(XMVectorGetX(XMVector3Dot(toOrigin, forwardOf(camera))), 0.0f);
    EXPECT_NEAR(XMVectorGetX(XMVector3Length(toOrigin)), camera.getNearPlane(), 1e-3f);
}

TEST(EditorCameraRayTest, SpansNearToFarUnnormalised) {
    editor::EditorCamera camera;
    camera.setViewportSize(1280, 720);

    XMFLOAT3 origin{};
    XMFLOAT3 direction{};
    ASSERT_TRUE(camera.screenPointToRay(0.0f, 0.0f, origin, direction));

    // The contract is near-to-far and NOT a unit vector: TerrainCanvas::raycast()
    // normalises, and a caller that assumed metres here would march the whole
    // depth range in one step.
    //
    // Half a per cent, not an epsilon. Reconstructing the FAR point means
    // unprojecting z = 1, where a 0.1 / 5000 float depth buffer has almost no
    // resolution left -- the measured error is ~7 m in 5000. That is the
    // projection's precision, not this function's, and tightening the bound
    // here would only pin the near/far pair the camera happens to ship with.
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

    // NDC +Y is UP and +X is RIGHT. Getting either backwards is invisible in a
    // centre-of-screen test and obvious the moment somebody paints a hill.
    const struct { float ndcX, ndcY, expectRight, expectUp; } corners[] = {
        { -1.0f,  1.0f, -1.0f,  1.0f },   // top-left
        {  1.0f,  1.0f,  1.0f,  1.0f },   // top-right
        { -1.0f, -1.0f, -1.0f, -1.0f },   // bottom-left
        {  1.0f, -1.0f,  1.0f, -1.0f },   // bottom-right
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

    // What the Viewport panel reports on the frame before it has been laid out.
    // setViewportSize() drops it, so the last good projection survives and the
    // brush keeps working -- the alternative is an aspect ratio of 0/0 and a
    // ray of NaNs, which marches forever and hits nothing.
    camera.setViewportSize(0, 0);

    XMFLOAT3 after{};
    XMFLOAT3 afterDir{};
    ASSERT_TRUE(camera.screenPointToRay(0.5f, -0.25f, after, afterDir));

    EXPECT_FLOAT_EQ(before.x, after.x);
    EXPECT_FLOAT_EQ(before.y, after.y);
    EXPECT_FLOAT_EQ(before.z, after.z);
    EXPECT_TRUE(std::isfinite(afterDir.x) && std::isfinite(afterDir.y) && std::isfinite(afterDir.z));
}
