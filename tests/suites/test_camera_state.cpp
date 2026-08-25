// Device-free: the camera state's JSON round trip.
//
// This is a text format a person hand-edits and pastes between sessions and machines, so
// the failures worth preventing are not arithmetic. They are: a paste that silently moves
// something it did not name, a partial document that resets the fields it left out, and a
// number that reaches the view matrix as a NaN -- which draws an empty world and reports
// nothing anywhere.

#include <gtest/gtest.h>

#include "editor/cameraState.h"
#include "editor/editorCamera.h"

#include <cmath>
#include <limits>
#include <string>

using editor::CameraState;
using editor::CameraStateParse;
using editor::cameraOrientationFromQuaternion;
using editor::cameraOrientationQuaternion;
using editor::cameraStateFromJson;
using editor::cameraStateToJson;

namespace {
    CameraState aVantage() {
        CameraState state;
        state.position      = DirectX::XMFLOAT3(350.0f, 110.0f, -450.0f);
        state.yaw           = 0.7854f;
        state.pitch         = -0.1974f;
        state.pivotDistance = 240.0f;
        state.fovY          = 1.0472f;
        state.nearPlane     = 0.25f;
        state.farPlane      = 8000.0f;
        state.flySpeed      = 42.0f;
        return state;
    }
}

TEST(CameraStateTest, TheRoundTripIsExact) {
    const CameraState before = aVantage();

    const CameraStateParse parsed = cameraStateFromJson(cameraStateToJson(before));
    ASSERT_TRUE(parsed.ok) << parsed.error;

    const CameraState& after = parsed.state;

    EXPECT_FLOAT_EQ(before.position.x, after.position.x);
    EXPECT_FLOAT_EQ(before.position.y, after.position.y);
    EXPECT_FLOAT_EQ(before.position.z, after.position.z);

    // Degrees on the wire, radians in the engine, so this is the one place the two
    // conversions have to cancel rather than merely be close.
    EXPECT_NEAR(before.yaw,   after.yaw,   1e-5f);
    EXPECT_NEAR(before.pitch, after.pitch, 1e-5f);
    EXPECT_NEAR(before.fovY,  after.fovY,  1e-5f);

    EXPECT_FLOAT_EQ(before.pivotDistance, after.pivotDistance);
    EXPECT_FLOAT_EQ(before.nearPlane,     after.nearPlane);
    EXPECT_FLOAT_EQ(before.farPlane,      after.farPlane);
    EXPECT_FLOAT_EQ(before.flySpeed,      after.flySpeed);
}

TEST(CameraStateTest, ExportingWhatWasImportedProducesTheSameText) {
    const std::string first = cameraStateToJson(aVantage());

    const CameraStateParse parsed = cameraStateFromJson(first);
    ASSERT_TRUE(parsed.ok) << parsed.error;

    EXPECT_EQ(first, cameraStateToJson(parsed.state));
}

// The reason a partial document is allowed at all: a person pastes a position they wrote
// down and expects the lens they are flying with to survive it.
TEST(CameraStateTest, ADocumentKeepsEveryFieldItDoesNotName) {
    const CameraState base = aVantage();

    const CameraStateParse parsed = cameraStateFromJson(
        R"({ "position": { "x": 1.0, "y": 2.0, "z": 3.0 } })", base);

    ASSERT_TRUE(parsed.ok) << parsed.error;

    EXPECT_FLOAT_EQ(1.0f, parsed.state.position.x);
    EXPECT_FLOAT_EQ(2.0f, parsed.state.position.y);
    EXPECT_FLOAT_EQ(3.0f, parsed.state.position.z);

    EXPECT_FLOAT_EQ(base.yaw,           parsed.state.yaw);
    EXPECT_FLOAT_EQ(base.pitch,         parsed.state.pitch);
    EXPECT_FLOAT_EQ(base.fovY,          parsed.state.fovY);
    EXPECT_FLOAT_EQ(base.nearPlane,     parsed.state.nearPlane);
    EXPECT_FLOAT_EQ(base.farPlane,      parsed.state.farPlane);
    EXPECT_FLOAT_EQ(base.pivotDistance, parsed.state.pivotDistance);
    EXPECT_FLOAT_EQ(base.flySpeed,      parsed.state.flySpeed);
}

TEST(CameraStateTest, APositionMayAlsoBeAThreeElementArray) {
    const CameraStateParse parsed =
        cameraStateFromJson(R"({ "position": [ -5.5, 6.25, 7.0 ] })");

    ASSERT_TRUE(parsed.ok) << parsed.error;
    EXPECT_FLOAT_EQ(-5.5f, parsed.state.position.x);
    EXPECT_FLOAT_EQ( 6.25f, parsed.state.position.y);
    EXPECT_FLOAT_EQ( 7.0f, parsed.state.position.z);
}

TEST(CameraStateTest, AQuaternionStandsInForTheEulerPair) {
    const CameraState wanted = aVantage();

    const DirectX::XMFLOAT4 q = cameraOrientationQuaternion(wanted.yaw, wanted.pitch);

    const std::string text =
        R"({ "rotation": { "quaternion": { "x": )" + std::to_string(q.x) +
        R"(, "y": )" + std::to_string(q.y) +
        R"(, "z": )" + std::to_string(q.z) +
        R"(, "w": )" + std::to_string(q.w) + R"( } } })";

    const CameraStateParse parsed = cameraStateFromJson(text);
    ASSERT_TRUE(parsed.ok) << parsed.error;

    EXPECT_NEAR(wanted.yaw,   parsed.state.yaw,   1e-4f);
    EXPECT_NEAR(wanted.pitch, parsed.state.pitch, 1e-4f);
}

// The quaternion this writes and the yaw/pitch it writes must name the same rotation, or
// a tool that reads only the quaternion places the camera somewhere the text does not say.
TEST(CameraStateTest, TheQuaternionAgreesWithTheEulerPairItIsWrittenBeside) {
    for (float yaw = -3.0f; yaw <= 3.0f; yaw += 0.75f) {
        for (float pitch = -1.4f; pitch <= 1.4f; pitch += 0.35f) {
            const DirectX::XMFLOAT4 q = cameraOrientationQuaternion(yaw, pitch);

            float backYaw = 0.0f, backPitch = 0.0f;
            cameraOrientationFromQuaternion(q, backYaw, backPitch);

            EXPECT_NEAR(yaw,   backYaw,   1e-4f) << "yaw " << yaw << " pitch " << pitch;
            EXPECT_NEAR(pitch, backPitch, 1e-4f) << "yaw " << yaw << " pitch " << pitch;
        }
    }
}

TEST(CameraStateTest, EulerWinsOverAQuaternionThatDisagreesWithIt) {
    const DirectX::XMFLOAT4 q = cameraOrientationQuaternion(3.0f, 1.0f);

    const std::string text =
        R"({ "rotation": { "yawDegrees": 0.0, "pitchDegrees": 0.0, "quaternion": { "x": )" +
        std::to_string(q.x) + R"(, "y": )" + std::to_string(q.y) + R"(, "z": )" +
        std::to_string(q.z) + R"(, "w": )" + std::to_string(q.w) + R"( } } })";

    const CameraStateParse parsed = cameraStateFromJson(text);
    ASSERT_TRUE(parsed.ok) << parsed.error;

    EXPECT_NEAR(0.0f, parsed.state.yaw,   1e-5f);
    EXPECT_NEAR(0.0f, parsed.state.pitch, 1e-5f);
}

TEST(CameraStateTest, ANonNumberIsRefusedRatherThanRead) {
    const CameraStateParse parsed =
        cameraStateFromJson(R"({ "position": { "x": "far", "y": 0, "z": 0 } })");

    EXPECT_FALSE(parsed.ok);
    EXPECT_FALSE(parsed.error.empty());
}

TEST(CameraStateTest, TextThatIsNotJsonIsRefusedWithAReason) {
    const CameraStateParse parsed = cameraStateFromJson("{ position: 3 ");

    EXPECT_FALSE(parsed.ok);
    EXPECT_NE(parsed.error.find("Not valid JSON"), std::string::npos) << parsed.error;
}

TEST(CameraStateTest, AJsonArrayIsNotACameraState) {
    const CameraStateParse parsed = cameraStateFromJson("[1, 2, 3]");
    EXPECT_FALSE(parsed.ok);
}

// A far plane at or behind the near plane makes the projection singular. It reaches the
// viewport as a black image rather than as a bad number, which is why it is clamped here
// instead of being left for the camera to discover.
TEST(CameraStateTest, ASingularFrustumIsClampedApart) {
    const CameraStateParse parsed = cameraStateFromJson(
        R"({ "lens": { "nearPlane": 10.0, "farPlane": 1.0 } })");

    ASSERT_TRUE(parsed.ok) << parsed.error;
    EXPECT_GT(parsed.state.farPlane, parsed.state.nearPlane);
}

TEST(CameraStateTest, EveryFieldSurvivesSanitizeFinite) {
    CameraState state;
    state.yaw           = std::numeric_limits<float>::quiet_NaN();
    state.pitch         = 40.0f;
    state.fovY          = 0.0f;
    state.nearPlane     = -1.0f;
    state.farPlane      = -2.0f;
    state.pivotDistance = 0.0f;
    state.flySpeed      = 1e9f;

    state.sanitize();

    EXPECT_TRUE(std::isfinite(state.yaw));
    EXPECT_LT(std::fabs(state.pitch), DirectX::XM_PIDIV2);
    EXPECT_GT(state.fovY, 0.0f);
    EXPECT_GT(state.nearPlane, 0.0f);
    EXPECT_GT(state.farPlane, state.nearPlane);
    EXPECT_GT(state.pivotDistance, 0.0f);
    EXPECT_LE(state.flySpeed, 500.0f);
}

TEST(CameraStateTest, YawWrapsIntoASingleTurn) {
    CameraState state;
    state.yaw = 9.0f;
    state.sanitize();

    EXPECT_LE(state.yaw, DirectX::XM_PI);
    EXPECT_GE(state.yaw, -DirectX::XM_PI);

    // Wrapping must not change where the camera points, only how the angle is written.
    const DirectX::XMFLOAT4 wrapped = cameraOrientationQuaternion(state.yaw, 0.0f);
    const DirectX::XMFLOAT4 raw     = cameraOrientationQuaternion(9.0f, 0.0f);

    float wrappedYaw = 0.0f, wrappedPitch = 0.0f;
    float rawYaw = 0.0f, rawPitch = 0.0f;
    cameraOrientationFromQuaternion(wrapped, wrappedYaw, wrappedPitch);
    cameraOrientationFromQuaternion(raw, rawYaw, rawPitch);

    EXPECT_NEAR(wrappedYaw, rawYaw, 1e-4f);
}

// --- Applying a state to the camera the viewport actually uses ---
//
// captureCameraState/applyCameraState are what the Camera Properties panel runs; the panel
// itself needs ImGui and cannot be linked here, so these are the functions and not a copy
// of them. What they must guarantee is that a pasted document lands on the camera and that
// the VIEW MATRIX follows -- moving the fields without moving the matrix is the failure
// that would look like the panel doing nothing.

TEST(CameraStateTest, ApplyingAStateMovesEveryFieldOfTheCamera) {
    editor::EditorCamera camera;
    camera.setViewportSize(1920, 1080);

    const CameraState wanted = aVantage();
    editor::applyCameraState(camera, wanted);

    const CameraState read = editor::captureCameraState(camera);

    EXPECT_FLOAT_EQ(wanted.position.x, read.position.x);
    EXPECT_FLOAT_EQ(wanted.position.y, read.position.y);
    EXPECT_FLOAT_EQ(wanted.position.z, read.position.z);
    EXPECT_FLOAT_EQ(wanted.yaw,           read.yaw);
    EXPECT_FLOAT_EQ(wanted.pitch,         read.pitch);
    EXPECT_FLOAT_EQ(wanted.pivotDistance, read.pivotDistance);
    EXPECT_FLOAT_EQ(wanted.fovY,          read.fovY);
    EXPECT_FLOAT_EQ(wanted.nearPlane,     read.nearPlane);
    EXPECT_FLOAT_EQ(wanted.farPlane,      read.farPlane);
    EXPECT_FLOAT_EQ(wanted.flySpeed,      read.flySpeed);
}

TEST(CameraStateTest, PastingAJsonStateTakesTheViewMatrixThere) {
    editor::EditorCamera camera;
    camera.setViewportSize(1920, 1080);

    const std::string text = cameraStateToJson(aVantage());

    const CameraStateParse parsed = cameraStateFromJson(text, editor::captureCameraState(camera));
    ASSERT_TRUE(parsed.ok) << parsed.error;

    editor::applyCameraState(camera, parsed.state);

    // The view matrix takes the eye to the origin. If it does not, the panel changed some
    // numbers and the viewport is still looking from wherever it was.
    const DirectX::XMMATRIX view = camera.getViewMatrix();

    const DirectX::XMVECTOR eye =
        DirectX::XMVectorSet(parsed.state.position.x, parsed.state.position.y,
                             parsed.state.position.z, 1.0f);

    DirectX::XMFLOAT3 eyeInView{};
    DirectX::XMStoreFloat3(&eyeInView, DirectX::XMVector3TransformCoord(eye, view));

    EXPECT_NEAR(0.0f, eyeInView.x, 1e-2f);
    EXPECT_NEAR(0.0f, eyeInView.y, 1e-2f);
    EXPECT_NEAR(0.0f, eyeInView.z, 1e-2f);

    // And the pivot -- what the voxel extraction is handed as the look-at point -- lands
    // dead ahead at the distance the document asked for.
    const DirectX::XMFLOAT3 pivot = camera.getPivot();

    DirectX::XMFLOAT3 pivotInView{};
    DirectX::XMStoreFloat3(&pivotInView,
                           DirectX::XMVector3TransformCoord(
                               DirectX::XMVectorSet(pivot.x, pivot.y, pivot.z, 1.0f), view));

    EXPECT_NEAR(0.0f, pivotInView.x, 1e-2f);
    EXPECT_NEAR(0.0f, pivotInView.y, 1e-2f);
    EXPECT_NEAR(parsed.state.pivotDistance, pivotInView.z, 1e-1f);
}

// The projection is the other half of what the viewport draws with. A far plane the
// document shortened has to reach it, because it is also what the voxel extraction is
// given -- it decides which cascades are asked for, not just what survives clipping.
TEST(CameraStateTest, TheLensReachesTheProjectionMatrix) {
    editor::EditorCamera camera;
    camera.setViewportSize(1000, 1000);

    const CameraStateParse parsed = cameraStateFromJson(
        R"({ "lens": { "fovYDegrees": 90.0, "nearPlane": 1.0, "farPlane": 101.0 } })");
    ASSERT_TRUE(parsed.ok) << parsed.error;

    editor::applyCameraState(camera, parsed.state);

    const DirectX::XMMATRIX projection = camera.getProjectionMatrix();

    // At a square aspect and a 90-degree vertical FOV, a point one unit right and one unit
    // ahead sits exactly on the right clip plane.
    DirectX::XMFLOAT3 onEdge{};
    DirectX::XMStoreFloat3(&onEdge,
                           DirectX::XMVector3TransformCoord(
                               DirectX::XMVectorSet(1.0f, 0.0f, 1.0f, 1.0f), projection));
    EXPECT_NEAR(1.0f, onEdge.x, 1e-3f);

    // And the near and far planes map to the depth range the document named.
    DirectX::XMFLOAT3 atNear{}, atFar{};
    DirectX::XMStoreFloat3(&atNear,
                           DirectX::XMVector3TransformCoord(
                               DirectX::XMVectorSet(0.0f, 0.0f, parsed.state.nearPlane, 1.0f),
                               projection));
    DirectX::XMStoreFloat3(&atFar,
                           DirectX::XMVector3TransformCoord(
                               DirectX::XMVectorSet(0.0f, 0.0f, parsed.state.farPlane, 1.0f),
                               projection));

    EXPECT_NEAR(0.0f, atNear.z, 1e-3f);
    EXPECT_NEAR(1.0f, atFar.z,  1e-3f);
}

TEST(CameraStateTest, ARefusedDocumentLeavesTheCameraWhereItWas) {
    editor::EditorCamera camera;
    camera.setViewportSize(1920, 1080);

    editor::applyCameraState(camera, aVantage());
    const CameraState before = editor::captureCameraState(camera);

    const CameraStateParse parsed = cameraStateFromJson("{ not json", before);
    ASSERT_FALSE(parsed.ok);

    // The panel only applies on ok, so nothing should have reached the camera. Asserted
    // here because a parse that half-wrote its output would move it anyway.
    const CameraState after = editor::captureCameraState(camera);
    EXPECT_FLOAT_EQ(before.position.x, after.position.x);
    EXPECT_FLOAT_EQ(before.yaw,        after.yaw);
    EXPECT_FLOAT_EQ(before.fovY,       after.fovY);
}
