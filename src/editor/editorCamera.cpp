#include "editor/editorCamera.h"

#include <algorithm>
#include <cmath>

using namespace DirectX;

namespace {
    constexpr float kLookSpeed = 0.006f;

    constexpr float kMinFlySpeed  = 0.05f;
    constexpr float kMaxFlySpeed  = 500.0f;
    constexpr float kSpeedNotch   = 1.15f;

    constexpr float kBoostFactor = 4.0f;

    constexpr float kPitchLimit = XM_PIDIV2 - 0.001f;

    constexpr float kMinFocusDistance = 0.05f;
    constexpr float kMaxFocusDistance = 4000.0f;

    constexpr float kMinPanScaleDistance = 0.25f;

    constexpr float kMinFovY = 0.0873f;
    constexpr float kMaxFovY = 2.9670f;

    constexpr float kMinNearPlane = 1e-4f;
}

namespace editor {
    XMVECTOR EditorCamera::orientation() const {
        return XMQuaternionRotationRollPitchYaw(pitch, yaw, 0.0f);
    }

    void EditorCamera::basis(XMVECTOR& right, XMVECTOR& up, XMVECTOR& forward) const {
        const XMVECTOR q = orientation();
        right   = XMVector3Rotate(g_XMIdentityR0, q);
        up      = XMVector3Rotate(g_XMIdentityR1, q);
        forward = XMVector3Rotate(g_XMIdentityR2, q);
    }

    void EditorCamera::look(float deltaXPixels, float deltaYPixels) {
        yaw += deltaXPixels * kLookSpeed;

        if (yaw > XM_PI || yaw < -XM_PI) {
            yaw -= XM_2PI * std::floor((yaw + XM_PI) / XM_2PI);
        }

        pitch = std::clamp(pitch + deltaYPixels * kLookSpeed, -kPitchLimit, kPitchLimit);
    }

    void EditorCamera::fly(float right, float up, float forward, float deltaSeconds, bool boost) {
        if (!(deltaSeconds > 0.0f)) return;
        if (right == 0.0f && up == 0.0f && forward == 0.0f) return;

        XMVECTOR rightAxis, upAxis, forwardAxis;
        basis(rightAxis, upAxis, forwardAxis);

        XMVECTOR direction = XMVectorScale(forwardAxis, forward);
        direction = XMVectorAdd(direction, XMVectorScale(rightAxis, right));
        direction = XMVectorAdd(direction, XMVectorScale(g_XMIdentityR1, up));

        direction = XMVector3Normalize(direction);

        const float distance = flySpeed * (boost ? kBoostFactor : 1.0f) * deltaSeconds;

        XMStoreFloat3(&position, XMVectorAdd(XMLoadFloat3(&position),
                                             XMVectorScale(direction, distance)));
    }

    void EditorCamera::pan(float deltaXPixels, float deltaYPixels) {
        const float depth = std::max(focusDistance, kMinPanScaleDistance);
        const float worldPerPixel =
            2.0f * depth * std::tan(fovY * 0.5f) / static_cast<float>(std::max(viewportHeight, 1u));

        XMVECTOR right, up, forward;
        basis(right, up, forward);

        XMVECTOR offset = XMVectorScale(right, -deltaXPixels * worldPerPixel);
        offset = XMVectorAdd(offset, XMVectorScale(up, deltaYPixels * worldPerPixel));

        XMStoreFloat3(&position, XMVectorAdd(XMLoadFloat3(&position), offset));
    }

    void EditorCamera::adjustSpeed(float wheelDelta) {
        flySpeed = std::clamp(flySpeed * std::pow(kSpeedNotch, wheelDelta),
                              kMinFlySpeed, kMaxFlySpeed);
    }

    void EditorCamera::focusOn(const XMFLOAT3& center, float radius) {
        const float safeRadius = std::max(radius, 0.001f);
        const float halfFovY = fovY * 0.5f;
        const float halfFovX = std::atan(std::tan(halfFovY) * std::max(aspectRatio, 0.001f));

        const float fit = safeRadius / std::sin(std::min(halfFovY, halfFovX));
        focusDistance = std::clamp(fit * 1.25f, kMinFocusDistance, kMaxFocusDistance);

        XMVECTOR right, up, forward;
        basis(right, up, forward);

        XMStoreFloat3(&position, XMVectorSubtract(XMLoadFloat3(&center),
                                                  XMVectorScale(forward, focusDistance)));

        flySpeed = std::clamp(focusDistance * 0.5f, kMinFlySpeed, kMaxFlySpeed);
    }

    void EditorCamera::setPose(const XMFLOAT3& eye, float yawRadians, float pitchRadians,
                               float pivotDistance) {
        position = eye;
        yaw      = yawRadians;

        pitch         = std::clamp(pitchRadians, -kPitchLimit, kPitchLimit);
        focusDistance = std::clamp(pivotDistance, kMinFocusDistance, kMaxFocusDistance);
    }

    void EditorCamera::setLens(float fovYRadians, float near, float far) {
        fovY      = std::clamp(fovYRadians, kMinFovY, kMaxFovY);
        nearPlane = std::max(near, kMinNearPlane);

        // A far plane at or behind the near plane makes the projection singular, which
        // shows up as a black viewport rather than as a bad number.
        farPlane  = std::max(far, nearPlane * 1.001f);
    }

    void EditorCamera::setFlySpeed(float metresPerSecond) {
        flySpeed = std::clamp(metresPerSecond, kMinFlySpeed, kMaxFlySpeed);
    }

    void EditorCamera::setViewportSize(uint32_t width, uint32_t height) {
        if (width == 0 || height == 0) return;

        aspectRatio    = static_cast<float>(width) / static_cast<float>(height);
        viewportHeight = height;
    }

    XMFLOAT3 EditorCamera::getPivot() const {
        XMVECTOR right, up, forward;
        basis(right, up, forward);

        XMFLOAT3 focus;
        XMStoreFloat3(&focus, XMVectorAdd(XMLoadFloat3(&position),
                                          XMVectorScale(forward, focusDistance)));
        return focus;
    }

    XMMATRIX EditorCamera::getViewMatrix() const {
        XMVECTOR right, up, forward;
        basis(right, up, forward);

        const XMVECTOR eye = XMLoadFloat3(&position);

        XMMATRIX view = XMMatrixIdentity();
        view.r[0] = XMVectorSet(XMVectorGetX(right), XMVectorGetX(up), XMVectorGetX(forward), 0.0f);
        view.r[1] = XMVectorSet(XMVectorGetY(right), XMVectorGetY(up), XMVectorGetY(forward), 0.0f);
        view.r[2] = XMVectorSet(XMVectorGetZ(right), XMVectorGetZ(up), XMVectorGetZ(forward), 0.0f);
        view.r[3] = XMVectorSet(-XMVectorGetX(XMVector3Dot(right, eye)),
                                -XMVectorGetX(XMVector3Dot(up, eye)),
                                -XMVectorGetX(XMVector3Dot(forward, eye)),
                                1.0f);
        return view;
    }

    XMMATRIX EditorCamera::getProjectionMatrix() const {
        return XMMatrixPerspectiveFovLH(fovY, aspectRatio, nearPlane, farPlane);
    }

    CameraState captureCameraState(const EditorCamera& camera) {
        CameraState state;
        state.position      = camera.getPosition();
        state.yaw           = camera.getYaw();
        state.pitch         = camera.getPitch();
        state.pivotDistance = camera.getFocusDistance();
        state.fovY          = camera.getFovY();
        state.nearPlane     = camera.getNearPlane();
        state.farPlane      = camera.getFarPlane();
        state.flySpeed      = camera.getFlySpeed();
        return state;
    }

    void applyCameraState(EditorCamera& camera, const CameraState& input) {
        CameraState state = input;
        state.sanitize();

        camera.setPose(state.position, state.yaw, state.pitch, state.pivotDistance);
        camera.setLens(state.fovY, state.nearPlane, state.farPlane);
        camera.setFlySpeed(state.flySpeed);
    }

    bool EditorCamera::screenPointToRay(float ndcX, float ndcY,
                                        XMFLOAT3& origin, XMFLOAT3& direction) const {
        XMVECTOR determinant{};
        const XMMATRIX invViewProj = XMMatrixInverse(
            &determinant, XMMatrixMultiply(getViewMatrix(), getProjectionMatrix()));

        if (XMVectorGetX(XMVectorAbs(determinant)) < 1e-12f) return false;

        const XMVECTOR nearPoint =
            XMVector3TransformCoord(XMVectorSet(ndcX, ndcY, 0.0f, 1.0f), invViewProj);
        const XMVECTOR farPoint =
            XMVector3TransformCoord(XMVectorSet(ndcX, ndcY, 1.0f, 1.0f), invViewProj);

        XMStoreFloat3(&origin, nearPoint);
        XMStoreFloat3(&direction, XMVectorSubtract(farPoint, nearPoint));
        return true;
    }
}
