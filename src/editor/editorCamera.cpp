#include "editor/editorCamera.h"

#include <algorithm>
#include <cmath>

using namespace DirectX;

namespace {
    // Radians per pixel of drag. Tuned so a drag across a 1080p viewport is a
    // little under a full revolution.
    constexpr float kLookSpeed = 0.006f;

    // Fly speed bounds, and the factor one wheel notch applies. Multiplicative
    // for the same reason the old dolly was: a fixed increment is unusable at
    // both ends of a range this wide.
    constexpr float kMinFlySpeed  = 0.05f;
    constexpr float kMaxFlySpeed  = 500.0f;
    constexpr float kSpeedNotch   = 1.15f;

    /// Shift multiplier. Every engine's fly mode has one; without it the wheel
    /// has to be spun to cross a level and spun back to place anything.
    constexpr float kBoostFactor = 4.0f;

    // Pitch stops a hair short of the poles. The basis itself stays valid there
    // -- that is the point of deriving it from a quaternion -- but letting the
    // view reach exactly straight down makes the next horizontal drag read as a
    // roll, which is disorienting rather than wrong.
    constexpr float kPitchLimit = XM_PIDIV2 - 0.001f;

    constexpr float kMinFocusDistance = 0.05f;
    constexpr float kMaxFocusDistance = 4000.0f;

    // Floor on the depth a pan is scaled by. Without it, panning stalls
    // completely once the focus point is right up against the camera.
    constexpr float kMinPanScaleDistance = 0.25f;
}

namespace editor {

    // ==========================================================================
    // FRAME
    //
    // One quaternion, three rotated axes. No cross products and no normalisation
    // anywhere in this file, which is exactly why looking straight down is not a
    // special case.
    // ==========================================================================
    XMVECTOR EditorCamera::orientation() const {
        return XMQuaternionRotationRollPitchYaw(pitch, yaw, 0.0f);
    }

    void EditorCamera::basis(XMVECTOR& right, XMVECTOR& up, XMVECTOR& forward) const {
        const XMVECTOR q = orientation();
        right   = XMVector3Rotate(g_XMIdentityR0, q);   // (1, 0, 0)
        up      = XMVector3Rotate(g_XMIdentityR1, q);   // (0, 1, 0)
        forward = XMVector3Rotate(g_XMIdentityR2, q);   // (0, 0, 1)
    }

    // ==========================================================================
    // NAVIGATION
    // ==========================================================================
    void EditorCamera::look(float deltaXPixels, float deltaYPixels) {
        // Both signs positive, and unchanged from the orbit camera this replaces:
        // under the quaternion convention a rising yaw turns `forward` toward the
        // viewer's right and a rising pitch tips it down. What changed is only
        // which point is held fixed -- the eye now, the pivot before -- so the
        // same signs that made the *scene* follow the cursor now make the *view*
        // follow it, which is the non-inverted first-person feel.
        yaw += deltaXPixels * kLookSpeed;

        // Keep yaw in [-pi, pi] so it cannot drift into the range where a float
        // no longer resolves a single pixel of drag. A fly camera can spin for a
        // long time without anything recentring it.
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

        // Horizontal travel is camera-relative; vertical is world-relative. E and
        // Q are "gain and lose altitude", and running them along the camera's own
        // up would make them drift sideways whenever the view is pitched.
        XMVECTOR direction = XMVectorScale(forwardAxis, forward);
        direction = XMVectorAdd(direction, XMVectorScale(rightAxis, right));
        direction = XMVectorAdd(direction, XMVectorScale(g_XMIdentityR1, up));

        // Normalised, so holding W+D is not 1.41x faster than W alone.
        direction = XMVector3Normalize(direction);

        const float distance = flySpeed * (boost ? kBoostFactor : 1.0f) * deltaSeconds;

        XMStoreFloat3(&position, XMVectorAdd(XMLoadFloat3(&position),
                                             XMVectorScale(direction, distance)));
    }

    void EditorCamera::pan(float deltaXPixels, float deltaYPixels) {
        // World units per pixel at the focus depth. Derived from the frustum
        // rather than from a tuning constant, so the point under the cursor stays
        // under the cursor for the whole drag at any distance or field of view.
        const float depth = std::max(focusDistance, kMinPanScaleDistance);
        const float worldPerPixel =
            2.0f * depth * std::tan(fovY * 0.5f) / static_cast<float>(std::max(viewportHeight, 1u));

        XMVECTOR right, up, forward;
        basis(right, up, forward);

        // The scene follows the cursor, so the camera travels against it: drag
        // right and the eye moves left, which is -right.
        XMVECTOR offset = XMVectorScale(right, -deltaXPixels * worldPerPixel);
        offset = XMVectorAdd(offset, XMVectorScale(up, deltaYPixels * worldPerPixel));

        XMStoreFloat3(&position, XMVectorAdd(XMLoadFloat3(&position), offset));
    }

    void EditorCamera::adjustSpeed(float wheelDelta) {
        flySpeed = std::clamp(flySpeed * std::pow(kSpeedNotch, wheelDelta),
                              kMinFlySpeed, kMaxFlySpeed);
    }

    void EditorCamera::focusOn(const XMFLOAT3& center, float radius) {
        // Pull back far enough that a sphere of this radius fits the *narrower*
        // of the two field-of-view angles. Fitting only the vertical one lets a
        // wide object spill out of the sides of a letterboxed viewport.
        const float safeRadius = std::max(radius, 0.001f);
        const float halfFovY = fovY * 0.5f;
        const float halfFovX = std::atan(std::tan(halfFovY) * std::max(aspectRatio, 0.001f));

        const float fit = safeRadius / std::sin(std::min(halfFovY, halfFovX));
        focusDistance = std::clamp(fit * 1.25f, kMinFocusDistance, kMaxFocusDistance);

        // Placed along the current view direction, so framing something does not
        // also swing the camera to a canned angle -- the user keeps whatever
        // vantage they had flown to.
        XMVECTOR right, up, forward;
        basis(right, up, forward);

        XMStoreFloat3(&position, XMVectorSubtract(XMLoadFloat3(&center),
                                                  XMVectorScale(forward, focusDistance)));

        // The fly speed should suit the thing being looked at: focusing on a
        // crate and on a mountain should both leave W feeling usable.
        flySpeed = std::clamp(focusDistance * 0.5f, kMinFlySpeed, kMaxFlySpeed);
    }

    void EditorCamera::setPose(const XMFLOAT3& eye, float yawRadians, float pitchRadians,
                               float pivotDistance) {
        position = eye;
        yaw      = yawRadians;

        // The same clamp look() applies. A caller that asks for straight down
        // gets straight down; one that asks past the pole is brought back to it
        // rather than allowed to roll the view over.
        pitch         = std::clamp(pitchRadians, -kPitchLimit, kPitchLimit);
        focusDistance = std::clamp(pivotDistance, kMinFocusDistance, kMaxFocusDistance);
    }

    void EditorCamera::setViewportSize(uint32_t width, uint32_t height) {
        if (width == 0 || height == 0) return;

        aspectRatio    = static_cast<float>(width) / static_cast<float>(height);
        viewportHeight = height;
    }

    // ==========================================================================
    // MATRICES
    // ==========================================================================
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

        // Assembled by hand instead of through XMMatrixLookToLH. That helper
        // re-derives the basis with cross products and normalises, which is the
        // step that degenerates at the poles -- the frame is already orthonormal
        // here, so the view matrix is just its transpose plus a translation row.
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

    bool EditorCamera::screenPointToRay(float ndcX, float ndcY,
                                        XMFLOAT3& origin, XMFLOAT3& direction) const {
        XMVECTOR determinant{};
        const XMMATRIX invViewProj = XMMatrixInverse(
            &determinant, XMMatrixMultiply(getViewMatrix(), getProjectionMatrix()));

        if (XMVectorGetX(XMVectorAbs(determinant)) < 1e-12f) return false;

        // z = 0 is the near plane and z = 1 the far one: D3D's NDC depth range,
        // not OpenGL's [-1, 1]. Using -1 would put the near point behind the eye.
        const XMVECTOR nearPoint =
            XMVector3TransformCoord(XMVectorSet(ndcX, ndcY, 0.0f, 1.0f), invViewProj);
        const XMVECTOR farPoint =
            XMVector3TransformCoord(XMVectorSet(ndcX, ndcY, 1.0f, 1.0f), invViewProj);

        XMStoreFloat3(&origin, nearPoint);
        XMStoreFloat3(&direction, XMVectorSubtract(farPoint, nearPoint));
        return true;
    }
}
