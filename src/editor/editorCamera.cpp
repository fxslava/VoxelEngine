#include "editor/editorCamera.h"

#include <algorithm>
#include <cmath>

using namespace DirectX;

namespace {
    // Radians per pixel of drag. Tuned so a drag across a 1080p viewport is a
    // little under a full revolution.
    constexpr float kOrbitSpeed = 0.006f;

    // Pitch stops a hair short of the poles. The basis itself stays valid there
    // -- that is the point of deriving it from a quaternion -- but letting the
    // view reach exactly straight down makes the next horizontal drag read as a
    // roll, which is disorienting rather than wrong.
    constexpr float kPitchLimit = XM_PIDIV2 - 0.001f;

    constexpr float kMinDistance = 0.05f;
    constexpr float kMaxDistance = 4000.0f;

    // Floor on the distance a pan is scaled by. Without it, panning stalls
    // completely once you have dollied right up against the pivot.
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
    void EditorCamera::orbit(float deltaXPixels, float deltaYPixels) {
        // Both signs are positive, and that is the correction rather than an
        // oversight. Under the quaternion convention the eye sits at
        // pivot - forward * distance, so a *rising* yaw walks the eye toward the
        // viewer's left and a rising pitch lifts it -- which is the DCC feel:
        // drag right and the face you are looking at travels right with the
        // cursor, drag down and you end up looking at the top of the object.
        yaw += deltaXPixels * kOrbitSpeed;

        // Keep yaw in [-pi, pi] so it cannot drift into the range where a float
        // no longer resolves a single pixel of drag.
        if (yaw > XM_PI || yaw < -XM_PI) {
            yaw -= XM_2PI * std::floor((yaw + XM_PI) / XM_2PI);
        }

        pitch = std::clamp(pitch + deltaYPixels * kOrbitSpeed, -kPitchLimit, kPitchLimit);
    }

    void EditorCamera::pan(float deltaXPixels, float deltaYPixels) {
        // World units per pixel at the pivot's depth. Derived from the frustum
        // rather than from a tuning constant, so the point under the cursor stays
        // under the cursor for the whole drag at any distance or field of view.
        const float depth = std::max(distance, kMinPanScaleDistance);
        const float worldPerPixel =
            2.0f * depth * std::tan(fovY * 0.5f) / static_cast<float>(std::max(viewportHeight, 1u));

        XMVECTOR right, up, forward;
        basis(right, up, forward);

        // The scene follows the cursor, so the camera travels against it: drag
        // right and the eye moves left, which is -right.
        XMVECTOR offset = XMVectorScale(right, -deltaXPixels * worldPerPixel);
        offset = XMVectorAdd(offset, XMVectorScale(up, deltaYPixels * worldPerPixel));

        XMStoreFloat3(&pivot, XMVectorAdd(XMLoadFloat3(&pivot), offset));
    }

    void EditorCamera::zoom(float wheelDelta) {
        // Multiplicative, so one wheel notch covers the same visual fraction at
        // every scale. Linear zoom crawls when far out and overshoots when close.
        distance = std::clamp(distance * std::pow(0.88f, wheelDelta), kMinDistance, kMaxDistance);
    }

    void EditorCamera::focusOn(const XMFLOAT3& center, float radius) {
        pivot = center;

        // Pull back far enough that a sphere of this radius fits the *narrower*
        // of the two field-of-view angles. Fitting only the vertical one lets a
        // wide object spill out of the sides of a letterboxed viewport.
        const float safeRadius = std::max(radius, 0.001f);
        const float halfFovY = fovY * 0.5f;
        const float halfFovX = std::atan(std::tan(halfFovY) * std::max(aspectRatio, 0.001f));

        const float fit = safeRadius / std::sin(std::min(halfFovY, halfFovX));
        distance = std::clamp(fit * 1.25f, kMinDistance, kMaxDistance);
    }

    void EditorCamera::setViewportSize(uint32_t width, uint32_t height) {
        if (width == 0 || height == 0) return;

        aspectRatio    = static_cast<float>(width) / static_cast<float>(height);
        viewportHeight = height;
    }

    // ==========================================================================
    // MATRICES
    // ==========================================================================
    XMFLOAT3 EditorCamera::getPosition() const {
        XMVECTOR right, up, forward;
        basis(right, up, forward);

        XMFLOAT3 position;
        XMStoreFloat3(&position,
                      XMVectorSubtract(XMLoadFloat3(&pivot), XMVectorScale(forward, distance)));
        return position;
    }

    XMMATRIX EditorCamera::getViewMatrix() const {
        XMVECTOR right, up, forward;
        basis(right, up, forward);

        const XMVECTOR eye = XMVectorSubtract(XMLoadFloat3(&pivot), XMVectorScale(forward, distance));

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
}
