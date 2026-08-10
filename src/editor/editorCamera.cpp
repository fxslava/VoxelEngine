#include "editor/editorCamera.h"

#include <algorithm>
#include <cmath>

using namespace DirectX;

namespace {
    // Radians per pixel of drag. Tuned so a drag across a 1080p viewport is a
    // little under a full revolution.
    constexpr float kOrbitSpeed = 0.006f;

    // Pitch is clamped just short of the poles: at exactly +/-90 degrees the view
    // direction becomes parallel to the world up vector and the basis collapses.
    constexpr float kPitchLimit = XM_PIDIV2 - 0.01f;

    constexpr float kMinDistance = 0.5f;
    constexpr float kMaxDistance = 4000.0f;
}

namespace editor {

    void EditorCamera::orbit(float deltaYawPixels, float deltaPitchPixels) {
        yaw += deltaYawPixels * kOrbitSpeed;
        pitch = std::clamp(pitch + deltaPitchPixels * kOrbitSpeed, -kPitchLimit, kPitchLimit);
    }

    void EditorCamera::pan(float deltaXPixels, float deltaYPixels) {
        // Pan in the camera's own screen plane, scaled by distance so the pivot
        // tracks the cursor at roughly the same rate however far out you are.
        const float scale = distance * 0.0015f;

        const XMMATRIX inverseView = XMMatrixInverse(nullptr, getViewMatrix());
        const XMVECTOR right = inverseView.r[0];
        const XMVECTOR up    = inverseView.r[1];

        XMVECTOR offset = XMVectorScale(right, -deltaXPixels * scale);
        offset = XMVectorAdd(offset, XMVectorScale(up, deltaYPixels * scale));

        XMStoreFloat3(&pivot, XMVectorAdd(XMLoadFloat3(&pivot), offset));
    }

    void EditorCamera::zoom(float wheelDelta) {
        // Multiplicative, so one wheel notch covers the same visual fraction at
        // every scale. Linear zoom crawls when far out and overshoots when close.
        distance = std::clamp(distance * std::pow(0.88f, wheelDelta), kMinDistance, kMaxDistance);
    }

    DirectX::XMFLOAT3 EditorCamera::getPosition() const {
        const float cosPitch = std::cos(pitch);

        XMFLOAT3 position;
        position.x = pivot.x + distance * cosPitch * std::sin(yaw);
        position.y = pivot.y + distance * std::sin(pitch);
        position.z = pivot.z + distance * cosPitch * std::cos(yaw);
        return position;
    }

    DirectX::XMMATRIX EditorCamera::getViewMatrix() const {
        const XMFLOAT3 position = getPosition();
        return XMMatrixLookAtLH(
            XMLoadFloat3(&position),
            XMLoadFloat3(&pivot),
            XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f));
    }

    DirectX::XMMATRIX EditorCamera::getProjectionMatrix() const {
        return XMMatrixPerspectiveFovLH(fovY, aspectRatio, nearPlane, farPlane);
    }
}
