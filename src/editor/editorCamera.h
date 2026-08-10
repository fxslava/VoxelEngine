#pragma once
#include <DirectXMath.h>
#include <cstdint>

namespace editor {

    // ==========================================================================
    // VIEWPORT CAMERA
    //
    // An orbit camera, which is what a scene editor wants before it has a scene:
    // it always has something to look at, and it cannot get lost. Distinct from
    // scene::camera on purpose -- that one belongs to gameplay and is driven by a
    // transform in the ECS; this one is a tool, owned by the viewport panel.
    //
    // Angles are spherical around a pivot. Input arrives already gated by
    // EditorApp, so this type never has to ask who owns the mouse.
    // ==========================================================================
    class EditorCamera {
    public:
        void orbit(float deltaYawPixels, float deltaPitchPixels);
        void pan(float deltaXPixels, float deltaYPixels);
        void zoom(float wheelDelta);

        // Aspect comes from the Viewport panel, so the projection always matches
        // the pixels the image is displayed at.
        void setAspectRatio(float aspect) { aspectRatio = aspect > 0.0f ? aspect : 1.0f; }

        DirectX::XMMATRIX getViewMatrix() const;
        DirectX::XMMATRIX getProjectionMatrix() const;
        DirectX::XMFLOAT3 getPosition() const;

        float getDistance() const { return distance; }

    private:
        DirectX::XMFLOAT3 pivot{ 0.0f, 0.0f, 0.0f };
        float distance = 18.0f;

        float yaw   = -0.7f;   // radians, around +Y
        float pitch = 0.45f;   // radians, above the horizon

        float aspectRatio = 16.0f / 9.0f;
        float fovY        = DirectX::XM_PIDIV4;
        float nearPlane   = 0.1f;
        float farPlane    = 5000.0f;
    };
}
