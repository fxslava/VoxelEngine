#pragma once
#include "editor/cameraState.h"

#include <DirectXMath.h>
#include <cstdint>

namespace editor {
    class EditorCamera {
    public:
        void look(float deltaXPixels, float deltaYPixels);

        void fly(float right, float up, float forward, float deltaSeconds, bool boost);

        void pan(float deltaXPixels, float deltaYPixels);

        void adjustSpeed(float wheelDelta);

        float getFlySpeed() const { return flySpeed; }

        void focusOn(const DirectX::XMFLOAT3& center, float radius);

        void setPose(const DirectX::XMFLOAT3& eye, float yawRadians, float pitchRadians,
                     float pivotDistance);

        // The lens half of a restored pose. Separate from setPose because the headless
        // route and the trace replay both set a pose without ever owning a lens.
        void setLens(float fovYRadians, float near, float far);

        void setFlySpeed(float metresPerSecond);

        void setViewportSize(uint32_t width, uint32_t height);

        DirectX::XMMATRIX getViewMatrix() const;
        DirectX::XMMATRIX getProjectionMatrix() const;

        bool screenPointToRay(float ndcX, float ndcY,
                              DirectX::XMFLOAT3& origin,
                              DirectX::XMFLOAT3& direction) const;

        DirectX::XMFLOAT3 getPosition() const { return position; }

        DirectX::XMFLOAT3 getPivot() const;

        float getFocusDistance() const { return focusDistance; }
        float getYaw() const { return yaw; }
        float getPitch() const { return pitch; }
        float getFovY() const { return fovY; }
        float getNearPlane() const { return nearPlane; }
        float getFarPlane() const { return farPlane; }

    private:
        DirectX::XMVECTOR orientation() const;
        void basis(DirectX::XMVECTOR& right,
                   DirectX::XMVECTOR& up,
                   DirectX::XMVECTOR& forward) const;

        DirectX::XMFLOAT3 position{ 0.0f, 20.0f, -100.0f };

        float focusDistance = 102.0f;

        float yaw   = 0.0f;
        float pitch = 0.1974f;

        float flySpeed = 6.0f;

        float aspectRatio = 16.0f / 9.0f;
        uint32_t viewportHeight = 1080;

        float fovY      = DirectX::XM_PIDIV4;
        float nearPlane = 0.1f;
        float farPlane  = 5000.0f;
    };

    // The two halves of the Camera Properties round trip. Free functions rather than
    // panel methods so the thing the panel actually runs is what the test binary compiles
    // -- cameraPanel.cpp needs ImGui and cannot be linked into it.
    CameraState captureCameraState(const EditorCamera& camera);
    void        applyCameraState(EditorCamera& camera, const CameraState& state);
}
