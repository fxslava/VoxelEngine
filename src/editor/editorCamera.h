#pragma once
#include <DirectXMath.h>
#include <cstdint>

namespace editor {

    // ==========================================================================
    // VIEWPORT CAMERA
    //
    // An orbit camera, which is what a scene editor wants: it always has
    // something to look at, and it cannot get lost. Distinct from scene::camera
    // on purpose -- that one belongs to gameplay and is driven by a transform in
    // the ECS; this one is a tool, owned by the viewport panel.
    //
    // --------------------------------------------------------------------------
    // ORIENTATION
    //
    // Stored as a yaw/pitch pair but *never* consumed as Euler angles. Every
    // basis vector comes out of one quaternion,
    //
    //     q = XMQuaternionRotationRollPitchYaw(pitch, yaw, 0)
    //
    // rotated onto the canonical axes. The basis is therefore orthonormal by
    // construction at every pitch, including exactly +/-90 degrees, where the
    // look-at formulation this class used to build collapses: XMMatrixLookAtLH
    // derives its right vector from cross(worldUp, forward), and that cross
    // product is the zero vector when you are looking straight down. Angles are
    // kept rather than a raw quaternion because the pitch clamp that stops the
    // view rolling past the pole has to be expressible, and because two floats
    // survive a round trip through a settings file without renormalisation.
    //
    // The convention that follows from the quaternion above:
    //
    //     forward = q * (0, 0, 1)      pitch > 0 tips the view down, so the
    //     right   = q * (1, 0, 0)      camera sits *above* the pivot
    //     up      = q * (0, 1, 0)
    //     eye     = pivot - forward * distance
    //
    // Input arrives already gated by EditorApp, so this type never has to ask
    // who owns the mouse.
    // ==========================================================================
    class EditorCamera {
    public:
        // --- navigation (3ds Max / Unity bindings, see EditorApp::updateCamera) -
        //
        // All three take raw pixel deltas and are sign-corrected so the scene
        // follows the cursor, which is what every DCC tool does: drag right and
        // the face you are looking at travels right, i.e. the camera swings the
        // other way around the pivot.

        /// Alt + LMB. Tumbles the eye around the pivot.
        void orbit(float deltaXPixels, float deltaYPixels);

        /// Alt + MMB. Slides pivot and eye together across the view plane.
        void pan(float deltaXPixels, float deltaYPixels);

        /// Wheel. Dollies along local Z toward the pivot, multiplicatively so one
        /// notch covers the same visual fraction at every scale.
        void zoom(float wheelDelta);

        /// Frames a bounding sphere -- what "focus on the selection" needs.
        void focusOn(const DirectX::XMFLOAT3& center, float radius);

        // --- projection --------------------------------------------------------

        // Viewport pixels come from the Viewport panel, so the projection always
        // matches the pixels the image is displayed at -- and pan() can size a
        // drag in world units that exactly tracks the cursor.
        void setViewportSize(uint32_t width, uint32_t height);

        DirectX::XMMATRIX getViewMatrix() const;
        DirectX::XMMATRIX getProjectionMatrix() const;

        DirectX::XMFLOAT3 getPosition() const;
        DirectX::XMFLOAT3 getPivot() const { return pivot; }

        float getDistance() const { return distance; }
        float getYaw() const { return yaw; }
        float getPitch() const { return pitch; }
        float getFovY() const { return fovY; }
        float getNearPlane() const { return nearPlane; }
        float getFarPlane() const { return farPlane; }

    private:
        // Orientation quaternion and the orthonormal frame it induces. Both are
        // recomputed on demand: the camera moves once per frame at most, and a
        // cached basis is one more thing that can go stale.
        DirectX::XMVECTOR orientation() const;
        void basis(DirectX::XMVECTOR& right,
                   DirectX::XMVECTOR& up,
                   DirectX::XMVECTOR& forward) const;

        DirectX::XMFLOAT3 pivot{ 0.0f, 0.0f, 0.0f };
        float distance = 18.0f;

        float yaw   = 0.7f;    // radians, around +Y
        float pitch = 0.45f;   // radians, positive looks down from above

        float aspectRatio = 16.0f / 9.0f;
        uint32_t viewportHeight = 1080;   // pixels, only used to scale a pan

        float fovY      = DirectX::XM_PIDIV4;
        float nearPlane = 0.1f;
        float farPlane  = 5000.0f;
    };
}
