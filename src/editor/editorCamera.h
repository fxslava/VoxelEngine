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
    //     forward = q * (0, 0, 1)      pitch > 0 tips the view down
    //     right   = q * (1, 0, 0)
    //     up      = q * (0, 1, 0)
    //
    // --------------------------------------------------------------------------
    // WHAT IS STORED
    //
    // The eye position, not a pivot. This is a fly camera: the primary gesture
    // moves the eye through the world and nothing orbits, so a pivot would be a
    // derived quantity pretending to be state -- and one that has to be corrected
    // on every translation to stop it drifting behind the camera.
    //
    // focusDistance survives as the distance to the notional point of interest
    // ahead of the camera. It is not a constraint on anything; it only sizes a
    // pan (so a drag tracks the cursor at the depth being looked at) and answers
    // "where is the user looking" for asset placement.
    //
    // Input arrives already gated by EditorApp, so this type never has to ask
    // who owns the mouse.
    // ==========================================================================
    class EditorCamera {
    public:
        // --- navigation (Unity / Unreal fly bindings, see EditorApp::updateCamera)

        /// RMB drag. Turns the view in place; the eye does not move. Not
        /// inverted: drag right and the view turns right.
        void look(float deltaXPixels, float deltaYPixels);

        /// RMB + WASD/EQ. `right`, `up` and `forward` are in [-1, 1] and are
        /// scaled by the fly speed and the frame's delta time, so travel is in
        /// metres per second rather than metres per frame.
        ///
        /// Up is world up, not camera up: tipping the view down and pressing E
        /// should still gain altitude, which is what both Unity and Unreal do.
        void fly(float right, float up, float forward, float deltaSeconds, bool boost);

        /// MMB drag. Slides the eye across the view plane, scaled so the point
        /// under the cursor stays under it.
        void pan(float deltaXPixels, float deltaYPixels);

        /// Wheel. Scales the fly speed multiplicatively, so one notch is the same
        /// proportional change whether you are crawling or crossing the level.
        void adjustSpeed(float wheelDelta);

        float getFlySpeed() const { return flySpeed; }

        /// Frames a bounding sphere -- what "focus on the selection" needs. Moves
        /// the eye back along its current forward axis rather than reorienting,
        /// so focusing does not also spin the view.
        void focusOn(const DirectX::XMFLOAT3& center, float radius);

        // --- projection --------------------------------------------------------

        // Viewport pixels come from the Viewport panel, so the projection always
        // matches the pixels the image is displayed at -- and pan() can size a
        // drag in world units that exactly tracks the cursor.
        void setViewportSize(uint32_t width, uint32_t height);

        DirectX::XMMATRIX getViewMatrix() const;
        DirectX::XMMATRIX getProjectionMatrix() const;

        DirectX::XMFLOAT3 getPosition() const { return position; }

        /// The point the camera is looking at, focusDistance ahead of the eye.
        /// Where a newly placed asset lands, so it appears in front of whoever
        /// placed it rather than at the world origin.
        DirectX::XMFLOAT3 getPivot() const;

        float getFocusDistance() const { return focusDistance; }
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

        DirectX::XMFLOAT3 position{ -9.0f, 8.0f, -12.0f };
        float focusDistance = 18.0f;

        float yaw   = 0.7f;    // radians, around +Y
        float pitch = 0.45f;   // radians, positive looks down from above

        /// Metres per second at full stick. Persisted across a drag so the wheel
        /// is a setting rather than a gesture.
        float flySpeed = 6.0f;

        float aspectRatio = 16.0f / 9.0f;
        uint32_t viewportHeight = 1080;   // pixels, only used to scale a pan

        float fovY      = DirectX::XM_PIDIV4;
        float nearPlane = 0.1f;
        float farPlane  = 5000.0f;
    };
}
