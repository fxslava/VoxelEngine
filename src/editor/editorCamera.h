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

        /// Places the eye and aims it outright, bypassing the gestures above.
        /// For unattended runs, which have a route to follow rather than a mouse
        /// to read. `focusDistance` is re-derived from `pivotDistance` so a pan
        /// or a placement issued afterwards still scales sensibly.
        void setPose(const DirectX::XMFLOAT3& eye, float yawRadians, float pitchRadians,
                     float pivotDistance);

        // --- projection --------------------------------------------------------

        // Viewport pixels come from the Viewport panel, so the projection always
        // matches the pixels the image is displayed at -- and pan() can size a
        // drag in world units that exactly tracks the cursor.
        void setViewportSize(uint32_t width, uint32_t height);

        DirectX::XMMATRIX getViewMatrix() const;
        DirectX::XMMATRIX getProjectionMatrix() const;

        /// Unprojects a viewport point into a world-space ray.
        ///
        /// @param ndcX,ndcY  Direct3D normalised device coordinates: [-1, 1]
        ///                   with +Y up.
        /// @param origin     Receives the point on the near plane.
        /// @param direction  Receives near-to-far, UNNORMALISED. Callers that
        ///                   march in metres must normalise it themselves.
        /// @return false for a degenerate projection -- a zero-sized viewport,
        ///         which has no ray to offer.
        bool screenPointToRay(float ndcX, float ndcY,
                              DirectX::XMFLOAT3& origin,
                              DirectX::XMFLOAT3& direction) const;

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

        // ======================================================================
        // OUTSIDE THE WORLD, LOOKING AT IT.
        //
        // The old default (-9, 8, -12) put the eye about 17 m from the origin,
        // which is INSIDE anything a scene puts there -- and the editor's own
        // default scene puts a procedural sphere at the origin. Two consequences,
        // and the second is the one that cost a debugging session:
        //
        //   * you cannot see the shape you are editing, because you are in it;
        //   * every chunk around the eye is at distance ~0, so the LOD bands all
        //     resolve to LOD0 and the mesher is asked for maximum detail on the
        //     whole neighbourhood at once. That is a spike in bake load and in
        //     arena pressure that has nothing to do with the scene's size, and
        //     it makes the paging system look like it is thrashing when what is
        //     actually happening is that the camera is standing in the geometry.
        //
        // 100 m back and 20 m up, aimed at the origin: outside a default sphere
        // by a comfortable margin, far enough that the LOD bands (0 / 256 / 512 m
        // in VoxelRenderExtractionConfig) put the near field at LOD0 and
        // everything beyond it coarser, which is the distribution the budgets
        // were measured against.
        DirectX::XMFLOAT3 position{ 0.0f, 20.0f, -100.0f };

        /// The origin is what the eye above is aimed at, so this is |position|.
        float focusDistance = 102.0f;

        /// Aimed at (0,0,0) from the position above. yaw 0 looks down +Z; the
        /// pitch is atan(20 / 100), positive because positive tips the view down
        /// and the eye is above what it is looking at.
        float yaw   = 0.0f;     // radians, around +Y
        float pitch = 0.1974f;  // radians, positive looks down from above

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
