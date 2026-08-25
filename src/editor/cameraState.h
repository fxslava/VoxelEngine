#pragma once

#include <DirectXMath.h>
#include <string>

namespace editor {
    // The viewport camera's pose as data. Free of ImGui, of EditorCamera and of every
    // engine header for the same reason treemapLayout is: the JSON schema below is what
    // a person pastes between sessions, so it is asserted directly rather than only
    // through a running editor.
    //
    // Angles are RADIANS here and DEGREES in the JSON -- the engine never sees degrees
    // and a person never wants to read radians.
    struct CameraState {
        DirectX::XMFLOAT3 position{ 0.0f, 20.0f, -100.0f };

        float yaw   = 0.0f;
        float pitch = 0.1974f;

        // How far ahead the orbit/pan pivot sits. Not derivable from the pose, and the
        // thing that decides how a restored camera pans -- so it is part of the state.
        float pivotDistance = 102.0f;

        float fovY      = DirectX::XM_PIDIV4;
        float nearPlane = 0.1f;
        float farPlane  = 5000.0f;

        float flySpeed = 6.0f;

        // Clamps every field into the range EditorCamera itself enforces and wraps yaw
        // into (-pi, pi]. Applied on both sides of the round trip, so exporting a state
        // that was pasted in returns the same text.
        void sanitize();
    };

    inline constexpr int kCameraStateSchemaVersion = 1;

    inline constexpr const char* kCameraStateSchemaId = "dx12.editorCamera";

    std::string cameraStateToJson(const CameraState& state);

    struct CameraStateParse {
        bool        ok = false;
        std::string error;
        CameraState state;
    };

    // `base` supplies every field the text does not name, so a paste carrying only a
    // position moves the camera without also resetting its lens.
    CameraStateParse cameraStateFromJson(const std::string& text,
                                         const CameraState& base = CameraState{});

    // Yaw/pitch <-> quaternion in the editor camera's own convention, which is
    // XMQuaternionRotationRollPitchYaw(pitch, yaw, 0). The camera has no roll, so a
    // pasted quaternion that carries one loses it.
    DirectX::XMFLOAT4 cameraOrientationQuaternion(float yaw, float pitch);
    void cameraOrientationFromQuaternion(const DirectX::XMFLOAT4& quaternion,
                                         float& yaw, float& pitch);
}
