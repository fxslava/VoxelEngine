#include "editor/cameraState.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>

using json = nlohmann::ordered_json;
using namespace DirectX;

namespace editor {
    namespace {
        constexpr float kPitchLimit = XM_PIDIV2 - 0.001f;

        constexpr float kMinFovY = 0.0873f;
        constexpr float kMaxFovY = 2.9670f;

        constexpr float kMinNearPlane = 1e-4f;

        constexpr float kMinFlySpeed = 0.05f;
        constexpr float kMaxFlySpeed = 500.0f;

        constexpr float kMinPivot = 0.05f;
        constexpr float kMaxPivot = 4000.0f;

        float toDegrees(float radians) { return radians * 180.0f / XM_PI; }
        float toRadians(float degrees) { return degrees * XM_PI / 180.0f; }

        // Every number that reaches a CameraState goes through here. A NaN in the pose
        // propagates into the view matrix and the voxel extraction reads it as a camera at
        // no position at all, which draws an empty world and reports no error anywhere.
        bool finite(const json& node, float& out, std::string& error, const char* what) {
            if (!node.is_number()) {
                error = std::string(what) + " is not a number.";
                return false;
            }
            const double value = node.get<double>();
            if (!std::isfinite(value)) {
                error = std::string(what) + " is not finite.";
                return false;
            }
            out = static_cast<float>(value);
            return true;
        }

        const json* find(const json& node, const char* key) {
            if (!node.is_object()) return nullptr;
            const auto it = node.find(key);
            return (it == node.end()) ? nullptr : &(*it);
        }

        // Accepts { "x":, "y":, "z": } and [x, y, z] alike: the first is what this writes,
        // the second is what most other tools print a vector as.
        bool readVec3(const json& node, XMFLOAT3& out, std::string& error, const char* what) {
            if (node.is_array()) {
                if (node.size() != 3) {
                    error = std::string(what) + " must have 3 elements.";
                    return false;
                }
                return finite(node[0], out.x, error, what)
                    && finite(node[1], out.y, error, what)
                    && finite(node[2], out.z, error, what);
            }

            if (!node.is_object()) {
                error = std::string(what) + " must be an object or a 3-element array.";
                return false;
            }

            const json* x = find(node, "x");
            const json* y = find(node, "y");
            const json* z = find(node, "z");
            if (!x || !y || !z) {
                error = std::string(what) + " needs x, y and z.";
                return false;
            }
            return finite(*x, out.x, error, "position.x")
                && finite(*y, out.y, error, "position.y")
                && finite(*z, out.z, error, "position.z");
        }

        bool readQuaternion(const json& node, XMFLOAT4& out, std::string& error) {
            if (node.is_array()) {
                if (node.size() != 4) {
                    error = "quaternion must have 4 elements (x, y, z, w).";
                    return false;
                }
                return finite(node[0], out.x, error, "quaternion.x")
                    && finite(node[1], out.y, error, "quaternion.y")
                    && finite(node[2], out.z, error, "quaternion.z")
                    && finite(node[3], out.w, error, "quaternion.w");
            }

            const json* x = find(node, "x");
            const json* y = find(node, "y");
            const json* z = find(node, "z");
            const json* w = find(node, "w");
            if (!x || !y || !z || !w) {
                error = "quaternion needs x, y, z and w.";
                return false;
            }
            return finite(*x, out.x, error, "quaternion.x")
                && finite(*y, out.y, error, "quaternion.y")
                && finite(*z, out.z, error, "quaternion.z")
                && finite(*w, out.w, error, "quaternion.w");
        }

        // Reads `<name>Degrees` or `<name>Radians` from either `scope` or the root, so a
        // flat document and a grouped one both parse.
        bool readAngle(const json& root, const json* scope, const char* degreeKey,
                       const char* radianKey, float& out, std::string& error, bool& found) {
            const json* node = scope ? find(*scope, degreeKey) : nullptr;
            if (!node) node = find(root, degreeKey);
            if (node) {
                float value = 0.0f;
                if (!finite(*node, value, error, degreeKey)) return false;
                out   = toRadians(value);
                found = true;
                return true;
            }

            node = scope ? find(*scope, radianKey) : nullptr;
            if (!node) node = find(root, radianKey);
            if (node) {
                float value = 0.0f;
                if (!finite(*node, value, error, radianKey)) return false;
                out   = value;
                found = true;
                return true;
            }
            return true;
        }

        bool readScalar(const json& root, const json* scope, const char* key,
                        const char* alias, float& out, std::string& error) {
            const json* node = scope ? find(*scope, key) : nullptr;
            if (!node && alias && scope) node = find(*scope, alias);
            if (!node) node = find(root, key);
            if (!node && alias) node = find(root, alias);
            if (!node) return true;

            return finite(*node, out, error, key);
        }
    }

    void CameraState::sanitize() {
        if (!std::isfinite(yaw)) yaw = 0.0f;
        if (yaw > XM_PI || yaw < -XM_PI) {
            yaw -= XM_2PI * std::floor((yaw + XM_PI) / XM_2PI);
        }

        pitch         = std::clamp(pitch, -kPitchLimit, kPitchLimit);
        pivotDistance = std::clamp(pivotDistance, kMinPivot, kMaxPivot);

        fovY      = std::clamp(fovY, kMinFovY, kMaxFovY);
        nearPlane = std::max(nearPlane, kMinNearPlane);
        farPlane  = std::max(farPlane, nearPlane * 1.001f);

        flySpeed = std::clamp(flySpeed, kMinFlySpeed, kMaxFlySpeed);
    }

    XMFLOAT4 cameraOrientationQuaternion(float yaw, float pitch) {
        XMFLOAT4 out{};
        XMStoreFloat4(&out, XMQuaternionRotationRollPitchYaw(pitch, yaw, 0.0f));
        return out;
    }

    void cameraOrientationFromQuaternion(const XMFLOAT4& quaternion, float& yaw, float& pitch) {
        const XMVECTOR q = XMQuaternionNormalize(XMLoadFloat4(&quaternion));

        XMFLOAT3 forward{};
        XMStoreFloat3(&forward, XMVector3Rotate(g_XMIdentityR2, q));

        // Straight up or straight down leaves yaw undetermined; atan2(0, 0) answers 0,
        // which is the same answer the camera itself gives at its pitch limit.
        pitch = -std::asin(std::clamp(forward.y, -1.0f, 1.0f));
        yaw   = std::atan2(forward.x, forward.z);
    }

    std::string cameraStateToJson(const CameraState& input) {
        CameraState state = input;
        state.sanitize();

        const XMFLOAT4 q = cameraOrientationQuaternion(state.yaw, state.pitch);

        json root;
        root["schema"]  = kCameraStateSchemaId;
        root["version"] = kCameraStateSchemaVersion;

        root["position"] = json{
            { "x", state.position.x },
            { "y", state.position.y },
            { "z", state.position.z },
        };

        root["rotation"] = json{
            { "yawDegrees",   toDegrees(state.yaw)   },
            { "pitchDegrees", toDegrees(state.pitch) },
            { "quaternion", json{ { "x", q.x }, { "y", q.y }, { "z", q.z }, { "w", q.w } } },
        };

        root["pivotDistance"] = state.pivotDistance;

        root["lens"] = json{
            { "fovYDegrees", toDegrees(state.fovY) },
            { "nearPlane",   state.nearPlane       },
            { "farPlane",    state.farPlane        },
        };

        root["flySpeed"] = state.flySpeed;

        return root.dump(4);
    }

    CameraStateParse cameraStateFromJson(const std::string& text, const CameraState& base) {
        CameraStateParse result;
        result.state = base;

        json root;
        try {
            root = json::parse(text);
        } catch (const json::parse_error& error) {
            result.error = std::string("Not valid JSON: ") + error.what();
            return result;
        }

        if (!root.is_object()) {
            result.error = "The document must be a JSON object.";
            return result;
        }

        if (const json* position = find(root, "position")) {
            if (!readVec3(*position, result.state.position, result.error, "position")) return result;
        }

        const json* rotation = find(root, "rotation");

        bool sawYaw = false, sawPitch = false;
        if (!readAngle(root, rotation, "yawDegrees", "yawRadians",
                       result.state.yaw, result.error, sawYaw)) return result;
        if (!readAngle(root, rotation, "pitchDegrees", "pitchRadians",
                       result.state.pitch, result.error, sawPitch)) return result;

        // Euler wins when both are present: it is what this writes, and it is the only one
        // of the two that can state the pose without a roll to discard.
        if (!sawYaw || !sawPitch) {
            const json* quaternion = rotation ? find(*rotation, "quaternion") : nullptr;
            if (!quaternion) quaternion = find(root, "quaternion");
            if (!quaternion && rotation && (rotation->is_array() || find(*rotation, "w"))) {
                quaternion = rotation;
            }

            if (quaternion) {
                XMFLOAT4 q{};
                if (!readQuaternion(*quaternion, q, result.error)) return result;

                if (XMVector4Equal(XMLoadFloat4(&q), XMVectorZero())) {
                    result.error = "quaternion is all zeroes; it names no rotation.";
                    return result;
                }

                float yaw = 0.0f, pitch = 0.0f;
                cameraOrientationFromQuaternion(q, yaw, pitch);
                if (!sawYaw)   result.state.yaw   = yaw;
                if (!sawPitch) result.state.pitch = pitch;
            }
        }

        if (!readScalar(root, nullptr, "pivotDistance", "focusDistance",
                        result.state.pivotDistance, result.error)) return result;

        const json* lens = find(root, "lens");

        bool sawFov = false;
        if (!readAngle(root, lens, "fovYDegrees", "fovYRadians",
                       result.state.fovY, result.error, sawFov)) return result;

        if (!readScalar(root, lens, "nearPlane", "near", result.state.nearPlane, result.error))
            return result;
        if (!readScalar(root, lens, "farPlane", "far", result.state.farPlane, result.error))
            return result;

        if (!readScalar(root, nullptr, "flySpeed", nullptr, result.state.flySpeed, result.error))
            return result;

        result.state.sanitize();
        result.ok = true;
        return result;
    }
}
