#pragma once
#include <DirectXMath.h>

#include <algorithm>
#include <cmath>

namespace core {

    class transform {
    public:
        DirectX::XMFLOAT3 position = { 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 rotation = { 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 scale    = { 1.0f, 1.0f, 1.0f };

        DirectX::XMMATRIX currentMatrix = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX previousMatrix = DirectX::XMMatrixIdentity();

        DirectX::XMMATRIX getMatrix() const {
            return DirectX::XMMatrixScaling(scale.x, scale.y, scale.z) *
                   DirectX::XMMatrixRotationRollPitchYaw(rotation.x, rotation.y, rotation.z) *
                   DirectX::XMMatrixTranslation(position.x, position.y, position.z);
        }

        void updateHistory() {
            previousMatrix = currentMatrix;
            currentMatrix = getMatrix();
        }

        /// Orientation as a quaternion, matching getMatrix()'s rotation exactly.
        DirectX::XMVECTOR getRotationQuaternion() const {
            return DirectX::XMQuaternionRotationRollPitchYaw(rotation.x, rotation.y, rotation.z);
        }

        /// Adopts an orientation produced elsewhere -- a physics body, a gizmo
        /// drag -- converting it back into the Euler triple this class stores.
        void setRotationFromQuaternion(DirectX::FXMVECTOR quaternion) {
            rotation = eulerFromRotationMatrix(DirectX::XMMatrixRotationQuaternion(quaternion));
        }

        // ======================================================================
        // The exact inverse of XMMatrixRotationRollPitchYaw.
        //
        // Anything that hands this class an orientation as a matrix or a
        // quaternion has to come back through here, and it cannot be replaced by
        // a generic Euler extraction: XMMatrixRotationRollPitchYaw applies roll,
        // then pitch, then yaw -- Rz * Rx * Ry in DirectXMath's row-vector form,
        // which is *not* the Rx * Ry * Rz order most libraries assume. Using the
        // wrong one round-trips cleanly for rotations about a single axis and
        // silently reorients everything else, which is the failure nobody catches
        // by hand.
        //
        // Writing that product out:
        //
        //     M[2][1] = -sin(p)
        //     M[2][0] =  cos(p) sin(y)      M[2][2] = cos(p) cos(y)
        //     M[0][1] =  sin(r) cos(p)      M[1][1] = cos(r) cos(p)
        //
        // which inverts directly. Where cos(p) vanishes -- pitch at a pole -- roll
        // and yaw cease to be separable and the whole rotation is attributed to
        // yaw, the conventional resolution.
        //
        // `rotationMatrix` must be a pure rotation. Decompose the scale out first
        // (XMMatrixDecompose) if it might carry one.
        // ======================================================================
        static DirectX::XMFLOAT3 eulerFromRotationMatrix(const DirectX::XMMATRIX& rotationMatrix) {
            DirectX::XMFLOAT4X4 m;
            DirectX::XMStoreFloat4x4(&m, rotationMatrix);

            DirectX::XMFLOAT3 angles;
            angles.x = std::asin(std::clamp(-m._32, -1.0f, 1.0f));

            const float cosPitch = std::cos(angles.x);
            if (std::abs(cosPitch) > 1e-5f) {
                angles.y = std::atan2(m._31, m._33);
                angles.z = std::atan2(m._12, m._22);
            } else {
                angles.y = std::atan2(-m._13, m._11);
                angles.z = 0.0f;
            }
            return angles;
        }
    };

}
