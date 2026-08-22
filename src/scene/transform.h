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

        DirectX::XMVECTOR getRotationQuaternion() const {
            return DirectX::XMQuaternionRotationRollPitchYaw(rotation.x, rotation.y, rotation.z);
        }

        void setRotationFromQuaternion(DirectX::FXMVECTOR quaternion) {
            rotation = eulerFromRotationMatrix(DirectX::XMMatrixRotationQuaternion(quaternion));
        }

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
