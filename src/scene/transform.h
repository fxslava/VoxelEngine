#pragma once
#include <DirectXMath.h>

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
    };

}