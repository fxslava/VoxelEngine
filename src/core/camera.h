#pragma once
#include <DirectXMath.h>

namespace core {

    class camera {
    private:
        DirectX::XMFLOAT3 position = { 0.0f, 0.0f, -5.0f };
        DirectX::XMFLOAT3 target   = { 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 up       = { 0.0f, 1.0f, 0.0f };

        float fov         = DirectX::XM_PIDIV4;
        float aspectRatio = 16.0f / 9.0f;
        float nearZ       = 0.1f;
        float farZ        = 1000.0f;

    public:
        void setPosition(float x, float y, float z) { position = { x, y, z }; }
        void lookAt(float x, float y, float z) { target = { x, y, z }; }
        
        void setPerspective(float fovRadians, float aspect, float nZ, float fZ) {
            fov = fovRadians;
            aspectRatio = aspect;
            nearZ = nZ;
            farZ = fZ;
        }

        void setAspectRatio(float aspect) { aspectRatio = aspect; }

        DirectX::XMMATRIX getViewMatrix() const {
            DirectX::XMVECTOR posVec = DirectX::XMLoadFloat3(&position);
            DirectX::XMVECTOR targetVec = DirectX::XMLoadFloat3(&target);
            DirectX::XMVECTOR upVec = DirectX::XMLoadFloat3(&up);
            return DirectX::XMMatrixLookAtLH(posVec, targetVec, upVec);
        }

        DirectX::XMMATRIX getProjectionMatrix() const {
            return DirectX::XMMatrixPerspectiveFovLH(fov, aspectRatio, nearZ, farZ);
        }
    };

}