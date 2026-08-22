#pragma once
#include "scene/camera.h"
#include "core/engineContext.h"
#include "input/inputManager.h"
#include <DirectXMath.h>
#include <cmath>

namespace core {
    class iCameraController {
    public:
        virtual ~iCameraController() = default;

        virtual void possess(camera& cam) = 0;

        virtual void update(float deltaTime, camera& cam) = 0;
    };

    class FreeFlyCameraController : public iCameraController {
    private:
        EngineContext* engine;

        DirectX::XMFLOAT3 pos;
        float yaw;
        float pitch;

        float moveSpeed;
        float mouseSensitivity;

    public:
        FreeFlyCameraController(EngineContext* ctx, DirectX::XMFLOAT3 startPos)
            : engine(ctx), pos(startPos), yaw(0.0f), pitch(0.0f),
              moveSpeed(50.0f), mouseSensitivity(0.001f) {}

        void possess(camera& cam) override {
            pos = cam.getPosition();
            DirectX::XMFLOAT3 forward = cam.getForward();

            pitch = std::asin(forward.y);
            yaw = std::atan2(forward.x, forward.z);
        }

        void update(float deltaTime, camera& cam) override {
            if (!engine || !engine->input) return;

            auto* input = engine->input;

            if (input->isRightMouseDown()) {
                yaw += input->getMouseDeltaX() * mouseSensitivity;
                pitch -= input->getMouseDeltaY() * mouseSensitivity;

                const float PI_HALF = 1.570796f;
                if (pitch > PI_HALF - 0.01f) pitch = PI_HALF - 0.01f;
                if (pitch < -PI_HALF + 0.01f) pitch = -PI_HALF + 0.01f;
            }

            float cosPitch = std::cos(pitch);
            DirectX::XMFLOAT3 forward = {
                std::sin(yaw) * cosPitch,
                std::sin(pitch),
                std::cos(yaw) * cosPitch
            };
            DirectX::XMFLOAT3 right = {
                std::cos(yaw),
                0.0f,
                -std::sin(yaw)
            };

            float currentSpeed = moveSpeed * deltaTime;
            if (input->isKeyDown(VK_SHIFT)) currentSpeed *= 3.0f;

            if (input->isKeyDown('W')) { pos.x += forward.x * currentSpeed; pos.y += forward.y * currentSpeed; pos.z += forward.z * currentSpeed; }
            if (input->isKeyDown('S')) { pos.x -= forward.x * currentSpeed; pos.y -= forward.y * currentSpeed; pos.z -= forward.z * currentSpeed; }
            if (input->isKeyDown('A')) { pos.x -= right.x * currentSpeed; pos.y -= right.y * currentSpeed; pos.z -= right.z * currentSpeed; }
            if (input->isKeyDown('D')) { pos.x += right.x * currentSpeed; pos.y += right.y * currentSpeed; pos.z += right.z * currentSpeed; }
            if (input->isKeyDown('E')) pos.y += currentSpeed;
            if (input->isKeyDown('Q')) pos.y -= currentSpeed;

            cam.setPosition(pos.x, pos.y, pos.z);
            cam.lookAt(pos.x + forward.x, pos.y + forward.y, pos.z + forward.z);
        }

        void setSpeed(float speed) { moveSpeed = speed; }
        void setPosition(const DirectX::XMFLOAT3& newPos) { pos = newPos; }
    };

}
