#pragma once
#include "editor/editorCamera.h"
#include <algorithm>

namespace editor::route {
    struct CameraWaypoint {
        uint64_t          untilFrame;
        DirectX::XMFLOAT3 eye;
        float             yaw;
        float             pitch;
        float             pivotDistance;
    };

    constexpr CameraWaypoint kHeadlessRoute[] = {
        { 300, { 0.0f,   30.0f, -120.0f },  0.00f, 0.15f, 130.0f },
        { 600, { 350.0f, 110.0f, -450.0f }, -0.66f, 0.25f, 580.0f },
        { 900, { 0.0f,  240.0f, -800.0f },  0.00f, 0.35f, 840.0f },
    };

    constexpr uint64_t kWaypointBlendFrames = 60;

    inline float easeInOut(float t) {
        t = std::clamp(t, 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    inline float lerp(float a, float b, float t) { return a + (b - a) * t; }

    inline float lerpAngle(float a, float b, float t) {
        float delta = b - a;
        while (delta >  DirectX::XM_PI) delta -= DirectX::XM_2PI;
        while (delta < -DirectX::XM_PI) delta += DirectX::XM_2PI;
        return a + delta * t;
    }

    inline void apply(EditorCamera& camera, uint64_t frameIndex) {
        constexpr size_t kCount = sizeof(kHeadlessRoute) / sizeof(kHeadlessRoute[0]);

        size_t segment = kCount - 1;
        for (size_t i = 0; i < kCount; ++i) {
            if (frameIndex <= kHeadlessRoute[i].untilFrame) { segment = i; break; }
        }

        const CameraWaypoint& here = kHeadlessRoute[segment];

        float blend = 0.0f;
        if (segment + 1 < kCount) {
            const uint64_t blendFrom = (here.untilFrame >= kWaypointBlendFrames)
                                     ? here.untilFrame - kWaypointBlendFrames : 0;
            if (frameIndex > blendFrom) {
                blend = easeInOut(static_cast<float>(frameIndex - blendFrom)
                                / static_cast<float>(kWaypointBlendFrames));
            }
        }

        const CameraWaypoint& next = kHeadlessRoute[std::min(segment + 1, kCount - 1)];

        const DirectX::XMFLOAT3 eye{ lerp(here.eye.x, next.eye.x, blend),
                                     lerp(here.eye.y, next.eye.y, blend),
                                     lerp(here.eye.z, next.eye.z, blend) };

        camera.setPose(eye,
                       lerpAngle(here.yaw,   next.yaw,   blend),
                       lerp(here.pitch,      next.pitch, blend),
                       lerp(here.pivotDistance, next.pivotDistance, blend));
    }
}
