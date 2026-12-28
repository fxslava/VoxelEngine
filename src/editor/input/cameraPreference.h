#pragma once
#include <filesystem>
#include "core/cinematicSettings.h"

namespace editor {
std::filesystem::path cameraLightProfile();
CameraLightSettings loadCameraLight(const std::filesystem::path& path);
bool saveCameraLight(const std::filesystem::path& path, const CameraLightSettings& light);
inline bool cameraLightSaveFailed = false;
inline void persistCameraLight() {
    cameraLightSaveFailed = !saveCameraLight(cameraLightProfile(), gCameraLight);
}
inline void toggleCameraLight(bool persist = true) {
    static int previousMode = 1;
    if (gCameraLight.mode) {
        previousMode = gCameraLight.mode;
        gCameraLight.mode = 0;
    } else gCameraLight.mode = previousMode;
    if (persist) persistCameraLight();
}

// Independent of scene saves and keymap imports. A missing file means
// the interactive editor starts with terrain collision requested.
bool loadCameraCollision(const std::filesystem::path& path);
bool saveCameraCollision(const std::filesystem::path& path, bool enabled);
}
