#include "editor/panels/cameraPanel.h"

#include "editor/editorCamera.h"

#include <cstring>
#include <imgui.h>

using namespace DirectX;

namespace editor {
    namespace {
        constexpr float kRadToDeg = 180.0f / XM_PI;
        constexpr float kDegToRad = XM_PI / 180.0f;

        const ImVec4 kOkColour   { 0.45f, 0.85f, 0.50f, 1.0f };
        const ImVec4 kFailColour { 0.95f, 0.45f, 0.35f, 1.0f };

        void copyInto(char* buffer, int size, const std::string& text) {
            const int length = static_cast<int>(text.size());
            if (length >= size) {
                std::memcpy(buffer, text.data(), static_cast<size_t>(size - 1));
                buffer[size - 1] = '\0';
                return;
            }
            std::memcpy(buffer, text.data(), static_cast<size_t>(length));
            buffer[length] = '\0';
        }
    }

    void CameraPanel::setLocked(bool isLocked, const char* why) {
        locked     = isLocked;
        lockReason = (isLocked && why) ? why : "";
    }

    CameraState CameraPanel::liveState() const {
        if (!target) return CameraState{};
        return captureCameraState(*target);
    }

    void CameraPanel::applyState(const CameraState& state) {
        if (!target) return;
        applyCameraState(*target, state);
    }

    void CameraPanel::draw(bool* open) {
        ImGui::SetNextWindowSize(ImVec2(400, 620), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Camera Properties", open)) {
            ImGui::End();
            return;
        }

        if (!target) {
            ImGui::TextColored(kFailColour, "No viewport camera.");
            ImGui::End();
            return;
        }

        if (locked) {
            ImGui::TextColored(ImVec4(0.95f, 0.75f, 0.35f, 1.0f), "Camera is driven elsewhere.");
            ImGui::TextWrapped("%s", lockReason.c_str());
            ImGui::Spacing();
        }

        ImGui::BeginDisabled(locked);
        drawPose();
        drawLens();
        ImGui::EndDisabled();

        drawExport();

        ImGui::BeginDisabled(locked);
        drawImport();
        ImGui::EndDisabled();

        ImGui::End();
    }

    void CameraPanel::drawPose() {
        CameraState state = liveState();
        bool changed = false;

        ImGui::SeparatorText("Pose");

        float position[3] = { state.position.x, state.position.y, state.position.z };
        if (ImGui::DragFloat3("Position", position, 0.25f, 0.0f, 0.0f, "%.3f m")) {
            state.position = XMFLOAT3(position[0], position[1], position[2]);
            changed = true;
        }

        float yaw = state.yaw * kRadToDeg;
        if (ImGui::DragFloat("Yaw", &yaw, 0.25f, 0.0f, 0.0f, "%.2f deg")) {
            state.yaw = yaw * kDegToRad;
            changed = true;
        }

        float pitch = state.pitch * kRadToDeg;
        if (ImGui::DragFloat("Pitch", &pitch, 0.25f, -89.9f, 89.9f, "%.2f deg")) {
            state.pitch = pitch * kDegToRad;
            changed = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Positive pitch looks DOWN, matching the mouse-look this "
                              "camera has always used.");
        }

        if (ImGui::DragFloat("Pivot distance", &state.pivotDistance, 0.5f, 0.05f, 4000.0f, "%.2f m")) {
            changed = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("How far ahead the orbit/pan pivot sits, and what the voxel\n"
                              "extraction is handed as the look-at point. Middle-drag panning\n"
                              "scales with it.");
        }

        const XMFLOAT4 q = cameraOrientationQuaternion(state.yaw, state.pitch);
        ImGui::TextDisabled("Quaternion  %.4f, %.4f, %.4f, %.4f", q.x, q.y, q.z, q.w);

        if (changed) applyState(state);
    }

    void CameraPanel::drawLens() {
        CameraState state = liveState();
        bool changed = false;

        ImGui::SeparatorText("Lens");

        float fov = state.fovY * kRadToDeg;
        if (ImGui::SliderFloat("FOV (vertical)", &fov, 5.0f, 170.0f, "%.1f deg")) {
            state.fovY = fov * kDegToRad;
            changed = true;
        }

        if (ImGui::DragFloat("Near plane", &state.nearPlane, 0.01f, 0.0001f, 100.0f, "%.4f m")) {
            changed = true;
        }
        if (ImGui::DragFloat("Far plane", &state.farPlane, 5.0f, 0.01f, 100000.0f, "%.1f m")) {
            changed = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("The far plane is also what the voxel extraction is given, so\n"
                              "shortening it changes which cascades are asked for -- not just\n"
                              "what survives clipping.");
        }

        ImGui::SeparatorText("Navigation");

        if (ImGui::DragFloat("Fly speed", &state.flySpeed, 0.1f, 0.05f, 500.0f, "%.2f m/s")) {
            changed = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Right-drag + WASD. The mouse wheel changes this too.");
        }

        if (changed) applyState(state);
    }

    void CameraPanel::drawExport() {
        ImGui::SeparatorText("State JSON");

        const CameraState state = liveState();

        if (!exportBoxActive) {
            copyInto(exportBuffer, kJsonBufferSize, cameraStateToJson(state));
        }

        if (ImGui::Button("Copy to clipboard")) {
            const std::string text = cameraStateToJson(state);
            ImGui::SetClipboardText(text.c_str());
            copyInto(exportBuffer, kJsonBufferSize, text);
            importStatus = "Copied the current camera state to the clipboard.";
            importFailed = false;
        }

        ImGui::SameLine();
        if (ImGui::Button("Copy into Apply box")) {
            copyInto(importBuffer, kJsonBufferSize, cameraStateToJson(state));
            importStatus.clear();
            importFailed = false;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Stage the current vantage below, so you can fly away, edit a\n"
                              "field, and come back to it.");
        }

        const float height = ImGui::GetTextLineHeight() * 11.0f;
        ImGui::InputTextMultiline("##cameraExport", exportBuffer, kJsonBufferSize,
                                  ImVec2(-1.0f, height), ImGuiInputTextFlags_ReadOnly);

        exportBoxActive = ImGui::IsItemActive();
    }

    void CameraPanel::drawImport() {
        ImGui::SeparatorText("Apply JSON");

        if (ImGui::Button("Paste from clipboard")) {
            const char* text = ImGui::GetClipboardText();
            copyInto(importBuffer, kJsonBufferSize, text ? text : "");
            importStatus.clear();
            importFailed = false;
        }

        ImGui::SameLine();
        const bool apply = ImGui::Button("Apply");

        ImGui::SameLine();
        if (ImGui::Button("Clear")) {
            importBuffer[0] = '\0';
            importStatus.clear();
            importFailed = false;
        }

        const float height = ImGui::GetTextLineHeight() * 9.0f;
        ImGui::InputTextMultiline("##cameraImport", importBuffer, kJsonBufferSize,
                                  ImVec2(-1.0f, height));

        if (apply) {
            // Seeded from the live camera, so a partial document moves only what it names.
            const CameraStateParse parsed = cameraStateFromJson(importBuffer, liveState());
            if (parsed.ok) {
                applyState(parsed.state);
                importStatus = "Applied. The viewport moves this frame.";
                importFailed = false;
            } else {
                importStatus = parsed.error;
                importFailed = true;
            }
        }

        if (!importStatus.empty()) {
            ImGui::TextColored(importFailed ? kFailColour : kOkColour, "%s", importStatus.c_str());
        } else {
            ImGui::TextDisabled("Paste a state and press Apply. Fields the document omits "
                                "keep their current value.");
        }
    }
}
