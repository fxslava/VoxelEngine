#pragma once

#include "editor/cameraState.h"

#include <string>

namespace editor {
    class EditorCamera;

    // "Camera Properties": the live pose as editable numbers, plus the JSON round trip
    // that makes a vantage reproducible between sessions and between machines.
    //
    // It writes straight into EditorCamera, and EditorApp draws the UI BEFORE it updates
    // the camera and hands the matrices to the renderer -- so an Apply lands in the same
    // frame it was clicked, in both the viewport and the voxel extraction.
    class CameraPanel {
    public:
        void initialize(EditorCamera* camera) { target = camera; }

        void draw(bool* open);

        // Something else is driving the camera (the trace replay, the headless route).
        // The editing controls grey out rather than fighting it for the pose.
        void setLocked(bool isLocked, const char* why);

    private:
        CameraState liveState() const;
        void        applyState(const CameraState& state);

        void drawPose();
        void drawLens();
        void drawExport();
        void drawImport();

        EditorCamera* target = nullptr;

        bool        locked = false;
        std::string lockReason;

        // A camera state is ~450 bytes of JSON. 8 KB leaves room for a hand-annotated one
        // and still fits on the stack of the panel rather than in an allocation per frame.
        static constexpr int kJsonBufferSize = 8192;

        char exportBuffer[kJsonBufferSize] = {};
        char importBuffer[kJsonBufferSize] = {};

        // The export box refills from the live camera every frame EXCEPT while the caret
        // is in it, because refilling it would drop a selection mid-drag.
        bool exportBoxActive = false;

        std::string importStatus;
        bool        importFailed = false;
    };
}
