#pragma once

#include "core/asyncProgress.h"

#include <cstdint>
#include <string>

namespace editor {
    enum class LoadingOverlayAnchor : uint8_t {
        Centre = 0,
        BottomRight,
    };

    struct LoadingOverlayState {
        bool visible = false;

        std::string title = "Loading";

        float fraction = 0.0f;

        std::string status;

        std::string detail;

        bool cancellable = false;

        bool indeterminate = false;

        bool dimBackground = true;

        LoadingOverlayAnchor anchor = LoadingOverlayAnchor::Centre;
    };

    class LoadingOverlay {
    public:
        void draw(const LoadingOverlayState& state);

        void setWindowId(const char* id) { windowId = id; }

        bool consumeCancelRequest() {
            const bool requested = cancelRequested;
            cancelRequested = false;
            return requested;
        }

        void setSpinnerPhase(float seconds) { phase = seconds; }

    private:
        bool cancelRequested = false;

        float phase = 0.0f;

        float shownFraction = 0.0f;

        const char* windowId = "##LoadingOverlay";

        float smoothTowards(float target);
    };
}
