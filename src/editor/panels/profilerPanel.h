#pragma once

// ============================================================================
// "Performance Profiler" -- the Gantt view over core::Profiler's ring.
//
// The panel OWNS NOTHING. It copies one frame out of the ring per draw and
// renders that copy, which is what lets Pause mean "hold this frame still" while
// the ring behind it keeps filling: a paused view is a copy, not a lock.
//
// The whole picture is ImDrawList. There is no ImGui widget for a Gantt chart and
// building one out of buttons would put a widget in the ID stack for every scope
// in the frame -- hundreds of them, most a pixel wide.
// ============================================================================

#include "core/profiler.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace editor {

    class ProfilerPanel {
    public:
        void draw(bool* open);

    private:
        void drawToolbar();
        void drawFrameStrip();
        void drawTimeline();
        void drawSummary();

        // Pulls the frame the view is pointed at out of the ring. Cheap enough to do every
        // frame: a frame is a few hundred 16-byte events.
        void syncFrame();

        // Frames the whole span of the displayed frame in the plot, with a margin.
        void fitView(float plotWidth);

        const std::string& nameOf(uint32_t id);
        uint32_t colourOf(uint32_t id);

        // ---- the displayed frame ----------------------------------------------------
        core::ProfileFrame m_frame;
        std::vector<core::ProfileFrameSummary> m_summaries;

        // Follow the newest closed frame. Cleared by clicking a column in the strip or by
        // pausing, because both of those mean "I want to look at THIS one".
        bool     m_followLive   = true;
        uint64_t m_selectedFrame = 0;

        // ---- the view transform -----------------------------------------------------
        // X is milliseconds from the frame origin; the plot maps [viewStart, viewStart +
        // width * msPerPixel] onto the canvas.
        float m_viewStartMs = 0.0f;
        float m_msPerPixel  = 0.02f;
        bool  m_viewSeeded  = false;

        // Set while the user is driving the view, so a new frame arriving does not yank
        // the window back to a fit.
        bool m_userFramed = false;

        bool m_autoFitOnFrameChange = true;

        // ---- per-lane row layout ----------------------------------------------------
        struct LaneRow {
            uint32_t lane   = 0;
            uint32_t depths = 0;   // rows this lane needs; 0 means it contributed nothing
            float    top    = 0.0f;
            float    height = 0.0f;
        };
        std::vector<LaneRow> m_laneRows;

        // ---- name/colour cache ------------------------------------------------------
        // Interned ids are stable for the life of the process, so a miss is resolved once.
        std::vector<std::string> m_names;
        std::vector<uint32_t>    m_colours;

        // ---- the aggregate table ----------------------------------------------------
        struct SummaryRow {
            uint32_t nameId = 0;
            uint8_t  lane   = 0;
            uint32_t calls  = 0;
            float    totalMs = 0.0f;
            float    maxMs   = 0.0f;
        };
        std::vector<SummaryRow> m_summaryRows;
        std::unordered_map<uint64_t, uint32_t> m_summaryIndex;

        bool m_showSummary = true;

        // The scope the cursor was over last draw, so the summary can highlight it.
        int32_t m_hoveredEvent = -1;
    };
}
