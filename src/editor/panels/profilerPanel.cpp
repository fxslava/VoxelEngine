#include "editor/panels/collectionLayout.h"
#include "editor/panels/profilerPanel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <imgui.h>

namespace editor {

    namespace {
        constexpr float kGutterWidth = 168.0f;
        constexpr float kRulerHeight = 22.0f;
        constexpr float kRowHeight   = 17.0f;
        constexpr float kRowGap      = 1.0f;
        constexpr float kLanePadding = 6.0f;

        constexpr float kStripHeight = 68.0f;

        // The two budgets every column of the frame strip is read against.
        constexpr float k60HzMs = 1000.0f / 60.0f;
        constexpr float k30HzMs = 1000.0f / 30.0f;

        ImU32 dim(ImU32 colour, float factor) {
            const ImU32 r = static_cast<ImU32>(((colour       ) & 0xFFu) * factor);
            const ImU32 g = static_cast<ImU32>(((colour >>  8u) & 0xFFu) * factor);
            const ImU32 b = static_cast<ImU32>(((colour >> 16u) & 0xFFu) * factor);
            return (colour & 0xFF000000u) | (b << 16u) | (g << 8u) | r;
        }

        // 1 / 2 / 5 x 10^k, so the ruler's labels stay round however far it is zoomed.
        float niceStep(float raw) {
            if (raw <= 0.0f) return 1.0f;
            const float magnitude = std::pow(10.0f, std::floor(std::log10(raw)));
            const float normalised = raw / magnitude;
            if (normalised <= 1.0f) return magnitude;
            if (normalised <= 2.0f) return magnitude * 2.0f;
            if (normalised <= 5.0f) return magnitude * 5.0f;
            return magnitude * 10.0f;
        }

        void formatMs(char* out, size_t size, float ms) {
            if (ms >= 1.0f)        std::snprintf(out, size, "%.2f ms", ms);
            else if (ms >= 0.001f) std::snprintf(out, size, "%.0f us", ms * 1000.0f);
            else                   std::snprintf(out, size, "%.0f ns", ms * 1000000.0f);
        }
    }

    const std::string& ProfilerPanel::nameOf(uint32_t id) {
        if (id >= m_names.size()) m_names.resize(id + 1u);
        if (m_names[id].empty()) m_names[id] = core::Profiler::get().nameOf(id);
        return m_names[id];
    }

    uint32_t ProfilerPanel::colourOf(uint32_t id) {
        if (id >= m_colours.size()) m_colours.resize(id + 1u, 0u);
        if (m_colours[id] == 0u) m_colours[id] = core::Profiler::get().colourOf(id);
        return m_colours[id];
    }

    void ProfilerPanel::syncFrame() {
        core::Profiler& profiler = core::Profiler::get();

        profiler.copySummaries(m_summaries);

        const uint64_t newest = profiler.newestClosedFrame();
        if (m_followLive && newest != 0) m_selectedFrame = newest;

        const uint64_t previous = m_frame.index;
        if (!profiler.copyFrame(m_selectedFrame, m_frame)) {
            // The ring has moved past the selection -- snap forward rather than showing a
            // blank panel, which reads as "the profiler is broken".
            if (newest != 0 && profiler.copyFrame(newest, m_frame)) {
                m_selectedFrame = newest;
            }
        }

        // Lane rows: a lane that contributed nothing to this frame takes no space at all,
        // so an idle GPU lane does not push the main thread off the top of the view.
        m_laneRows.assign(core::kProfileLaneCount, LaneRow{});
        for (uint32_t lane = 0; lane < core::kProfileLaneCount; ++lane) {
            m_laneRows[lane].lane = lane;
        }
        for (const core::ProfileEvent& event : m_frame.events) {
            if (event.lane >= core::kProfileLaneCount) continue;
            LaneRow& row = m_laneRows[event.lane];
            row.depths = std::max<uint32_t>(row.depths, static_cast<uint32_t>(event.depth) + 1u);
        }

        float top = 0.0f;
        for (LaneRow& row : m_laneRows) {
            if (row.depths == 0) { row.top = top; row.height = 0.0f; continue; }
            row.top    = top;
            row.height = static_cast<float>(row.depths) * (kRowHeight + kRowGap) + kLanePadding;
            top += row.height;
        }

        if (m_frame.index != previous && m_autoFitOnFrameChange && !m_userFramed) {
            m_viewSeeded = false;
        }
    }

    void ProfilerPanel::fitView(float plotWidth) {
        float spanMs = m_frame.cpuFrameMs;
        for (const core::ProfileEvent& event : m_frame.events) {
            spanMs = std::max(spanMs, event.endMs);
        }
        if (spanMs <= 0.0f) spanMs = 16.0f;

        m_viewStartMs = -spanMs * 0.02f;
        m_msPerPixel  = (spanMs * 1.04f) / std::max(plotWidth, 1.0f);
        m_viewSeeded  = true;
    }

    void ProfilerPanel::draw(bool* open) {
        ImGui::SetNextWindowSize(ImVec2(1100.0f, 620.0f), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Performance Profiler", open)) {
            ImGui::End();
            return;
        }

        syncFrame();

        drawToolbar();
        ImGui::Separator();
        drawFrameStrip();
        ImGui::Separator();
        if (m_showSummary && collection::canSplit(8)) {
            if (collection::beginUpper("Timeline size",3,4,.6f,ImGuiWindowFlags_NoScrollWithMouse))
                drawTimeline();
            ImGui::EndChild();
        } else drawTimeline();

        if (m_showSummary) {
            ImGui::Separator();
            drawSummary();
        }

        ImGui::End();
    }

    void ProfilerPanel::drawToolbar() {
        core::Profiler& profiler = core::Profiler::get();

        bool enabled = profiler.enabled();
        if (ImGui::Checkbox("Record", &enabled)) profiler.setEnabled(enabled);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Stops every scope at the source. The ring keeps whatever it\n"
                              "already holds, so turning this off freezes the last 120 frames\n"
                              "without paying for the next one.");
        }

        ImGui::SameLine();
        const bool paused = profiler.paused();
        if (ImGui::Button(paused ? "Resume" : "Pause", ImVec2(80.0f, 0.0f))) {
            profiler.setPaused(!paused);
            if (!paused) m_followLive = false;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Holds the ring still. GPU results for frames already in it\n"
                              "still land -- they name the frame they belong to.");
        }

        ImGui::SameLine();
        if (ImGui::Button("Clear")) {
            profiler.reset();
            m_frame.clear();
            m_summaries.clear();
            m_viewSeeded = false;
            m_userFramed = false;
        }

        ImGui::SameLine();
        ImGui::Checkbox("Follow live", &m_followLive);

        ImGui::SameLine();
        if (ImGui::Button("Fit")) {
            m_viewSeeded = false;
            m_userFramed = false;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Frames the whole frame in the timeline. Double-clicking the\n"
                              "timeline does the same thing.");
        }

        ImGui::SameLine();
        ImGui::Checkbox("Breakdown", &m_showSummary);

        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();

        const uint64_t oldest = profiler.oldestFrame();
        const uint64_t newest = profiler.newestClosedFrame();

        ImGui::Text("Frame %llu", static_cast<unsigned long long>(m_frame.index));
        ImGui::SameLine();
        ImGui::TextDisabled("(ring holds %llu..%llu)",
                            static_cast<unsigned long long>(oldest),
                            static_cast<unsigned long long>(newest));

        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();
        ImGui::Text("CPU %.2f ms", m_frame.cpuFrameMs);

        const uint32_t dropped = profiler.droppedEvents();
        if (dropped != 0) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.95f, 0.65f, 0.25f, 1.0f), "| %u dropped", dropped);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Events the ring refused: either a frame overflowed its\n"
                                  "4096-event cap, or a GPU result came back after its frame\n"
                                  "had been recycled. Neither corrupts what is drawn.");
            }
        }
    }

    void ProfilerPanel::drawFrameStrip() {
        ImDrawList* draw = ImGui::GetWindowDrawList();

        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const float  width  = std::max(ImGui::GetContentRegionAvail().x, 1.0f);

        ImGui::InvisibleButton("##frameStrip", ImVec2(width, kStripHeight));
        const bool hovered = ImGui::IsItemHovered();

        draw->AddRectFilled(origin, ImVec2(origin.x + width, origin.y + kStripHeight),
                            IM_COL32(24, 26, 31, 255));

        // The strip is scaled to the worst frame in the ring, floored at the 30 Hz budget
        // so a quiet ring does not make 2 ms look like a spike.
        float peak = k30HzMs;
        for (const core::ProfileFrameSummary& summary : m_summaries) {
            if (!summary.valid) continue;
            peak = std::max({ peak, summary.cpuMs, summary.gpuComputeMs, summary.gpuGraphicsMs });
        }

        const float columnWidth = width / static_cast<float>(core::Profiler::kRingFrames);
        const auto  yFor = [&](float ms) {
            const float t = std::min(ms / peak, 1.0f);
            return origin.y + kStripHeight - t * kStripHeight;
        };

        for (float budget : { k60HzMs, k30HzMs }) {
            const float y = yFor(budget);
            draw->AddLine(ImVec2(origin.x, y), ImVec2(origin.x + width, y),
                          IM_COL32(120, 120, 140, 90));
        }

        int32_t hoveredColumn = -1;
        if (hovered) {
            const float local = ImGui::GetIO().MousePos.x - origin.x;
            hoveredColumn = static_cast<int32_t>(local / std::max(columnWidth, 0.0001f));
        }

        for (uint32_t i = 0; i < m_summaries.size(); ++i) {
            const core::ProfileFrameSummary& summary = m_summaries[i];
            if (!summary.valid) continue;

            const float x0 = origin.x + static_cast<float>(i) * columnWidth;
            const float x1 = x0 + std::max(columnWidth - 1.0f, 1.0f);

            const bool selected = summary.index == m_frame.index;

            // CPU behind, the two GPU lanes as narrower bars in front, so a frame whose GPU
            // outruns its CPU is visible as a bar standing proud of the block behind it.
            draw->AddRectFilled(ImVec2(x0, yFor(summary.cpuMs)),
                                ImVec2(x1, origin.y + kStripHeight),
                                summary.cpuMs > k30HzMs ? IM_COL32(198, 92, 84, 255)
                              : summary.cpuMs > k60HzMs ? IM_COL32(198, 158, 84, 255)
                                                        : IM_COL32(86, 132, 178, 255));

            const float inner = std::max(columnWidth * 0.34f, 1.0f);
            if (summary.gpuComputeMs > 0.0f) {
                draw->AddRectFilled(ImVec2(x0, yFor(summary.gpuComputeMs)),
                                    ImVec2(x0 + inner, origin.y + kStripHeight),
                                    IM_COL32(126, 196, 128, 220));
            }
            if (summary.gpuGraphicsMs > 0.0f) {
                draw->AddRectFilled(ImVec2(x0 + inner, yFor(summary.gpuGraphicsMs)),
                                    ImVec2(x0 + inner * 2.0f, origin.y + kStripHeight),
                                    IM_COL32(168, 132, 210, 220));
            }

            if (selected) {
                draw->AddRect(ImVec2(x0 - 1.0f, origin.y),
                              ImVec2(x1 + 1.0f, origin.y + kStripHeight),
                              IM_COL32(255, 235, 160, 255));
            }

            if (hoveredColumn == static_cast<int32_t>(i)) {
                ImGui::BeginTooltip();
                ImGui::Text("Frame %llu", static_cast<unsigned long long>(summary.index));
                ImGui::Separator();
                ImGui::Text("CPU          %.3f ms", summary.cpuMs);
                ImGui::Text("GPU compute  %.3f ms", summary.gpuComputeMs);
                ImGui::Text("GPU graphics %.3f ms", summary.gpuGraphicsMs);
                ImGui::EndTooltip();

                if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    m_selectedFrame = summary.index;
                    m_followLive    = false;
                    core::Profiler::get().setPaused(true);
                }
            }
        }

        char label[32];
        formatMs(label, sizeof(label), peak);
        draw->AddText(ImVec2(origin.x + 4.0f, origin.y + 2.0f), IM_COL32(150, 150, 160, 200), label);
    }

    void ProfilerPanel::drawTimeline() {
        ImDrawList* draw = ImGui::GetWindowDrawList();
        ImGuiIO& io = ImGui::GetIO();

        float laneExtent = 0.0f;
        for (const LaneRow& row : m_laneRows) laneExtent += row.height;

        const float available = m_showSummary ? 0.f : ImGui::GetContentRegionAvail().y;
        const float canvasHeight = std::max(available, laneExtent + kRulerHeight + ImGui::GetStyle().ItemSpacing.y);
        const float canvasWidth  = std::max(ImGui::GetContentRegionAvail().x, kGutterWidth + 1.0f);

        const ImVec2 canvas = ImGui::GetCursorScreenPos();
        ImGui::InvisibleButton("##timeline", ImVec2(canvasWidth, canvasHeight),
                               ImGuiButtonFlags_MouseButtonLeft |
                               ImGuiButtonFlags_MouseButtonMiddle |
                               ImGuiButtonFlags_MouseButtonRight);

        const bool hovered = ImGui::IsItemHovered();

        const float plotX0 = canvas.x + kGutterWidth;
        const float plotX1 = canvas.x + canvasWidth;
        const float plotW  = std::max(plotX1 - plotX0, 1.0f);
        const float plotY0 = canvas.y + kRulerHeight;

        if (!m_viewSeeded) fitView(plotW);

        // ---- pan and zoom -----------------------------------------------------------
        if (hovered && io.MouseWheel != 0.0f) {
            const float anchorMs = m_viewStartMs + (io.MousePos.x - plotX0) * m_msPerPixel;
            const float factor   = std::pow(1.18f, -io.MouseWheel);

            // A floor of a nanosecond per pixel and a ceiling of a second: past either the
            // float arithmetic below stops being able to tell two events apart.
            m_msPerPixel  = std::clamp(m_msPerPixel * factor, 0.000001f, 10.0f);
            m_viewStartMs = anchorMs - (io.MousePos.x - plotX0) * m_msPerPixel;
            m_userFramed  = true;
        }

        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.0f)) {
            m_viewStartMs -= io.MouseDelta.x * m_msPerPixel;
            m_userFramed   = true;
        }

        if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            m_userFramed = false;
            fitView(plotW);
        }

        draw->PushClipRect(canvas, ImVec2(plotX1, canvas.y + canvasHeight), true);

        draw->AddRectFilled(canvas, ImVec2(plotX1, canvas.y + canvasHeight),
                            IM_COL32(20, 22, 26, 255));

        // ---- ruler ------------------------------------------------------------------
        const float stepMs = niceStep(110.0f * m_msPerPixel);
        const float firstTick = std::floor(m_viewStartMs / stepMs) * stepMs;
        const float lastMs = m_viewStartMs + plotW * m_msPerPixel;

        for (float t = firstTick; t <= lastMs; t += stepMs) {
            const float x = plotX0 + (t - m_viewStartMs) / m_msPerPixel;
            if (x < plotX0) continue;

            draw->AddLine(ImVec2(x, canvas.y), ImVec2(x, canvas.y + canvasHeight),
                          IM_COL32(52, 56, 64, 255));

            char label[32];
            formatMs(label, sizeof(label), t);
            draw->AddText(ImVec2(x + 3.0f, canvas.y + 3.0f), IM_COL32(150, 152, 162, 255), label);
        }

        // The frame's own wall time, so "the CPU frame ended here" is on the same picture
        // as the GPU work that had not finished by then.
        if (m_frame.cpuFrameMs > 0.0f) {
            const float x = plotX0 + (m_frame.cpuFrameMs - m_viewStartMs) / m_msPerPixel;
            if (x >= plotX0 && x <= plotX1) {
                draw->AddLine(ImVec2(x, canvas.y), ImVec2(x, canvas.y + canvasHeight),
                              IM_COL32(255, 235, 160, 140), 1.0f);
            }
        }

        // ---- lanes ------------------------------------------------------------------
        int32_t hoveredEvent = -1;

        for (const LaneRow& row : m_laneRows) {
            if (row.depths == 0) continue;

            const float top = plotY0 + row.top;

            draw->AddRectFilled(ImVec2(canvas.x, top), ImVec2(plotX1, top + row.height),
                                (row.lane % 2u) ? IM_COL32(26, 28, 33, 255)
                                                : IM_COL32(22, 24, 28, 255));
            draw->AddLine(ImVec2(canvas.x, top), ImVec2(plotX1, top),
                          IM_COL32(48, 52, 60, 255));
        }

        for (uint32_t i = 0; i < m_frame.events.size(); ++i) {
            const core::ProfileEvent& event = m_frame.events[i];
            if (event.lane >= core::kProfileLaneCount) continue;

            const LaneRow& row = m_laneRows[event.lane];
            if (row.depths == 0) continue;

            float x0 = plotX0 + (event.startMs - m_viewStartMs) / m_msPerPixel;
            float x1 = plotX0 + (event.endMs   - m_viewStartMs) / m_msPerPixel;

            if (x1 < plotX0 || x0 > plotX1) continue;

            // Sub-pixel scopes still have to be visible, or a storm of tiny launches looks
            // like an empty lane.
            if (x1 - x0 < 1.5f) x1 = x0 + 1.5f;

            const float y0 = plotY0 + row.top + kLanePadding * 0.5f
                           + static_cast<float>(event.depth) * (kRowHeight + kRowGap);
            const float y1 = y0 + kRowHeight;

            const ImU32 colour = colourOf(event.nameId);

            const float clipped0 = std::max(x0, plotX0);
            const float clipped1 = std::min(x1, plotX1);

            const bool over = hovered
                           && io.MousePos.x >= clipped0 && io.MousePos.x <= clipped1
                           && io.MousePos.y >= y0 && io.MousePos.y <= y1;
            if (over) hoveredEvent = static_cast<int32_t>(i);

            draw->AddRectFilled(ImVec2(clipped0, y0), ImVec2(clipped1, y1),
                                over ? colour : dim(colour, 0.82f), 2.0f);
            draw->AddRect(ImVec2(clipped0, y0), ImVec2(clipped1, y1),
                          IM_COL32(12, 12, 14, 160), 2.0f);

            const float boxWidth = clipped1 - clipped0;
            if (boxWidth > 26.0f) {
                const std::string& name = nameOf(event.nameId);
                draw->PushClipRect(ImVec2(clipped0 + 3.0f, y0), ImVec2(clipped1 - 2.0f, y1), true);
                draw->AddText(ImVec2(clipped0 + 4.0f, y0 + 1.0f),
                              IM_COL32(16, 16, 20, 255), name.c_str());
                draw->PopClipRect();
            }
        }

        // ---- lane gutter, painted last so a wide bar cannot run under the labels ------
        draw->AddRectFilled(canvas, ImVec2(canvas.x + kGutterWidth, canvas.y + canvasHeight),
                            IM_COL32(30, 32, 38, 255));
        draw->AddLine(ImVec2(canvas.x + kGutterWidth, canvas.y),
                      ImVec2(canvas.x + kGutterWidth, canvas.y + canvasHeight),
                      IM_COL32(60, 64, 72, 255));

        for (const LaneRow& row : m_laneRows) {
            if (row.depths == 0) continue;

            const core::ProfileLane lane = static_cast<core::ProfileLane>(row.lane);
            const float top = plotY0 + row.top;

            draw->AddText(ImVec2(canvas.x + 8.0f, top + 4.0f),
                          IM_COL32(214, 216, 224, 255), core::profileLaneName(lane));

            const core::Profiler::LaneStatus status = core::Profiler::get().laneStatus(lane);
            if (core::profileLaneIsGpu(lane) && !status.cpuAligned) {
                draw->AddText(ImVec2(canvas.x + 8.0f, top + 4.0f + ImGui::GetTextLineHeight()),
                              IM_COL32(210, 170, 110, 255), "zero = first GPU work");
            }
        }

        draw->PopClipRect();

        // ---- tooltip ----------------------------------------------------------------
        m_hoveredEvent = hoveredEvent;
        if (hoveredEvent >= 0) {
            const core::ProfileEvent& event = m_frame.events[static_cast<size_t>(hoveredEvent)];
            const core::ProfileLane lane = static_cast<core::ProfileLane>(event.lane);

            ImGui::BeginTooltip();
            ImGui::TextUnformatted(nameOf(event.nameId).c_str());
            ImGui::Separator();

            char duration[32];
            formatMs(duration, sizeof(duration), event.durationMs());
            ImGui::Text("Duration  %s", duration);
            ImGui::Text("Start     %.4f ms", static_cast<double>(event.startMs));
            ImGui::Text("End       %.4f ms", static_cast<double>(event.endMs));
            ImGui::Text("Lane      %s", core::profileLaneName(lane));
            ImGui::Text("Depth     %u", static_cast<uint32_t>(event.depth));

            const core::Profiler::LaneStatus status = core::Profiler::get().laneStatus(lane);
            if (core::profileLaneIsGpu(lane) && !status.note.empty()) {
                ImGui::Separator();
                ImGui::PushTextWrapPos(420.0f);
                ImGui::TextDisabled("%s", status.note.c_str());
                ImGui::PopTextWrapPos();
            }
            ImGui::EndTooltip();
        }

        if (hovered && hoveredEvent < 0) {
            ImGui::SetTooltip("Middle-drag to pan, mouse wheel to zoom, double-click to fit.");
        }
    }

    void ProfilerPanel::drawSummary() {
        m_summaryRows.clear();
        m_summaryIndex.clear();

        for (const core::ProfileEvent& event : m_frame.events) {
            const uint64_t key = (static_cast<uint64_t>(event.lane) << 32) | event.nameId;

            auto it = m_summaryIndex.find(key);
            if (it == m_summaryIndex.end()) {
                it = m_summaryIndex.emplace(key, static_cast<uint32_t>(m_summaryRows.size())).first;
                SummaryRow row;
                row.nameId = event.nameId;
                row.lane   = event.lane;
                m_summaryRows.push_back(row);
            }

            SummaryRow& row = m_summaryRows[it->second];
            ++row.calls;
            row.totalMs += event.durationMs();
            row.maxMs = std::max(row.maxMs, event.durationMs());
        }

        std::sort(m_summaryRows.begin(), m_summaryRows.end(),
                  [](const SummaryRow& a, const SummaryRow& b) { return a.totalMs > b.totalMs; });

        const int32_t hoveredName = m_hoveredEvent >= 0
            ? static_cast<int32_t>(m_frame.events[static_cast<size_t>(m_hoveredEvent)].nameId)
            : -1;

        const bool scroll=collection::canSplit(2);
        const ImGuiTableFlags flags = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg
                                    | (scroll?ImGuiTableFlags_ScrollY:0) | ImGuiTableFlags_SizingFixedFit;
        if (ImGui::BeginTable("##profileBreakdown", 5, flags)) {
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableSetupColumn("Scope", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Lane");
            ImGui::TableSetupColumn("Calls");
            ImGui::TableSetupColumn("Total");
            ImGui::TableSetupColumn("Max");
            ImGui::TableHeadersRow();

            for (const SummaryRow& row : m_summaryRows) {
                ImGui::TableNextRow();

                ImGui::TableNextColumn();

                // Painted rather than widgeted: a ColorButton per row would put one ID per
                // scope into the table, and they would all be "##swatch".
                const ImVec2 swatch = ImGui::GetCursorScreenPos();
                const float  side   = ImGui::GetTextLineHeight() - 4.0f;
                ImGui::GetWindowDrawList()->AddRectFilled(
                    ImVec2(swatch.x, swatch.y + 2.0f),
                    ImVec2(swatch.x + side, swatch.y + 2.0f + side),
                    colourOf(row.nameId), 2.0f);
                ImGui::Dummy(ImVec2(side, ImGui::GetTextLineHeight()));
                ImGui::SameLine();
                if (static_cast<int32_t>(row.nameId) == hoveredName) {
                    ImGui::TextColored(ImVec4(1.0f, 0.92f, 0.62f, 1.0f), "%s",
                                       nameOf(row.nameId).c_str());
                } else {
                    ImGui::TextUnformatted(nameOf(row.nameId).c_str());
                }

                ImGui::TableNextColumn();
                ImGui::TextDisabled("%s",
                    core::profileLaneName(static_cast<core::ProfileLane>(row.lane)));

                ImGui::TableNextColumn();
                ImGui::Text("%u", row.calls);

                ImGui::TableNextColumn();
                ImGui::Text("%.3f ms", static_cast<double>(row.totalMs));

                ImGui::TableNextColumn();
                ImGui::Text("%.3f ms", static_cast<double>(row.maxMs));
            }

            ImGui::EndTable();
        }
    }
}
