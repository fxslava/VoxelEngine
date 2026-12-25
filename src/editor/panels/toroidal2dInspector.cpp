#include "editor/panels/toroidal2dInspector.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <imgui.h>
#include <unordered_map>
#include <vector>

namespace editor {
    namespace {
        ImU32 toImU32(const DirectX::XMFLOAT4& c) {
            return IM_COL32(static_cast<int>(std::clamp(c.x, 0.0f, 1.0f) * 255.0f),
                            static_cast<int>(std::clamp(c.y, 0.0f, 1.0f) * 255.0f),
                            static_cast<int>(std::clamp(c.z, 0.0f, 1.0f) * 255.0f),
                            static_cast<int>(std::clamp(c.w, 0.0f, 1.0f) * 255.0f));
        }

        constexpr ImU32 kEmptyFill    = IM_COL32(26, 28, 32, 255);
        constexpr ImU32 kEmptyEdge    = IM_COL32(96, 44, 44, 255);
        constexpr ImU32 kOutsideFill  = IM_COL32(14, 14, 16, 255);
        constexpr ImU32 kOutsideEdge  = IM_COL32(40, 42, 46, 255);
        constexpr ImU32 kCellEdge     = IM_COL32(70, 74, 82, 255);
        constexpr ImU32 kSeamEdge     = IM_COL32(255, 214, 64, 255);
        constexpr ImU32 kWindowEdge   = IM_COL32(90, 230, 255, 255);
        constexpr ImU32 kWorldEdge    = IM_COL32(130, 136, 150, 255);
        constexpr ImU32 kCameraMark   = IM_COL32(255, 255, 255, 255);
        constexpr ImU32 kStaleEdge    = IM_COL32(255, 90, 90, 255);
        constexpr ImU32 kHoverEdge    = IM_COL32(120, 220, 255, 255);
        constexpr ImU32 kLabel        = IM_COL32(150, 155, 165, 255);

        // ANSWERED, AND THE ANSWER WAS "NOTHING". Its own fill because it is neither a hole
        // nor a fill: the bake wrote no density in this sector, the sweep has recorded that,
        // and it will never propose the cell again. Painting it like a miss sends someone
        // looking for a streaming bug in empty sky.
        constexpr ImU32 kAbsentFill   = IM_COL32(30, 33, 38, 255);
        constexpr ImU32 kAbsentEdge   = IM_COL32(62, 68, 78, 255);

        // The 4x4x4 breakdown's four states.
        constexpr ImU32 kChunkResident = IM_COL32(94, 214, 122, 255);
        constexpr ImU32 kChunkBaked    = IM_COL32(224, 168, 72, 255);
        constexpr ImU32 kChunkAir      = IM_COL32(38, 41, 47, 255);
        constexpr ImU32 kChunkGhost    = IM_COL32(226, 92, 226, 255);
        constexpr ImU32 kChunkEdge     = IM_COL32(18, 19, 22, 255);

        void bytesLabel(uint64_t bytes, char* buffer, size_t capacity) {
            if (bytes >= 1024ull * 1024ull) {
                std::snprintf(buffer, capacity, "%.2f MiB", bytes / (1024.0 * 1024.0));
            } else if (bytes >= 1024ull) {
                std::snprintf(buffer, capacity, "%.1f KiB", bytes / 1024.0);
            } else {
                std::snprintf(buffer, capacity, "%llu B", (unsigned long long)bytes);
            }
        }

        // THE 64 CHUNKS INSIDE ONE SECTOR, as `edge` layers of `edge`^2.
        //
        // The cell colour says ONE thing about a whole sector, and a container is SPARSE --
        // so a sector holding one chunk and a sector holding all 64 are the same square.
        // This is the breakdown that separates them, and it is the only place the view can
        // answer "is that particular chunk baked, and is it decoded right now".
        //
        // Two masks, four states, and the fourth is the one worth drawing loudly: RESIDENT
        // WITHOUT BAKED is a page in the cube that the occupancy mirror does not account
        // for, which is the two tables disagreeing rather than a sparse bake.
        //
        // No hover here. The grid lives inside a tooltip that follows the cursor, so a
        // chunk square can never be pointed at -- the layers carry their own LOD0 chunk
        // coordinates instead, which is what makes a reading here comparable with a log line.
        void drawChunkBreakdown(const ToroidalCellRow& cell, uint32_t edge,
                                int32_t cornerX, int32_t cornerY, int32_t cornerZ,
                                int32_t step) {
            if (edge == 0) return;

            const float sq     = 14.0f;
            const float gap    = 14.0f;
            const float header = 16.0f;
            const float layerW = sq * static_cast<float>(edge);

            ImDrawList* draw  = ImGui::GetWindowDrawList();
            const ImVec2 base = ImGui::GetCursorScreenPos();

            ImGui::Dummy(ImVec2((layerW + gap) * static_cast<float>(edge),
                                layerW + header + 4.0f));

            for (uint32_t ly = 0; ly < edge; ++ly) {
                const float ox = base.x + (layerW + gap) * static_cast<float>(ly);

                // The layer's own LOD0 chunk Y, not its index in the sector. One is
                // comparable with every other number the engine prints and the other is not.
                char label[24];
                std::snprintf(label, sizeof(label), "y=%d",
                              cornerY + static_cast<int32_t>(ly) * step);
                draw->AddText(ImVec2(ox, base.y), kLabel, label);

                for (uint32_t lz = 0; lz < edge; ++lz) {
                    for (uint32_t lx = 0; lx < edge; ++lx) {
                        const uint32_t slot = toroidalChunkSlot(lx, ly, lz, edge);

                        const bool baked    = ((cell.occupancy      >> slot) & 1ull) != 0ull;
                        const bool resident = ((cell.residentChunks >> slot) & 1ull) != 0ull;

                        const ImVec2 lo(ox + sq * static_cast<float>(lx),
                                        base.y + header + sq * static_cast<float>(lz));
                        const ImVec2 hi(lo.x + sq - 2.0f, lo.y + sq - 2.0f);

                        ImU32 fill = kChunkAir;
                        if (resident && baked) fill = kChunkResident;
                        else if (baked)        fill = kChunkBaked;
                        else if (resident)     fill = kChunkGhost;

                        draw->AddRectFilled(lo, hi, fill, 2.0f);
                        draw->AddRect(lo, hi, kChunkEdge, 2.0f, 0, 1.0f);
                    }
                }
            }

            ImGui::TextDisabled("x -> across each layer (%d..%d), z v down (%d..%d), "
                                "one layer per y",
                                cornerX, cornerX + (int32_t)(edge - 1) * step,
                                cornerZ, cornerZ + (int32_t)(edge - 1) * step);
        }

        // Three axis values as an indexable triple, so a plane's axis indices can address
        // them without a second switch that could fall out of step with the first.
        struct Triple {
            int32_t v[3] = { 0, 0, 0 };
        };

        Triple tripleOf(int32_t x, int32_t y, int32_t z) {
            Triple t; t.v[0] = x; t.v[1] = y; t.v[2] = z; return t;
        }

        DirectX::XMFLOAT4 cellColour(const ToroidalCellRow& cell, ToroidalColorMode mode,
                                     uint32_t cascades, uint64_t largest) {
            switch (mode) {
                case ToroidalColorMode::SectorId: {
                    uint64_t x = (cell.key ? cell.key : cell.sectorIndex)
                               * 0x9E3779B97F4A7C15ull;
                    x ^= (x >> 29); x *= 0xBF58476D1CE4E5B9ull; x ^= (x >> 32);
                    const auto ch = [&](uint32_t s) {
                        return 0.35f + 0.65f * (float)((x >> s) & 0xFFu) / 255.0f;
                    };
                    return DirectX::XMFLOAT4(ch(0), ch(8), ch(16), 1.0f);
                }
                case ToroidalColorMode::Bytes: {
                    const float t = static_cast<float>(cell.bytes)
                                  / static_cast<float>(std::max<uint64_t>(1, largest));
                    return DirectX::XMFLOAT4(std::clamp(t * 1.8f, 0.0f, 1.0f),
                                             std::clamp(t * 1.1f + 0.15f, 0.0f, 1.0f),
                                             std::clamp(1.0f - t * 1.4f, 0.0f, 1.0f), 1.0f);
                }
                case ToroidalColorMode::Cascade:
                default:
                    return toroidalCascadeColour(cell.lod, cascades, 1.0f);
            }
        }
    }

    // ===================================================================================
    // ALL CASCADES AT ONCE, IN LOD0 SECTOR UNITS.
    //
    // Every other view in this window shows one cascade, and one cascade is always
    // self-consistent -- its origin is on a sector boundary, its cells wrap correctly, its
    // camera sits inside it. What no single-cascade view can show is whether the eleven of
    // them AGREE: a coarse window is the parent of the finer one nested inside it, and an
    // origin rule that is one sector out on one cascade leaves a face where the coarse
    // window stops short of the fine one. Terrain in that band is resident at neither
    // cascade, and both windows look perfect on their own.
    //
    // So this projects them all onto the LOD0 sector grid, where "encloses" is a plain
    // integer comparison, and it says so in words as well as in pixels -- an eyeballed
    // rectangle at 8 px a cell cannot resolve one sector.
    // ===================================================================================
    void Toroidal2DInspector::renderAllLodsOverlay(const ToroidalCacheView& view) {
        const Toroidal2DAxes axes = toroidal2DAxes(settings.plane);
        const char* axisNames[3] = { "X", "Y", "Z" };

        // Cascades in COARSEST-FIRST order, so the fine ones draw on top of the coarse
        // ones rather than under them. Sorted rather than assumed: `windows` is built by
        // whoever snapshotted it and a reversed run here is a picture that reads backwards.
        std::vector<const ToroidalWindowRow*> rows;
        rows.reserve(view.windows.size());
        for (const ToroidalWindowRow& row : view.windows) {
            if (row.dimSectors == 0) continue;
            if (row.lod < 32u && !(settings.overlayLodMask & (1u << row.lod))) continue;
            rows.push_back(&row);
        }
        std::sort(rows.begin(), rows.end(),
                  [](const ToroidalWindowRow* a, const ToroidalWindowRow* b) {
                      return a->lod > b->lod;
                  });

        if (rows.empty()) {
            ImGui::TextDisabled("No cascade is selected.");
            return;
        }

        // ---- controls ----------------------------------------------------------------

        ImGui::Checkbox("Resident cells", &settings.overlayCells);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(120.0f);
        ImGui::SliderFloat("Fill", &settings.overlayFillAlpha, 0.0f, 0.6f, "%.2f");

        ImGui::TextUnformatted("Cascades");
        for (const ToroidalWindowRow& row : view.windows) {
            if (row.lod >= 32u) continue;
            ImGui::SameLine();
            bool on = (settings.overlayLodMask & (1u << row.lod)) != 0u;

            char id[16];
            std::snprintf(id, sizeof(id), "%u##ovl", row.lod);
            ImGui::PushStyleColor(ImGuiCol_Text,
                                  toImU32(toroidalCascadeColour(row.lod, view.cascades, 1.0f)));
            if (ImGui::Checkbox(id, &on)) {
                settings.overlayLodMask ^= (1u << row.lod);
            }
            ImGui::PopStyleColor();
        }

        // ---- the extent, in LOD0 sectors ----------------------------------------------
        //
        // THE WORLD, not the union of the windows. A deep cascade's window is 1024 LOD0
        // sectors across over a world of 32, so fitting them all would draw the world as
        // one cell and every crack at a thirtieth of a pixel. The coarse rectangles are
        // clipped instead, and the table below prints their true spans.
        const ToroidalWindowRow* lod0 = nullptr;
        for (const ToroidalWindowRow& row : view.windows) {
            if (row.lod == 0) { lod0 = &row; break; }
        }
        if (!lod0) { ImGui::TextDisabled("No LOD0 window to project onto."); return; }

        const Triple worldGrid = tripleOf((int32_t)lod0->sectorGridX,
                                          (int32_t)lod0->sectorGridY,
                                          (int32_t)lod0->sectorGridZ);
        const Triple camera = tripleOf(lod0->cameraSx, lod0->cameraSy, lod0->cameraSz);

        Triple lowBound, highBound;
        for (uint32_t a = 0; a < 3; ++a) {
            lowBound.v[a]  = -settings.margin;
            highBound.v[a] = worldGrid.v[a] + settings.margin;
        }

        const int32_t depthLo = lowBound.v[axes.depth];
        const int32_t depthHi = highBound.v[axes.depth];
        settings.sliceDepth = std::clamp(settings.sliceDepth, depthLo, depthHi - 1);

        ImGui::SetNextItemWidth(240.0f);
        ImGui::SliderInt("Slice depth", &settings.sliceDepth, depthLo, depthHi - 1,
                         "LOD0 sector %d");
        ImGui::SameLine();
        ImGui::TextDisabled("(along %s)", axisNames[axes.depth]);
        ImGui::SameLine();
        if (ImGui::SmallButton("Follow camera")) settings.sliceDepth = camera.v[axes.depth];

        ImGui::Separator();

        // ---- the crack test, in words -------------------------------------------------
        //
        // Between CONSECUTIVE DRAWN cascades. Not lod against lod+1 by number: hiding a
        // cascade with the checkboxes above would otherwise report a crack between two
        // windows that have a third between them doing the covering.
        struct Crack { uint32_t coarse = 0, fine = 0, axis = 0; int side = 0; };
        std::vector<Crack> cracks;

        for (size_t i = 1; i < rows.size(); ++i) {
            const ToroidalWindowRow& coarse = *rows[i - 1];
            const ToroidalWindowRow& fine   = *rows[i];

            uint32_t axis = 0;
            int side = 0;
            if (!toroidalWindowEncloses(coarse, fine, axis, side)) {
                cracks.push_back({ coarse.lod, fine.lod, axis, side });
            }
        }

        if (cracks.empty()) {
            ImGui::TextColored(ImVec4(0.45f, 0.9f, 0.5f, 1.0f),
                               "Nested: every drawn cascade encloses the one below it on all "
                               "three axes.");
        } else {
            for (const Crack& crack : cracks) {
                ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f),
                                   "CRACK: L%u does not reach L%u's %s%s face -- terrain in "
                                   "that band is resident at neither cascade.",
                                   crack.coarse, crack.fine,
                                   crack.side < 0 ? "-" : "+", axisNames[crack.axis]);
            }
        }

        ImGui::TextDisabled("Axes are LOD0 SECTOR coordinates: a cascade-N cell is drawn at "
                            "index << N, one << N sectors wide. Outlines are the windows; "
                            "fills are what is resident.");

        // A TRUNCATED SNAPSHOT LOOKS EXACTLY LIKE A HALF-EMPTY CACHE here, and this view is
        // the one that gets believed about coverage.
        if (view.droppedCells > 0) {
            ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.25f, 1.0f),
                               "Snapshot truncated: %u cell(s) dropped. Fills are INCOMPLETE; "
                               "the window outlines are not affected.", view.droppedCells);
        }

        ImGui::Spacing();

        // ---- the grid -------------------------------------------------------------------

        const int32_t cols = highBound.v[axes.horizontal] - lowBound.v[axes.horizontal];
        const int32_t rows2 = highBound.v[axes.vertical] - lowBound.v[axes.vertical];
        if (cols <= 0 || rows2 <= 0) return;

        const float gutter = 24.0f;

        float cell = settings.cellPixels;
        if (settings.fitToWindow) {
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const float usable = std::min(avail.x, avail.y) - gutter - 8.0f;
            cell = std::clamp(usable / static_cast<float>(std::max(cols, rows2)), 3.0f, 48.0f);
        }

        const ImVec2 topLeft = ImGui::GetCursorScreenPos();
        const ImVec2 gridTopLeft(topLeft.x + gutter, topLeft.y + gutter);

        ImDrawList* draw = ImGui::GetWindowDrawList();
        ImGui::Dummy(ImVec2(cell * cols + gutter, cell * rows2 + gutter));

        // Grid coordinate -> pixels. Fractional on purpose: a coarse cascade's rectangle
        // does not land on a LOD0 cell boundary when it is clipped, and snapping it would
        // hide exactly the sub-cell misalignment this view is for.
        const auto px = [&](float h, float v) {
            return ImVec2(gridTopLeft.x + cell * (h - (float)lowBound.v[axes.horizontal]),
                          gridTopLeft.y + cell * (v - (float)lowBound.v[axes.vertical]));
        };

        // The empty LOD0 lattice underneath everything, so the projection has a ruler.
        for (int32_t r = 0; r < rows2; ++r) {
            for (int32_t c = 0; c < cols; ++c) {
                const int32_t h = lowBound.v[axes.horizontal] + c;
                const int32_t v = lowBound.v[axes.vertical] + r;

                const bool inWorld = h >= 0 && h < worldGrid.v[axes.horizontal]
                                  && v >= 0 && v < worldGrid.v[axes.vertical];

                const ImVec2 lo = px((float)h, (float)v);
                const ImVec2 hi(lo.x + cell - 1.0f, lo.y + cell - 1.0f);

                draw->AddRectFilled(lo, hi, inWorld ? kEmptyFill : kOutsideFill, 1.0f);
                draw->AddRect(lo, hi, inWorld ? kCellEdge : kOutsideEdge, 1.0f, 0, 1.0f);
            }
        }

        // ---- one pass per cascade, coarsest first ---------------------------------------

        for (size_t i = 0; i < rows.size(); ++i) {
            const ToroidalWindowRow& row = *rows[i];
            const uint32_t lod  = row.lod;
            const int32_t  step = 1 << lod;             // LOD0 sectors across one cell here

            const DirectX::XMFLOAT4 rgb = toroidalCascadeColour(lod, view.cascades, 1.0f);

            if (settings.overlayCells && settings.overlayFillAlpha > 0.0f) {
                const DirectX::XMFLOAT4 faded(rgb.x, rgb.y, rgb.z, settings.overlayFillAlpha);
                const ImU32 fill = toImU32(faded);

                for (const ToroidalCellRow& c : view.cells) {
                    if (c.lod != lod) continue;

                    const Triple at = tripleOf(c.sx, c.sy, c.sz);

                    // THE SLICE, AT THIS CASCADE'S SCALE. A coarse cell spans `step` LOD0
                    // sectors on the depth axis too, so it is on screen whenever the slice
                    // falls anywhere inside it -- testing the projected corner alone would
                    // show a coarse cascade only on every 2^N-th slice.
                    const int32_t d0 = toroidalToLod0Sector(at.v[axes.depth], lod);
                    if (settings.sliceDepth < d0 || settings.sliceDepth >= d0 + step) continue;

                    const float h = (float)toroidalToLod0Sector(at.v[axes.horizontal], lod);
                    const float v = (float)toroidalToLod0Sector(at.v[axes.vertical], lod);

                    draw->AddRectFilled(px(h, v), px(h + step, v + step), fill, 2.0f);
                }
            }

            // The window outline. Thicker for finer cascades so the innermost rectangle --
            // the one whose alignment matters most -- is the one that reads first.
            const ToroidalLod0Span span = toroidalWindowInLod0Sectors(row);
            const float thickness = 1.5f + 1.5f * (float)(rows.size() - 1 - i)
                                         / (float)std::max<size_t>(1, rows.size() - 1);

            draw->AddRect(px((float)span.lo[axes.horizontal], (float)span.lo[axes.vertical]),
                          px((float)span.hi[axes.horizontal], (float)span.hi[axes.vertical]),
                          toImU32(rgb), 2.0f, 0, thickness);
        }

        // ---- the failing faces, over the top --------------------------------------------
        for (const Crack& crack : cracks) {
            const ToroidalWindowRow* fine = nullptr;
            for (const ToroidalWindowRow* row : rows) {
                if (row->lod == crack.fine) { fine = row; break; }
            }
            if (!fine) continue;

            const ToroidalLod0Span span = toroidalWindowInLod0Sectors(*fine);

            // Only a crack on an axis the picture actually shows can be drawn. One on the
            // depth axis is still reported in words above, which is why that report is not
            // conditional on this.
            if (crack.axis == axes.depth) continue;

            const bool horizontal = crack.axis == axes.horizontal;
            const float at = crack.side < 0 ? (float)span.lo[crack.axis]
                                            : (float)span.hi[crack.axis];

            const ImVec2 a = horizontal ? px(at, (float)span.lo[axes.vertical])
                                        : px((float)span.lo[axes.horizontal], at);
            const ImVec2 b = horizontal ? px(at, (float)span.hi[axes.vertical])
                                        : px((float)span.hi[axes.horizontal], at);

            draw->AddLine(a, b, kStaleEdge, 4.0f);
        }

        // The camera, in LOD0 sectors.
        {
            const ImVec2 lo = px((float)camera.v[axes.horizontal],
                                 (float)camera.v[axes.vertical]);
            const ImVec2 centre(lo.x + cell * 0.5f, lo.y + cell * 0.5f);
            draw->AddCircle(centre, std::max(cell * 0.32f, 3.0f), kCameraMark, 12, 2.0f);
        }

        draw->AddText(ImVec2(gridTopLeft.x + cell * cols + 6.0f,
                             gridTopLeft.y - gutter + 6.0f),
                      kLabel, axisNames[axes.horizontal]);
        draw->AddText(ImVec2(gridTopLeft.x - gutter + 2.0f,
                             gridTopLeft.y + cell * rows2 + 4.0f),
                      kLabel, axisNames[axes.vertical]);

        // ---- the same thing as numbers ---------------------------------------------------
        //
        // The picture cannot resolve one sector at these cell sizes, and one sector is
        // exactly the error this mode is looking for.
        if (ImGui::BeginTable("cascade spans", 5,
                              ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg)) {
            ImGui::TableSetupColumn("LOD");
            ImGui::TableSetupColumn("dim");
            ImGui::TableSetupColumn("origin (own sectors)");
            ImGui::TableSetupColumn("span (LOD0 sectors)");
            ImGui::TableSetupColumn("encloses the next");
            ImGui::TableHeadersRow();

            for (size_t i = 0; i < rows.size(); ++i) {
                const ToroidalWindowRow& row = *rows[i];
                const ToroidalLod0Span span = toroidalWindowInLod0Sectors(row);

                ImGui::TableNextRow();

                const DirectX::XMFLOAT4 swatch =
                    toroidalCascadeColour(row.lod, view.cascades, 1.0f);

                ImGui::TableNextColumn();
                ImGui::TextColored(ImVec4(swatch.x, swatch.y, swatch.z, swatch.w),
                                   "L%u", row.lod);

                ImGui::TableNextColumn();
                ImGui::Text("%u^3", row.dimSectors);

                ImGui::TableNextColumn();
                ImGui::Text("%d, %d, %d", row.originSx, row.originSy, row.originSz);

                ImGui::TableNextColumn();
                ImGui::Text("[%d,%d) [%d,%d) [%d,%d)",
                            span.lo[0], span.hi[0], span.lo[1], span.hi[1],
                            span.lo[2], span.hi[2]);

                ImGui::TableNextColumn();
                if (i + 1 >= rows.size()) {
                    ImGui::TextDisabled("finest drawn");
                } else {
                    uint32_t axis = 0;
                    int side = 0;
                    if (toroidalWindowEncloses(row, *rows[i + 1], axis, side)) {
                        ImGui::TextColored(ImVec4(0.45f, 0.9f, 0.5f, 1.0f), "yes");
                    } else {
                        ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "NO (%s%s)",
                                           side < 0 ? "-" : "+", axisNames[axis]);
                    }
                }
            }
            ImGui::EndTable();
        }
    }

    void Toroidal2DInspector::render() {
        if (!settings.open) return;

        ImGui::SetNextWindowSize(ImVec2(680.0f, 680.0f), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("[Debug] Toroidal 2D Inspector", &settings.open)) {
            ImGui::End();
            return;
        }

        if (!data || !data->available || data->windows.empty()) {
            ImGui::TextDisabled("No streaming manager. There is no toroidal array to inspect.");
            ImGui::End();
            return;
        }

        const ToroidalCacheView& view = *data;

        // ---- controls ----------------------------------------------------------------

        settings.lod = std::min(settings.lod, view.cascades ? view.cascades - 1u : 0u);

        char label[24];
        std::snprintf(label, sizeof(label), "LOD %u", settings.lod);

        ImGui::SetNextItemWidth(120.0f);
        if (ImGui::BeginCombo("Cascade", label)) {
            for (uint32_t lod = 0; lod < view.cascades; ++lod) {
                char item[24];
                std::snprintf(item, sizeof(item), "LOD %u", lod);
                if (ImGui::Selectable(item, settings.lod == lod)) settings.lod = lod;
            }
            ImGui::EndCombo();
        }

        ImGui::SameLine();
        ImGui::TextUnformatted("  Plane");
        for (uint32_t i = 0; i < (uint32_t)Toroidal2DPlane::Count; ++i) {
            ImGui::SameLine();
            if (ImGui::RadioButton(kToroidal2DPlaneNames[i], (uint32_t)settings.plane == i)) {
                settings.plane = (Toroidal2DPlane)i;
            }
        }

        // THE SPACE. The two questions this window can answer, and they are different --
        // see Toroidal2DSpace.
        ImGui::TextUnformatted("Axes");
        for (uint32_t i = 0; i < (uint32_t)Toroidal2DSpace::Count; ++i) {
            ImGui::SameLine();
            if (ImGui::RadioButton(kToroidal2DSpaceNames[i], (uint32_t)settings.space == i)) {
                settings.space = (Toroidal2DSpace)i;
            }
        }

        if (settings.space == Toroidal2DSpace::AllLods) {
            renderAllLodsOverlay(view);
            ImGui::End();
            return;
        }

        const ToroidalWindowRow* window = nullptr;
        for (const ToroidalWindowRow& row : view.windows) {
            if (row.lod == settings.lod) { window = &row; break; }
        }

        if (!window || window->dimSectors == 0) {
            ImGui::TextDisabled("Cascade %u has no toroidal window.", settings.lod);
            ImGui::End();
            return;
        }

        const int32_t dim = static_cast<int32_t>(window->dimSectors);
        const bool    svoSpace = settings.space == Toroidal2DSpace::SvoSpace;

        const Toroidal2DAxes axes = toroidal2DAxes(settings.plane);
        const char* axisNames[3] = { "X", "Y", "Z" };

        const Triple origin = tripleOf(window->originSx, window->originSy, window->originSz);
        const Triple camera = tripleOf(window->cameraSx, window->cameraSy, window->cameraSz);
        const Triple worldGrid = tripleOf((int32_t)window->sectorGridX,
                                          (int32_t)window->sectorGridY,
                                          (int32_t)window->sectorGridZ);

        // ---- the extent of the drawn grid, in whichever space --------------------------
        //
        // Index space is always [0, dim). SVO space is the whole sector grid plus a margin,
        // because a window that has run off the world is only visible if the view does not
        // stop exactly where the world does.
        Triple lowBound, highBound;   // half-open [low, high)
        for (uint32_t a = 0; a < 3; ++a) {
            if (svoSpace) {
                lowBound.v[a]  = std::min(0 - settings.margin, origin.v[a] - 1);
                highBound.v[a] = std::max(worldGrid.v[a] + settings.margin,
                                          origin.v[a] + dim + 1);
            } else {
                lowBound.v[a]  = 0;
                highBound.v[a] = dim;
            }
        }

        const int32_t depthLo = lowBound.v[axes.depth];
        const int32_t depthHi = highBound.v[axes.depth];

        settings.sliceDepth = std::clamp(settings.sliceDepth, depthLo, depthHi - 1);

        ImGui::SetNextItemWidth(240.0f);
        ImGui::SliderInt("Slice depth", &settings.sliceDepth, depthLo, depthHi - 1,
                         svoSpace ? "sector %d" : "index %d");
        ImGui::SameLine();
        ImGui::TextDisabled("(along %s)", axisNames[axes.depth]);

        if (svoSpace) {
            ImGui::SameLine();
            if (ImGui::SmallButton("Follow camera")) {
                settings.sliceDepth = camera.v[axes.depth];
            }
        }

        ImGui::SetNextItemWidth(150.0f);
        if (ImGui::BeginCombo("Colour", kToroidalColorModeNames[(size_t)settings.color])) {
            for (uint32_t i = 0; i < (uint32_t)ToroidalColorMode::Count; ++i) {
                if (ImGui::Selectable(kToroidalColorModeNames[i],
                                      (uint32_t)settings.color == i)) {
                    settings.color = (ToroidalColorMode)i;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        ImGui::Checkbox("Fit", &settings.fitToWindow);
        if (!settings.fitToWindow) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth(120.0f);
            ImGui::SliderFloat("Cell px", &settings.cellPixels, 6.0f, 48.0f, "%.0f");
        }

        ImGui::Separator();

        // ---- index the populated cells -------------------------------------------------
        //
        // In index space, by the SLOT the occupant lands in -- which is what makes a stale
        // slot visible. In SVO space, by the sector itself.
        std::unordered_map<int64_t, const ToroidalCellRow*> lookup;
        lookup.reserve(view.cells.size());

        const auto sectorKey = [](int32_t x, int32_t y, int32_t z) {
            return ((int64_t)(x + (1 << 20)) << 42)
                 ^ ((int64_t)(y + (1 << 20)) << 21)
                 ^  (int64_t)(z + (1 << 20));
        };

        uint64_t largest = 1;
        for (const ToroidalCellRow& cell : view.cells) {
            if (cell.lod != settings.lod) continue;

            if (svoSpace) {
                lookup[sectorKey(cell.sx, cell.sy, cell.sz)] = &cell;
            } else {
                lookup[toroidalSlotIndex(toroidalWrap(cell.sx, dim),
                                         toroidalWrap(cell.sy, dim),
                                         toroidalWrap(cell.sz, dim), dim)] = &cell;
            }
            largest = std::max(largest, cell.bytes);
        }

        Triple originIndex, cameraIndex;
        for (uint32_t a = 0; a < 3; ++a) {
            originIndex.v[a] = toroidalWrap(origin.v[a], dim);
            cameraIndex.v[a] = toroidalWrap(camera.v[a], dim);
        }

        // ---- the readout ---------------------------------------------------------------

        ImGui::Text("Window origin %d, %d, %d   dim %d^3   |   world is %u x %u x %u sector(s)",
                    origin.v[0], origin.v[1], origin.v[2], dim,
                    window->sectorGridX, window->sectorGridY, window->sectorGridZ);
        ImGui::Text("Camera sector %d, %d, %d   ->  toroidal index %d, %d, %d",
                    camera.v[0], camera.v[1], camera.v[2],
                    cameraIndex.v[0], cameraIndex.v[1], cameraIndex.v[2]);

        // ⚠️ THE HEADLINE IS `resident`, NOT `with a container`. The second is a VRAM CACHE
        // of the compressed bytes, oversubscribed by design and dropped whenever the staging
        // ring was full at decode time -- it sits far below the first in a perfectly healthy
        // window, and reading it as "streamed in" is what makes this view lie.
        ImGui::Text("Cells: %u/%u answered, %u resident, %u holding a cached container",
                    window->answered, window->cells, window->resident,
                    window->withContainer);
        ImGui::Text("Chunks: %u decoded of %u baked across the window",
                    window->residentChunks, window->bakedChunks);

        if (svoSpace) {
            ImGui::TextDisabled("Axes are ABSOLUTE sector coordinates over the whole cascade. "
                                "Cyan is the toroidal window; grey is the world edge.");
        } else {
            ImGui::TextDisabled("Axes are the ARRAY's own indices [0, %d). Yellow is the wrap "
                                "seam; white ring is the camera.", dim);
        }

        ImGui::Spacing();

        // ---- the grid ------------------------------------------------------------------

        const int32_t cols = highBound.v[axes.horizontal] - lowBound.v[axes.horizontal];
        const int32_t rows = highBound.v[axes.vertical]   - lowBound.v[axes.vertical];
        if (cols <= 0 || rows <= 0) { ImGui::End(); return; }

        const float gutter = 24.0f;

        float cell = settings.cellPixels;
        if (settings.fitToWindow) {
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const float usable = std::min(avail.x, avail.y) - gutter - 8.0f;
            cell = std::clamp(usable / static_cast<float>(std::max(cols, rows)), 6.0f, 48.0f);
        }

        const ImVec2 topLeft = ImGui::GetCursorScreenPos();
        const ImVec2 gridTopLeft(topLeft.x + gutter, topLeft.y + gutter);

        ImDrawList* draw = ImGui::GetWindowDrawList();
        ImGui::Dummy(ImVec2(cell * cols + gutter, cell * rows + gutter));

        const ImVec2 mouse = ImGui::GetMousePos();
        int32_t hoveredH = INT32_MIN, hoveredV = INT32_MIN;

        // In SVO space the labels would collide at one per cell, so they are thinned to
        // whatever fits.
        const int32_t labelEvery =
            std::max(1, static_cast<int32_t>(std::ceil(22.0f / std::max(cell, 1.0f))));

        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t c = 0; c < cols; ++c) {
                const int32_t h = lowBound.v[axes.horizontal] + c;
                const int32_t v = lowBound.v[axes.vertical]   + r;

                const ImVec2 lo(gridTopLeft.x + cell * static_cast<float>(c),
                                gridTopLeft.y + cell * static_cast<float>(r));
                const ImVec2 hi(lo.x + cell - 1.0f, lo.y + cell - 1.0f);

                Triple at;
                at.v[axes.horizontal] = h;
                at.v[axes.vertical]   = v;
                at.v[axes.depth]      = settings.sliceDepth;

                // What this square IS, in both spaces, so the two readings never drift.
                Triple sector, index;
                if (svoSpace) {
                    sector = at;
                    for (uint32_t a = 0; a < 3; ++a) index.v[a] = toroidalWrap(at.v[a], dim);
                } else {
                    index = at;
                    for (uint32_t a = 0; a < 3; ++a) {
                        sector.v[a] = toroidalCoveredCoord(origin.v[a], dim, at.v[a]);
                    }
                }

                const bool inWindow =
                    sector.v[0] >= origin.v[0] && sector.v[0] < origin.v[0] + dim &&
                    sector.v[1] >= origin.v[1] && sector.v[1] < origin.v[1] + dim &&
                    sector.v[2] >= origin.v[2] && sector.v[2] < origin.v[2] + dim;

                const bool inWorld =
                    sector.v[0] >= 0 && sector.v[0] < worldGrid.v[0] &&
                    sector.v[1] >= 0 && sector.v[1] < worldGrid.v[1] &&
                    sector.v[2] >= 0 && sector.v[2] < worldGrid.v[2];

                const auto found = lookup.find(
                    svoSpace ? sectorKey(sector.v[0], sector.v[1], sector.v[2])
                             : toroidalSlotIndex(index.v[0], index.v[1], index.v[2], dim));
                const ToroidalCellRow* occupant = found == lookup.end() ? nullptr
                                                                        : found->second;

                // STALE: the slot holds a sector this window does not cover. Only asked in
                // index space -- in SVO space a cell is looked up BY its sector, so the
                // question cannot arise.
                const bool stale = !svoSpace && occupant
                                && (occupant->sx != sector.v[0]
                                 || occupant->sy != sector.v[1]
                                 || occupant->sz != sector.v[2]);

                const bool absent = occupant && occupant->answered
                                 && occupant->occupancy == 0
                                 && occupant->residentChunks == 0;

                if (occupant && absent) {
                    // The sweep resolved this cell and found the bake had written nothing.
                    // Flat, so it reads as neither populated nor owed.
                    draw->AddRectFilled(lo, hi, kAbsentFill, 2.0f);
                    draw->AddRect(lo, hi, stale ? kStaleEdge : kAbsentEdge, 2.0f, 0,
                                  stale ? 2.0f : 1.0f);
                } else if (occupant) {
                    draw->AddRectFilled(lo, hi,
                                        toImU32(cellColour(*occupant, settings.color,
                                                           view.cascades, largest)), 2.0f);
                    draw->AddRect(lo, hi, stale ? kStaleEdge : kCellEdge, 2.0f, 0,
                                  stale ? 2.0f : 1.0f);
                } else if (svoSpace && !inWorld) {
                    // Outside the world entirely. Drawn, not skipped: a window that has
                    // wandered off the grid is only visible against the cells that do not
                    // exist.
                    draw->AddRectFilled(lo, hi, kOutsideFill, 2.0f);
                    draw->AddRect(lo, hi, kOutsideEdge, 2.0f, 0, 1.0f);
                } else if (settings.showEmpty) {
                    draw->AddRectFilled(lo, hi, kEmptyFill, 2.0f);
                    draw->AddRect(lo, hi, kEmptyEdge, 2.0f, 0, 1.0f);
                }

                if (!svoSpace) {
                    // THE SEAM, which only exists in index space: the row and column the
                    // origin lands on, where the ring wraps.
                    if (h == originIndex.v[axes.horizontal]
                        || v == originIndex.v[axes.vertical]) {
                        draw->AddRect(lo, hi, kSeamEdge, 2.0f, 0, 2.0f);
                    }
                }

                const bool isCamera = svoSpace
                    ? (h == camera.v[axes.horizontal] && v == camera.v[axes.vertical])
                    : (h == cameraIndex.v[axes.horizontal]
                       && v == cameraIndex.v[axes.vertical]);

                if (isCamera) {
                    const ImVec2 centre((lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f);
                    draw->AddCircle(centre, cell * 0.32f, kCameraMark, 12, 2.0f);
                    draw->AddLine(ImVec2(centre.x - cell * 0.45f, centre.y),
                                  ImVec2(centre.x + cell * 0.45f, centre.y), kCameraMark, 1.0f);
                    draw->AddLine(ImVec2(centre.x, centre.y - cell * 0.45f),
                                  ImVec2(centre.x, centre.y + cell * 0.45f), kCameraMark, 1.0f);
                }

                if (mouse.x >= lo.x && mouse.x <= hi.x && mouse.y >= lo.y && mouse.y <= hi.y) {
                    hoveredH = h;
                    hoveredV = v;
                    draw->AddRect(lo, hi, kHoverEdge, 2.0f, 0, 2.0f);
                }
            }
        }

        // ---- the two rectangles that make SVO space worth looking at --------------------
        if (svoSpace) {
            const auto rectOf = [&](int32_t h0, int32_t h1, int32_t v0, int32_t v1,
                                    ImU32 colour, float thickness) {
                const ImVec2 lo(gridTopLeft.x + cell * (h0 - lowBound.v[axes.horizontal]),
                                gridTopLeft.y + cell * (v0 - lowBound.v[axes.vertical]));
                const ImVec2 hi(gridTopLeft.x + cell * (h1 - lowBound.v[axes.horizontal]),
                                gridTopLeft.y + cell * (v1 - lowBound.v[axes.vertical]));
                draw->AddRect(lo, hi, colour, 3.0f, 0, thickness);
            };

            // The world's edge, and the window inside it. The whole point of this mode is
            // the RELATIONSHIP between these two rectangles.
            rectOf(0, worldGrid.v[axes.horizontal], 0, worldGrid.v[axes.vertical],
                   kWorldEdge, 1.5f);

            rectOf(origin.v[axes.horizontal], origin.v[axes.horizontal] + dim,
                   origin.v[axes.vertical],   origin.v[axes.vertical] + dim,
                   kWindowEdge, 2.5f);

            // Is the slice even inside the window on the depth axis? A grid with no cyan
            // cells in it because the slice missed the window reads exactly like a window
            // holding nothing.
            const bool depthInWindow = settings.sliceDepth >= origin.v[axes.depth]
                                    && settings.sliceDepth <  origin.v[axes.depth] + dim;
            if (!depthInWindow) {
                draw->AddText(ImVec2(gridTopLeft.x, gridTopLeft.y - gutter + 4.0f),
                              IM_COL32(255, 170, 60, 255),
                              "slice is outside the window on this axis");
            }
        }

        // ---- axis labels -----------------------------------------------------------------
        for (int32_t c = 0; c < cols; ++c) {
            const int32_t h = lowBound.v[axes.horizontal] + c;
            if (h % labelEvery != 0) continue;

            char text[12];
            std::snprintf(text, sizeof(text), "%d", h);
            const ImVec2 size = ImGui::CalcTextSize(text);
            draw->AddText(ImVec2(gridTopLeft.x + cell * c + (cell - size.x) * 0.5f,
                                 gridTopLeft.y - gutter + 6.0f), kLabel, text);
        }
        for (int32_t r = 0; r < rows; ++r) {
            const int32_t v = lowBound.v[axes.vertical] + r;
            if (v % labelEvery != 0) continue;

            char text[12];
            std::snprintf(text, sizeof(text), "%d", v);
            const ImVec2 size = ImGui::CalcTextSize(text);
            draw->AddText(ImVec2(gridTopLeft.x - gutter + 2.0f,
                                 gridTopLeft.y + cell * r + (cell - size.y) * 0.5f),
                          kLabel, text);
        }

        draw->AddText(ImVec2(gridTopLeft.x + cell * cols + 6.0f,
                             gridTopLeft.y - gutter + 6.0f),
                      kLabel, axisNames[axes.horizontal]);
        draw->AddText(ImVec2(gridTopLeft.x - gutter + 2.0f,
                             gridTopLeft.y + cell * rows + 4.0f),
                      kLabel, axisNames[axes.vertical]);

        // ---- the tooltip -------------------------------------------------------------------

        if (hoveredH != INT32_MIN
            && ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByPopup)) {

            Triple at;
            at.v[axes.horizontal] = hoveredH;
            at.v[axes.vertical]   = hoveredV;
            at.v[axes.depth]      = settings.sliceDepth;

            Triple sector, index;
            if (svoSpace) {
                sector = at;
                for (uint32_t a = 0; a < 3; ++a) index.v[a] = toroidalWrap(at.v[a], dim);
            } else {
                index = at;
                for (uint32_t a = 0; a < 3; ++a) {
                    sector.v[a] = toroidalCoveredCoord(origin.v[a], dim, at.v[a]);
                }
            }

            const bool inWindow =
                sector.v[0] >= origin.v[0] && sector.v[0] < origin.v[0] + dim &&
                sector.v[1] >= origin.v[1] && sector.v[1] < origin.v[1] + dim &&
                sector.v[2] >= origin.v[2] && sector.v[2] < origin.v[2] + dim;

            const bool inWorld =
                sector.v[0] >= 0 && sector.v[0] < worldGrid.v[0] &&
                sector.v[1] >= 0 && sector.v[1] < worldGrid.v[1] &&
                sector.v[2] >= 0 && sector.v[2] < worldGrid.v[2];

            const int32_t slot = toroidalSlotIndex(index.v[0], index.v[1], index.v[2], dim);

            const auto found = lookup.find(
                svoSpace ? sectorKey(sector.v[0], sector.v[1], sector.v[2]) : slot);
            const ToroidalCellRow* occupant = found == lookup.end() ? nullptr : found->second;

            ImGui::BeginTooltip();

            ImGui::Text("Toroidal index  (%d, %d, %d)", index.v[0], index.v[1], index.v[2]);
            ImGui::TextDisabled("flat slot %d of %d", slot, dim * dim * dim);

            ImGui::Separator();

            // THE REVERSE MAP in index space; the identity in SVO space. Both printed the
            // same way on purpose -- the tooltip should read identically whichever set of
            // axes you happen to be looking at.
            ImGui::Text("Mapped world sector  (%d, %d, %d)",
                        sector.v[0], sector.v[1], sector.v[2]);

            // The chunk that sector's corner is, at LOD0. The number every other log line
            // in the engine is in, so a reading here can be compared with one there.
            const int32_t stride = (int32_t)view.sectorEdge * (1 << settings.lod);
            ImGui::TextDisabled("LOD0 chunk corner (%d, %d, %d), %d chunk(s) across",
                                sector.v[0] * stride, sector.v[1] * stride,
                                sector.v[2] * stride, stride);

            ImGui::Separator();

            if (!inWorld) {
                ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.25f, 1.0f),
                                   "Outside the world: this cascade is %u x %u x %u sector(s).",
                                   window->sectorGridX, window->sectorGridY,
                                   window->sectorGridZ);
            }
            ImGui::Text("In window: %s", inWindow ? "yes" : "NO");

            if (occupant) {
                const bool stale = occupant->sx != sector.v[0]
                                || occupant->sy != sector.v[1]
                                || occupant->sz != sector.v[2];

                if (stale) {
                    ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f),
                                       "Status: STALE -- slot holds sector (%d, %d, %d), "
                                       "which this window does not cover.",
                                       occupant->sx, occupant->sy, occupant->sz);
                } else {
                    // FOUR STATES, AND THIS LINE USED TO HAVE TWO. "Populated" meant only
                    // that the compressed container was still in the VRAM ring, which is a
                    // cache: it is dropped when the staging ring was full at decode time,
                    // when the container was RAW, and whenever the bump allocator laps it.
                    // A window can be fully decoded and drawing with almost none of its
                    // containers still cached, and that read as "empty".
                    const uint32_t resident = toroidalPopcount(occupant->residentChunks);
                    const uint32_t baked    = toroidalPopcount(occupant->occupancy);

                    if (resident > 0) {
                        ImGui::TextColored(ImVec4(0.45f, 0.9f, 0.5f, 1.0f),
                                           "Status: Resident -- %u chunk(s) decoded in the "
                                           "page cube right now", resident);
                    } else if (occupant->answered && baked == 0) {
                        ImGui::TextColored(ImVec4(0.62f, 0.66f, 0.72f, 1.0f),
                                           "Status: Absent -- the sweep answered this cell "
                                           "and the bake wrote nothing in it.");
                    } else if (occupant->answered) {
                        ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.3f, 1.0f),
                                           "Status: Answered, nothing resident -- %u chunk(s) "
                                           "baked, 0 decoded.", baked);
                    } else {
                        ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.3f, 1.0f),
                                           "Status: Owed -- the sweep has not answered this "
                                           "cell yet.");
                    }
                }

                ImGui::Spacing();

                if (occupant->hasContainer) {
                    char bytes[32];
                    bytesLabel(occupant->bytes, bytes, sizeof(bytes));
                    ImGui::Text("Container:    cached in VRAM, %s over %u chunk(s)",
                                bytes, occupant->chunks);
                    ImGui::Text("Sector index: %u", occupant->sectorIndex);
                    ImGui::Text("Cache key:    %016llx", (unsigned long long)occupant->key);
                } else {
                    ImGui::TextDisabled("Container:    not in the VRAM ring.");
                    ImGui::TextDisabled("              Staged decode, a RAW container, or the "
                                        "ring lapped it -- none of");
                    ImGui::TextDisabled("              which says the density is missing.");
                }

                // ---- the 64 chunks -----------------------------------------------------
                //
                // What the user came here for: not "is this sector populated" but "does
                // chunk (64, 9, 63) have data". The cell square cannot show it, because a
                // container is sparse and one chunk fills the square as well as sixty-four.
                ImGui::Separator();

                const int32_t step = 1 << settings.lod;
                ImGui::Text("Chunks: %u decoded / %u baked of %u",
                            toroidalPopcount(occupant->residentChunks),
                            toroidalPopcount(occupant->occupancy),
                            view.sectorEdge * view.sectorEdge * view.sectorEdge);

                drawChunkBreakdown(*occupant, view.sectorEdge,
                                   sector.v[0] * stride, sector.v[1] * stride,
                                   sector.v[2] * stride, step);

                ImGui::TextColored(ImVec4(0.37f, 0.84f, 0.48f, 1.0f), "decoded");
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(0.88f, 0.66f, 0.28f, 1.0f), "baked, not decoded");
                ImGui::SameLine();
                ImGui::TextDisabled("air");
                if ((occupant->residentChunks & ~occupant->occupancy) != 0ull) {
                    ImGui::TextColored(ImVec4(0.89f, 0.36f, 0.89f, 1.0f),
                                       "MAGENTA: resident with no occupancy bit -- the page "
                                       "cube and the occupancy mirror disagree.");
                }
            } else {
                ImGui::TextDisabled("Status: Untouched -- the sweep has not reached this cell "
                                    "yet, and nothing is bound at this slot.");
            }

            ImGui::EndTooltip();
        }

        ImGui::End();
    }
}
