#include "editor/panels/pickerPanel.h"

#include <imgui.h>

namespace editor {
    namespace {
        const ImVec4 kWarn { 0.95f, 0.75f, 0.35f, 1.0f };
        const ImVec4 kBad  { 0.95f, 0.45f, 0.35f, 1.0f };
        const ImVec4 kGood { 0.45f, 0.85f, 0.50f, 1.0f };

        void vec3(const char* label, const float v[3]) {
            ImGui::Text("%s  %.3f, %.3f, %.3f", label, v[0], v[1], v[2]);
        }
    }

    void PickerPanel::draw(bool* open) {
        ImGui::SetNextWindowSize(ImVec2(880, 620), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("Picker", open)) {
            ImGui::End();
            return;
        }

        if (!result.valid) {
            ImGui::TextWrapped("No pick yet. Turn on Pick in the viewport toolbar and click a "
                               "pixel, or run the editor with --pick-pixel <x> <y>.");
            ImGui::Spacing();
            ImGui::TextDisabled("Tool A reads the rasterized PageID at that pixel.\n"
                                "Tool B marches the SVO along the ray through it and reports\n"
                                "every chunk box it crosses. They are independent answers --\n"
                                "a disagreement between them is the finding.");
            ImGui::End();
            return;
        }

        if (ImGui::Button("Copy to clipboard")) {
            ImGui::SetClipboardText(result.plainText.c_str());
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("The whole readout as text -- camera, both tools, the chunk\n"
                              "table and the seam list. Same content as the [Pick] log lines.");
        }

        ImGui::SameLine();
        ImGui::Checkbox("Only chunks with something in them", &onlyInteresting);
        ImGui::SameLine();
        ImGui::Checkbox("Tile map", &showTileMap);

        drawHeader();

        if (ImGui::BeginTabBar("##pickerTabs")) {
            if (ImGui::BeginTabItem("Tool B  (SVO ray)")) {
                drawToolB();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Tool A  (PageID)")) {
                drawToolA();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Seams")) {
                drawSeams();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Raw text")) {
                ImGui::TextDisabled("%zu characters", result.plainText.size());
                ImGui::InputTextMultiline("##pickerRaw",
                                          const_cast<char*>(result.plainText.c_str()),
                                          result.plainText.size() + 1,
                                          ImVec2(-1.0f, -1.0f),
                                          ImGuiInputTextFlags_ReadOnly);
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }

        ImGui::End();
    }

    void PickerPanel::drawHeader() {
        ImGui::SeparatorText("Pick");
        ImGui::Text("pixel (%u, %u) of %ux%u   NDC (%.6f, %.6f)",
                    result.pixelX, result.pixelY, result.width, result.height,
                    result.ndcX, result.ndcY);

        ImGui::Text("eye  %.3f, %.3f, %.3f    yaw %.4f  pitch %.4f  fovY %.4f  "
                    "near %.3f  far %.1f  aspect %.5f",
                    result.eye[0], result.eye[1], result.eye[2],
                    result.yaw, result.pitch, result.fovY,
                    result.nearPlane, result.farPlane, result.aspect);
    }

    void PickerPanel::drawToolA() {
        if (!result.pageAvailable) {
            ImGui::TextColored(kWarn, "No PageID snapshot for this pixel.");
            ImGui::TextWrapped("The feedback PASS still runs in vista-only mode -- only its "
                               "consumer is gated -- so this means the readback has not "
                               "landed yet, or the pick was outside the render target.");
            return;
        }

        if (result.pageIsGeometry) {
            ImGui::TextColored(kGood, "The rasterizer saw a surface at this pixel.");
        } else {
            ImGui::TextColored(kBad, "The rasterizer saw SKY at this pixel "
                                     "(the no-page sentinel).");
        }

        ImGui::TextWrapped("%s", result.pageLine.c_str());

        ImGui::Spacing();
        if (result.tilesTotal > 0) {
            ImGui::Text("Whole frame: %u of %u tiles carry a surface (%.1f%% covered).",
                        result.tilesCovered, result.tilesTotal,
                        100.0 * static_cast<double>(result.tilesCovered)
                              / static_cast<double>(result.tilesTotal));
        }

        if (!showTileMap || result.tileMap.empty()) return;

        ImGui::SeparatorText("Tiles around the pick");
        ImGui::TextDisabled("'.' = sky, digit = cascade, X = the picked tile");

        if (ImGui::BeginChild("##tileMap", ImVec2(-1.0f, 260.0f),
                              ImGuiChildFlags_Border,
                              ImGuiWindowFlags_HorizontalScrollbar)) {
            for (const std::string& row : result.tileMap) {
                ImGui::TextUnformatted(row.c_str());
            }
        }
        ImGui::EndChild();
    }

    void PickerPanel::drawToolB() {
        if (!result.rayHitWorld) {
            ImGui::TextColored(kWarn, "The ray misses the world box entirely.");
            return;
        }

        vec3("origin", result.rayOrigin);
        ImGui::SameLine();
        ImGui::Text("   dir  %.4f, %.4f, %.4f",
                    result.rayDir[0], result.rayDir[1], result.rayDir[2]);
        ImGui::Text("entered the world at t=%.2f m, left at t=%.2f m   |   %u chunk(s) crossed",
                    result.tNear, result.tFar, result.chunksCrossed);

        const auto describe = [&](int32_t index, const char* what, const ImVec4& colour) {
            if (index < 0 || static_cast<size_t>(index) >= result.chunks.size()) {
                ImGui::TextDisabled("%s: none along the ray.", what);
                return;
            }
            const PickChunkRow& row = result.chunks[static_cast<size_t>(index)];
            ImGui::TextColored(colour, "%s: chunk (%d,%d,%d) macro %u at t=%.2f m",
                               what, row.cx, row.cy, row.cz, row.macroIdx, row.tEnter);
        };
        describe(result.firstWithMatter,   "First chunk with CSG matter", kWarn);
        describe(result.firstWithGeometry, "First chunk with drawable geometry", kGood);

        ImGui::SeparatorText("Chunks the ray crosses, in order");

        constexpr ImGuiTableFlags flags =
            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY
            | ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_Resizable;

        if (!ImGui::BeginTable("##pickChunks", 9, flags, ImVec2(-1.0f, -1.0f))) return;

        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("t (m)");
        ImGui::TableSetupColumn("chunk");
        ImGui::TableSetupColumn("macro");
        ImGui::TableSetupColumn("csg");
        ImGui::TableSetupColumn("want");
        ImGui::TableSetupColumn("got");
        ImGui::TableSetupColumn("AABB min");
        ImGui::TableSetupColumn("AABB max");
        ImGui::TableSetupColumn("cascades");
        ImGui::TableHeadersRow();

        for (const PickChunkRow& row : result.chunks) {
            const bool interesting = row.csgPrims > 0 || row.recordFound
                                  || row.resolvedMask != 0 || !row.cascades.empty();
            if (onlyInteresting && !interesting) continue;

            ImGui::TableNextRow();

            ImGui::TableNextColumn();
            ImGui::Text("%7.2f", row.tEnter);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("exits at t=%.2f m\nentered by the %s\nentry point %.3f, "
                                  "%.3f, %.3f",
                                  row.tExit, row.enterFace.c_str(),
                                  row.enterPoint[0], row.enterPoint[1], row.enterPoint[2]);
            }

            ImGui::TableNextColumn();
            ImGui::Text("%d,%d,%d", row.cx, row.cy, row.cz);

            ImGui::TableNextColumn();
            ImGui::Text("%u", row.macroIdx);

            ImGui::TableNextColumn();
            if (row.csgPrims > 0) ImGui::TextColored(kWarn, "%u", row.csgPrims);
            else                  ImGui::TextDisabled("0");

            ImGui::TableNextColumn();
            ImGui::Text("L%u", row.desiredLod);

            ImGui::TableNextColumn();
            if (row.finestLod > 10) ImGui::TextColored(kBad, "none");
            else if (row.finestLod > row.desiredLod)
                ImGui::TextColored(kWarn, "L%u", row.finestLod);
            else ImGui::TextColored(kGood, "L%u", row.finestLod);

            ImGui::TableNextColumn();
            ImGui::Text("%.2f %.2f %.2f", row.aabbMin[0], row.aabbMin[1], row.aabbMin[2]);

            ImGui::TableNextColumn();
            ImGui::Text("%.2f %.2f %.2f", row.aabbMax[0], row.aabbMax[1], row.aabbMax[2]);

            ImGui::TableNextColumn();
            ImGui::TextUnformatted(row.cascades.c_str());
            if (row.hasDrawnUnit && ImGui::IsItemHovered()) {
                ImGui::SetTooltip("drawn block covers %u chunk(s) per axis\n"
                                  "unit AABB  %.2f, %.2f, %.2f  ->  %.2f, %.2f, %.2f",
                                  row.unitSpanChunks,
                                  row.unitMin[0], row.unitMin[1], row.unitMin[2],
                                  row.unitMax[0], row.unitMax[1], row.unitMax[2]);
            }
        }

        ImGui::EndTable();
    }

    void PickerPanel::drawSeams() {
        ImGui::TextWrapped("Boundaries along the ray where the cascade actually drawn "
                           "changes. At AABB level a crack can only appear where two "
                           "neighbouring volumes are drawn at different resolutions, so "
                           "these are the planes worth looking at.");
        ImGui::Spacing();

        if (result.seams.empty()) {
            ImGui::TextColored(kGood, "No cascade change along this ray.");
            return;
        }

        constexpr ImGuiTableFlags flags =
            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp;

        if (!ImGui::BeginTable("##pickSeams", 4, flags)) return;

        ImGui::TableSetupColumn("t (m)");
        ImGui::TableSetupColumn("from");
        ImGui::TableSetupColumn("to");
        ImGui::TableSetupColumn("shared plane");
        ImGui::TableHeadersRow();

        for (const PickSeamRow& seam : result.seams) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn(); ImGui::Text("%7.2f", seam.t);
            ImGui::TableNextColumn();
            if (seam.fromLod > 10) ImGui::TextColored(kBad, "none");
            else ImGui::Text("L%u", seam.fromLod);
            ImGui::TableNextColumn();
            if (seam.toLod > 10) ImGui::TextColored(kBad, "none");
            else ImGui::Text("L%u", seam.toLod);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(seam.plane.c_str());
            if (!seam.detail.empty() && ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", seam.detail.c_str());
            }
        }

        ImGui::EndTable();
    }
}
