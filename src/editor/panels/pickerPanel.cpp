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

    bool PickerPanel::consumeRequest(PickerRequest& outRequest) {
        if (request.kind == PickerRequest::Kind::None) return false;

        outRequest = request;
        request    = PickerRequest{};
        return true;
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
                                "a disagreement between them is the finding.\n\n"
                                "A pick also drops a 3D cursor on the first chunk the ray\n"
                                "meets. WASD/QE then flies it through the volume.");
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
            if (ImGui::BeginTabItem("3D cursor")) {
                drawCursor();
                ImGui::EndTabItem();
            }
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

    void PickerPanel::drawCursor() {
        ImGui::SeparatorText("Cascade");

        int lod = static_cast<int>(cursor.lod);
        const int maxLod = cursor.liveCascades > 0
                         ? static_cast<int>(cursor.liveCascades) - 1 : 10;

        ImGui::SetNextItemWidth(220.0f);
        if (ImGui::SliderInt("LOD", &lod, 0, maxLod, "L%d")) {
            request = PickerRequest{};
            request.kind = PickerRequest::Kind::SetLod;
            request.lod  = static_cast<uint32_t>(lod < 0 ? 0 : lod);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("The cursor is one UNIT of this cascade. A unit at L spans\\n"
                              "2^L chunks per axis, so the box and the WASD step both grow\\n"
                              "with the cascade -- the cursor is always exactly one unit.");
        }

        if (!cursor.valid) {
            ImGui::Spacing();
            ImGui::TextDisabled("No cursor. Pick a pixel in the viewport to drop one.");
            return;
        }

        ImGui::SameLine();
        ImGui::Text("unit spans %u chunk(s) = %.2f m", cursor.spanChunks, cursor.sizeMetres);

        ImGui::SeparatorText("Position");

        int coord[3] = { cursor.gx, cursor.gy, cursor.gz };
        ImGui::SetNextItemWidth(280.0f);
        if (ImGui::DragInt3("unit x,y,z", coord, 0.15f, 0, 0)) {
            request = PickerRequest{};
            request.kind = PickerRequest::Kind::SetCoord;
            request.gx = coord[0]; request.gy = coord[1]; request.gz = coord[2];
        }

        ImGui::TextDisabled("grid is %ux%ux%u units at this cascade",
                            cursor.gridX, cursor.gridY, cursor.gridZ);

        const auto nudge = [this](const char* label, int dx, int dy, int dz,
                                  const char* tip) {
            if (ImGui::Button(label, ImVec2(34.0f, 0.0f))) {
                request = PickerRequest{};
                request.kind = PickerRequest::Kind::Move;
                request.dx = dx; request.dy = dy; request.dz = dz;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
            ImGui::SameLine();
        };

        nudge("A", -1, 0, 0, "-X");
        nudge("D", +1, 0, 0, "+X");
        nudge("Q", 0, -1, 0, "-Y");
        nudge("E", 0, +1, 0, "+Y");
        nudge("S", 0, 0, -1, "-Z");
        nudge("W", 0, 0, +1, "+Z");

        if (ImGui::Button("Clear")) {
            request = PickerRequest{};
            request.kind = PickerRequest::Kind::Clear;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("WASD/QE move the cursor while Pick is armed and you are not "
                            "right-dragging the camera.");

        ImGui::SeparatorText("What is in it");

        const auto flag = [](const char* label, bool value, const ImVec4& yes,
                             const ImVec4& no, const char* tip) {
            ImGui::TextColored(value ? yes : no, "%s", label);
            if (tip && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();
        };

        flag(cursor.groupResolved ? "GEOMETRY" : "no geometry",
             cursor.groupResolved, kGood, kBad,
             "A mesh run at this cascade that the pool still resolves.");
        flag(cursor.densityResident ? "density" : "no density",
             cursor.densityResident, kGood, kWarn,
             "The coarse page for this unit is in the arena.");
        flag(cursor.vistaOccupied ? "AST solid" : "AST empty",
             cursor.vistaOccupied, kWarn, kGood,
             "The hull test the vista culls with. It is one box around the WHOLE CSG\\n"
             "tree, so it means 'inside the authored region', not 'matter is here'.");
        flag(cursor.meshedEmpty ? "MESHED EMPTY" : "not measured empty",
             cursor.meshedEmpty, kWarn, kGood,
             "The mesher ran here and produced nothing. The traversal treats such a\\n"
             "unit as COVERED and draws nothing -- it is never counted as a hole.");

        ImGui::NewLine();

        if (cursor.csgPrims > 0) {
            ImGui::TextColored(kWarn, "%u CSG primitive(s) reach this box", cursor.csgPrims);
        } else {
            ImGui::TextDisabled("no CSG primitive reaches this box");
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Solid-bounds overlap per primitive -- sharper than the AST\\n"
                              "hull, but still an AABB test, so it does not prove the\\n"
                              "surface enters the box.");
        }

        ImGui::Text("vertices at L%u: %u", cursor.lod, cursor.groupVertices);
        ImGui::Text("distance %.1f m    the bands want L%u here",
                    cursor.distanceMetres, cursor.desiredLod);
        if (cursor.desiredLod != cursor.lod) {
            ImGui::SameLine();
            ImGui::TextColored(kWarn, "(you are inspecting L%u)", cursor.lod);
        }

        ImGui::SeparatorText("Addresses");
        ImGui::Text("unit index %u   anchor chunk (%d,%d,%d)   macro %u",
                    cursor.unitIdx, cursor.anchorCx, cursor.anchorCy, cursor.anchorCz,
                    cursor.anchorMacro);
        ImGui::Text("record at the anchor: %s   stored 0x%03x   resolved 0x%03x",
                    cursor.anchorRecordFound ? "yes" : "NO",
                    cursor.storedMask, cursor.resolvedMask);

        ImGui::SeparatorText("Box");
        ImGui::Text("min  %.3f, %.3f, %.3f", cursor.aabbMin[0], cursor.aabbMin[1],
                    cursor.aabbMin[2]);
        ImGui::Text("max  %.3f, %.3f, %.3f", cursor.aabbMax[0], cursor.aabbMax[1],
                    cursor.aabbMax[2]);

        ImGui::Spacing();
        if (ImGui::Button("Copy cursor readout")) {
            ImGui::SetClipboardText(cursor.plainText.c_str());
        }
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
