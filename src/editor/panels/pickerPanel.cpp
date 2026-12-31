#include "editor/panels/collectionLayout.h"
#include "editor/panels/pickerPanel.h"

#include "core/pageIdFeedback.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>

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

    void PickerPanel::draw(bool* open, const EditorShortcuts& keys) {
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
                                "meets. Use the cursor controls to move through the volume.");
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
        ImGui::Checkbox("Tile cubes", &showTileIso);
        ImGui::SameLine();
        ImGui::Checkbox("Tile map", &showTileMap);

        drawHeader();

        if (ImGui::BeginTabBar("##pickerTabs")) {
            if (ImGui::BeginTabItem("3D cursor")) {
                drawCursor(keys);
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

        if (showTileIso && !result.tileCells.empty()) {
            ImGui::SeparatorText("Tiles around the pick");

            ImGui::TextDisabled("Each cube is one 8x8 px tile. HEIGHT IS THE CASCADE, and "
                                "taller is finer -- so a step in this surface is a cascade "
                                "change, which at AABB level is the only place a crack can "
                                "be. Flat outlines are sky: the rasterizer drew nothing "
                                "there.");

            int radius = static_cast<int>(isoParams.radius);
            ImGui::SetNextItemWidth(120.0f);
            if (ImGui::SliderInt("radius##iso", &radius, 1, 12, "%d tiles")) {
                isoParams.radius = static_cast<int32_t>(radius);
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(120.0f);
            ImGui::SliderFloat("size##iso", &isoParams.scale, 6.0f, 34.0f, "%.0f px");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(120.0f);
            ImGui::SliderFloat("lift##iso", &isoParams.height, 0.0f, 22.0f, "%.0f px");

            drawTileIsometric();
            drawTileLegend();
        }

        if (!showTileMap || result.tileMap.empty()) return;

        ImGui::SeparatorText("Tiles around the pick (text)");
        ImGui::TextDisabled("'.' = sky, digit = cascade, X = the picked tile");

        const float height = collection::canSplit(2) ? 0.f :
            ImGui::GetTextLineHeightWithSpacing()*float(result.tileMap.size())+
            ImGui::GetStyle().ScrollbarSize+2*ImGui::GetStyle().WindowPadding.y;
        if (ImGui::BeginChild("##tileMap", ImVec2(0, height),
                              ImGuiChildFlags_Border,
                              ImGuiWindowFlags_HorizontalScrollbar)) {
            for (const std::string& row : result.tileMap) {
                ImGui::TextUnformatted(row.c_str());
            }
        }
        ImGui::EndChild();
    }

    void PickerPanel::rebuildIsoCache() {
        iso = buildIsoLayout(result.tileCells, isoParams);

        isoSerial    = result.serial;
        isoBuiltWith = isoParams;
        isoBuilt     = true;
    }

    void PickerPanel::drawTileIsometric() {
        const bool stale = !isoBuilt
                        || isoSerial != result.serial
                        || isoBuiltWith.scale  != isoParams.scale
                        || isoBuiltWith.height != isoParams.height
                        || isoBuiltWith.radius != isoParams.radius
                        || isoBuiltWith.inset  != isoParams.inset;

        // THE WHOLE POINT OF THE CACHE. On a frame where nothing changed this is skipped
        // and the loop below is a copy into ImGui's vertex buffer.
        if (stale) rebuildIsoCache();

        if (iso.faces.empty()) {
            ImGui::TextDisabled("No tiles in range to draw.");
            return;
        }

        const float width  = iso.maxX - iso.minX;
        const float height = iso.maxY - iso.minY;

        const float below=showTileMap && !result.tileMap.empty()?8.f:3.f;
        const float content=height+24.f+2*ImGui::GetStyle().WindowPadding.y+ImGui::GetStyle().ScrollbarSize;
        const bool visible=collection::canSplit(below+4) ?
            collection::beginUpper("##tileIso",3,below,.6f,ImGuiWindowFlags_HorizontalScrollbar) :
            ImGui::BeginChild("##tileIso",{0,content},ImGuiChildFlags_Borders,ImGuiWindowFlags_HorizontalScrollbar);
        if (visible) {
            const ImVec2 origin = ImGui::GetCursorScreenPos();
            const float  avail  = ImGui::GetContentRegionAvail().x;

            // Centred on the canvas, from the extent measured at build time. The cached
            // points are panel-local, so this is the only place screen space enters.
            const float offsetX = origin.x + std::max(8.0f, (avail - width) * 0.5f) - iso.minX;
            const float offsetY = origin.y + 12.0f - iso.minY;

            ImDrawList* draw = ImGui::GetWindowDrawList();

            const ImU32 pickedEdge = ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 1.0f));
            const ImU32 solidEdge  = ImGui::GetColorU32(ImVec4(0.05f, 0.05f, 0.07f, 0.85f));

            // A VOID CELL IS WIREFRAME ONLY, and dim: it has to be legible as a hole in
            // the surface without competing with the cascades for attention.
            const ImU32 voidEdge   = ImGui::GetColorU32(ImVec4(0.45f, 0.48f, 0.55f, 0.5f));

            for (const IsoFace& face : iso.faces) {
                const ImVec2 p0(face.x[0] + offsetX, face.y[0] + offsetY);
                const ImVec2 p1(face.x[1] + offsetX, face.y[1] + offsetY);
                const ImVec2 p2(face.x[2] + offsetX, face.y[2] + offsetY);
                const ImVec2 p3(face.x[3] + offsetX, face.y[3] + offsetY);

                if (face.filled) {
                    float rgb[3] = { 1.0f, 1.0f, 1.0f };

                    // The engine's own ramp, not a palette of this panel's invention. Every
                    // other LOD-coloured surface indexes this, so a cube here and a tile in
                    // the Page LODs viewport are the same colour for the same cascade by
                    // construction.
                    core::pageIdCascadeColour(face.lod, iso.maxLod, rgb);

                    const float alpha = face.picked ? 0.95f : 0.55f;
                    draw->AddQuadFilled(p0, p1, p2, p3,
                                        ImGui::GetColorU32(ImVec4(rgb[0] * face.shade,
                                                                  rgb[1] * face.shade,
                                                                  rgb[2] * face.shade,
                                                                  alpha)));
                }

                const ImU32 edge = face.picked ? pickedEdge
                                               : (face.filled ? solidEdge : voidEdge);

                draw->AddQuad(p0, p1, p2, p3, edge, face.filled ? 1.0f : 1.2f);
            }

            // Reserve the space we painted into, or the child clips to nothing and the
            // scrollbar never appears.
            ImGui::Dummy(ImVec2(width + 16.0f, height + 24.0f));
        }
        ImGui::EndChild();
    }

    void PickerPanel::drawTileLegend() {
        // Only the cascades this pick actually contains. A legend naming eleven when the
        // view shows two is a legend nobody reads, and the ramp is stretched over the live
        // set anyway -- so a fixed list would print the wrong swatches as well.
        bool present[PickCursorReadout::kCascades] = {};
        bool anySky = false;

        const int32_t limit = isoParams.radius < 0 ? 0 : isoParams.radius;
        for (const IsoTileCell& cell : result.tileCells) {
            if (cell.dx < -limit || cell.dx > limit) continue;
            if (cell.dy < -limit || cell.dy > limit) continue;
            if (!cell.inGrid) continue;

            if (!cell.geometry) { anySky = true; continue; }
            if (cell.lod < PickCursorReadout::kCascades) present[cell.lod] = true;
        }

        ImGui::Text("%u cube(s) with a surface, %u sky.", iso.cubesDrawn, iso.cubesEmpty);

        const float square = ImGui::GetTextLineHeight();
        bool first = true;

        for (uint32_t lod = 0; lod < PickCursorReadout::kCascades; ++lod) {
            if (!present[lod]) continue;

            if (!first) ImGui::SameLine();
            first = false;

            float rgb[3] = { 1.0f, 1.0f, 1.0f };
            core::pageIdCascadeColour(lod, iso.maxLod, rgb);

            ImGui::ColorButton(("##legend" + std::to_string(lod)).c_str(),
                               ImVec4(rgb[0], rgb[1], rgb[2], 1.0f),
                               ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop,
                               ImVec2(square, square));
            ImGui::SameLine(0.0f, 4.0f);
            ImGui::Text("L%u  %s", lod, lod == iso.maxLod ? "(tallest)" : "");
        }

        if (anySky) {
            if (!first) ImGui::SameLine();
            ImGui::TextDisabled("   [flat outline] = sky");
        }

        if (first && !anySky) ImGui::TextDisabled("Nothing in range to label.");
    }

    void PickerPanel::drawToolB() {
        ImGui::SeparatorText("Cascade");

        int lod = static_cast<int>(result.rayLod);
        const int maxLod = cursor.liveCascades > 0
                         ? static_cast<int>(cursor.liveCascades) - 1 : 10;

        ImGui::SetNextItemWidth(220.0f);
        if (ImGui::SliderInt("LOD##rayLod", &lod, 0, maxLod, "L%d")) {
            request = PickerRequest{};
            request.kind = PickerRequest::Kind::SetRayLod;
            request.lod  = static_cast<uint32_t>(lod < 0 ? 0 : lod);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Which GRID the ray is marched on. At L the DDA steps one\n"
                              "UNIT -- 2^L chunks -- per cell, so a coarse trace crosses the\n"
                              "same volumes the coarse cascades are cached and drawn in.\n\n"
                              "Every coordinate, anchor and box below is this cascade's, and\n"
                              "matches what the 3D cursor reports for the same unit.\n\n"
                              "The ray does not move: it is re-marched through the pixel you\n"
                              "already picked.");
        }

        ImGui::SameLine();
        if (result.raySpanChunks > 1) {
            ImGui::Text("one cell = %u chunk(s) = %.2f m",
                        result.raySpanChunks, result.rayCellMetres);
        } else {
            ImGui::Text("one cell = 1 chunk = %.2f m", result.rayCellMetres);
        }

        if (!result.rayHitWorld) {
            ImGui::Spacing();
            ImGui::TextColored(kWarn, "The ray misses the world box entirely.");
            return;
        }

        ImGui::SeparatorText("Ray");

        vec3("origin", result.rayOrigin);
        ImGui::SameLine();
        ImGui::Text("   dir  %.4f, %.4f, %.4f",
                    result.rayDir[0], result.rayDir[1], result.rayDir[2]);
        ImGui::Text("entered the world at t=%.2f m, left at t=%.2f m   |   %u %s crossed",
                    result.tNear, result.tFar, result.chunksCrossed,
                    result.rayLod > 0 ? "unit(s)" : "chunk(s)");

        const auto describe = [&](int32_t index, const char* what, const ImVec4& colour) {
            if (index < 0 || static_cast<size_t>(index) >= result.chunks.size()) {
                ImGui::TextDisabled("%s: none along the ray.", what);
                return;
            }
            const PickChunkRow& row = result.chunks[static_cast<size_t>(index)];
            ImGui::TextColored(colour, "%s: L%u %s (%d,%d,%d) idx %u, anchor (%d,%d,%d), "
                                       "at t=%.2f m",
                               what, result.rayLod,
                               result.rayLod > 0 ? "unit" : "chunk",
                               row.cx, row.cy, row.cz, row.macroIdx,
                               row.anchorCx, row.anchorCy, row.anchorCz, row.tEnter);
        };
        describe(result.firstWithMatter,   "First cell with CSG matter", kWarn);
        describe(result.firstWithGeometry, "First cell with drawable geometry", kGood);

        ImGui::SeparatorText(result.rayLod > 0 ? "Units the ray crosses, in order"
                                               : "Chunks the ray crosses, in order");

        constexpr ImGuiTableFlags flags =
            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY
            | ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_Resizable;

        if (!ImGui::BeginTable("##pickChunks", 10, flags, ImVec2(-1.0f, -1.0f))) return;

        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("t (m)");
        ImGui::TableSetupColumn(result.rayLod > 0 ? "unit" : "chunk");
        ImGui::TableSetupColumn("idx");
        ImGui::TableSetupColumn("anchor");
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
            ImGui::Text("%d,%d,%d", row.anchorCx, row.anchorCy, row.anchorCz);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("The chunk this cell is filed under (macro %u).\n"
                                  "Every per-chunk oracle in this row was asked here,\n"
                                  "because that is where a group's record and its\n"
                                  "geometry actually live.", row.anchorMacroIdx);
            }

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

    void PickerPanel::drawCursor(const EditorShortcuts& keys) {
        ImGui::SeparatorText("Drawing");

        ImGui::Checkbox("Depth Test (Z-Test)", &depthTestCursor);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("On: the wireframe is depth-tested (LESS_EQUAL) against the\n"
                              "scene, so geometry in front of the box hides the box's far\n"
                              "edges and it reads as a solid position in the world.\n\n"
                              "Off: the box draws over everything (ALWAYS). Always visible,\n"
                              "but it is then a Necker cube -- nothing says which face is\n"
                              "nearer.");
        }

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
                              "2^L chunks per axis, so the box and the cursor step both grow\\n"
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
        ImGui::TextDisabled("Move cursor    %s / %s    %s / %s    %s / %s",
                            keys.labelFor(EditorAction::CursorForward), keys.labelFor(EditorAction::CursorBack),
                            keys.labelFor(EditorAction::CursorLeft), keys.labelFor(EditorAction::CursorRight),
                            keys.labelFor(EditorAction::CursorUp), keys.labelFor(EditorAction::CursorDown));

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

        ImGui::Text("distance %.1f m    the bands want L%u here",
                    cursor.distanceMetres, cursor.desiredLod);
        if (cursor.desiredLod != cursor.lod) {
            ImGui::SameLine();
            ImGui::TextColored(kWarn, "(you are inspecting L%u)", cursor.lod);
        }

        drawCursorCaches();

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


    // The explicit cache readout: every cascade over this volume, what each cache holds
    // for it, and what the queues are doing about it. A raw 0x004 says "something at L2";
    // it cannot say 11523 vertices at L2 and nothing at the L1 the camera is asking for,
    // which is the difference between a working cache and a stalled one.
    void PickerPanel::drawCursorCaches() {
        ImGui::SeparatorText("Caches, cascade by cascade");

        constexpr ImGuiTableFlags flags =
            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp;

        if (ImGui::BeginTable("##cursorCaches", 5, flags)) {
            ImGui::TableSetupColumn("cascade");
            ImGui::TableSetupColumn("geometry cache");
            ImGui::TableSetupColumn("vertices");
            ImGui::TableSetupColumn("density cache");
            ImGui::TableSetupColumn("mesher");
            ImGui::TableHeadersRow();

            const uint32_t cascades = cursor.liveCascades > 0
                                    ? cursor.liveCascades : PickCursorReadout::kCascades;

            for (uint32_t level = 0; level < cascades; ++level) {
                const bool here = (level == cursor.lod);
                const bool wanted = (level == cursor.desiredLod);

                ImGui::TableNextRow();

                ImGui::TableNextColumn();
                if (here) ImGui::TextColored(kGood, "L%u  <", level);
                else      ImGui::Text("L%u", level);
                if (wanted) {
                    ImGui::SameLine();
                    ImGui::TextColored(kWarn, "want");
                }
                if (ImGui::IsItemHovered() && cursor.cascadeUnitIdx[level] != 0) {
                    ImGui::SetTooltip("unit %u at this cascade", cursor.cascadeUnitIdx[level]);
                }

                ImGui::TableNextColumn();
                if (cursor.cascadeResolved[level]) {
                    ImGui::TextColored(kGood, "resident");
                } else if (cursor.cascadeStored[level]) {
                    ImGui::TextColored(kBad, "stored, UNRESOLVED");
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("The record names a run the pool no longer holds.\n"
                                          "That is a dangling handle, not a missing bake.");
                    }
                } else {
                    ImGui::TextDisabled("no run");
                }

                ImGui::TableNextColumn();
                if (cursor.cascadeVertices[level] > 0) {
                    ImGui::Text("%u", cursor.cascadeVertices[level]);
                } else {
                    ImGui::TextDisabled("--");
                }

                ImGui::TableNextColumn();
                if (cursor.cascadeDensity[level]) ImGui::TextColored(kGood, "resident");
                else                              ImGui::TextDisabled("not paged in");

                ImGui::TableNextColumn();
                if (cursor.cascadeEmpty[level]) {
                    ImGui::TextColored(kWarn, "measured empty");
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("The mesher ran here and produced nothing, so the\n"
                                          "traversal treats this unit as COVERED rather than\n"
                                          "missing. It is never counted as a hole.");
                    }
                } else {
                    ImGui::TextDisabled("--");
                }
            }
            ImGui::EndTable();
        }

        ImGui::SeparatorText("Job queues");

        const auto queueFlag = [](const char* label, bool value, const ImVec4& on,
                                  const char* tip) {
            ImGui::TextColored(value ? on : ImVec4(0.55f, 0.57f, 0.60f, 1.0f), "%s", label);
            if (tip && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();
        };

        queueFlag(cursor.queueNeeded ? "NEEDED" : "not needed", cursor.queueNeeded, kGood,
                  "This frame's needed set names this unit, so something wants it baked.");
        queueFlag(cursor.queueAdding ? "ADDITION PENDING" : "no addition",
                  cursor.queueAdding, kGood,
                  "The coordinator granted it a slot this tick; the bake is imminent.");
        queueFlag(cursor.queueBatching ? "MESHING NOW" : "not meshing",
                  cursor.queueBatching, kGood,
                  "It is in the batch being estimated and meshed on this tick.");
        queueFlag(cursor.queueEvicting ? "EVICTION PROPOSED" : "no eviction",
                  cursor.queueEvicting, kWarn,
                  "The frame proposed evicting it to fund something else. A proposal is\n"
                  "not a commitment -- an operation that cannot run is withheld whole.");
        ImGui::NewLine();

        if (cursor.journalKnown) {
            ImGui::Text("bake journal: batched %u, published %u, measured empty %u, evicted %u",
                        cursor.journalBatched, cursor.journalPublished,
                        cursor.journalEmpty, cursor.journalEvicted);
            if (cursor.journalBudgetEvicted > 0) {
                ImGui::TextColored(kWarn, "              SWEPT %u by the capacity sweep",
                                   cursor.journalBudgetEvicted);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Not a coordinator eviction: nothing asked for the\n"
                                      "slot -- the mesh pool was over its ceiling and this\n"
                                      "was among the least recently DRAWN records.\n\n"
                                      "Distance cannot cause this. Moving away from a volume\n"
                                      "no longer deletes it; only running out of room does,\n"
                                      "so a count here means the pool is too small for what\n"
                                      "the bands are asking for.");
                }
            }
            ImGui::Text("              withheld %u, alloc failed %u, residency refused %u, "
                        "last %u verts",
                        cursor.journalWithheld, cursor.journalAllocFail,
                        cursor.journalRefused, cursor.journalVertices);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Published far above evicted, with no run here now, means\n"
                                  "something removed it OUTSIDE the eviction path -- the\n"
                                  "capacity sweep takes runs and keeps no journal.");
            }
        } else {
            ImGui::TextDisabled("No bake journal (run with --trace-holes to keep one).");
        }

        // THE STALL, said outright. Every input to this sentence is on screen above it.
        const bool wantedHere = (cursor.desiredLod == cursor.lod);
        const bool blankHere  = !cursor.cascadeResolved[cursor.lod];
        const bool idle = !cursor.queueNeeded && !cursor.queueAdding && !cursor.queueBatching;

        if (cursor.valid && wantedHere && blankHere && !cursor.meshedEmpty && idle) {
            uint32_t coarser = PickCursorReadout::kCascades;
            for (uint32_t level = cursor.lod + 1; level < PickCursorReadout::kCascades; ++level) {
                if (cursor.cascadeResolved[level]) { coarser = level; break; }
            }

            ImGui::Spacing();
            if (coarser < PickCursorReadout::kCascades) {
                ImGui::TextColored(kBad,
                    "STALLED: the bands want L%u, this cascade is blank, the mesher never "
                    "measured it empty, and nothing has queued it. L%u covers the volume "
                    "instead, so the screen shows coarse geometry and nothing asks for finer.",
                    cursor.lod, coarser);
            } else {
                ImGui::TextColored(kBad,
                    "STALLED: the bands want L%u, no cascade covers this volume, and nothing "
                    "has queued it.", cursor.lod);
            }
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
