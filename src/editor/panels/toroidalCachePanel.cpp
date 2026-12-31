#include "editor/panels/toroidalCachePanel.h"

#include <algorithm>
#include <cstdio>
#include <imgui.h>

namespace editor {
    namespace {
        const char* humanBytes(uint64_t bytes, char* buffer, size_t capacity) {
            if (bytes >= 1024ull * 1024ull) {
                std::snprintf(buffer, capacity, "%.2f MiB", bytes / (1024.0 * 1024.0));
            } else if (bytes >= 1024ull) {
                std::snprintf(buffer, capacity, "%.1f KiB", bytes / 1024.0);
            } else {
                std::snprintf(buffer, capacity, "%llu B", (unsigned long long)bytes);
            }
            return buffer;
        }
    }

    // ---- the panel -------------------------------------------------------------------

    void ToroidalCachePanel::render() {
        if (!settings.open) return;

        ImGui::SetNextWindowSize(ImVec2(520.0f, 460.0f), ImGuiCond_FirstUseEver);
        if (!ImGui::Begin("[Debug] Toroidal Bitstream Cache", &settings.open)) {
            ImGui::End();
            return;
        }

        if (!data.available) {
            ImGui::TextDisabled("No streaming manager. The bitstream clipmap only exists "
                                "once a layer is streaming.");
            ImGui::End();
            return;
        }

        ImGui::TextDisabled("Compressed sector containers (GpuBitstreamCache) -- NOT the "
                            "decoded page cache.");
        ImGui::Separator();

        // ---- slice ------------------------------------------------------------------
        ImGui::TextUnformatted("Slice");
        for (uint32_t i = 0; i < (uint32_t)ToroidalSliceMode::Count; ++i) {
            if (i > 0) ImGui::SameLine();
            if (ImGui::RadioButton(kToroidalSliceModeNames[i],
                                   (uint32_t)settings.slice == i)) {
                settings.slice = (ToroidalSliceMode)i;
            }
        }
        if (settings.slice != ToroidalSliceMode::Volume) {
            ImGui::TextDisabled("One slab through the camera; boxes the plane misses are cut.");
        }

        // ---- cascade ----------------------------------------------------------------
        ImGui::Spacing();
        const uint32_t cascades = std::max(1u, data.cascades);

        char label[32];
        if (settings.lodFilter < 0) std::snprintf(label, sizeof(label), "All LODs");
        else                        std::snprintf(label, sizeof(label), "LOD %d", settings.lodFilter);

        ImGui::SetNextItemWidth(180.0f);
        if (ImGui::BeginCombo("Cascade", label)) {
            if (ImGui::Selectable("All LODs", settings.lodFilter < 0)) settings.lodFilter = -1;
            for (uint32_t lod = 0; lod < cascades; ++lod) {
                char item[24];
                std::snprintf(item, sizeof(item), "LOD %u", lod);
                if (ImGui::Selectable(item, settings.lodFilter == (int)lod)) {
                    settings.lodFilter = (int)lod;
                }
            }
            ImGui::EndCombo();
        }

        // ---- colour -----------------------------------------------------------------
        ImGui::Spacing();
        ImGui::TextUnformatted("Colour cells by");
        for (uint32_t i = 0; i < (uint32_t)ToroidalColorMode::Count; ++i) {
            if (i > 0) ImGui::SameLine();
            if (ImGui::RadioButton(kToroidalColorModeNames[i],
                                   (uint32_t)settings.color == i)) {
                settings.color = (ToroidalColorMode)i;
            }
        }
        if (settings.color == ToroidalColorMode::SectorId) {
            ImGui::TextDisabled("Hashed: two cells the same colour hold one sector index.");
        }

        // ---- draw options -----------------------------------------------------------
        ImGui::Spacing();
        ImGui::Checkbox("Window bounds", &settings.drawWindows);
        ImGui::SameLine();
        ImGui::Checkbox("Cells", &settings.drawCells);
        ImGui::SameLine();
        ImGui::Checkbox("Depth test", &settings.depthTest);

        ImGui::SetNextItemWidth(140.0f);
        ImGui::SliderFloat("Stroke", &settings.thickness, 1.0f, 6.0f, "%.1f px");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(140.0f);
        ImGui::SliderFloat("Cell size", &settings.cellScale, 0.1f, 1.0f, "%.2f");

        ImGui::SetNextItemWidth(140.0f);
        ImGui::SliderFloat("Fill alpha", &settings.fillAlpha, 0.05f, 1.0f, "%.2f");

        ImGui::Separator();

        // ---- the alignment readout --------------------------------------------------
        //
        // The table this panel was actually built for. "Offset" is the window centre
        // against the camera in that cascade's own sectors: it is NOT expected to be zero
        // -- the origin is snapped down to a sector and derived from the vista's box
        // corner, so a settled window sits deliberately off-centre -- but it is expected to
        // be SMALL and to stay put while the camera holds still.
        ImGui::TextUnformatted("Windows");

        const ImGuiTableFlags flags = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg
                                    | ImGuiTableFlags_SizingStretchProp
                                    | ImGuiTableFlags_ScrollY;

        if (ImGui::BeginTable("toroidal_windows", 6, flags, ImVec2(0.0f, std::max(ImGui::GetFrameHeight()*2,ImGui::GetContentRegionAvail().y-ImGui::GetFrameHeightWithSpacing()*3)))) {
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableSetupColumn("LOD");
            ImGui::TableSetupColumn("Origin (sectors)");
            ImGui::TableSetupColumn("Dim");
            ImGui::TableSetupColumn("Offset from camera");
            ImGui::TableSetupColumn("Cells");
            ImGui::TableSetupColumn("Bytes");
            ImGui::TableHeadersRow();

            for (const ToroidalWindowRow& window : data.windows) {
                if (!toroidalPassesLodFilter(settings, window.lod)) continue;

                ImGui::TableNextRow();

                ImGui::TableNextColumn();
                const DirectX::XMFLOAT4 tint = toroidalCascadeColour(window.lod, cascades, 1.0f);
                ImGui::TextColored(ImVec4(tint.x, tint.y, tint.z, 1.0f), "L%u", window.lod);

                ImGui::TableNextColumn();
                ImGui::Text("%d, %d, %d", window.originSx, window.originSy, window.originSz);

                ImGui::TableNextColumn();
                ImGui::Text("%u^3", window.dimSectors);

                ImGui::TableNextColumn();
                {
                    const int32_t half = (int32_t)window.dimSectors / 2;
                    ImGui::Text("%+d, %+d, %+d",
                                window.originSx + half - window.cameraSx,
                                window.originSy + half - window.cameraSy,
                                window.originSz + half - window.cameraSz);
                }

                ImGui::TableNextColumn();
                ImGui::Text("%u / %u", window.populated,
                            window.dimSectors * window.dimSectors * window.dimSectors);

                ImGui::TableNextColumn();
                char buffer[32];
                ImGui::TextUnformatted(humanBytes(window.bytes, buffer, sizeof(buffer)));
            }
            ImGui::EndTable();
        }

        ImGui::Separator();
        ImGui::Text("Camera chunk [%d, %d, %d]",
                    data.cameraChunk[0], data.cameraChunk[1], data.cameraChunk[2]);

        size_t shown = 0;
        for (const ToroidalCellRow& cell : data.cells) {
            if (toroidalPassesLodFilter(settings, cell.lod)) ++shown;
        }
        ImGui::Text("%zu populated cell(s) shown of %zu", shown, data.cells.size());

        if (data.droppedCells > 0) {
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.2f, 1.0f),
                               "%u cell(s) past the %u-box budget were not drawn.",
                               data.droppedCells, renderer::kMaxDebugBoxes);
        }

        ImGui::End();
    }
}
