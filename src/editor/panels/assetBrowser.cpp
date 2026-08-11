#include "editor/panels/assetBrowser.h"

#include "assets/assetManager.h"
#include "core/logger.h"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>

namespace fs = std::filesystem;

namespace {

    std::string toLower(std::string text) {
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return text;
    }

    editor::AssetKind classify(const std::string& extension) {
        if (extension == ".gltf" || extension == ".glb")  return editor::AssetKind::Mesh;
        if (extension == ".png"  || extension == ".jpg"  ||
            extension == ".jpeg" || extension == ".tga"  ||
            extension == ".bmp")                          return editor::AssetKind::Texture;
        if (extension == ".r32")                          return editor::AssetKind::Heightmap;
        return editor::AssetKind::Other;
    }

    const char* kindLabel(editor::AssetKind kind) {
        switch (kind) {
        case editor::AssetKind::Mesh:      return "MESH";
        case editor::AssetKind::Texture:   return "TEX";
        case editor::AssetKind::Heightmap: return "HGT";
        case editor::AssetKind::Other:     break;
        }
        return "FILE";
    }

    // One hue per kind. The tile is the icon -- there are no thumbnails yet, and
    // a flat colour block that is honest about that reads better than a generic
    // file glyph repeated forty times.
    ImU32 kindColor(editor::AssetKind kind) {
        switch (kind) {
        case editor::AssetKind::Mesh:      return IM_COL32( 62, 116, 168, 255);
        case editor::AssetKind::Texture:   return IM_COL32(140,  98, 168, 255);
        case editor::AssetKind::Heightmap: return IM_COL32( 84, 140,  96, 255);
        case editor::AssetKind::Other:     break;
        }
        return IM_COL32(78, 84, 94, 255);
    }

    void formatSize(uintmax_t bytes, char* out, size_t outSize) {
        const char* units[] = { "B", "KB", "MB", "GB" };
        double value = static_cast<double>(bytes);

        int unit = 0;
        while (value >= 1024.0 && unit < 3) {
            value /= 1024.0;
            ++unit;
        }
        std::snprintf(out, outSize, "%.*f %s", unit == 0 ? 0 : 1, value, units[unit]);
    }

    // Load state, straight from the handle. Absent means the asset has never been
    // asked for, which is different from having failed and is shown as such.
    struct StateBadge {
        const char* text;
        ImVec4 color;
    };

    StateBadge stateBadge(core::AssetManager* assets, const std::string& uri) {
        if (!assets) return { "-", ImVec4(0.44f, 0.46f, 0.50f, 1.0f) };

        const auto handle = assets->getAsset(uri);
        if (!handle) return { "Not loaded", ImVec4(0.44f, 0.46f, 0.50f, 1.0f) };

        switch (handle->state.load()) {
        case core::AssetState::Ready:        return { "Ready",     ImVec4(0.42f, 0.76f, 0.45f, 1.0f) };
        case core::AssetState::Failed:       return { "Failed",    ImVec4(0.86f, 0.36f, 0.34f, 1.0f) };
        case core::AssetState::LoadingCPU:   return { "Reading",   ImVec4(0.86f, 0.72f, 0.32f, 1.0f) };
        case core::AssetState::UploadingGPU: return { "Uploading", ImVec4(0.86f, 0.72f, 0.32f, 1.0f) };
        case core::AssetState::Unloaded:     break;
        }
        return { "Not loaded", ImVec4(0.44f, 0.46f, 0.50f, 1.0f) };
    }
}

namespace editor {

    void AssetBrowser::initialize(core::AssetManager* assetManager, std::string contentRoot) {
        assets = assetManager;
        root = std::move(contentRoot);
        rescan();
    }

    // ==========================================================================
    // SCAN
    //
    // Recursive, and tolerant by construction: the iterator is constructed with
    // skip_permission_denied and every step takes an error_code, so one
    // unreadable subdirectory yields a partial catalogue rather than an
    // exception out of a UI callback.
    // ==========================================================================
    void AssetBrowser::rescan() {
        catalogue.clear();
        scanError.clear();
        scanned = true;

        const fs::path assetRoot = fs::path(root) / "assets";

        std::error_code error;
        if (!fs::exists(assetRoot, error) || !fs::is_directory(assetRoot, error)) {
            scanError = "No 'assets' directory under " + fs::absolute(fs::path(root), error).string();
            LOG_WARN("[Editor] Asset browser: {}", scanError);
            return;
        }

        fs::recursive_directory_iterator it(
            assetRoot, fs::directory_options::skip_permission_denied, error);
        const fs::recursive_directory_iterator end;

        for (; it != end; it.increment(error)) {
            if (error) {
                // Log and keep walking: a single bad entry must not truncate the
                // whole catalogue.
                LOG_WARN("[Editor] Asset browser: skipping an unreadable entry ({}).", error.message());
                error.clear();
                continue;
            }

            if (!it->is_regular_file(error) || error) {
                error.clear();
                continue;
            }

            const fs::path& path = it->path();

            AssetEntry entry;
            entry.extension   = toLower(path.extension().string());
            entry.kind        = classify(entry.extension);
            entry.displayName = path.stem().string();
            entry.sizeBytes   = it->file_size(error);
            if (error) {
                entry.sizeBytes = 0;
                error.clear();
            }

            // Stored with forward slashes and relative to the content root, which
            // is what makes a URI written into a .scene file portable between
            // machines -- and what lets AssetManager resolve it against the
            // working directory the editor sets at startup.
            fs::path relative = fs::relative(path, fs::path(root), error);
            if (error) {
                relative = path;
                error.clear();
            }

            entry.relativePath = relative.generic_string();
            entry.uri          = "file://" + entry.relativePath;

            catalogue.push_back(std::move(entry));
        }

        // Meshes first, then textures, then everything else; alphabetical inside
        // each group. Kind is what the user is looking for far more often than a
        // name, and the grid has no other grouping affordance.
        std::sort(catalogue.begin(), catalogue.end(), [](const AssetEntry& a, const AssetEntry& b) {
            if (a.kind != b.kind) return static_cast<int>(a.kind) < static_cast<int>(b.kind);
            return toLower(a.displayName) < toLower(b.displayName);
        });

        LOG_INFO("[Editor] Asset browser catalogued {} file(s) under '{}'.",
                 catalogue.size(), assetRoot.generic_string());
    }

    const AssetEntry* AssetBrowser::find(const std::string& uri) const {
        const auto it = std::find_if(catalogue.begin(), catalogue.end(),
                                     [&](const AssetEntry& entry) { return entry.uri == uri; });
        return it != catalogue.end() ? &(*it) : nullptr;
    }

    void AssetBrowser::requestLoad(const AssetEntry& entry) {
        if (!assets) return;

        switch (entry.kind) {
        case AssetKind::Mesh:
            assets->loadMeshAsync(entry.uri);
            break;
        case AssetKind::Texture:
            assets->loadTextureAsync(entry.uri);
            break;
        case AssetKind::Heightmap:
            // Deliberately not loaded from here. A .r32 is a bare float grid with
            // no header, so its dimensions cannot be recovered from the file --
            // loadHeightmapAsync needs them supplied, and guessing would silently
            // produce a garbage texture.
            LOG_WARN("[Editor] '{}' is a raw heightmap; its dimensions are not stored in the file, "
                     "so it has to be loaded by the scene that knows them.", entry.relativePath);
            break;
        case AssetKind::Other:
            LOG_WARN("[Editor] No loader for '{}'.", entry.extension);
            break;
        }
    }

    bool AssetBrowser::consumeSpawnRequest(AssetEntry& out) {
        if (!spawnPending) return false;

        spawnPending = false;
        out = spawnRequest;
        return true;
    }

    bool AssetBrowser::matchesFilter(const AssetEntry& entry) const {
        if (searchBuffer[0] == '\0') return true;
        return toLower(entry.displayName).find(toLower(searchBuffer)) != std::string::npos;
    }

    // ==========================================================================
    // UI
    // ==========================================================================
    void AssetBrowser::draw(bool* open) {
        if (!ImGui::Begin("Content Browser", open)) {
            ImGui::End();
            return;
        }

        drawToolbar();
        ImGui::Separator();

        if (!scanError.empty()) {
            ImGui::TextWrapped("%s", scanError.c_str());
        } else if (catalogue.empty()) {
            ImGui::TextDisabled("No files found.");
        } else {
            drawGrid();
        }

        ImGui::End();
    }

    void AssetBrowser::drawToolbar() {
        if (ImGui::Button("Rescan")) {
            rescan();
        }

        ImGui::SameLine();
        ImGui::SetNextItemWidth(200.0f);
        ImGui::InputTextWithHint("##search", "Search", searchBuffer, sizeof(searchBuffer));

        ImGui::SameLine();
        ImGui::SetNextItemWidth(120.0f);
        ImGui::SliderFloat("##tilesize", &tileSize, 56.0f, 160.0f, "%.0f px");

        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();
        ImGui::TextDisabled("%zu asset%s", catalogue.size(), catalogue.size() == 1 ? "" : "s");
    }

    void AssetBrowser::drawGrid() {
        const float labelHeight = ImGui::GetTextLineHeightWithSpacing() * 2.0f;
        const float cellWidth   = tileSize + ImGui::GetStyle().ItemSpacing.x;

        const int columns = std::max(1, static_cast<int>(ImGui::GetContentRegionAvail().x / cellWidth));

        int column = 0;
        for (const AssetEntry& entry : catalogue) {
            if (!matchesFilter(entry)) continue;

            ImGui::PushID(entry.uri.c_str());
            ImGui::BeginGroup();

            // --- tile ---------------------------------------------------------
            const ImVec2 tileTopLeft = ImGui::GetCursorScreenPos();
            const bool selected = (entry.uri == selectedUri);

            // An invisible button carries the interaction so the visuals can be
            // drawn freely underneath it; Selectable would impose its own frame
            // and its own hit rect.
            ImGui::InvisibleButton("##tile", ImVec2(tileSize, tileSize + labelHeight));

            const bool hovered = ImGui::IsItemHovered();

            if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
                selectedUri = entry.uri;
            }
            if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                requestLoad(entry);
                spawnRequest = entry;
                spawnPending = (entry.kind == AssetKind::Mesh);
            }

            // Dragging a mesh is how it gets into the scene. The payload is the
            // URI rather than an index into the catalogue, so a rescan between
            // the drag starting and the drop landing cannot invalidate it.
            if (entry.kind == AssetKind::Mesh &&
                ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
                ImGui::SetDragDropPayload(kAssetDragDropId,
                                          entry.uri.c_str(),
                                          entry.uri.size() + 1);
                ImGui::Text("%s", entry.displayName.c_str());
                ImGui::TextDisabled("Drop into the viewport or the outliner");
                ImGui::EndDragDropSource();
            }

            ImDrawList* drawList = ImGui::GetWindowDrawList();
            const ImVec2 iconMin = tileTopLeft;
            const ImVec2 iconMax(tileTopLeft.x + tileSize, tileTopLeft.y + tileSize);

            drawList->AddRectFilled(iconMin, iconMax, kindColor(entry.kind), 3.0f);

            if (selected || hovered) {
                drawList->AddRect(ImVec2(iconMin.x - 1.0f, iconMin.y - 1.0f),
                                  ImVec2(iconMax.x + 1.0f, iconMax.y + 1.0f),
                                  selected ? IM_COL32(61, 127, 193, 255) : IM_COL32(150, 156, 166, 180),
                                  3.0f, 0, 2.0f);
            }

            const char* kindText = kindLabel(entry.kind);
            const ImVec2 kindSize = ImGui::CalcTextSize(kindText);
            drawList->AddText(ImVec2(iconMin.x + (tileSize - kindSize.x) * 0.5f,
                                     iconMin.y + (tileSize - kindSize.y) * 0.5f),
                              IM_COL32(255, 255, 255, 210), kindText);

            // --- state dot ----------------------------------------------------
            const StateBadge badge = stateBadge(assets, entry.uri);
            drawList->AddCircleFilled(ImVec2(iconMax.x - 9.0f, iconMin.y + 9.0f), 4.0f,
                                      ImGui::GetColorU32(badge.color));

            // --- label --------------------------------------------------------
            // Wrapped to the tile width and hard-clipped to the two lines the
            // layout reserved, so a long file name can neither widen the cell nor
            // spill into the row below. (A null font and a zero size mean "the
            // current ones", which is what ImDrawList::AddText substitutes.)
            const ImVec4 labelClip(iconMin.x, iconMax.y,
                                   iconMin.x + tileSize, iconMax.y + labelHeight);
            drawList->AddText(nullptr, 0.0f,
                              ImVec2(iconMin.x, iconMax.y + 2.0f),
                              ImGui::GetColorU32(ImGuiCol_Text),
                              entry.displayName.c_str(), nullptr,
                              tileSize, &labelClip);

            ImGui::EndGroup();

            if (hovered) {
                char sizeText[32] = {};
                formatSize(entry.sizeBytes, sizeText, sizeof(sizeText));

                ImGui::BeginTooltip();
                ImGui::TextUnformatted(entry.displayName.c_str());
                ImGui::Separator();
                ImGui::TextDisabled("%s", entry.relativePath.c_str());
                ImGui::TextDisabled("%s  |  %s", kindLabel(entry.kind), sizeText);
                ImGui::TextColored(badge.color, "%s", badge.text);
                if (entry.kind == AssetKind::Mesh) {
                    ImGui::Separator();
                    ImGui::TextDisabled("Double-click to load and place, or drag into the scene.");
                }
                ImGui::EndTooltip();
            }

            ImGui::PopID();

            if (++column < columns) {
                ImGui::SameLine();
            } else {
                column = 0;
            }
        }
    }
}
