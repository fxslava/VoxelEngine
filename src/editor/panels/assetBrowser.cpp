#include "editor/panels/assetBrowser.h"

#include "assets/assetManager.h"
#include "assets/materialLibrary.h"
#include "core/logger.h"
#include "editor/thumbnailCache.h"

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
        if (extension == ".mat")                          return editor::AssetKind::Material;
        if (extension == ".png"  || extension == ".jpg"  ||
            extension == ".jpeg" || extension == ".tga"  ||
            extension == ".bmp")                          return editor::AssetKind::Texture;
        if (extension == ".r32" || extension == ".r16" || extension == ".raw") return editor::AssetKind::Heightmap;
        return editor::AssetKind::Other;
    }

    const char* kindLabel(editor::AssetKind kind) {
        switch (kind) {
        case editor::AssetKind::Mesh:      return "MESH";
        case editor::AssetKind::Material:  return "MAT";
        case editor::AssetKind::Texture:   return "TEX";
        case editor::AssetKind::Heightmap: return "HGT";
        case editor::AssetKind::Other:     break;
        }
        return "FILE";
    }

    ImU32 kindColor(editor::AssetKind kind) {
        switch (kind) {
        case editor::AssetKind::Mesh:      return IM_COL32( 62, 116, 168, 255);
        case editor::AssetKind::Material:  return IM_COL32(168, 122,  62, 255);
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
    void AssetBrowser::initialize(core::AssetManager* assetManager,
                                  core::MaterialLibrary* materialLibrary,
                                  ThumbnailCache* thumbnailCache,
                                  std::string contentRoot) {
        assets = assetManager;
        materials = materialLibrary;
        thumbnails = thumbnailCache;
        root = std::move(contentRoot);
        rescan();
    }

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

            fs::path relative = fs::relative(path, fs::path(root), error);
            if (error) {
                relative = path;
                error.clear();
            }

            entry.relativePath = relative.generic_string();
            entry.uri          = "file://" + entry.relativePath;

            catalogue.push_back(std::move(entry));
        }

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
        case AssetKind::Material:
            if (materials) materials->find(entry.uri);
            break;
        case AssetKind::Texture:
            assets->loadTextureAsync(entry.uri);
            break;
        case AssetKind::Heightmap:
            // The import panel owns validation and the explicit replacement decision.
            terrainPath = (fs::path(root) / entry.relativePath).string();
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

    void AssetBrowser::createMaterial() {
        if (!materials) return;

        const fs::path directory = fs::path(root) / "assets" / "materials";

        std::error_code error;
        fs::path target;
        for (int index = 0; index < 1000; ++index) {
            const std::string name = index == 0 ? "NewMaterial"
                                                : "NewMaterial" + std::to_string(index);
            target = directory / (name + ".mat");
            if (!fs::exists(target, error)) break;
        }

        const std::string uri = "file://" +
            fs::relative(target, fs::path(root), error).generic_string();

        if (error || !materials->save(uri, core::MaterialAsset{})) {
            LOG_ERROR("[Editor] Could not create a new material under '{}'.",
                      directory.generic_string());
            return;
        }

        LOG_INFO("[Editor] Created material '{}'.", uri);

        rescan();
        selectedUri = uri;
    }

    void AssetBrowser::drawToolbar() {
        if (ImGui::Button("Rescan")) {
            rescan();
        }

        ImGui::SameLine();
        if (ImGui::Button("New Material")) {
            createMaterial();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Create a default material under assets/materials/, "
                              "then drag it onto an entity.");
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

    ImTextureID AssetBrowser::previewFor(const AssetEntry& entry, bool hovered) {
        if (!thumbnails) return 0;

        constexpr uintmax_t kPreviewLoadLimitBytes = 32ull * 1024 * 1024;
        const bool mayLoad = hovered && entry.sizeBytes <= kPreviewLoadLimitBytes;

        switch (entry.kind) {
        case AssetKind::Texture:
            return thumbnails->request(entry.uri, ThumbnailKind::Texture, mayLoad);
        case AssetKind::Mesh:
            return thumbnails->request(entry.uri, ThumbnailKind::Mesh, mayLoad);
        case AssetKind::Material:
            return thumbnails->request(entry.uri, ThumbnailKind::Material, hovered);
        case AssetKind::Heightmap:
        case AssetKind::Other:
            break;
        }
        return 0;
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

            const ImVec2 tileTopLeft = ImGui::GetCursorScreenPos();
            const bool selected = (entry.uri == selectedUri);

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

            const bool draggable = entry.kind == AssetKind::Mesh
                                || entry.kind == AssetKind::Material
                                || entry.kind == AssetKind::Texture;

            if (draggable && ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
                ImGui::SetDragDropPayload(kAssetDragDropId,
                                          entry.uri.c_str(),
                                          entry.uri.size() + 1);
                ImGui::Text("%s", entry.displayName.c_str());
                ImGui::TextDisabled("%s", entry.kind == AssetKind::Mesh
                                        ? "Drop into the viewport or the outliner"
                                        : "Drop onto an entity's Material section");
                ImGui::EndDragDropSource();
            }

            ImDrawList* drawList = ImGui::GetWindowDrawList();
            const ImVec2 iconMin = tileTopLeft;
            const ImVec2 iconMax(tileTopLeft.x + tileSize, tileTopLeft.y + tileSize);

            const ImTextureID preview = previewFor(entry, hovered);

            if (preview != 0) {
                drawList->AddImage(preview, iconMin, iconMax);
            } else {
                drawList->AddRectFilled(iconMin, iconMax, kindColor(entry.kind), 3.0f);
            }

            if (selected || hovered) {
                drawList->AddRect(ImVec2(iconMin.x - 1.0f, iconMin.y - 1.0f),
                                  ImVec2(iconMax.x + 1.0f, iconMax.y + 1.0f),
                                  selected ? IM_COL32(61, 127, 193, 255) : IM_COL32(150, 156, 166, 180),
                                  3.0f, 0, 2.0f);
            }

            const char* kindText = kindLabel(entry.kind);
            const ImVec2 kindSize = ImGui::CalcTextSize(kindText);

            if (preview != 0) {
                const ImVec2 tagMin(iconMin.x + 4.0f, iconMax.y - kindSize.y - 6.0f);
                const ImVec2 tagMax(tagMin.x + kindSize.x + 8.0f, iconMax.y - 2.0f);

                drawList->AddRectFilled(tagMin, tagMax, IM_COL32(10, 11, 13, 170), 2.0f);
                drawList->AddText(ImVec2(tagMin.x + 4.0f, tagMin.y + 1.0f),
                                  IM_COL32(255, 255, 255, 210), kindText);
            } else {
                drawList->AddText(ImVec2(iconMin.x + (tileSize - kindSize.x) * 0.5f,
                                         iconMin.y + (tileSize - kindSize.y) * 0.5f),
                                  IM_COL32(255, 255, 255, 210), kindText);
            }

            const StateBadge badge = stateBadge(assets, entry.uri);
            drawList->AddCircleFilled(ImVec2(iconMax.x - 9.0f, iconMin.y + 9.0f), 4.0f,
                                      ImGui::GetColorU32(badge.color));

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
                } else if (entry.kind == AssetKind::Heightmap) {
                    ImGui::Separator();
                    ImGui::TextDisabled("Double-click to set placement in Sculpt > Gaea import.");
                } else if (entry.kind == AssetKind::Material) {
                    ImGui::Separator();
                    ImGui::TextDisabled("Drag onto an entity to use this material.");
                } else if (entry.kind == AssetKind::Texture) {
                    ImGui::Separator();
                    ImGui::TextDisabled("Drag onto a map slot in the Details panel.");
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
