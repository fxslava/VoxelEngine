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
        if (extension == ".r32")                          return editor::AssetKind::Heightmap;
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

    // One hue per kind, and the tile's fallback face: a texture that has streamed
    // in replaces it with the real image (see ThumbnailCache), and everything
    // else keeps the flat block, which is honest about there being nothing to
    // preview and reads better than a generic file glyph repeated forty times.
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
        case AssetKind::Material:
            // Not an AssetManager asset: a .mat holds no GPU resource of its own,
            // only the URIs of the textures that do. MaterialLibrary reads it and
            // requests those, which is the load that matters.
            if (materials) materials->find(entry.uri);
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

    // ==========================================================================
    // AUTHORING
    //
    // The one asset the editor can create from nothing. A material has no source
    // file to import -- it *is* its own authored data -- so without this there is
    // no way to get the first .mat into a project, and the Details panel's
    // material section would only ever have inline materials to show.
    // ==========================================================================
    void AssetBrowser::createMaterial() {
        if (!materials) return;

        const fs::path directory = fs::path(root) / "assets" / "materials";

        // Numbered rather than overwriting: "New Material" is a name people press
        // the button for twice, and silently replacing the first one is data loss.
        std::error_code error;
        fs::path target;
        for (int index = 0; index < 1000; ++index) {
            const std::string name = index == 0 ? "NewMaterial"
                                                : "NewMaterial" + std::to_string(index);
            target = directory / (name + ".mat");
            if (!fs::exists(target, error)) break;
        }

        // The URI is built from the same relative path the scanner would produce,
        // so the entry this creates is indistinguishable from one found on disk.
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

    // ==========================================================================
    // PREVIEWS
    //
    // The browser decides which assets are previewable and the cache decides how
    // to draw them; this function is the whole of the seam between the two.
    //
    // A heightmap gets no preview even though it is an image: a .r32 is a bare
    // float grid with no header, so AssetManager cannot load it without being
    // told its dimensions (see requestLoad), and there is nothing to sample.
    // ==========================================================================
    ImTextureID AssetBrowser::previewFor(const AssetEntry& entry, bool hovered) {
        if (!thumbnails) return 0;

        // Hovering is what licenses a load -- but only for an asset small enough
        // that loading it is a reasonable thing to do by accident. This project
        // ships 8193x8193 PNGs: ~280 MB on disk, ~258 MB of upload once
        // decoded, and several seconds of blocking I/O. Sweeping the cursor
        // across the grid must not start that.
        //
        // The gate is on the *preview*, not on the asset: double-clicking still
        // loads it, and once anything else has, the preview appears from the
        // resident copy at no extra cost.
        constexpr uintmax_t kPreviewLoadLimitBytes = 32ull * 1024 * 1024;
        const bool mayLoad = hovered && entry.sizeBytes <= kPreviewLoadLimitBytes;

        switch (entry.kind) {
        case AssetKind::Texture:
            return thumbnails->request(entry.uri, ThumbnailKind::Texture, mayLoad);
        case AssetKind::Mesh:
            return thumbnails->request(entry.uri, ThumbnailKind::Mesh, mayLoad);
        case AssetKind::Material:
            // Not gated: a .mat is a few hundred bytes. Its maps go through
            // MaterialLibrary, which requests them because the material is in
            // use, not because a tile is being drawn.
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

            // Dragging is how an asset reaches the scene. The payload is the URI
            // rather than an index into the catalogue, so a rescan between the
            // drag starting and the drop landing cannot invalidate it -- and it
            // is one payload type for every kind, so a drop target decides what
            // it will accept by looking at the extension rather than by having
            // been told in advance which kinds exist.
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

            // The preview, if there is one. Drawn through the window's draw list
            // rather than ImGui::Image() because the tile's interaction is
            // already carried by the InvisibleButton above -- an Image here would
            // advance the cursor and lay a second item over the same rectangle.
            //
            // AddImage takes the descriptor as an ImTextureID exactly as
            // ImGui::Image() does, so a texture's own SRV and a rendered mesh
            // preview arrive here indistinguishable, which is the whole point of
            // routing both through ThumbnailCache.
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

            // The kind tag is the icon when there is no preview, and a corner
            // label when there is -- over a rendered image it still has to say
            // what the file is, but it must not sit across the middle of it.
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
