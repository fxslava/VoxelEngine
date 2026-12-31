#include "editor/panels/collectionLayout.h"
#include "editor/panels/assetBrowser.h"
#ifdef ISOLITH_GRAPH_RUNTIME
#include "editor/graphPanel.h"
#endif

#include "assets/assetManager.h"
#include "assets/materialLibrary.h"
#include "core/logger.h"
#include "core/assetInput.h"
#include "editor/fileDialog.h"
#include "scene/sceneComponents.h"
#ifdef VOXEL_DX12_ONLY
#include "material/proceduralAssets.h"
#include "editor/vegetationAsset.h"
#endif
#include <cmath>
#include <tuple>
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
#ifdef VOXEL_DX12_ONLY
        if (extension == ".isomat") return editor::AssetKind::Geology;
#endif
#ifdef ISOLITH_GRAPH_RUNTIME
        if (extension == ".isopbr") return editor::AssetKind::PbrSet;
        if (extension == ".isograph") return editor::AssetKind::Graph;
        if (extension == ".isoinstance") return editor::AssetKind::GraphInstance;
#endif
        if (extension == ".mat")                          return editor::AssetKind::Material;
        if (extension == ".png"  || extension == ".jpg"  ||
            extension == ".jpeg" || extension == ".tga"  ||
            extension == ".bmp")                          return editor::AssetKind::Texture;
        if (extension == ".r32" || extension == ".r16" || extension == ".raw") return editor::AssetKind::Heightmap;
        return editor::AssetKind::Other;
    }

    bool graphAsset(editor::AssetKind kind) {
        return kind == editor::AssetKind::Graph || kind == editor::AssetKind::GraphInstance;
    }

    const char* kindLabel(editor::AssetKind kind) {
        switch (kind) {
        case editor::AssetKind::PbrSet: return "PBR";
        case editor::AssetKind::Graph: return "GRAPH";
        case editor::AssetKind::GraphInstance: return "INST";
        case editor::AssetKind::Distribution: return "DIST";
        case editor::AssetKind::Geology:   return "GEO";
        case editor::AssetKind::Technical: return "CSG";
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
        case editor::AssetKind::PbrSet: return IM_COL32(144,95,48,255);
        case editor::AssetKind::Graph: return IM_COL32(27,119,120,255);
        case editor::AssetKind::GraphInstance: return IM_COL32(72,102,142,255);
        case editor::AssetKind::Distribution: return IM_COL32(45,126,83,255);
        case editor::AssetKind::Geology:   return IM_COL32(122,99,81,255);
        case editor::AssetKind::Technical: return IM_COL32(50,119,124,255);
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
#ifdef VOXEL_DX12_ONLY
        flora::initialize();
#endif
        rescan();
    }

    void AssetBrowser::rescan() {
        catalogue.clear();
        firstMesh.reset(); meshCount=0;
        scanError.clear();
        scanned = true;

        documentRevision = distributionRevision = 0;
        auto paths = core::AssetManager::catalogueFiles(root);
        paths.insert(paths.end(), imports.begin(), imports.end());
        for (const auto& path : paths) {
            const fs::path file(path);
            AssetEntry entry;
            entry.extension = toLower(file.extension().string());
            entry.kind = classify(entry.extension);
            // Scene archives and private journals are not runtime assets.
            if (entry.kind == AssetKind::Other) continue;
            entry.displayName = file.stem().string();
            std::error_code ec;
            entry.sizeBytes = fs::file_size(core::assetInput(fs::path(root) / file),ec);
            if (ec) entry.sizeBytes = 0;
            entry.relativePath = file.generic_string();
            entry.uri = "file://" + entry.relativePath;
            if (!find(entry.uri)) catalogue.push_back(std::move(entry));
        }
#ifdef VOXEL_DX12_ONLY
        for (unsigned i=0; i<unsigned(core::VoxelPrimitiveKind::Count); ++i) {
            if (core::toVoxelPrimitiveKind(i)==core::VoxelPrimitiveKind::Mesh) continue;
            const auto* name = core::kVoxelPrimitiveKindNames[i];
            AssetEntry entry;
            entry.displayName = name;
            entry.kind = AssetKind::Technical;
            entry.uri = std::string("technical://") + name;
            entry.relativePath = "Technical Assets";
            catalogue.push_back(std::move(entry));
        }
        refreshDocument();
#else
        std::sort(catalogue.begin(),catalogue.end(),[](const auto& a, const auto& b) {
            return std::tie(a.kind,a.displayName)<std::tie(b.kind,b.displayName);
        });
#endif
    }

    void AssetBrowser::remember(const std::string& path) {
        const auto uri = "file://" + fs::path(path).generic_string();
        if (!find(uri)) {
            imports.push_back(path);
            rescan();
        }
        selectedUri = uri;
    }

    void AssetBrowser::syncGeometry(const geometry::Library& library) {
        // Scene libraries are append-only and their assets are immutable.
        auto first = library.assets.empty() ? nullptr : library.assets.begin()->second;
        if (meshCount==library.assets.size() && firstMesh==first) return;
        firstMesh=first;
        meshCount=library.assets.size();
        catalogue.erase(std::remove_if(catalogue.begin(),catalogue.end(),
            [](const AssetEntry& e) { return bool(e.embedded); }), catalogue.end());
        for (auto& [id,asset] : library.assets) {
            AssetEntry entry;
            entry.embedded=asset;
            entry.uri="geometry://"+id;
            entry.relativePath=asset->source+"   "+id;
            entry.displayName=fs::u8path(asset->source).stem().u8string()+
                (asset->solid ? " (Solid) " : " (Static) ")+id.substr(id.size()-6);
            entry.kind=asset->solid ? AssetKind::Technical : AssetKind::Mesh;
            catalogue.push_back(std::move(entry));
        }
        if (selectedUri.rfind("geometry://",0)==0 && !find(selectedUri)) selectedUri.clear();
        if (spawnRequest.embedded && library.resolve(spawnRequest.uri)!=spawnRequest.embedded) {
            spawnPending=false;
            spawnRequest={};
        }
    }

    bool AssetBrowser::selectGeometry(const std::string& id, bool place) {
        const auto* item=find("geometry://"+id);
        if (!item) return false;
        selectedUri=item->uri;
        filter=int(item->kind)+1;
        searchBuffer[0]=0;
        if (place) { spawnRequest=*item; spawnPending=true; }
        return true;
    }

    void AssetBrowser::refreshDocument() {
#ifdef VOXEL_DX12_ONLY
        namespace mat = isolith::materials;
        if (distributionRevision != isolith::vegetation::revision()) {
            distributionRevision=isolith::vegetation::revision();
            catalogue.erase(std::remove_if(catalogue.begin(),catalogue.end(),
                [](const AssetEntry& e){return e.kind==AssetKind::Distribution;}),catalogue.end());
            for(auto& [uri,d]:flora::library()) {
                AssetEntry entry;
                entry.uri=uri;
                entry.kind=AssetKind::Distribution;
                entry.displayName=d.asset.name;
                entry.relativePath=uri;
                catalogue.push_back(std::move(entry));
            }
        }
        if (documentRevision == mat::revision()) return;
        documentRevision = mat::revision();
        catalogue.erase(std::remove_if(catalogue.begin(),catalogue.end(),
            [](const AssetEntry& e) { return e.geologyId != 0; }), catalogue.end());
        for (const auto& asset : mat::current().assets) {
            AssetEntry entry;
            entry.displayName = asset.name;
            entry.kind = AssetKind::Geology;
            entry.uri = "geology://" + core::uuidToString(asset.id);
            entry.geologyId = asset.id;
            entry.relativePath = "Embedded in scene";
            catalogue.push_back(std::move(entry));
        }
        std::sort(catalogue.begin(),catalogue.end(),[](const auto& a, const auto& b) {
            return std::tie(a.kind,a.displayName)<std::tie(b.kind,b.displayName);
        });
#endif
    }

    const AssetEntry* AssetBrowser::find(const std::string& uri) const {
        const auto it = std::find_if(catalogue.begin(), catalogue.end(),
                                     [&](const AssetEntry& entry) { return entry.uri == uri; });
        return it != catalogue.end() ? &(*it) : nullptr;
    }

    void AssetBrowser::requestLoad(const AssetEntry& entry) {
        if (!assets || entry.embedded) return;

        switch (entry.kind) {
        case AssetKind::PbrSet:
#ifdef ISOLITH_GRAPH_RUNTIME
            sg::openGraphPanel();
#endif
            break;
        case AssetKind::Graph:
        case AssetKind::GraphInstance:
#ifdef ISOLITH_GRAPH_RUNTIME
            sg::openGraphPanel(entry.relativePath);
#endif
            break;
        case AssetKind::Distribution:
#ifdef VOXEL_DX12_ONLY
            flora::inspect(entry.uri);
#endif
            break;
        case AssetKind::Geology:
            geologyRequest = entry.uri;
            break;
        case AssetKind::Technical:
            break;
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
            terrainPath = core::assetInput(fs::path(root) / entry.relativePath).string();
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
        if (filter && int(entry.kind)+1 != filter && !(entry.embedded && filter==int(AssetKind::Mesh)+1)) return false;
        if (searchBuffer[0] == '\0') return true;
        return toLower(entry.displayName).find(toLower(searchBuffer)) != std::string::npos;
    }

    void AssetBrowser::draw(bool* open) {
        refreshDocument();
#ifdef VOXEL_DX12_ONLY
        flora::drawInspector(*this);
#endif
        if (!ImGui::Begin(title, open)) {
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
            collection::Body grid("Assets",catalogue.size());
            if(grid) drawGrid();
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
        static const char* types[] = {"All assets", "Geological materials", "Technical Assets",
                                      "Meshes", "Materials", "Textures", "Heightmaps", "Distribution Assets"
#ifdef ISOLITH_GRAPH_RUNTIME
                                      , "Material graphs", "Material instances", "PBR texture sets"
#endif
        };
        const float em=ImGui::GetFontSize();
        const float width=ImGui::GetContentRegionAvail().x;
        const bool split=width>=15*em;
        ImGui::SetNextItemWidth(split?std::min(12*em,width*.52f):-1);
        ImGui::Combo("##type",&filter,types,IM_ARRAYSIZE(types));
        if(split) ImGui::SameLine();
        ImGui::SetNextItemWidth(split?std::min(14*em,ImGui::GetContentRegionAvail().x):-1);
        ImGui::InputTextWithHint("##search","Search assets",searchBuffer,sizeof searchBuffer);
        collection::next("Open...");
        if (ImGui::Button("Open...")) {
            const auto path = openFileDialog(ImGui::GetMainViewport()->PlatformHandleRaw,"Open asset",
#ifdef VOXEL_DX12_ONLY
                "Assets\0*.obj;*.isomesh;"
#else
                "Assets\0"
#endif
#ifdef ISOLITH_GRAPH_RUNTIME
                "*.isograph;*.isoinstance;*.isopbr;"
#endif
                "*.isomat;*.glb;*.gltf;*.mat;*.png;*.jpg;*.jpeg;*.bmp;*.tga;*.r16;*.r32;*.raw\0");
            if (!path.empty()) {
                auto ext=toLower(fs::u8path(path).extension().string());
                if (ext==".obj" || ext==".isomesh") {
                    geometryPath=path;
                    return;
                }
                remember(path);
                if (const auto* entry = find(selectedUri)) {
                    requestLoad(*entry);
                    filter = int(entry->kind)+1;
                    searchBuffer[0]=0;
                    if (entry->kind==AssetKind::Mesh) {
                        spawnRequest=*entry;
                        spawnPending=true;
                    }
                }
            }
        }
        collection::next("Rescan");
        if (ImGui::Button("Rescan")) rescan();
#ifdef VOXEL_DX12_ONLY
        if(auto* item=find(selectedUri); item && (item->embedded || item->kind==AssetKind::Distribution)) {
            collection::next(item->embedded?"Convert to Distribution":"Inspect Distribution");
            if(item->embedded) {
                if(ImGui::Button("Convert to Distribution")) flora::inspect(*item->embedded);
            } else if(ImGui::Button("Inspect Distribution")) flora::inspect(item->uri);
        }
#endif
        collection::next("New...");
        if (ImGui::Button("New...")) ImGui::OpenPopup("Asset types");
        if (ImGui::BeginPopup("Asset types")) {
#ifdef VOXEL_DX12_ONLY
            if (ImGui::MenuItem("Distribution Asset from mesh or file...")) flora::open();
            if (ImGui::MenuItem("Geological material")) geologyRequest="new";
#endif
#ifdef ISOLITH_GRAPH_RUNTIME
            if (ImGui::MenuItem("Material graph")) sg::newGraphPanel();
#endif
            if (ImGui::MenuItem("Surface material")) createMaterial();
            ImGui::EndPopup();
        }
        if (width>34*em) {
            collection::next(6*em);
            ImGui::SetNextItemWidth(6*em);
            ImGui::SliderFloat("##tilesize", &tileSize, 56.0f, 160.0f, "%.0f px");
        }
    }

    ImTextureID AssetBrowser::previewFor(const AssetEntry& entry, bool hovered) {
        if (entry.embedded) return 0;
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
        case AssetKind::Graph:
        case AssetKind::GraphInstance:
        case AssetKind::PbrSet:
        case AssetKind::Geology:
        case AssetKind::Distribution:
        case AssetKind::Technical:
        case AssetKind::Heightmap:
        case AssetKind::Other:
            break;
        }
        return 0;
    }

    static void drawAssetIcon(ImDrawList* draw,const AssetEntry& entry,ImVec2 origin,float size) {
        const auto p=[&](float x,float y) { return ImVec2(origin.x+size*x,origin.y+size*y); };
        const ImU32 white=IM_COL32(232,246,252,238);
        const ImU32 shadow=IM_COL32(31,43,51,170);
        const auto c=p(.5f,.44f);
        const float r=size*.26f;
#ifdef VOXEL_DX12_ONLY
        if (graphAsset(entry.kind)) {
            for (float y : { .21f, .55f }) {
                draw->AddLine(p(.32f,y+.085f),p(.68f,.47f),white,size*.032f);
                draw->AddRectFilled(p(.12f,y), p(.35f,y+.17f), white, 2.f);
            }
            draw->AddRectFilled(p(.62f,.36f), p(.88f,.58f), white, 2.f);
            return;
        }
        if(entry.kind==AssetKind::Distribution) {
            draw->AddLine(p(.38f,.76f),p(.62f,.25f),white,size*.04f);
            draw->AddTriangleFilled(p(.47f,.6f),p(.14f,.31f),p(.4f,.35f),white);
            draw->AddTriangleFilled(p(.47f,.59f),p(.75f,.52f),p(.87f,.27f),white);
            return;
        }
        if(entry.geologyId) {
            if(auto* a=isolith::materials::find(isolith::materials::current(),entry.geologyId)) {
                draw->AddRectFilled(origin,p(1,1),IM_COL32(38,42,49,255),4);
                for(unsigned i=0;i<4;i++) {
                    const auto& palette=a->palette[i];
                    float total=0;
                    for(const auto& m:palette) total+=m.probability;
                    float left=.06f;
                    for(const auto& m:palette) {
                        auto rgb=m.rgb;
                        for(auto& channel:rgb) channel=std::pow(channel,1.f/2.2f);
                        const float right=left+.88f*m.probability/total;
                        draw->AddRectFilled(p(left,.07f+i*.17f),p(right,.22f+i*.17f),
                            ImGui::GetColorU32(ImVec4(rgb[0],rgb[1],rgb[2],1)));
                        left=right;
                    }
                }
                return;
            }
        }
#endif
        const auto& name=entry.displayName;
        if(entry.kind==AssetKind::Heightmap || entry.kind==AssetKind::Texture || name=="Cone") {
            draw->AddTriangleFilled(p(.17f,.68f),p(.5f,.18f),p(.83f,.68f),white);
            if(name!="Cone") draw->AddTriangleFilled(p(.38f,.68f),p(.63f,.37f),p(.87f,.68f),shadow);
        } else if(name=="Torus" || name=="Sphere" || name=="Rock" || entry.kind==AssetKind::Material) {
            draw->AddCircleFilled(c,r,white,name=="Rock"?7:32);
            draw->AddCircleFilled(name=="Torus"?c:p(.56f,.49f),r*(name=="Torus"?.51f:.72f),shadow);
        } else if(name=="Capsule") {
            draw->AddLine(p(.38f,.56f),p(.64f,.30f),white,.29f*size);
            draw->AddCircleFilled(p(.38f,.56f),.145f*size,white);
            draw->AddCircleFilled(p(.64f,.30f),.145f*size,white);
        } else if(name=="Cylinder" || name=="Truncated Cone") {
            const float dx=name=="Cylinder"?.24f:.12f;
            draw->AddQuadFilled(p(.5f-dx,.25f),p(.5f+dx,.25f),p(.74f,.68f),p(.26f,.68f),white);
            draw->AddEllipseFilled(p(.5f,.25f),ImVec2(size*dx,size*.08f),shadow);
        } else if(name=="Spline") {
            draw->AddBezierCubic(p(.21f,.68f),p(.14f,-.2f),p(.76f,1.08f),p(.82f,.19f),white,4);
        } else {
            draw->AddQuadFilled(p(.2f,.29f),p(.5f,.15f),p(.8f,.29f),p(.5f,.45f),white);
            draw->AddQuadFilled(p(.2f,.31f),p(.5f,.47f),p(.5f,.72f),p(.2f,.56f),shadow);
            draw->AddQuad(p(.8f,.31f),p(.5f,.47f),p(.5f,.72f),p(.8f,.56f),white,2);
        }
    }

    void AssetBrowser::drawGrid() {
        const float available=std::max(1.f,ImGui::GetContentRegionAvail().x);
        const float tile=std::min(available,tileSize*ImGui::GetFontSize()/16.f);
        const float labelHeight = ImGui::GetTextLineHeightWithSpacing() * 2.0f;
        const float cellWidth   = tile + ImGui::GetStyle().ItemSpacing.x;

        const int columns = std::max(1, static_cast<int>((available+ImGui::GetStyle().ItemSpacing.x) / cellWidth));

        const auto token=ImHashStr(selectedUri.c_str(),0,ImHashStr(searchBuffer,0,ImGuiID(filter)));
        const auto key=ImGui::GetID("##selectedTile");
        auto* storage=ImGui::GetStateStorage();
        const bool reveal=ImGuiID(storage->GetInt(key))!=token;
        storage->SetInt(key,int(token));
        int column = 0;
        for (const AssetEntry& entry : catalogue) {
            if (!matchesFilter(entry)) continue;

            ImGui::PushID(entry.uri.c_str());
            ImGui::BeginGroup();

            const ImVec2 tileTopLeft = ImGui::GetCursorScreenPos();
            const bool selected = (entry.uri == selectedUri);

            ImGui::InvisibleButton("##tile", ImVec2(tile, tile + labelHeight));

            if(selected && reveal) collection::Body::revealItem();
            const bool hovered = ImGui::IsItemHovered();

            if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
                selectedUri = entry.uri;
            }
            if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                requestLoad(entry);
                if (entry.embedded) selectGeometry(entry.embedded->id,true);
                else {
                    spawnRequest = entry;
                    spawnPending = entry.kind==AssetKind::Mesh || entry.kind==AssetKind::Technical;
                }
            }

            const bool draggable = entry.kind==AssetKind::PbrSet || graphAsset(entry.kind) || entry.kind == AssetKind::Distribution || entry.kind == AssetKind::Mesh
                                || entry.kind == AssetKind::Geology
                                || entry.kind == AssetKind::Technical
                                || entry.kind == AssetKind::Material
                                || entry.kind == AssetKind::Texture;

            if (draggable && ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
                ImGui::SetDragDropPayload(entry.kind==AssetKind::PbrSet ? "ISOLITH_PBR_SET" : graphAsset(entry.kind) ? "ISOLITH_GRAPH_URI" :
                                          entry.kind==AssetKind::Geology ? "ISOLITH_GEO_URI" : kAssetDragDropId,
                                          entry.uri.c_str(),
                                          entry.uri.size() + 1);
                ImGui::Text("%s", entry.displayName.c_str());
                ImGui::TextDisabled("%s", entry.kind==AssetKind::PbrSet ? "Drop on the PBR set selector in a graph node" : graphAsset(entry.kind) ? "Drop on a surface material layer" :
                    entry.kind == AssetKind::Geology ? "Drop on an existing terrain layer or its material" :
                    entry.kind == AssetKind::Distribution ? "Drop on a Distribution layer" :
                    entry.kind == AssetKind::Mesh || entry.kind == AssetKind::Technical ?
                    "Drop on the viewport or Placer. Convert static meshes before distribution." : "Drop onto an entity material");
                ImGui::EndDragDropSource();
            }

            ImDrawList* drawList = ImGui::GetWindowDrawList();
            const ImVec2 iconMin = tileTopLeft;
            const ImVec2 iconMax(tileTopLeft.x + tile, tileTopLeft.y + tile);

            if (!ImGui::IsItemVisible() && !hovered) {
                ImGui::EndGroup();
                ImGui::PopID();
                if (++column<columns) ImGui::SameLine(); else column=0;
                continue;
            }
            const ImTextureID preview = previewFor(entry, hovered);

            if (preview != 0) {
                drawList->AddImage(preview, iconMin, iconMax);
            } else {
                drawList->AddRectFilled(iconMin, iconMax, kindColor(entry.kind), 3.0f);
                drawAssetIcon(drawList, entry, iconMin, tile);
            }

            if (selected || hovered) {
                drawList->AddRect(ImVec2(iconMin.x - 1.0f, iconMin.y - 1.0f),
                                  ImVec2(iconMax.x + 1.0f, iconMax.y + 1.0f),
                                  selected ? IM_COL32(61, 127, 193, 255) : IM_COL32(150, 156, 166, 180),
                                  3.0f, 0, 2.0f);
            }

            const char* kindText = entry.embedded ? (entry.embedded->solid ? "SOLID" : "STATIC") : kindLabel(entry.kind);
            const ImVec2 kindSize = ImGui::CalcTextSize(kindText);

            {
                const ImVec2 tagMin(iconMin.x + 4.0f, iconMax.y - kindSize.y - 6.0f);
                const ImVec2 tagMax(tagMin.x + kindSize.x + 8.0f, iconMax.y - 2.0f);

                drawList->AddRectFilled(tagMin, tagMax, IM_COL32(10, 11, 13, 170), 2.0f);
                drawList->AddText(ImVec2(tagMin.x + 4.0f, tagMin.y + 1.0f),
                                  IM_COL32(255, 255, 255, 210), kindText);
            }

            const StateBadge badge = (entry.kind==AssetKind::PbrSet || graphAsset(entry.kind)) ? StateBadge{"Source asset",{.43f,.82f,.82f,1.f}} :
                entry.embedded || entry.geologyId || entry.kind==AssetKind::Distribution || entry.kind==AssetKind::Technical ?
                StateBadge{"Ready",{.42f,.76f,.45f,1.f}} : stateBadge(assets, entry.uri);
            drawList->AddCircleFilled(ImVec2(iconMax.x - 9.0f, iconMin.y + 9.0f), 4.0f,
                                      ImGui::GetColorU32(badge.color));

            const ImVec4 labelClip(iconMin.x, iconMax.y,
                                   iconMin.x + tile, iconMax.y + labelHeight);
            drawList->AddText(nullptr, 0.0f,
                              ImVec2(iconMin.x, iconMax.y + 2.0f),
                              ImGui::GetColorU32(ImGuiCol_Text),
                              entry.displayName.c_str(), nullptr,
                              tile, &labelClip);

            ImGui::EndGroup();

            if (hovered) {
                char sizeText[32] = {};
                formatSize(entry.sizeBytes, sizeText, sizeof(sizeText));

                ImGui::BeginTooltip();
                ImGui::TextUnformatted(entry.displayName.c_str());
                ImGui::Separator();
                ImGui::TextDisabled("%s", entry.relativePath.c_str());
                if (entry.embedded) {
                    const auto& mesh=*entry.embedded;
                    ImGui::Text("%zu vertices   %zu triangles",mesh.positions.size(),mesh.indices.size()/3);
                    ImGui::TextDisabled("%.3g x %.3g x %.3g m",mesh.maximum.x-mesh.minimum.x,
                        mesh.maximum.y-mesh.minimum.y,mesh.maximum.z-mesh.minimum.z);
                } else ImGui::TextDisabled("%s  |  %s", kindLabel(entry.kind), sizeText);
                ImGui::TextColored(badge.color, "%s", badge.text);
                if (entry.kind==AssetKind::PbrSet) {
                    ImGui::TextDisabled("Drag to the PBR texture set control in a graph node.");
                } else if (graphAsset(entry.kind)) {
                    ImGui::TextDisabled("Double-click to edit, or drag onto a surface material layer.");
                } else if (entry.kind == AssetKind::Distribution) {
                    ImGui::TextDisabled("Double-click to inspect and bake, or drag onto a Distribution layer.");
                } else if (entry.kind == AssetKind::Geology) {
                    ImGui::TextDisabled("Double-click to edit, or drag onto a terrain layer.");
                } else if (entry.kind == AssetKind::Mesh || entry.kind == AssetKind::Technical) {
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
