#include "editor/geometryPanel.h"
#include "editor/fileDialog.h"
#include "editor/geometryPlacement.h"
#include "editor/sceneEdits.h"
#include "scene/sceneSerializer.h"
#include <imgui.h>
#include <algorithm>
#include <chrono>

namespace editor {
namespace {
    using namespace geometry;
    constexpr char objFilter[] = "Wavefront OBJ\0*.obj\0";
    constexpr char meshFilter[] = "ISOLITH mesh\0*.isomesh\0";
    void* owner() { return ImGui::GetMainViewport()->PlatformHandleRaw; }

    // Orthographic inspection only. Never submits meshes to terrain rendering.
    void preview(const Mesh& mesh, float& yaw, float& pitch) {
        using namespace DirectX;
        const auto origin = ImGui::GetCursorScreenPos();
        const float width = (std::max)(120.f, ImGui::GetContentRegionAvail().x);
        constexpr float height = 214;
        ImGui::InvisibleButton("Orbit mesh", {width, height});
        if (ImGui::IsItemActive()) {
            const auto delta = ImGui::GetIO().MouseDelta;
            yaw += delta.x * .012f;
            pitch = std::clamp(pitch - delta.y * .012f, -1.55f, 1.55f);
        }
        ImGui::SetItemTooltip("Drag to orbit");
        auto* draw = ImGui::GetWindowDrawList();
        const ImVec2 end{origin.x+width, origin.y+height};
        draw->AddRectFilled(origin, end, IM_COL32(23,29,35,255), 4);
        draw->PushClipRect(origin, end, true);
        const auto lo = XMLoadFloat3(&mesh.minimum), hi = XMLoadFloat3(&mesh.maximum);
        const auto center = XMVectorLerp(lo, hi, .5f);
        const auto rotation = XMMatrixRotationY(yaw) * XMMatrixRotationX(-pitch);
        const float span = XMVectorGetX(XMVector3Length(XMVectorSubtract(hi, lo)));
        const float zoom = .99f * (std::min)(width,height) / (std::max)(1e-10f,span);
        struct Face { ImVec2 points[3]; float depth; ImU32 color; };
        std::vector<Face> faces;
        const size_t count = mesh.indices.size()/3;
        const auto stride = (count + 65535)/65536;
        faces.reserve((std::min)(count,size_t(65536)));
        for (size_t i=0; i<count; i+=stride) {
            XMVECTOR p[3];
            Face f{};
            for (int j=0; j<3; ++j) {
                auto v = XMLoadFloat3(&mesh.positions[mesh.indices[3*i+j]]);
                p[j] = XMVector3TransformNormal(XMVectorSubtract(v, center), rotation);
                f.depth += XMVectorGetZ(p[j]);
                f.points[j] = {origin.x + width*.5f + XMVectorGetX(p[j])*zoom,
                               origin.y + height*.5f - XMVectorGetY(p[j])*zoom};
            }
            auto normal = XMVector3Normalize(XMVector3Cross(XMVectorSubtract(p[1],p[0]),XMVectorSubtract(p[2],p[0])));
            if (XMVectorGetZ(normal)>0) normal = XMVectorNegate(normal);
            const float light = .44f + .56f * (std::max)(0.f, XMVectorGetX(
                XMVector3Dot(normal, XMVectorSet(-.42f, .73f, -.53f, 0))));
            f.color = IM_COL32(int(147*light),int(205*light),int(211*light),255);
            faces.push_back(f);
        }
        std::sort(faces.begin(), faces.end(), [](const Face& a,const Face& b){return a.depth>b.depth;});
        const auto flags = draw->Flags;
        draw->Flags &= ~ImDrawListFlags_AntiAliasedFill;
        for (auto& f:faces) draw->AddTriangleFilled(f.points[0], f.points[1], f.points[2], f.color);
        draw->Flags = flags;
        draw->PopClipRect();
        if (stride>1) ImGui::TextDisabled("Sampled preview of large static mesh");
    }

    void repairs(MeshOptions& options) {
        ImGui::Checkbox("Weld identical positions", &options.weld);
        ImGui::Checkbox("Correct winding and cavity orientation", &options.orient);
    }

    void exportMesh(const Mesh& mesh, std::string& message, bool asset) {
        const auto path = saveFileDialog(owner(), asset ? "Save mesh asset" : "Export Selected Mesh",
            asset ? meshFilter : objFilter, asset ? "isomesh" : "obj");
        if (path.empty()) return;
        const bool ok = asset ? saveMesh(path, mesh, message) : exportObj(path, mesh, message);
        if (ok) message = "Wrote " + path;
    }

    Asset selection(EditorScene& scene, Library& library) {
        auto e = scene.selection();
        auto& world = scene.registry();
        if (!world.valid(e)) return {};
        if (auto* layer = world.try_get<core::ProceduralLayerComponent>(e))
            e = scene.findByUUID(layer->content);
        if (!world.valid(e)) return {};
        if (auto* solid = world.try_get<core::VoxelMeshComponent>(e)) return solid->mesh;
        if (auto* mesh = world.try_get<core::MeshAssetComponent>(e)) return library.resolve(mesh->meshUri);
        return {};
    }
}

void GeometryPanel::show(Page target) {
    page = target;
    focus = open = true;
    message.clear();
}

void GeometryPanel::exportSelection(EditorScene& scene) {
    if (job.valid()) return;
    if (auto asset = selection(scene, geometryLibrary(scene))) {
        show(Page::Library);
        selected = asset->id;
        exportMesh(*asset, message, false);
    }
}

void GeometryPanel::menu(EditorScene& scene) {
    auto& library = geometryLibrary(scene);
    auto asset = selection(scene, library);
    if (!asset) asset = library.find(selected);
    if (!asset && library.assets.size() == 1) asset = library.assets.begin()->second;
    ImGui::BeginDisabled(job.valid() || scene.fileBusy());
    if (ImGui::MenuItem("Import OBJ...")) show(Page::Import);
    if (ImGui::MenuItem("Export Selected Mesh...", nullptr, false, bool(asset))) {
        show(Page::Library);
        selected = asset->id;
        exportMesh(*asset, message, false);
    }
    if (ImGui::MenuItem("Export Terrain...")) show(Page::Terrain);
    if (ImGui::MenuItem("Export Isolation Box...", nullptr, false, core::fields::overlay().box.enabled))
        show(Page::Box);
    if (ImGui::MenuItem("Create Mesh Solid...", nullptr, false, !library.assets.empty())) {
        if (asset) selected = asset->id;
        show(Page::Library);
    }
    ImGui::EndDisabled();
}

void GeometryPanel::drop(const std::wstring& path) {
    if (_wcsicmp(std::filesystem::path(path).extension().c_str(), L".obj")) return;
    dropped.emplace_back(path);
    if (!job.valid()) show(Page::Import);
}

void GeometryPanel::accept(EditorScene& scene, Mesh mesh) {
    auto asset = geometryLibrary(scene).add(std::move(mesh));
    selected = asset->id;
    scene.markDirty();
    show(Page::Library);
    message = "Imported " + asset->source;
}

void GeometryPanel::importFile(EditorScene& scene, const std::filesystem::path& path) {
    if (path.empty()) return;
    Mesh mesh;
    bool ok = !_wcsicmp(path.extension().c_str(), L".isomesh")
        ? loadMesh(path, mesh, report) : importObj(path, options, mesh, report);
    if (ok) accept(scene, std::move(mesh));
    else message = report.error;
}

void GeometryPanel::drawAssets(EditorScene& scene, EditorUndo& undo) {
    if (page == Page::Import) {
        ImGui::SeparatorText("Source coordinates");
        ImGui::InputFloat("Scale", &options.scale);
        ImGui::Checkbox("Z up", &options.zUp);
        ImGui::SeparatorText("Import as");
        if (ImGui::RadioButton("Static Mesh", !options.solid)) options.solid = false;
        ImGui::SameLine();
        if (ImGui::RadioButton("Mesh Solid", options.solid)) options.solid = true;
        repairs(options);
        if (!dropped.empty()) {
            ImGui::TextWrapped("%s", dropped.front().u8string().c_str());
            if (ImGui::Button("Import dropped OBJ")) {
                importFile(scene, dropped.front());
                if (report.error.empty()) dropped.pop_front();
                if (!dropped.empty()) page = Page::Import;
            }
            ImGui::SameLine();
            if (ImGui::Button("Skip") && !dropped.empty()) dropped.pop_front();
        } else if (ImGui::Button("Choose OBJ or saved asset...")) {
            importFile(scene, openFileDialog(owner(), "Import geometry",
                "Geometry\0*.obj;*.isomesh\0Wavefront OBJ\0*.obj\0ISOLITH mesh\0*.isomesh\0"));
        }
        return;
    }
    auto& library = geometryLibrary(scene);
    auto asset = library.find(selected);
    if (!asset && !library.assets.empty()) asset = library.assets.begin()->second;
    if (!asset) { ImGui::TextDisabled("Import an OBJ or a saved mesh asset first."); return; }
    if (ImGui::BeginCombo("Scene mesh", asset->id.c_str())) {
        for (auto& pair : library.assets) {
            const auto& m = *pair.second;
            auto title = std::string(m.solid ? "Solid   " : "Static   ") + m.source + "   " + m.id;
            if (ImGui::Selectable(title.c_str(), asset == pair.second)) {
                asset = pair.second;
                message.clear();
                report = {};
            }
        }
        ImGui::EndCombo();
    }
    selected = asset->id;
    preview(*asset, yaw, pitch);
    ImGui::TextWrapped("%s", asset->source.c_str());
    ImGui::Text("%s     %zu vertices     %zu triangles", asset->solid ? "Mesh Solid" : "Static Mesh",
        asset->positions.size(), asset->indices.size()/3);
    const auto& lo = asset->minimum;
    const auto& hi = asset->maximum;
    ImGui::Text("Size    %.3g x %.3g x %.3g m", hi.x-lo.x, hi.y-lo.y, hi.z-lo.z);
    if (ImGui::Button("Export OBJ...")) exportMesh(*asset, message, false);
    ImGui::SameLine();
    if (ImGui::Button("Save asset...")) exportMesh(*asset, message, true);
    if (!asset->solid) {
        repairs(options);
        if (ImGui::Button("Validate and create Mesh Solid")) {
            Mesh copy = *asset;
            auto validation = options;
            validation.solid = true;
            if (prepareMesh(copy, validation, report)) accept(scene, std::move(copy));
            else message = report.error;
        }
    } else {
        ImGui::SeparatorText("Procedural layer");
        ImGui::Combo("Operation", &blend, core::kVoxelBlendModeNames, int(core::VoxelBlendMode::Count));
        if (ImGui::Button("Create Mesh Solid at authored coordinates")) {
            const auto e = instantiateGeometry(scene, undo, selected, {}, core::toVoxelBlendMode(blend));
            message = e == entt::null ? "Cannot create another procedural layer." :
                "Created. Edit the transform on the selected node and the operation on its layer.";
        }
    }
}

void GeometryPanel::drawTerrain(EditorScene& scene) {
    const auto settings = core::SceneSerializer::voxelSettingsOf(scene.registry());
    compute::svo::SvoWorldConfig world{settings.worldMin, settings.worldMax,
        settings.gridX, settings.gridY, settings.gridZ};
    if (page == Page::Box) {
        const auto& box = core::fields::overlay().box;
        if (!box.enabled) { ImGui::TextWrapped("Enable the Isolation Box in Inspection."); return; }
        output.bounds = box.bounds;
        const auto& b = box.bounds;
        ImGui::Text("Box min   %.3f   %.3f   %.3f", b.lo[0], b.lo[1], b.lo[2]);
        ImGui::Text("Box max   %.3f   %.3f   %.3f", b.hi[0], b.hi[1], b.hi[2]);
        if (box.inverted) ImGui::TextWrapped("Export uses the box interior even with inverted inspection.");
    } else {
        ImGui::Checkbox("Limit to world-space region", &region);
        if (region) {
            ImGui::InputFloat3("Minimum", bounds.lo.data());
            ImGui::InputFloat3("Maximum", bounds.hi.data());
        }
        output.bounds = region ? std::optional(bounds) : std::nullopt;
    }
    ImGui::SliderInt("Extraction LOD", &lod, 0, compute::svo::SVO_MAX_LODS-1);
    output.lod = lod;
    ImGui::InputFloat("Output scale", &scale);
    output.scale = scale;
    ImGui::Combo("Axes", &axis, "Y up\0Z up\0Reverse Z\0");
    output.axis = TerrainExportOptions::Axis(axis);
    ImGui::Checkbox("Local to minimum corner", &output.local);
    if (ImGui::RadioButton("Surface Only", !output.closed)) output.closed = false;
    ImGui::SameLine();
    if (ImGui::RadioButton("Closed Solid", output.closed)) output.closed = true;
    if (output.closed) {
        output.weld = true;
        ImGui::Checkbox("Validate and register as Mesh Solid", &saveSolid);
        if (saveSolid) ImGui::TextWrapped("The OBJ is retained even if validation fails. Maximum 65,536 triangles.");
    } else ImGui::Checkbox("Weld vertices", &output.weld);

    auto estimate = estimateTerrain(world, output);
    ImGui::Text("%llu chunks   ~%.2f MiB for a single surface", estimate.chunks, estimate.estimatedBytes/1048576.);
    if (!estimate.chunks) { ImGui::TextWrapped("Check bounds, LOD and scale."); return; }
    if (!ImGui::Button("Export OBJ...")) return;
    destination = saveFileDialog(owner(), "Export Terrain", objFilter, "obj");
    if (destination.empty()) return;
    auto sampler = capture();
    sceneVersion = scene.editVersion();
    source = editsOf(scene.registry());
    if (!source || !sampler) throw std::runtime_error("Terrain is unavailable.");
    auto config = output;
    reimport = saveSolid && config.closed;
    cancel = false;
    done = bytes = 0;
    total = estimate.chunks;
    message.clear();
    config.progress = [this, revision = source->generation(), view = source->terrain().viewGeneration()]
        (uint64_t n, uint64_t count, uint64_t size) {
            done = n;
            total = count;
            bytes = size;
            return !cancel && revision == source->generation() && view == source->terrain().viewGeneration();
        };
    job = std::async(std::launch::async, [this, world, sampler, config] {
        return exportTerrainObj(destination, world, sampler, config);
    });
}

void GeometryPanel::shutdown() {
    cancel = true;
    if (job.valid()) job.wait();
}

void GeometryPanel::draw(EditorScene& scene, EditorUndo& undo) {
    if (!open && !job.valid()) return;
    if (job.valid() && scene.editVersion() != sceneVersion) cancel = true;
    if (focus) { ImGui::SetNextWindowFocus(); focus = false; }
    ImGui::SetNextWindowSize({520, 600}, ImGuiCond_FirstUseEver);
    const bool visible = ImGui::Begin("Geometry", job.valid() ? nullptr : &open);
    try {
        if (job.valid() && job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            const auto result = job.get();
            if (!result.ok) message = result.cancelled ? "Cancelled or terrain changed." : result.error;
            else if (reimport && source == editsOf(scene.registry())) {
                MeshOptions validation;
                validation.solid = true;
                validation.zUp = output.axis == TerrainExportOptions::Axis::ZUp;
                Mesh mesh;
                if (importObj(destination, validation, mesh, report)) accept(scene, std::move(mesh));
                else message = "OBJ saved. " + report.error;
            } else message = "Wrote " + std::to_string(result.triangles) + " triangles to " + destination.u8string();
            source.reset();
            if (!dropped.empty()) page = Page::Import;
        }
        if (visible && job.valid()) {
            ImGui::ProgressBar(float(done) / float((std::max)(uint64_t(1),total.load())));
            ImGui::Text("%llu / %llu chunks    %.2f MiB", done.load(), total.load(), bytes/1048576.);
            if (ImGui::Button("Cancel export")) cancel = true;
        } else if (visible && !scene.fileBusy()) {
            if (ImGui::Button("Import")) show(Page::Import);
            ImGui::SameLine();
            if (ImGui::Button("Scene meshes")) show(Page::Library);
            ImGui::SameLine();
            if (ImGui::Button("Terrain")) show(Page::Terrain);
            ImGui::SameLine();
            if (ImGui::Button("Isolation Box")) show(Page::Box);
            ImGui::Separator();
            if (page == Page::Box || page == Page::Terrain) drawTerrain(scene);
            else drawAssets(scene, undo);
            if (report.triangles && (page == Page::Import || page == Page::Library)) {
                ImGui::SeparatorText("Last validation");
                ImGui::Text("%llu components    %llu boundary edges    %llu non-manifold edges",
                    report.components, report.boundaryEdges, report.nonManifoldEdges);
                ImGui::Text("Volume %.5g m^3    Estimated %.2f MiB", report.volume, report.memoryBytes/1048576.);
                if (report.weldedVertices || report.flippedTriangles)
                    ImGui::Text("Welded %llu vertices and reversed %llu triangles",
                        report.weldedVertices, report.flippedTriangles);
            }
        }
    } catch (const std::exception& e) { message = e.what(); }
    if (visible && !message.empty()) ImGui::TextWrapped("%s", message.c_str());
    ImGui::End();
}
}
