#include "editor/panels/collectionLayout.h"
#include "editor/panels/sceneHierarchy.h"

#include "editor/thumbnailCache.h"

#include <algorithm>

#include "assets/assetManager.h"
#include "assets/materialLibrary.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/svoWorldConfig.h"
#include "core/engineContext.h"
#include "editor/commands/editorUndo.h"
#include "editor/pointLightPlacement.h"
#include "editor/editorCamera.h"
#include "editor/editorScene.h"
#include "editor/panels/assetBrowser.h"
#include "geometry/library.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"
#include "scene/sceneSerializer.h"
#include "scene/transform.h"

#include "core/logger.h"

#include <imgui.h>
#include <DirectXCollision.h>

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <string>

using namespace DirectX;

namespace {
    constexpr float kRadToDeg = 57.2957795f;
    constexpr float kDegToRad = 0.01745329252f;

    constexpr float kMinScale = 0.001f;
    constexpr float kMaxScale = 1000.0f;

    std::string acceptAssetPayload() {
        const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(editor::kAssetDragDropId);
        if (!payload || payload->Data == nullptr || payload->DataSize <= 0) return {};

        return std::string(static_cast<const char*>(payload->Data));
    }

    std::string nameFromUri(const std::string& uri) {
        return std::filesystem::path(uri).stem().string();
    }

    bool hasExtension(const std::string& uri, const std::string& extension) {
        std::string found = std::filesystem::path(uri).extension().string();
        if (found.size() != extension.size()) return false;

        for (size_t i = 0; i < found.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(found[i])) !=
                std::tolower(static_cast<unsigned char>(extension[i]))) {
                return false;
            }
        }
        return true;
    }

    std::string shortenUri(const std::string& uri) {
        if (uri.size() <= 34) return uri;

        const std::filesystem::path path(uri);
        const std::filesystem::path parent = path.parent_path().filename();

        return ".../" + (parent.empty() ? std::string()
                                        : parent.generic_string() + "/")
                      + path.filename().generic_string();
    }

    const char* blendModeGlyph(core::VoxelBlendMode mode) {
        switch (mode) {
        case core::VoxelBlendMode::Union:          return "(+)";
        case core::VoxelBlendMode::Subtract:       return "(-)";
        case core::VoxelBlendMode::Intersect:      return "(&)";
        case core::VoxelBlendMode::SmoothUnion:    return "(~+)";
        case core::VoxelBlendMode::SmoothSubtract: return "(~-)";
        default:                                   return "(?)";
        }
    }

    constexpr const char* kCsgNodeDragDropId = "DND_CSG_NODE";

    constexpr ImU32 kDropLegalColour   = IM_COL32(120, 200, 120, 255);
    constexpr ImU32 kDropRefusedColour = IM_COL32(220,  90,  90, 255);

    const char* primitiveKindName(core::VoxelPrimitiveKind kind) {
        const auto index = static_cast<size_t>(kind);
        return (index < static_cast<size_t>(core::VoxelPrimitiveKind::Count))
             ? core::kVoxelPrimitiveKindNames[index]
             : "shape";
    }
}

namespace editor {
    SceneHierarchy::SceneHierarchy() = default;

    SceneHierarchy::~SceneHierarchy() = default;

    void SceneHierarchy::selectAt(float x,float y,bool toggle,bool cycle) {
        if (!scene || !camera) return;
        const auto initial=scene->selection();
        modelQuery.begin(*scene,*camera,x,y,[this,toggle,cycle,initial](const modeling::Ray& ray) {
            if (initial!=scene->selection()) return;
            const auto active=scene->hasSelection() ? scene->uuidOf(initial) : 0;
            auto id=modeling::pick(scene->csgTree(),ray,cycle,active,
                                         [this](auto e) { return scene->locked(e); });
#ifdef VOXEL_DX12_ONLY
            // Occlusion is measured along the normalized world ray. Pull the
            // ray into object space once per instance, preserving its length
            // conversion for rotated and nonuniformly scaled meshes.
            auto best=ray.result==compute::svo::TerrainRay::Hit ?
                XMVectorGetX(XMVector3Length(XMLoadFloat3(&ray.point)-XMLoadFloat3(&ray.origin))) : ray.range;
            auto& registry=scene->registry();
            for(auto e:registry.view<core::MeshAssetComponent,core::transform>()) {
                if(!assets || scene->locked(e)) continue;
                auto handle=assets->getAsset(registry.get<core::MeshAssetComponent>(e).meshUri);
                if(!handle || handle->state.load()!=core::AssetState::Ready) continue;
                auto inverse=XMMatrixInverse(nullptr,registry.get<core::transform>(e).getMatrix());
                auto origin=XMVector3TransformCoord(XMLoadFloat3(&ray.origin),inverse);
                auto direction=XMVector3TransformNormal(XMLoadFloat3(&ray.direction),inverse);
                const float k=XMVectorGetX(XMVector3Length(direction));
                if(!(k>0 && std::isfinite(k))) continue;
                direction=XMVector3Normalize(direction);
                BoundingBox bounds;
                BoundingBox::CreateFromPoints(bounds,XMLoadFloat3(&handle->aabbMin),XMLoadFloat3(&handle->aabbMax));
                float t=0;
                if(!bounds.Intersects(origin,direction,t) || t>k*best) continue;
                const auto& points=handle->previewVertices;
                const auto& ix=handle->previewIndices;
                for(size_t i=0;i+2<ix.size();i+=3) {
                    if(std::max({ix[i],ix[i+1],ix[i+2]})>=points.size()) continue;
                    if(TriangleTests::Intersects(origin,direction,XMLoadFloat3(&points[ix[i]]),
                        XMLoadFloat3(&points[ix[i+1]]),XMLoadFloat3(&points[ix[i+2]]),t) && t<k*best) {
                        best=t/k;
                        id=scene->uuidOf(e);
                    }
                }
            }
#endif
            if (id) scene->select(scene->findByUUID(id),toggle);
            else if (!toggle) scene->clearSelection();
            revealSelection=scene->hasSelection() ? scene->uuidOf(scene->selection()) : 0;
        });
    }

    void SceneHierarchy::drawOutliner(bool* open) {
        outlinerFocused = false;

        if (!ImGui::Begin("World Outliner", open)) {
            ImGui::End();
            return;
        }

        if (!scene) {
            ImGui::TextDisabled("No scene bound.");
            ImGui::End();
            return;
        }

        scene->refreshCsgTree();
        csgTree = &scene->csgTree();

        ImGui::BeginDisabled(modelQuery.busy());
        const bool add = ImGui::Button("+ Add");
        ImGui::EndDisabled();
        if (modelQuery.busy()) { collection::next("Finding surface..."); ImGui::TextDisabled("Finding surface..."); }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(kProceduralEditor ? "Add a procedural layer in front of the camera."
                                                : "Add an object to the scene.");
        }

        collection::next("Group");
        ImGui::BeginDisabled(!scene->hasSelection());
        if (ImGui::Button("Group") && undo) {
            if (undo->groupSelection()==entt::null)
                scene->setDiagnostic("Select unlocked layers, wrapped primitives or groups with geometry.");
            scene->refreshCsgTree();
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Ctrl-click several shapes to group them without changing CSG order.");
        const entt::registry& world = scene->registry();
        const auto picked=scene->hasSelection()?scene->uuidOf(scene->selection()):0;
        if(collection::Body list("World",csgTree->nodeCount(),collection::key(picked)); list) {
            if(add) ImGui::OpenPopup("##emptySpaceMenu");
            if(list.newSelection()) revealSelection=picked;
            drawCsgSection();

            size_t count = 0;
            for (const entt::entity entity : world.view<entt::entity>()) {
                if (isCsgNode(entity)) {
                    ++count;
                    continue;
                }

                drawEntityRow(entity);
                ++count;
            }

            if (count == 0) {
                ImGui::TextDisabled("Scene is empty.");
                ImGui::Spacing();
                ImGui::TextWrapped(kProceduralEditor ? "Use + Add to place your first primitive."
                                                    : "Drag a mesh from the Content Browser or double-click it there.");
            }

            const ImVec2 remaining = ImGui::GetContentRegionAvail();
            if (remaining.x > 0.0f && remaining.y > 0.0f) {
                ImGui::InvisibleButton("##emptySpace", remaining);

                if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
                    clearedOutliner=true;
                    scene->clearSelection();
                }
                if (ImGui::BeginDragDropTarget()) {
                    acceptAssetDrop( true);
                    ImGui::EndDragDropTarget();
                }

                ImGui::OpenPopupOnItemClick("##emptySpaceMenu", ImGuiPopupFlags_MouseButtonRight);
            }

            drawEmptySpaceContextMenu();
            revealSelection=0;
        }

        outlinerFocused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
        ImGui::End();

        if (pendingDestroy != entt::null) {
            destroyWithUndo(pendingDestroy);
            pendingDestroy = entt::null;
        }

        if (pendingReparent.node != 0) {
            if (undo) {
                undo->reparentCsgNode(pendingReparent.node,
                                      pendingReparent.parent,
                                      pendingReparent.slot);
            }
            pendingReparent = PendingReparent{};
        }

        if (pendingReorder.layer != 0) {
            applyLayerReorder(pendingReorder.layer, pendingReorder.insert);
            pendingReorder = PendingReorder{};
        }

        if (pendingCreate.active && camera) {
            const auto request=pendingCreate;
            modelQuery.begin(*scene,*camera,0,0,[this,request](const modeling::Ray& ray) {
                const auto* frame=scene->csgTree().globalTransform(request.parent);
                if (!frame || frame->singular || scene->locked(scene->findByUUID(request.parent))) return;
                const auto local=compute::svo::affineTransformPoint(frame->worldToObject,ray.point);
                const entt::entity created = request.isOperator
                    ? scene->instantiateCsgOperator(
                          request.operatorMode,
                          core::kVoxelBlendModeNames[static_cast<size_t>(request.operatorMode)],
                          local)
                    : scene->instantiateCsgPrimitive(
                          request.primitiveKind,
                          core::kVoxelPrimitiveKindNames[static_cast<size_t>(request.primitiveKind)],
                          local);

                if (created != entt::null) {
                    if (undo) {
                        undo->recordCreateInSlot(created, request.parent, request.slot,
                                                 "Create CSG Node");
                    } else {
                        const entt::entity parent = scene->findByUUID(request.parent);
                        entt::registry& registry = scene->registry();

                        if (parent != entt::null && registry.valid(parent)) {
                            if (auto* op = registry.try_get<core::VoxelOperatorComponent>(parent)) {
                                const uint64_t uuid = scene->uuidOf(created);
                                (request.slot == 0 ? op->operandA : op->operandB) = uuid;
                            }
                        }
                    }
                    scene->select(created);
                    revealSelection=scene->uuidOf(created);
                }
            });
            pendingCreate = PendingCreate{};
        }
    }

    void SceneHierarchy::drawEmptySpaceContextMenu() {
        if (!ImGui::BeginPopup("##emptySpaceMenu")) return;

        drawAddObjectMenu();

        ImGui::EndPopup();
    }

    void SceneHierarchy::drawAddObjectMenu() {
        if (ImGui::MenuItem("Point light",nullptr,false,camera && undo)) {
            modelQuery.begin(*scene,*camera,0,0,[this](const modeling::Ray& ray) {
                const auto e = placePointLight(*scene,*undo,"Point light",ray.point,{});
                if (e != entt::null) revealSelection = scene->uuidOf(e);
            });
        }
        if (kProceduralEditor) {
            drawAddCsgMenu();
            return;
        }
        if (ImGui::MenuItem("Empty")) {
            const entt::entity created = scene->createEmpty("Empty", { 0.0f, 0.0f, 0.0f });
            scene->select(created);

            if (undo) undo->recordCreate(created, "Create Empty");
        }

        ImGui::Separator();

        const bool voxelsAvailable = (context && context->cmdApplyRock != nullptr);

        ImGui::BeginDisabled(!voxelsAvailable);

        drawAddCsgMenu();

        ImGui::EndDisabled();

        if (!voxelsAvailable && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Voxel editing is unavailable: CUDA is not running.");
        }
    }

    void SceneHierarchy::drawAddCsgMenu() {
        // A new root needs both a shape and a layer.
        if (!scene->canAddNodes(2, false)) {
            ImGui::TextDisabled("DX12 CSG node limit reached.");
            return;
        }
        const bool canAddShape = scene->canAddNodes(2, true);
        if (!canAddShape) ImGui::TextDisabled("DX12 primitive limit reached.");

        ImGui::SetNextItemWidth(112.f);
        ImGui::DragFloat("No-hit distance", &modelQuery.fallbackMetres,.25f,.1f,10000.f,"%.1f m",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetItemTooltip("Place at the nearest surface under the viewport centre. Use this distance from the eye on a miss.");
        ImGui::Separator();

        const auto createWrapped = [this](entt::entity node, const char* label) {
            if (node == entt::null) return;

            const entt::entity layer = scene->wrapInProceduralLayer(node);
            if (layer != entt::null && csgTree) {
                // New cutters need to see the layers already on screen.
                auto& order = scene->registry().get<core::ProceduralLayerComponent>(layer).layerOrder;
                for (const auto& current : csgTree->nodes()) {
                    if (current.isProceduralLayer && current.layerOrder >= order) {
                        order = current.layerOrder == INT32_MAX ? INT32_MAX : current.layerOrder + 1;
                    }
                }
            }
            scene->select(node);
            revealSelection=scene->uuidOf(node);

            if (!undo) return;

            if (layer == entt::null) undo->recordCreate(node, label);
            else                     undo->recordCreateWrapped(node, layer, label);
        };

        auto spawnPrimitive=[this,createWrapped](core::VoxelPrimitiveKind kind) {
            if (!camera) return;
            modelQuery.begin(*scene,*camera,0,0,[this,kind,createWrapped](const modeling::Ray& ray) {
                createWrapped(scene->instantiateCsgPrimitive(kind,primitiveKindName(kind),ray.point),
                              "Create CSG Primitive");
            });
        };

        for (uint32_t index = 0; index < static_cast<uint32_t>(core::VoxelPrimitiveKind::Mesh); ++index) {
            const auto kind = core::toVoxelPrimitiveKind(index);
            if (kind == core::VoxelPrimitiveKind::Rock) continue;

            if (ImGui::MenuItem(core::kVoxelPrimitiveKindNames[index], nullptr, false, canAddShape)) {
                spawnPrimitive(kind);
            }
        }

        ImGui::Separator();

        if (ImGui::BeginMenu("Operator")) {
            static constexpr struct { core::VoxelBlendMode mode; const char* tooltip; } kOperators[] = {
                { core::VoxelBlendMode::Union,
                  "Keeps everything either operand covers." },
                { core::VoxelBlendMode::Subtract,
                  "Carves B out of A. B can never enlarge the result --\n"
                  "a chunk that misses A misses the whole node." },
                { core::VoxelBlendMode::Intersect,
                  "Keeps only what BOTH operands cover.\n\n"
                  "Powerful and easy to use catastrophically: an intersect\n"
                  "near the root deletes almost everything." },
                { core::VoxelBlendMode::SmoothUnion,
                  "Union with a fillet of width Smoothing where the two meet." },
                { core::VoxelBlendMode::SmoothSubtract,
                  "Subtract with a fillet. What makes a cave mouth read as\n"
                  "a cave rather than as a drilled hole." },
            };

            for (const auto& entry : kOperators) {
                const char* label = core::kVoxelBlendModeNames[static_cast<size_t>(entry.mode)];

                if (ImGui::MenuItem(label)) {
                    if (camera) modelQuery.begin(*scene,*camera,0,0,
                        [this,mode=entry.mode,label,createWrapped](const modeling::Ray& ray) {
                            createWrapped(scene->instantiateCsgOperator(mode,label,ray.point),
                                          "Create CSG Operator");
                        });
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", entry.tooltip);
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Procedural", canAddShape)) {
            if (ImGui::MenuItem("Rock")) {
                spawnPrimitive(core::VoxelPrimitiveKind::Rock);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("A sphere displaced by ridged multi-fractal noise.\n"
                                  "Tuned rather than specified -- amplitude, frequency,\n"
                                  "warp, octaves and a seed.");
            }
            ImGui::EndMenu();
        }

        ImGui::Separator();

        if (kProceduralEditor) {
            ImGui::TextDisabled("Use Sculpt for voxel edits.");
            return;
        }
        const bool haveCanvas = scene->terrainCanvasNode() != entt::null;

        ImGui::BeginDisabled(haveCanvas);
        if (ImGui::MenuItem("Terrain Canvas")) {
            const entt::entity created = scene->ensureTerrainCanvasNode();
            scene->select(created);
            if (undo) undo->recordCreate(created, "Promote Terrain Canvas");
        }
        ImGui::EndDisabled();

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip(haveCanvas
                ? "The scene already has a canvas node."
                : "Promotes the terrain to a node in the tree, so it can be\n"
                  "turned off or used as an operand -- Subtract the canvas\n"
                  "from a sphere to bite the ground out of it.");
        }

        ImGui::Separator();

        if (ImGui::BeginMenu("Legacy (flat stack)")) {
            const auto legacy=[this](bool cave) {
                if (camera) modelQuery.begin(*scene,*camera,0,0,[this,cave](const modeling::Ray& ray) {
                    const auto e=cave ? scene->instantiateCave("Cave",ray.point)
                                      : scene->instantiateRock("Rock",ray.point);
                    scene->select(e);
                    if (undo) undo->recordCreate(e,cave ? "Create Cave" : "Create Rock");
                });
            };
            if (ImGui::MenuItem("Procedural Rock")) legacy(false);
            if (ImGui::MenuItem("Cave (subtractive)")) legacy(true);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Carves a void out of the density beneath it.\n"
                                  "Invisible until dragged into ground -- subtracting\n"
                                  "from air leaves air.");
            }
            ImGui::EndMenu();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Modifiers on the pre-AST dispatch path. Kept so an older\n"
                              "scene can still be extended; use the CSG primitives above\n"
                              "for anything new.");
        }
    }

    bool SceneHierarchy::isCsgNode(entt::entity entity) const {
        return scene && scene->registry().all_of<core::VoxelNodeComponent>(entity);
    }

    void SceneHierarchy::drawLayerReorderGap(int insertIndex) {
        const float width = ImGui::GetContentRegionAvail().x;
        if (width <= 0.0f) return;

        const ImVec2 cursor = ImGui::GetCursorScreenPos();

        ImGui::PushID(insertIndex);
        ImGui::InvisibleButton("##layerGap", ImVec2(width, 5.0f));
        ImGui::PopID();

        if (!ImGui::BeginDragDropTarget()) return;

        const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(
            kCsgNodeDragDropId,
            ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);

        if (payload && payload->Data) {
            uint64_t dragged = 0;
            std::memcpy(&dragged, payload->Data, sizeof(dragged));

            const compute::svo::CsgNode* node = csgTree->find(dragged);
            const bool reorderable = node && node->isProceduralLayer;

            if (reorderable) {
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(cursor.x, cursor.y + 2.0f),
                    ImVec2(cursor.x + width, cursor.y + 2.0f),
                    ImGui::GetColorU32(ImVec4(0.35f, 0.72f, 0.42f, 1.0f)), 2.5f);

                if (payload->IsDelivery()) {
                    pendingReorder = PendingReorder{ dragged, insertIndex };
                }
            }
        }

        ImGui::EndDragDropTarget();
    }

    void SceneHierarchy::applyLayerReorder(uint64_t layer, int insertIndex) {
        if (!scene || layer == 0) return;

        scene->refreshCsgTree();
        csgTree = &scene->csgTree();

        entt::registry& world = scene->registry();

        std::vector<uint64_t> order;
        for (const uint64_t uuid : csgTree->layerStack()) {
            const compute::svo::CsgNode* node = csgTree->find(uuid);
            if (node && node->isProceduralLayer) order.push_back(uuid);
        }

        const auto found = std::find(order.begin(), order.end(), layer);
        if (found == order.end()) return;
        for (auto id:order) if (scene->locked(scene->findByUUID(id))) return;

        const int from = static_cast<int>(std::distance(order.begin(), found));

        int to = insertIndex;
        if (to > from) --to;

        to = std::clamp(to, 0, static_cast<int>(order.size()) - 1);
        if (to == from) return;

        order.erase(found);
        order.insert(order.begin() + to, layer);

        std::vector<EditorUndo::BatchEntry<core::ProceduralLayerComponent>> edits;
        edits.reserve(order.size());

        for (size_t i = 0; i < order.size(); ++i) {
            const entt::entity entity = scene->findByUUID(order[i]);
            if (entity == entt::null) continue;

            auto* component = world.try_get<core::ProceduralLayerComponent>(entity);
            if (!component) continue;

            const int32_t next = static_cast<int32_t>(i);
            if (component->layerOrder == next) continue;

            EditorUndo::BatchEntry<core::ProceduralLayerComponent> edit;
            edit.uuid   = order[i];
            edit.before = *component;

            component->layerOrder = next;
            edit.after = *component;

            edits.push_back(edit);
        }

        if (edits.empty()) return;

        if (undo) undo->recordBatchChange(edits, "Reorder Layer");
        scene->markDirty();
    }

    void SceneHierarchy::csgDragSource(uint64_t uuid, const char* label) {
        if (uuid == 0) return;

        if (!ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceNoDisableHover)) return;

        ImGui::SetDragDropPayload(kCsgNodeDragDropId, &uuid, sizeof(uuid));

        ImGui::TextUnformatted(label);

        ImGui::EndDragDropSource();
    }

    void SceneHierarchy::csgDropTarget(uint64_t parentUuid, int slot) {
        if (!csgTree || parentUuid == 0) return;
        if (!ImGui::BeginDragDropTarget()) return;

        const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(
            kCsgNodeDragDropId,
            ImGuiDragDropFlags_AcceptBeforeDelivery | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);

        if (payload && payload->Data != nullptr && payload->DataSize == sizeof(uint64_t)) {
            uint64_t dragged = 0;
            std::memcpy(&dragged, payload->Data, sizeof(dragged));

            const compute::svo::CsgNode* target = csgTree->find(parentUuid);

            int resolvedSlot = slot;
            if (target && target->isOperator && resolvedSlot < 0) {
                if (target->operandA == 0)      resolvedSlot = 0;
                else if (target->operandB == 0) resolvedSlot = 1;
            }

            if (target && (target->isGroup || target->isProceduralLayer)) resolvedSlot=0;
            const bool haveSlot = target && !scene->locked(target->entity) &&
                (target->isGroup || (target->isProceduralLayer && !target->layerContent) ||
                 (target->isOperator && resolvedSlot >= 0 && resolvedSlot <= 1 &&
                  !(resolvedSlot ? target->operandB : target->operandA)));

            const bool alreadyThere = haveSlot
                && ((resolvedSlot == 0 ? target->operandA : target->operandB) == dragged);

            const bool legal = haveSlot && !alreadyThere
                            && csgTree->canParent(dragged, parentUuid);

            ImGui::GetWindowDrawList()->AddRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
                                                legal ? kDropLegalColour : kDropRefusedColour,
                                                0.0f, 0, 2.0f);

            if (!legal) {
                ImGui::BeginTooltip();
                if (!haveSlot)          ImGui::TextUnformatted("Drop on an empty slot or an unlocked group.");
                else if (alreadyThere)  ImGui::TextUnformatted("Already in this slot.");
                else                    ImGui::TextUnformatted("A node cannot be placed inside its own subtree.");
                ImGui::EndTooltip();
            }

            if (legal && payload->IsDelivery()) {
                pendingReparent = PendingReparent{ dragged, parentUuid, resolvedSlot };
            }
        }

        ImGui::EndDragDropTarget();
    }

    void SceneHierarchy::drawCsgSection() {
        if (!csgTree) return;

        const bool haveNodes = csgTree->nodeCount() != 0 || !csgTree->rejected().empty();
        if (!haveNodes) return;

        if (revealSelection && csgTree->find(revealSelection)) ImGui::SetNextItemOpen(true);
        if (!ImGui::CollapsingHeader("CSG Tree", ImGuiTreeNodeFlags_DefaultOpen)) return;

        const ImGuiStyle& style = ImGui::GetStyle();

        ImGui::PushStyleVar(ImGuiStyleVar_IndentSpacing, kProceduralEditor ? 12.0f : style.IndentSpacing * 1.35f);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                            ImVec2(style.ItemSpacing.x, style.ItemSpacing.y + 3.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                            ImVec2(style.FramePadding.x, style.FramePadding.y + 1.0f));

        int layerIndex = 0;

        for (auto id:csgTree->roots()) {
            auto* root=csgTree->find(id);
            if (root && (root->isGroup || root->profileOnly)) drawCsgNodeRow(*root);
        }
        for (const uint64_t rootUuid : csgTree->layerStack()) {
            const compute::svo::CsgNode* root = csgTree->find(rootUuid);
            if (!root) continue;

            if (root->parent) {
                if (root->isProceduralLayer) ++layerIndex;
                continue;
            }
            if (root->isProceduralLayer) drawLayerReorderGap(layerIndex++);

            drawCsgNodeRow(*root);
        }

        if (layerIndex > 0) drawLayerReorderGap(layerIndex);
        ImGui::PopStyleVar(3);

        if (!csgTree->rejected().empty()) {
            ImGui::Spacing();
            ImGui::TextColored(ImVec4(0.86f, 0.36f, 0.34f, 1.0f),
                               "%zu node(s) unreachable", csgTree->rejected().size());
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("These sit in a cycle of operand slots, or below the\n"
                                  "%d-level depth cap. They compile to empty and produce\n"
                                  "no geometry.", core::kMaxCsgDepth);
            }
        }

        ImGui::Separator();
    }

    void SceneHierarchy::drawCsgNodeIcon(const compute::svo::CsgNode& node) {
        const float size = ImGui::GetTextLineHeight() * (kProceduralEditor ? 1.15f : 1.6f);

        const char* uri = nullptr;

        if (node.isProceduralLayer)  uri = "sys://meshes/layer";
        else if (node.isOperator)    uri = "sys://meshes/operator";
        else if (node.isLayer)       uri = "sys://meshes/terrain";
        else if (node.isPrimitive) {
            switch (node.kind) {
            case core::VoxelPrimitiveKind::Sphere:   uri = "sys://meshes/sphere";   break;
            case core::VoxelPrimitiveKind::Box:      uri = "sys://meshes/cube";     break;
            case core::VoxelPrimitiveKind::Cylinder: uri = "sys://meshes/cylinder"; break;
            case core::VoxelPrimitiveKind::Capsule:  uri = "sys://meshes/capsule";  break;

            case core::VoxelPrimitiveKind::Rock:     uri = "sys://meshes/sphere";   break;

            case core::VoxelPrimitiveKind::Count:
            default: break;
            }
        }

        const ImTextureID icon = (thumbnails && uri)
                               ? thumbnails->request(uri, ThumbnailKind::Mesh,  false)
                               : 0;

        const float textOffset = (size - ImGui::GetTextLineHeight()) * 0.5f;

        if (icon) ImGui::Image(icon, ImVec2(size, size));
        else {
            const auto p = ImGui::GetCursorScreenPos();
            auto* draw = ImGui::GetWindowDrawList();
            const auto color = ImGui::GetColorU32(ImGuiCol_Text);
            if (node.isPrimitive && node.kind == core::VoxelPrimitiveKind::Spline) {
                SplineEditor::icon(p, size, color);
            } else if (node.isPrimitive && node.kind == core::VoxelPrimitiveKind::Mesh) {
                const ImVec2 a{p.x+.5f*size,p.y+.05f*size}, b{p.x+.08f*size,p.y+.75f*size};
                const ImVec2 c{p.x+.92f*size,p.y+.75f*size}, d{p.x+.5f*size,p.y+.95f*size};
                draw->AddQuad(a,b,d,c,color,1.4f);
                draw->AddLine(a,d,color);
                draw->AddLine(b,c,color);
            } else if (node.isPrimitive && node.kind == core::VoxelPrimitiveKind::Torus) {
                draw->AddCircle({p.x + size*.5f, p.y + size*.5f}, size*.34f, color, 24, size*.19f);
            } else if (node.isPrimitive && (node.kind == core::VoxelPrimitiveKind::Cone ||
                                             node.kind == core::VoxelPrimitiveKind::TruncatedCone)) {
                const float scale = std::max({.001f, node.shape.radius, node.shape.upperRadius});
                const float lo = .43f * size * node.shape.radius / scale;
                const float hi = .43f * size * node.shape.upperRadius / scale;
                const float x = p.x + size*.5f;
                draw->AddQuad({x-lo,p.y+size*.9f}, {x+lo,p.y+size*.9f},
                              {x+hi,p.y+size*.1f}, {x-hi,p.y+size*.1f}, color, 1.5f);
            }
            ImGui::Dummy(ImVec2(size, size));
        }

        ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
        if (textOffset > 0.0f) {
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + textOffset);
        }
    }

    void SceneHierarchy::drawCsgNodeRow(const compute::svo::CsgNode& node) {
        ImGui::PushID(static_cast<int>(entt::to_integral(node.entity)));

        if (drawInlineRename(node.entity)) {
            ImGui::PopID();
            return;
        }

        entt::registry& world = scene->registry();

        if (auto* nodeComponent = world.try_get<core::VoxelNodeComponent>(node.entity)) {
            ImGui::BeginDisabled(scene->locked(node.entity));
            bool enabled = nodeComponent->enabled;
            if (ImGui::Checkbox("##enabled", &enabled)) {
                const core::VoxelNodeComponent before = *nodeComponent;
                nodeComponent->enabled = enabled;

                if (undo) undo->recordChange(node.entity, before, *nodeComponent, "Toggle CSG Node");
                scene->markDirty();
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Mutes this node and everything under it.\n"
                                  "The subtree stays in the scene and compiles to nothing.");
            }
            ImGui::SameLine();
        }

        if (world.all_of<core::VoxelNodeComponent>(node.entity)) ImGui::EndDisabled();
        drawCsgNodeIcon(node);

        std::string label;

        const compute::svo::CsgNode* parentNode =
            node.parent != 0 ? csgTree->find(node.parent) : nullptr;
        const bool parentIsLayer = parentNode && parentNode->isProceduralLayer;

        if (!parentIsLayer) {
            if (node.slot == 0)      label += "A: ";
            else if (node.slot == 1) label += "B: ";
        }

        label += scene->displayName(node.entity);
        if (const auto* source=world.try_get<core::VoxelNodeComponent>(node.entity); source && source->profileOnly)
            label += "  [profile]";

        ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow
                                 | ImGuiTreeNodeFlags_SpanAvailWidth
                                 | ImGuiTreeNodeFlags_DefaultOpen;

        if (scene->isSelected(node.entity)) flags |= ImGuiTreeNodeFlags_Selected;

        const bool hasChildren = node.isGroup || node.isOperator || node.isProceduralLayer;
        if (!hasChildren) flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;

        if (!node.effectiveEnabled) ImGui::PushStyleVar(ImGuiStyleVar_Alpha, 0.5f);

        // Open only the selected ancestry once. Preserve all unrelated folds.
        if (revealSelection && hasChildren) {
            for (auto id=csgTree->parentOf(revealSelection);id;id=csgTree->parentOf(id)) {
                if (id==node.uuid) { ImGui::SetNextItemOpen(true); break; }
            }
        }
        const bool open = ImGui::TreeNodeEx("##row", flags, "%s", label.c_str());
        if (revealSelection==node.uuid) collection::Body::revealItem();

        if (!node.effectiveEnabled) ImGui::PopStyleVar();

        if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
            scene->select(node.entity,ImGui::GetIO().KeyCtrl || scene->isSelected(node.entity));
        }
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            focusRequested = true;
        }

        csgDragSource(node.uuid, label.c_str());

        if (hasChildren) {
            csgDropTarget(node.uuid,  -1);
        } else if (node.parent != 0) {
            csgDropTarget(node.parent, node.slot);
        }

        drawCsgContextMenu(node);

        {
            std::string tag;
            if (node.isGroup) tag="group";
            else if (node.isProceduralLayer) {
                tag = std::to_string(node.layerOrder)+" "+blendModeGlyph(node.op);
                if (core::voxelBlendModeIsSmooth(node.op)) {
                    tag += " k=" + std::to_string(node.blendRadius).substr(0, 4);
                }
            } else if (node.isOperator) {
                tag = blendModeGlyph(node.op);
                if (core::voxelBlendModeIsSmooth(node.op)) {
                    tag += " k=" + std::to_string(node.blendRadius).substr(0, 4);
                }
            } else if (node.isLayer) {
                tag = "base";
            } else if (node.isPrimitive) {
                tag = primitiveKindName(node.kind);
            } else {
                tag = "no shape";
            }

            ImGui::SameLine();
            if (scene->locked(node.entity)) tag="locked  "+tag;
            const float rightAligned = ImGui::GetContentRegionMax().x - ImGui::CalcTextSize(tag.c_str()).x;
            if (rightAligned > ImGui::GetCursorPosX()) {
                ImGui::SetCursorPosX(rightAligned);
                ImGui::TextDisabled("%s", tag.c_str());
            } else {
                ImGui::SetItemTooltip("%s / %s",label.c_str(),tag.c_str());
                ImGui::Dummy({0,0});
            }
        }

        if (node.scaleWasClamped) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.86f, 0.36f, 0.34f, 1.0f), "!");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Operators are restricted to uniform scale: a non-uniform one\n"
                                  "above a rotated child composes to a matrix with shear, which\n"
                                  "a position/rotation/scale triple cannot express.\n\n"
                                  "The largest axis is being used for all three.");
            }
        }

        if (open && node.isGroup) {
            for (const auto& member:csgTree->nodes())
                if (member.parent==node.uuid) drawCsgNodeRow(member);
            ImGui::TreePop();
        } else if (open && hasChildren) {
            const int slotCount = node.isOperator ? 2 : 1;
            const uint64_t operands[2] = {
                node.isOperator ? node.operandA : node.layerContent,
                node.operandB
            };

            for (int slot = 0; slot < slotCount; ++slot) {
                const compute::svo::CsgNode* child =
                    operands[slot] != 0 ? csgTree->find(operands[slot]) : nullptr;

                if (child) drawCsgNodeRow(*child);
                else       drawCsgEmptySlotRow(node.uuid, slot);
            }
            ImGui::TreePop();
        }

        ImGui::PopID();
    }

    void SceneHierarchy::drawCsgEmptySlotRow(uint64_t parentUuid, int slot) {
        ImGui::PushID(slot);

        const compute::svo::CsgNode* parent = csgTree->find(parentUuid);
        const bool intoLayer = parent && parent->isProceduralLayer;

        const char* slotName = intoLayer ? "Content" : (slot == 0 ? "A" : "B");

        ImGui::TreeNodeEx("##emptySlot",
                          ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen
                          | ImGuiTreeNodeFlags_SpanAvailWidth,
                          "%s: (empty)  +", slotName);

        if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
            ImGui::OpenPopup("##slotMenu");
        }

        csgDropTarget(parentUuid, slot);

        const uint64_t selected = scene->hasSelection() ? scene->uuidOf(scene->selection()) : 0;
        const bool canFill = selected != 0 && csgTree->canParent(selected, parentUuid);

        ImGui::OpenPopupOnItemClick("##slotMenu", ImGuiPopupFlags_MouseButtonRight);

        if (ImGui::BeginPopup("##slotMenu")) {
            if (intoLayer) ImGui::TextDisabled("Layer content");
            else           ImGui::TextDisabled("Operand %s", slot == 0 ? "A" : "B");
            ImGui::Separator();

            drawCsgSlotCreateMenu(parentUuid, slot);

            ImGui::Separator();

            ImGui::BeginDisabled(!canFill);
            if (ImGui::MenuItem("Put Selection Here")) {
                pendingReparent = PendingReparent{ selected, parentUuid, slot };
            }
            ImGui::EndDisabled();

            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && !canFill) {
                ImGui::SetTooltip("Select a CSG node first. A node cannot be put inside\n"
                                  "its own subtree, and the tree is capped at %d levels.",
                                  core::kMaxCsgDepth);
            }

            ImGui::EndPopup();
        } else if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Empty operand -- compiles as empty space, so the operator\n"
                              "is inert rather than an error.\n\n"
                              "Click to create a node here, or drag one in.");
        }

        ImGui::PopID();
    }

    void SceneHierarchy::drawCsgSlotCreateMenu(uint64_t parentUuid, int slot) {
        const auto* parent = csgTree->find(parentUuid);
        if (parent && parent->depth + 1 >= core::kMaxCsgDepth) {
            ImGui::TextDisabled("Maximum CSG depth reached.");
            return;
        }
        if (!scene->canAddNodes(1, false)) {
            ImGui::TextDisabled("DX12 CSG node limit reached.");
            return;
        }
        const bool canAddShape = scene->canAddNodes(1, true);
        if (!canAddShape) ImGui::TextDisabled("DX12 primitive limit reached.");

        const auto queue = [&](bool isOperator,
                               core::VoxelPrimitiveKind kind,
                               core::VoxelBlendMode mode) {
            pendingCreate = PendingCreate{};
            pendingCreate.parent        = parentUuid;
            pendingCreate.slot          = slot;
            pendingCreate.active        = true;
            pendingCreate.isOperator    = isOperator;
            pendingCreate.primitiveKind = kind;
            pendingCreate.operatorMode  = mode;
        };

        for (uint32_t index = 0; index < static_cast<uint32_t>(core::VoxelPrimitiveKind::Mesh); ++index) {
            const auto kind = core::toVoxelPrimitiveKind(index);

            if (ImGui::MenuItem(core::kVoxelPrimitiveKindNames[index], nullptr, false, canAddShape)) {
                queue( false, kind, core::VoxelBlendMode::Union);
            }
        }

        ImGui::Separator();

        if (ImGui::BeginMenu("Operator")) {
            for (uint32_t index = 0; index < static_cast<uint32_t>(core::VoxelBlendMode::Count); ++index) {
                const auto mode = core::toVoxelBlendMode(index);

                if (ImGui::MenuItem(core::kVoxelBlendModeNames[index])) {
                    queue( true, core::VoxelPrimitiveKind::Sphere, mode);
                }
            }
            ImGui::EndMenu();
        }
    }

    void SceneHierarchy::drawCsgContextMenu(const compute::svo::CsgNode& node) {
        if (!ImGui::BeginPopupContextItem("##csgContext")) return;

        if (!scene->isSelected(node.entity)) scene->select(node.entity);
#ifdef VOXEL_DX12_ONLY
        if (scene->registry().all_of<core::VoxelMeshComponent>(node.entity) &&
            ImGui::MenuItem("Export Selected Mesh...")) {
            scene->select(node.entity);
            exportMesh = true;
        }
#endif
        auto& flags=scene->registry().get<core::VoxelNodeComponent>(node.entity);
        if (ImGui::MenuItem(flags.locked ? "Unlock" : "Lock")) {
            const auto prior=flags;
            flags.locked=!flags.locked;
            undo->recordChange(node.entity,prior,flags,"Toggle lock");
            scene->markDirty();
        }
        ImGui::BeginDisabled(scene->locked(node.entity));

        if (ImGui::MenuItem("Rename", keys->labelFor(EditorAction::Rename))) {
            beginRename(node.entity);
        }

        if (ImGui::MenuItem("Duplicate", keys->labelFor(EditorAction::DuplicateSelection))) {
            duplicateWithUndo(node.entity);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Copy the hierarchy with independent children.");
        }

        if (ImGui::MenuItem("Focus", keys->labelFor(EditorAction::FocusSelection))) {
            focusRequested = true;
        }

        ImGui::Separator();

        ImGui::BeginDisabled(node.parent == 0);
        if (ImGui::MenuItem("Unparent to Root")) {
            pendingReparent = PendingReparent{ node.uuid, 0, 0 };
        }
        ImGui::EndDisabled();

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Takes this node out of its operator and makes it a root,\n"
                              "carrying its own subtree with it.");
        }

        ImGui::Separator();

        const auto layers=scene->selectedLayers();
        ImGui::BeginDisabled(layers.empty());
        if (ImGui::MenuItem("Bake to Voxel Layer...")) {
            pendingBakeRoots=layers;
            pendingVoxelize=layers.front();
        }
        ImGui::EndDisabled();

        ImGui::Separator();

        if (ImGui::MenuItem("Delete", keys->labelFor(EditorAction::DeleteSelection))) {
            pendingDestroy = node.entity;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Deletes this subtree, including its operands.");
        }
        ImGui::EndDisabled();
        ImGui::EndPopup();
    }

    void SceneHierarchy::renameSelection() {
        if (scene->hasSelection() && renaming == entt::null) beginRename(scene->selection());
    }

    void SceneHierarchy::beginRename(entt::entity entity) {
        if (scene->locked(entity)) return;
        renaming = entity;

        const std::string current = scene->displayName(entity);
        const size_t length = (current.size() < sizeof(renameBuffer) - 1)
                            ? current.size() : sizeof(renameBuffer) - 1;

        std::memcpy(renameBuffer, current.data(), length);
        renameBuffer[length] = '\0';
    }

    bool SceneHierarchy::drawInlineRename(entt::entity entity) {
        if (renaming != entity) return false;

        ImGui::SetNextItemWidth(-1.0f);

        if (!ImGui::IsAnyItemActive()) ImGui::SetKeyboardFocusHere();

        const bool committed = ImGui::InputText("##rename", renameBuffer, sizeof(renameBuffer),
                                                ImGuiInputTextFlags_EnterReturnsTrue);

        if (committed || ImGui::IsItemDeactivatedAfterEdit()) {
            if (renameBuffer[0] != '\0') {
                entt::registry& world = scene->registry();

                const auto* existing = world.try_get<core::NameComponent>(entity);
                const core::NameComponent before = existing ? *existing : core::NameComponent{};
                const core::NameComponent after{ renameBuffer };

                world.emplace_or_replace<core::NameComponent>(entity, after);
                scene->markDirty();

                if (undo) undo->recordChange(entity, before, after, "Rename");
            }
            renaming = entt::null;
        } else if (ImGui::IsItemDeactivated()) {
            renaming = entt::null;
        }

        return true;
    }

    void SceneHierarchy::drawEntityRow(entt::entity entity) {
        ImGui::PushID(static_cast<int>(entt::to_integral(entity)));

        if (drawInlineRename(entity)) {
            ImGui::PopID();
            return;
        }

        const bool selected = (scene->selection() == entity);
        const std::string label = scene->displayName(entity);

        if (ImGui::Selectable(label.c_str(), selected)) {
            scene->select(entity,selected || ImGui::GetIO().KeyCtrl);
        }

        if (selected && revealSelection==scene->uuidOf(entity)) collection::Body::revealItem();
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            focusRequested = true;
        }

        if (ImGui::BeginDragDropTarget()) {
            acceptAssetDrop( false);
            ImGui::EndDragDropTarget();
        }

        drawContextMenu(entity);

        const entt::registry& world = scene->registry();
        const char* tag = nullptr;
        if (world.all_of<core::MeshAssetComponent>(entity))       tag = "mesh";
        else if (world.all_of<core::PointLightComponent>(entity)) tag = "light";
        else if (world.all_of<core::VoxelRockComponent>(entity))  tag = "rock";

        if (tag) {
            ImGui::SameLine();
            const float rightAligned = ImGui::GetContentRegionMax().x - ImGui::CalcTextSize(tag).x;
            if (rightAligned > ImGui::GetCursorPosX()) {
                ImGui::SetCursorPosX(rightAligned);
                ImGui::TextDisabled("%s", tag);
            } else {
                ImGui::SetItemTooltip("%s / %s",label.c_str(),tag);
                ImGui::Dummy({0,0});
            }
        }

        ImGui::PopID();
    }

    void SceneHierarchy::drawContextMenu(entt::entity entity) {
        if (!ImGui::BeginPopupContextItem("##entityContext")) return;

        scene->select(entity);
#ifdef VOXEL_DX12_ONLY
        if (auto* mesh = scene->registry().try_get<core::MeshAssetComponent>(entity);
            mesh && mesh->meshUri.rfind("geometry://",0)==0 && ImGui::MenuItem("Export Selected Mesh..."))
            exportMesh = true;
#endif

        if (ImGui::MenuItem("Rename", keys->labelFor(EditorAction::Rename))) {
            beginRename(entity);
        }

        if (ImGui::MenuItem("Duplicate", keys->labelFor(EditorAction::DuplicateSelection))) {
            duplicateWithUndo(entity);
        }

        if (ImGui::MenuItem("Focus", keys->labelFor(EditorAction::FocusSelection))) {
            focusRequested = true;
        }

        ImGui::Separator();

        if (ImGui::MenuItem("Delete", keys->labelFor(EditorAction::DeleteSelection))) {
            pendingDestroy = entity;
        }

        ImGui::EndPopup();
    }

    bool SceneHierarchy::acceptAssetDrop(bool ) {
        const std::string uri = acceptAssetPayload();
        if (uri.empty()) return false;

#ifdef VOXEL_DX12_ONLY
        droppedAsset=uri;
        return true;
#else
        const entt::entity entity = scene->instantiateMesh(uri, nameFromUri(uri), { 0.0f, 0.0f, 0.0f });
        scene->select(entity);

        if (undo) undo->recordCreate(entity, "Place Asset");
        return true;
#endif
    }

    void SceneHierarchy::destroyWithUndo(entt::entity entity) {
        if (!scene || !scene->registry().valid(entity)) return;

        if (undo) {
            for (auto child:scene->planCsgDeletion(entity).entities) if (scene->locked(child)) return;
            undo->recordDestroyTree(entity, "Delete");
            return;
        }
        scene->destroyEntityTree(entity);
    }

    entt::entity SceneHierarchy::duplicateWithUndo(entt::entity entity) {
        if (!scene) return entt::null;

        if (undo && isCsgNode(entity)) return undo->duplicateTree(entity);
        const entt::entity copy = scene->duplicate(entity);
        if (copy == entt::null) return entt::null;

        scene->select(copy);
        if (undo) undo->recordCreate(copy, "Duplicate");
        return copy;
    }

    bool SceneHierarchy::consumeFocusRequest() {
        if (!focusRequested) return false;

        focusRequested = false;
        return true;
    }

    void SceneHierarchy::drawInspector(bool* open) {
        if (!ImGui::Begin("Details", open)) {
            ImGui::End();
            return;
        }

        if (!scene || !scene->hasSelection()) {
            ImGui::TextDisabled("Nothing selected.");
            ImGui::End();
            return;
        }

        const entt::entity entity = scene->selection();

        scene->refreshCsgTree();
        csgTree = &scene->csgTree();

        if (scene->locked(entity)) ImGui::TextDisabled("Locked in the Outliner");
        ImGui::BeginDisabled(scene->locked(entity));
        {
            auto& name = scene->registry().get_or_emplace<core::NameComponent>(
                entity, core::NameComponent{ scene->displayName(entity) });

            char buffer[128];
            const size_t length = (name.name.size() < sizeof(buffer) - 1)
                                ? name.name.size() : sizeof(buffer) - 1;
            std::memcpy(buffer, name.name.data(), length);
            buffer[length] = '\0';

            auto edit = undo->trackComponent(entity, name, "Rename");

            ImGui::SetNextItemWidth(-64.0f);
            if (ImGui::InputText("##name", buffer, sizeof(buffer))) {
                if (buffer[0] != '\0') {
                    name.name = buffer;
                    scene->markDirty();
                }
            }
            edit.track();

            ImGui::SameLine();
            ImGui::TextDisabled("(id %u)", static_cast<uint32_t>(entt::to_entity(entity)));
        }
        ImGui::Separator();

        splines.inspector();
        drawTransformSection(entity);
        drawMeshSection(entity);
        if (auto* light = scene->registry().try_get<core::PointLightComponent>(entity);
            light && ImGui::CollapsingHeader("Point light",ImGuiTreeNodeFlags_DefaultOpen)) {
            auto edit = undo->trackComponent(entity,*light,"Point light");
            bool changed = ImGui::ColorEdit3("Linear color",&light->color.x);
            edit.track();
            changed |= ImGui::DragFloat("Intensity",&light->intensity,.1f,0,10000,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            edit.track();
            changed |= ImGui::DragFloat("Radius",&light->radius,.05f,.05f,250,"%.2f m",ImGuiSliderFlags_AlwaysClamp);
            edit.track();
            if (changed) scene->markDirty();
        }

        // Placer selects the solid leaf. Its procedural wrapper or binary
        // parent owns the actual operation, including its undo target.
        if (scene->registry().all_of<core::VoxelMeshComponent>(entity)) {
            const auto* owner=csgTree->find(csgTree->parentOf(scene->uuidOf(entity)));
            if (owner && (owner->isProceduralLayer || owner->isOperator)) {
                ImGui::PushID(static_cast<int>(entt::to_integral(owner->entity)));
                ImGui::TextDisabled("Parent   %s",scene->displayName(owner->entity).c_str());
                ImGui::BeginDisabled(scene->locked(owner->entity));
                if (owner->isProceduralLayer) drawProceduralLayerSection(owner->entity);
                else drawVoxelOperatorSection(owner->entity);
                ImGui::EndDisabled();
                ImGui::PopID();
            }
        }

        drawVoxelNodeSection(entity);
        drawProceduralLayerSection(entity);
        drawVoxelOperatorSection(entity);
        drawVoxelLayerSection(entity);
        drawVoxelPrimitiveSection(entity);

        drawVoxelRockSection(entity);
        drawVoxelSphereSection(entity);
        drawVoxelCaveSection(entity);
        drawVoxelBoxSection(entity);
        drawVoxelCylinderSection(entity);
        drawVoxelCapsuleSection(entity);
        drawVoxelProfileSection(entity);
        drawMaterialSection(entity);
        drawRigidBodySection(entity);
        ImGui::EndDisabled();

        ImGui::End();
    }

    void SceneHierarchy::drawTransformSection(entt::entity entity) {
        auto* tf = scene->registry().try_get<core::transform>(entity);
        if (!tf) return;

        if (!ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) return;

        entt::registry& world = scene->registry();

        const bool isNode     = world.all_of<core::VoxelNodeComponent>(entity);
        const bool isOperator = world.all_of<core::VoxelOperatorComponent>(entity);

        if (isNode) {
            const bool parented = isCsgNode(entity) && csgTree && csgTree->parentOf(
                scene->uuidOf(entity)) != 0;

            ImGui::TextDisabled(parented ? "Local to parent" : "World");
            if (parented) {
                const auto* resolved=csgTree->globalTransform(scene->uuidOf(entity));
                DirectX::XMFLOAT3 pos{};
                DirectX::XMStoreFloat3(&pos,compute::svo::affineToMatrix(resolved->objectToWorld).r[3]);
                ImGui::TextDisabled("World position   %.2f   %.2f   %.2f",pos.x,pos.y,pos.z);
            }
        }

        auto edit = undo->trackComponent(entity, *tf, "Transform");

        bool edited = false;
        edited |= ImGui::DragFloat3("Position", &tf->position.x, 0.05f, 0.0f, 0.0f, "%.3f");
        edit.track();

        XMFLOAT3 degrees{ tf->rotation.x * kRadToDeg,
                          tf->rotation.y * kRadToDeg,
                          tf->rotation.z * kRadToDeg };

        if (ImGui::DragFloat3("Rotation", &degrees.x, 0.5f, 0.0f, 0.0f, "%.2f deg")) {
            tf->rotation = { degrees.x * kDegToRad, degrees.y * kDegToRad, degrees.z * kDegToRad };
            edited = true;
        }
        edit.track();

        if (isOperator) {
            float uniform = tf->scale.x;
            if (ImGui::DragFloat("Scale", &uniform, 0.01f, kMinScale, kMaxScale, "%.3f",
                                 ImGuiSliderFlags_AlwaysClamp)) {
                tf->scale = { uniform, uniform, uniform };
                edited = true;
            }
            edit.track();

            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Operators scale uniformly. A non-uniform scale above a\n"
                                  "rotated child composes to a matrix with shear, which the\n"
                                  "gizmo cannot decompose back into a transform.\n\n"
                                  "Stretch the primitives underneath instead.");
            }
        } else {
            edited |= ImGui::DragFloat3("Scale", &tf->scale.x, 0.01f,
                                        kMinScale, kMaxScale, "%.3f",
                                        ImGuiSliderFlags_AlwaysClamp);
            edit.track();
        }

        if (ImGui::Button("Reset", ImVec2(-1.0f, 0.0f))) {
            tf->position = { 0.0f, 0.0f, 0.0f };
            tf->rotation = { 0.0f, 0.0f, 0.0f };
            tf->scale    = { 1.0f, 1.0f, 1.0f };
            edited = true;

            tf->currentMatrix = tf->getMatrix();
            edit.commitNow();
        }

        if (edited) {
            tf->currentMatrix = tf->getMatrix();
            scene->markDirty();
        }
    }

    void SceneHierarchy::drawMeshSection(entt::entity entity) {
        auto& world = scene->registry();
        const auto* authored = world.try_get<core::MeshAssetComponent>(entity);
#ifdef VOXEL_DX12_ONLY
        const auto* solid = world.try_get<core::VoxelMeshComponent>(entity);
        if (solid || (authored && authored->meshUri.rfind("geometry://",0)==0)) {
            if (!ImGui::CollapsingHeader(solid ? "Mesh Solid" : "Static Mesh",
                                         ImGuiTreeNodeFlags_DefaultOpen)) return;
            const auto* library = world.ctx().find<geometry::Library>();
            const auto asset = solid ? solid->mesh : (library ? library->resolve(authored->meshUri) : nullptr);
            if (!asset || (solid && !asset->solid)) {
                ImGui::TextWrapped("Missing or invalid embedded geometry.");
                return;
            }
            const auto& lo=asset->minimum;
            const auto& hi=asset->maximum;
            ImGui::Text("%zu vertices   %zu triangles",asset->positions.size(),asset->indices.size()/3);
            ImGui::TextDisabled("Local size   %.3g x %.3g x %.3g m",hi.x-lo.x,hi.y-lo.y,hi.z-lo.z);
            if (!asset->source.empty()) ImGui::TextWrapped("%s",asset->source.c_str());
            ImGui::TextDisabled("Embedded asset");
            ImGui::TextWrapped("%s",asset->id.c_str());
            if (ImGui::Button("Export Selected Mesh...")) exportMesh=true;
            return;
        }
#endif
        if (!authored) return;

        if (!ImGui::CollapsingHeader("Mesh", ImGuiTreeNodeFlags_DefaultOpen)) return;

        ImGui::TextDisabled("Asset");
        ImGui::TextWrapped("%s", authored->meshUri.c_str());

        const auto* mesh = scene->registry().try_get<core::MeshComponent>(entity);
        if (mesh && mesh->indexCount != 0) {
            ImGui::TextDisabled("%u indices", mesh->indexCount);
        } else {
            ImGui::TextDisabled("Loading...");
        }

    }

    void SceneHierarchy::drawVoxelRockSection(entt::entity entity) {
        auto* rock = scene->registry().try_get<core::VoxelRockComponent>(entity);
        if (!rock) return;

        if (!ImGui::CollapsingHeader("Voxel Rock", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *rock, "Rock Shape");

        bool edited = false;

        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        edited |= ImGui::SliderFloat("Radius", &rock->radius,
                                     core::kRockRadiusMin, core::kRockRadiusMax, "%.2f m",
                                     kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Base sphere radius in metres, before the entity's scale.");
        }

        edited |= ImGui::SliderFloat("Ridge Amplitude", &rock->ridgeAmplitude,
                                     core::kRockRidgeMin, core::kRockRidgeMax, "%.2f x radius", kClamp);
        edit.track();
        edited |= ImGui::SliderFloat("Noise Frequency", &rock->noiseFrequency,
                                     core::kRockFrequencyMin, core::kRockFrequencyMax, "%.3f cyc/m", kClamp);
        edit.track();
        edited |= ImGui::SliderFloat("Warp Strength", &rock->warpStrength,
                                     core::kRockWarpMin, core::kRockWarpMax, "%.2f m", kClamp);
        edit.track();

        int octaves = static_cast<int>(rock->octaves);
        if (ImGui::SliderInt("Octaves", &octaves,
                             core::kRockOctavesMin, core::kRockOctavesMax, "%d", kClamp)) {
            rock->octaves = static_cast<uint32_t>(octaves);
            edited = true;
        }
        edit.track();

        if (!isCsgNode(entity)) {
            edited |= drawCsgControls(rock->blendMode, rock->blendRadius, rock->layerOrder,
                                      core::kRockBlendMin, core::kRockBlendMax);
            edit.track();
        }

        ImGui::Separator();

        int seed = static_cast<int>(rock->seed);
        if (ImGui::InputInt("Seed", &seed)) {
            rock->seed = static_cast<uint32_t>(seed < 0 ? 0 : seed);
            edited = true;
        }
        edit.track();

        if (ImGui::Button("Randomise", ImVec2(-1.0f, 0.0f))) {
            rock->seed = rock->seed * 1664525u + 1013904223u;
            edited = true;
            edit.commitNow();
        }

        const float reach = std::abs(rock->radius) * (1.0f + std::abs(rock->ridgeAmplitude))
                          + std::abs(rock->warpStrength);
        ImGui::TextDisabled("Reaches %.2f m from centre, before scale.", reach);

        if (edited) {
            scene->markDirty();
        }
    }

    void SceneHierarchy::drawVoxelSphereSection(entt::entity entity) {
        auto* sphere = scene->registry().try_get<core::VoxelSphereComponent>(entity);
        if (!sphere) return;

        if (!ImGui::CollapsingHeader("Voxel Sphere", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *sphere, "Sphere Shape");

        bool edited = false;

        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        edited |= ImGui::SliderFloat("Radius", &sphere->radius,
                                     core::kSphereRadiusMin, core::kSphereRadiusMax, "%.3f m",
                                     kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Exact sphere radius in metres, before the entity's scale.\n"
                              "The surface is |p - c| - r with no displacement of any kind.");
        }

        edited |= ImGui::DragFloat3("Centre Offset", &sphere->centreOffset.x, 0.01f,
                                    -core::kSphereOffsetLimit, core::kSphereOffsetLimit,
                                    "%.3f m", kClamp);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Centre in local metres, applied before the transform.\n"
                              "Use it to park the surface across a chunk plane on purpose.");
        }

        if (!isCsgNode(entity)) {
            edited |= drawCsgControls(sphere->blendMode, sphere->blendRadius, sphere->layerOrder,
                                      core::kSphereBlendMin, core::kSphereBlendMax);
            edit.track();
        }

        ImGui::TextDisabled("Reaches %.3f m from centre, before scale.", std::abs(sphere->radius));

        if (edited) {
            scene->markDirty();
        }
    }

    bool SceneHierarchy::drawCsgControls(core::VoxelBlendMode& blendMode,
                                         float& blendRadius,
                                         int32_t& layerOrder,
                                         float smoothMin,
                                         float smoothMax) {
        bool edited = false;

        const bool isNode = scene->hasSelection()
                         && scene->registry().all_of<core::VoxelNodeComponent>(scene->selection());

        if (isNode) {
            ImGui::TextDisabled("Operator and order come from the CSG tree.");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("This shape is an operand. Which operator combines it, how wide\n"
                                  "the fillet is, and when it evaluates are properties of the node\n"
                                  "above it -- edit them there, or on the root join if this shape\n"
                                  "is itself a root.");
            }
        }

        ImGui::BeginDisabled(isNode);

        int current = static_cast<int>(blendMode);
        if (ImGui::Combo("Blend Mode", &current,
                         core::kVoxelBlendModeNames,
                         static_cast<int>(core::VoxelBlendMode::Count))) {
            blendMode = core::toVoxelBlendMode(static_cast<uint32_t>(current));
            edited = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("How this shape combines with the density already there.\n"
                              "Union adds, Subtract carves, Intersect keeps only the overlap.\n"
                              "Intersect clears everything the shape does not cover, within\n"
                              "the chunks it reaches.");
        }

        const bool smooth = core::voxelBlendModeIsSmooth(blendMode);

        ImGui::BeginDisabled(!smooth);
        edited |= ImGui::SliderFloat("Smoothing", &blendRadius, smoothMin, smoothMax,
                                     "%.2f m", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();

        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip(smooth
                ? "Fillet width where this shape meets the surface beneath it."
                : "Only read by the Smooth blend modes. The value is kept, not\n"
                  "cleared, so switching back to Smooth restores it.");
        }

        edited |= ImGui::DragInt("Stack Order", &layerOrder, 0.1f, -999, 999);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Lower evaluates FIRST, so a higher number carves into\n"
                              "what is below it. CSG is order-dependent: a cave cut\n"
                              "before a boulder is unioned is a solid boulder.\n\n"
                              "Ties break on the entity's stable id, so two shapes at\n"
                              "the same order still evaluate the same way every run.");
        }

        ImGui::EndDisabled();

        return isNode ? false : edited;
    }

    void SceneHierarchy::drawVoxelCaveSection(entt::entity entity) {
        auto* cave = scene->registry().try_get<core::VoxelCaveComponent>(entity);
        if (!cave) return;

        if (!ImGui::CollapsingHeader("Voxel Cave", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *cave, "Cave Shape");

        bool edited = false;
        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        edited |= ImGui::SliderFloat("Radius", &cave->radius,
                                     core::kCaveRadiusMin, core::kCaveRadiusMax, "%.3f m",
                                     kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Void radius in metres, before the entity's scale.\n"
                              "A non-uniform scale stretches it into a tunnel.");
        }

        edited |= ImGui::DragFloat3("Centre Offset", &cave->centreOffset.x, 0.01f,
                                    -core::kCaveOffsetLimit, core::kCaveOffsetLimit,
                                    "%.3f m", kClamp);
        edit.track();

        if (!isCsgNode(entity)) {
            edited |= drawCsgControls(cave->blendMode, cave->blendRadius, cave->layerOrder,
                                      core::kCaveBlendMin, core::kCaveBlendMax);
            edit.track();
        }

        ImGui::TextDisabled("Promotes the macro-chunks its bounds cover to 3D voxels.");

        if (edited) {
            scene->markDirty();
        }
    }

    void SceneHierarchy::drawVoxelNodeSection(entt::entity entity) {
        auto* node = scene->registry().try_get<core::VoxelNodeComponent>(entity);
        if (!node) return;

        if (!ImGui::CollapsingHeader("CSG Node", kProceduralEditor ? 0 : ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *node, "CSG Node");
        bool edited = false;

        edited |= ImGui::Checkbox("Enabled", &node->enabled);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Mutes this node and its whole subtree. A muted node compiles\n"
                              "to empty space, so hiding a branch costs nothing at all.");
        }

        if (!scene->registry().any_of<core::VoxelLayerComponent, core::VoxelSplineComponent>(entity)) {
            edited |= ImGui::Checkbox("Profile only", &node->profileOnly);
            edit.track();
            ImGui::SetItemTooltip("Keep this subtree available for spline slices without adding terrain geometry.");
        }

        const uint64_t uuid = scene->uuidOf(entity);

        if (csgTree) {
            if (const compute::svo::CsgNode* resolved = csgTree->find(uuid)) {
                ImGui::Spacing();
                ImGui::TextDisabled("Derived");
                ImGui::TextDisabled("Depth %d, %s", resolved->depth,
                                    resolved->parent == 0 ? "root" :
                                    (resolved->slot == 0 ? "in slot A" : "in slot B"));

                const auto solid = csgTree->solidBounds(uuid);
                if (solid.isEmpty()) {
                    ImGui::TextDisabled("Bounds: empty (compiles to nothing)");
                } else {
                    ImGui::TextDisabled("Bounds: %.1f x %.1f x %.1f m",
                                        solid.max.x - solid.min.x,
                                        solid.max.y - solid.min.y,
                                        solid.max.z - solid.min.z);
                }

                const auto influence = csgTree->influenceBounds(uuid);
                if (!influence.isEmpty() && !solid.isEmpty()) {
                    const float reach = solid.min.x - influence.min.x;
                    if (reach > 0.0f) {
                        ImGui::TextDisabled("Influence reaches %.2f m further (smooth join)", reach);
                    }
                }
            }
        }

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelOperatorSection(entt::entity entity) {
        auto* op = scene->registry().try_get<core::VoxelOperatorComponent>(entity);
        if (!op) return;

        if (!ImGui::CollapsingHeader("CSG Operator", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *op, "CSG Operator");
        bool edited = false;

        int current = static_cast<int>(op->op);
        if (ImGui::Combo("Operator", &current,
                         core::kVoxelBlendModeNames,
                         static_cast<int>(core::VoxelBlendMode::Count))) {
            op->op = core::toVoxelBlendMode(static_cast<uint32_t>(current));
            edit.commitNow();
            edited = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("How the two operands combine. Order matters for Subtract:\n"
                              "A is what is carved, B is what carves it.");
        }

        const bool smooth = core::voxelBlendModeIsSmooth(op->op);

        ImGui::BeginDisabled(!smooth);
        edited |= ImGui::SliderFloat("Smoothing", &op->blendRadius, 0.0f, 8.0f,
                                     "%.2f m", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();
        edit.track();

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip(smooth
                ? "Fillet width where the two operands meet. It lives on the JOIN\n"
                  "rather than on either shape, because two shapes cannot disagree\n"
                  "about how wide the blend between them is.\n\n"
                  "It also widens both operands' influence boxes by this much, so a\n"
                  "large value costs chunks."
                : "Only read by the Smooth operators. The value is kept, not cleared.");
        }

        ImGui::Spacing();
        ImGui::TextDisabled("Operands");

        const auto slotLabel = [&](uint64_t operand) -> std::string {
            if (operand == 0) return "(empty)";

            const entt::entity child = scene->findByUUID(operand);
            return (child == entt::null) ? "(missing)" : scene->displayName(child);
        };

        ImGui::TextDisabled("A: %s", slotLabel(op->operandA).c_str());
        ImGui::TextDisabled("B: %s", slotLabel(op->operandB).c_str());

        if (op->operandA == 0 || op->operandB == 0) {
            ImGui::TextDisabled("An empty operand compiles as empty space.");
        }

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelPrimitiveSection(entt::entity entity) {
        auto* primitive = scene->registry().try_get<core::VoxelPrimitiveComponent>(entity);
        if (!primitive || primitive->kind == core::VoxelPrimitiveKind::Mesh) return;

        if (!ImGui::CollapsingHeader("CSG Primitive", kProceduralEditor ? 0 : ImGuiTreeNodeFlags_DefaultOpen)) return;

        ImGui::TextDisabled("Shape: %s", primitiveKindName(primitive->kind));
        ImGui::TextWrapped("A leaf may be scaled non-uniformly -- stretching a sphere into a "
                           "tunnel is how the engine has always authored one. Only operators "
                           "are constrained to uniform scale.");
    }

    void SceneHierarchy::drawProceduralLayerSection(entt::entity entity) {
        auto* layer = scene->registry().try_get<core::ProceduralLayerComponent>(entity);
        if (!layer) return;

        if (!ImGui::CollapsingHeader("Procedural Layer", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *layer, "Procedural Layer");
        bool edited = false;

        int current = static_cast<int>(layer->blendMode);
        if (ImGui::Combo("Blend", &current,
                         core::kVoxelBlendModeNames,
                         static_cast<int>(core::VoxelBlendMode::Count))) {
            layer->blendMode = core::toVoxelBlendMode(static_cast<uint32_t>(current));
            edit.commitNow();
            edited = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("How everything in this layer meets the world beneath it.\n\n"
                              "Subtract makes the whole layer a carve -- the natural thing\n"
                              "to want from a cave system, and the reason this lives on the\n"
                              "layer rather than on each shape inside it.");
        }

        const bool smooth = core::voxelBlendModeIsSmooth(layer->blendMode);

        ImGui::BeginDisabled(!smooth);
        edited |= ImGui::SliderFloat("Smoothing", &layer->blendRadius, 0.0f, 8.0f,
                                     "%.2f m", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();
        edit.track();

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip(smooth
                ? "Fillet width where this layer meets what is beneath it.\n\n"
                  "It widens the layer's influence box by this much, so a large\n"
                  "value costs chunks."
                : "Only read by the Smooth modes. The value is kept, not cleared.");
        }

        edited |= ImGui::DragInt("Order", &layer->layerOrder, 0.1f);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Lower composites first. Subtract and Intersect are\n"
                              "order-dependent -- which layer carves which is exactly\n"
                              "this number -- so it is authored rather than left to the\n"
                              "entity ids.\n\n"
                              "The base canvas is beneath every value, including this one.");
        }

        ImGui::Spacing();
        ImGui::TextDisabled("Content");

        if (layer->content == 0) {
            ImGui::TextDisabled("(empty -- this layer compiles to nothing)");
        } else {
            const entt::entity child = scene->findByUUID(layer->content);
            ImGui::TextDisabled("%s", child == entt::null ? "(missing)"
                                                          : scene->displayName(child).c_str());
        }

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelLayerStorage(entt::entity entity) {
        if (!context || !context->queryVoxelLayerStorage || !scene) return;

        const auto* id = scene->registry().try_get<core::UUIDComponent>(entity);
        if (!id || id->value == 0) return;

        const core::EngineContext::VoxelLayerStorageReport report =
            context->queryVoxelLayerStorage(id->value);

        ImGui::Spacing();
        ImGui::TextDisabled("Storage");

        if (!report.known) {
            ImGui::TextDisabled("(no density registered -- nothing has been baked into "
                                "this layer in this session)");
            return;
        }

        const double storedMiB = report.storedBytes / (1024.0 * 1024.0);
        const double rawMiB    = report.rawBytes / (1024.0 * 1024.0);

        if (!report.compressed) {
            // Raw is the baseline the ratio is measured against, so it has no ratio of its
            // own. Saying "100%" would read as a codec that achieved nothing.
            ImGui::ProgressBar(1.0f, ImVec2(-FLT_MIN, 0.0f), "Uncompressed");
            ImGui::TextDisabled("%.2f MiB over %llu chunk(s), stored raw.",
                                storedMiB, (unsigned long long)report.chunks);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("This layer was baked with 'Compress the baked density'\n"
                                  "off, so every page is a dense array of one byte per voxel\n"
                                  "-- a fixed %u B per chunk whatever is in it.",
                                  static_cast<unsigned>(compute::svo::SVO_PAGE_VOXELS));
            }
            return;
        }

        const float ratio = report.ratio();

        char overlay[64];
        std::snprintf(overlay, sizeof(overlay), "Comp: %.0f%%", ratio * 100.0f);

        ImGui::ProgressBar(std::min(ratio, 1.0f), ImVec2(-FLT_MIN, 0.0f), overlay);

        ImGui::TextDisabled("%.2f MiB of %.2f MiB raw, over %llu chunk(s).",
                            storedMiB, rawMiB, (unsigned long long)report.chunks);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Encoded size as a percentage of what the same chunks would\n"
                              "cost stored raw (%u B per chunk plus its TOC entry). Lower\n"
                              "is better; the bar filling up means the codec is finding\n"
                              "little to remove, which is what solid noisy rock looks like.\n\n"
                              "This is the encoder's answer, not the dialog's estimate.",
                              static_cast<unsigned>(compute::svo::SVO_PAGE_VOXELS));
        }

        if (report.fileBacked) {
            ImGui::TextDisabled("Backed by a .voxel sidecar; sectors fault in by radius.");
        }
    }

    void SceneHierarchy::drawVoxelLayerSection(entt::entity entity) {
        auto* layer = scene->registry().try_get<core::VoxelLayerComponent>(entity);
        if (!layer) return;

        if (!ImGui::CollapsingHeader("Voxel Layer", ImGuiTreeNodeFlags_DefaultOpen)) return;

        ImGui::TextColored(ImVec4(0.55f, 0.72f, 0.95f, 1.0f), "Base Canvas");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("The bottom of the world. It has no blend mode because there\n"
                              "is nothing beneath it to blend with -- procedural layers\n"
                              "composite on top of this.");
        }

        const size_t source = static_cast<size_t>(layer->source);
        ImGui::TextDisabled("Source: %s",
                            source < static_cast<size_t>(core::VoxelLayerSource::Count)
                                ? core::kVoxelLayerSourceNames[source] : "unknown");

        if (layer->source == core::VoxelLayerSource::Canvas) {
            ImGui::TextWrapped("The terrain canvas as a node in the tree. It samples the "
                               "heightfield rather than stored voxels, so it has no memory "
                               "cost of its own and no transform -- moving the ground means "
                               "editing the canvas, not this entity.");
            ImGui::Spacing();
            ImGui::TextWrapped("Disable it to turn the terrain off. Put it in an operator's B "
                               "slot under a Subtract to bite the ground out of a shape.");
            return;
        }

        ImGui::TextDisabled("Band: %.3f m", layer->bandMetres);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("The layer's own quantisation half-width, chosen when it was\n"
                              "frozen. A wider band trades near-surface precision for reach,\n"
                              "which is what a parent smooth operator needs -- and the\n"
                              "near-surface precision that matters is the mesher's, which\n"
                              "reads the composited field rather than this layer.");
        }

        ImGui::TextDisabled("LOD mask: 0x%X", layer->lodMask);
        ImGui::TextDisabled("Content generation: %llu",
                            static_cast<unsigned long long>(layer->contentGeneration));

        drawVoxelLayerStorage(entity);

        ImGui::Spacing();
        ImGui::TextWrapped("A frozen layer is world-locked: freezing collapses the transform "
                           "into the data. Moving it means re-freezing from the source subtree.");
    }

    void SceneHierarchy::drawVoxelBoxSection(entt::entity entity) {
        auto* box = scene->registry().try_get<core::VoxelBoxComponent>(entity);
        if (!box) return;

        if (!ImGui::CollapsingHeader("Voxel Box", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *box, "Box Shape");
        bool edited = false;
        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        edited |= ImGui::DragFloat3("Extents", &box->extents.x, 0.05f,
                                    core::kBoxExtentMin, core::kBoxExtentMax, "%.3f m", kClamp);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Full dimensions in local metres before scaling.");
        }

        edited |= ImGui::SliderFloat("Corner Radius", &box->cornerRadius,
                                     core::kBoxCornerMin, core::kBoxCornerMax, "%.2f m", kClamp);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Rounds the edges inside the specified dimensions.");
        }

        edited |= ImGui::DragFloat3("Centre Offset", &box->centreOffset.x, 0.01f,
                                    -core::kPrimitiveOffsetLimit, core::kPrimitiveOffsetLimit,
                                    "%.3f m", kClamp);
        edit.track();

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelCylinderSection(entt::entity entity) {
        auto* cylinder = scene->registry().try_get<core::VoxelCylinderComponent>(entity);
        if (!cylinder) return;

        if (!ImGui::CollapsingHeader("Voxel Cylinder", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *cylinder, "Cylinder Shape");
        bool edited = false;
        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        edited |= ImGui::SliderFloat("Radius", &cylinder->radius,
                                     core::kCylinderRadiusMin, core::kCylinderRadiusMax,
                                     "%.3f m", kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();

        edited |= ImGui::SliderFloat("Height", &cylinder->height,
                                     core::kCylinderHeightMin, core::kCylinderHeightMax,
                                     "%.3f m", kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Full length along local Y. Rotate the entity to lay it on its side.");
        }

        edited |= ImGui::SliderFloat("Corner Radius", &cylinder->cornerRadius, 0.0f, 25.0f,
                                     "%.2f m", kClamp);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Rounds the rim where the cap meets the wall.");
        }

        edited |= ImGui::DragFloat3("Centre Offset", &cylinder->centreOffset.x, 0.01f,
                                    -core::kPrimitiveOffsetLimit, core::kPrimitiveOffsetLimit,
                                    "%.3f m", kClamp);
        edit.track();

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelProfileSection(entt::entity entity) {
        auto& world = scene->registry();
        constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
        bool edited = false;
        if (auto* cone = world.try_get<core::VoxelConeComponent>(entity)) {
            if (!ImGui::CollapsingHeader("Cone profile", ImGuiTreeNodeFlags_DefaultOpen)) return;
            auto edit = undo->trackComponent(entity, *cone, "Cone profile");
            ImGui::TextWrapped("Radii at the two ends of the local Y axis. Set either end to zero for a point.");
            edited |= ImGui::DragFloat("Lower radius", &cone->lowerRadius, .025f,
                cone->upperRadius > 0 ? 0.f : core::kCylinderRadiusMin, core::kCylinderRadiusMax, "%.3f m", clamp);
            edit.track();
            edited |= ImGui::DragFloat("Upper radius", &cone->upperRadius, .025f,
                cone->lowerRadius > 0 ? 0.f : core::kCylinderRadiusMin, core::kCylinderRadiusMax, "%.3f m", clamp);
            edit.track();
            edited |= ImGui::DragFloat("Height", &cone->height, .05f,
                core::kCylinderHeightMin, core::kCylinderHeightMax, "%.3f m", clamp);
            edit.track();
            if (ImGui::Button("Swap ends") && cone->lowerRadius != cone->upperRadius) {
                std::swap(cone->lowerRadius, cone->upperRadius);
                edit.commitNow();
                edited = true;
            }
            edited |= ImGui::DragFloat3("Centre offset", &cone->centreOffset.x, .01f,
                -core::kPrimitiveOffsetLimit, core::kPrimitiveOffsetLimit, "%.3f m", clamp);
            edit.track();
        } else if (auto* torus = world.try_get<core::VoxelTorusComponent>(entity)) {
            if (!ImGui::CollapsingHeader("Torus profile", ImGuiTreeNodeFlags_DefaultOpen)) return;
            auto edit = undo->trackComponent(entity, *torus, "Torus profile");
            edited |= ImGui::DragFloat("Ring radius", &torus->majorRadius, .05f,
                torus->minorRadius + .01f, core::kCylinderRadiusMax, "%.3f m", clamp);
            edit.track();
            edited |= ImGui::DragFloat("Tube radius", &torus->minorRadius, .025f,
                core::kCylinderRadiusMin, torus->majorRadius - .01f, "%.3f m", clamp);
            edit.track();
            edited |= ImGui::DragFloat3("Centre offset", &torus->centreOffset.x, .01f,
                -core::kPrimitiveOffsetLimit, core::kPrimitiveOffsetLimit, "%.3f m", clamp);
            edit.track();
        }
        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawVoxelCapsuleSection(entt::entity entity) {
        auto* capsule = scene->registry().try_get<core::VoxelCapsuleComponent>(entity);
        if (!capsule) return;

        if (!ImGui::CollapsingHeader("Voxel Capsule", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *capsule, "Capsule Shape");
        bool edited = false;
        constexpr ImGuiSliderFlags kClamp = ImGuiSliderFlags_AlwaysClamp;

        edited |= ImGui::SliderFloat("Radius", &capsule->radius,
                                     core::kCapsuleRadiusMin, core::kCapsuleRadiusMax,
                                     "%.3f m", kClamp | ImGuiSliderFlags_Logarithmic);
        edit.track();

        edited |= ImGui::SliderFloat("Height", &capsule->height,
                                     core::kCapsuleHeightMin, core::kCapsuleHeightMax,
                                     "%.3f m", kClamp);
        edit.track();
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Length between cap centres. Zero produces a sphere.");
        }

        edited |= ImGui::DragFloat3("Centre Offset", &capsule->centreOffset.x, 0.01f,
                                    -core::kPrimitiveOffsetLimit, core::kPrimitiveOffsetLimit,
                                    "%.3f m", kClamp);
        edit.track();

        if (edited) scene->markDirty();
    }

    void SceneHierarchy::drawMaterialSection(entt::entity entity) {
        entt::registry& world = scene->registry();
        auto* component = world.try_get<core::MaterialAssetComponent>(entity);

        if (!component) {
            if (ImGui::Button("Add Material", ImVec2(-1.0f, 0.0f))) {
                world.emplace<core::MaterialAssetComponent>(entity, core::MaterialAssetComponent{});
                scene->markDirty();
            }
            return;
        }

        if (!ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) return;

        const bool referencesAsset = !component->materialUri.empty();

        ImGui::TextDisabled("Source");

        const std::string sourceLabel = referencesAsset
                                      ? shortenUri(component->materialUri)
                                      : std::string("Inline (this entity only)");

        ImGui::Button(sourceLabel.c_str(), ImVec2(-1.0f, 0.0f));

        if (ImGui::BeginDragDropTarget()) {
            const std::string dropped = acceptAssetPayload();
            if (!dropped.empty()) {
                if (hasExtension(dropped, ".mat")) {
                    component->materialUri = dropped;
                    if (materials) materials->requestTextures(*component);
                    scene->markDirty();
                } else {
                    if (referencesAsset && materials) {
                        component->inlineMaterial = materials->resolve(*component);
                        component->materialUri.clear();
                    }
                    component->inlineMaterial.albedoUri = dropped;
                    if (assets) assets->loadTextureAsync(dropped);
                    scene->markDirty();
                }
            }
            ImGui::EndDragDropTarget();
        }

        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s\n\nDrop a .mat here to use it, or a texture to set the base colour map.",
                              referencesAsset ? component->materialUri.c_str()
                                              : "This entity owns its material outright.");
        }

        core::MaterialAsset* material = &component->inlineMaterial;
        if (referencesAsset && materials) {
            if (core::MaterialAsset* shared = materials->edit(component->materialUri)) {
                material = shared;
            } else {
                ImGui::TextColored(ImVec4(0.86f, 0.36f, 0.34f, 1.0f),
                                   "Material file could not be read.");
            }
        }

        if (referencesAsset) {
            if (ImGui::Button("Detach")) {
                component->inlineMaterial = *material;
                component->materialUri.clear();
                scene->markDirty();

                material = &component->inlineMaterial;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Copy these values onto this entity so they can be edited "
                                  "without changing every other user of the asset.");
            }

            ImGui::SameLine();
            if (ImGui::Button("Save Asset") && materials) {
                if (materials->save(component->materialUri, *material)) {
                    LOG_INFO("[Editor] Saved material '{}'.", component->materialUri);
                }
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Write the values below back to the .mat file. "
                                  "Until then they are only in memory.");
            }
        }

        ImGui::Spacing();

        const bool trackUndo = !referencesAsset;
        auto edit = undo->trackComponent(entity, *component, "Material");
        const auto trackIfInline = [&]() { if (trackUndo) edit.track(); };

        ImGui::TextDisabled("Maps");

        bool edited = false;
        edited |= drawTextureSlot("Albedo", material->albedoUri,
                                  "Base colour. Multiplied by the tint below.");
        edited |= drawTextureSlot("Normal", material->normalUri,
                                  "Tangent-space normal map.");
        edited |= drawTextureSlot("Emission", material->emissiveUri,
                                  "Multiplied by the emissive color.");
        edited |= drawTextureSlot("Metal-Rough", material->roughnessUri,
                                  "One packed map feeding both scalars. Which channel each of "
                                  "them reads is set below -- glTF packs roughness in G and "
                                  "metallic in B, an ORM map adds occlusion in R.");

        ImGui::BeginDisabled(material->roughnessUri.empty());
        ImGui::Indent();

        edited |= drawChannelCombo("Roughness channel", material->roughnessChannel,
                                   "Channel of the packed map multiplied into Roughness below. "
                                   "G for a glTF metallic-roughness map.");
        trackIfInline();
        edited |= drawChannelCombo("Metallic channel", material->metallicChannel,
                                   "Channel of the packed map multiplied into Metallic below. "
                                   "B for a glTF metallic-roughness map.");
        trackIfInline();

        ImGui::Unindent();
        ImGui::EndDisabled();

        ImGui::Spacing();

        ImGui::TextDisabled("Factors");

        edited |= ImGui::ColorEdit4("Base colour", &material->baseColor.x);
        trackIfInline();
        edited |= ImGui::ColorEdit3("Emissive", &material->emissive.x);
        trackIfInline();
        edited |= ImGui::SliderFloat("Roughness", &material->roughness, 0.0f, 1.0f, "%.2f");
        trackIfInline();
        edited |= ImGui::SliderFloat("Metallic",  &material->metallic,  0.0f, 1.0f, "%.2f");
        trackIfInline();

        if (edited) {
            if (!referencesAsset) scene->markDirty();
        }
    }

    bool SceneHierarchy::drawTextureSlot(const char* label, std::string& uri, const char* tooltip) {
        ImGui::PushID(label);

        bool changed = false;

        const float clearWidth = ImGui::GetFrameHeight();
        const float spacing    = ImGui::GetStyle().ItemInnerSpacing.x;

        const std::string value = uri.empty() ? std::string("Drop a texture") : shortenUri(uri);
        ImGui::Button(value.c_str(), ImVec2(-(clearWidth + spacing), 0.0f));

        if (ImGui::BeginDragDropTarget()) {
            const std::string dropped = acceptAssetPayload();

            if (!dropped.empty() && !hasExtension(dropped, ".mat")) {
                uri = dropped;
                if (assets) assets->loadTextureAsync(uri);
                changed = true;
            }
            ImGui::EndDragDropTarget();
        }

        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s\n\n%s", tooltip, uri.empty() ? "(none)" : uri.c_str());
        }

        ImGui::SameLine(0.0f, spacing);
        ImGui::BeginDisabled(uri.empty());
        if (ImGui::Button("x", ImVec2(clearWidth, 0.0f))) {
            uri.clear();
            changed = true;
        }
        ImGui::EndDisabled();

        ImGui::SameLine(0.0f, spacing);
        ImGui::TextUnformatted(label);

        ImGui::PopID();
        return changed;
    }

    bool SceneHierarchy::drawChannelCombo(const char* label, core::TextureChannel& channel,
                                          const char* tooltip) {
        ImGui::PushID(label);

        const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;
        ImGui::SetNextItemWidth(ImGui::GetFrameHeight() * 2.5f);

        int current = static_cast<int>(channel);
        bool changed = false;

        if (ImGui::Combo("##channel", &current,
                         core::kTextureChannelNames,
                         static_cast<int>(std::size(core::kTextureChannelNames)))) {
            channel = core::toTextureChannel(static_cast<uint32_t>(current));
            changed = true;
        }

        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("%s", tooltip);
        }

        ImGui::SameLine(0.0f, spacing);
        ImGui::TextUnformatted(label);

        ImGui::PopID();
        return changed;
    }

    void SceneHierarchy::drawRigidBodySection(entt::entity entity) {
        entt::registry& world = scene->registry();
        auto* body = world.try_get<core::RigidBodyComponent>(entity);

        if (!body) {
            if (ImGui::Button("Add Rigid Body", ImVec2(-1.0f, 0.0f))) {
                const core::RigidBodyComponent added{};
                world.emplace<core::RigidBodyComponent>(entity, added);
                scene->markDirty();

                if (undo) undo->recordAddition<core::RigidBodyComponent>(entity, added, "Add Rigid Body");
            }
            return;
        }

        if (!ImGui::CollapsingHeader("Rigid Body", ImGuiTreeNodeFlags_DefaultOpen)) return;

        auto edit = undo->trackComponent(entity, *body, "Rigid Body");
        bool edited = false;

        const char* shapeNames[] = { "Box", "Sphere", "Capsule" };
        int shape = static_cast<int>(body->shape);
        if (ImGui::Combo("Shape", &shape, shapeNames, IM_ARRAYSIZE(shapeNames))) {
            body->shape = static_cast<core::ColliderShape>(shape);
            edited = true;
        }
        edit.track();

        edited |= ImGui::Checkbox("Static", &body->isStatic);
        edit.track();
        ImGui::SameLine();
        edited |= ImGui::Checkbox("Fit to mesh", &body->autoFitCollider);
        edit.track();

        ImGui::BeginDisabled(body->autoFitCollider);
        switch (body->shape) {
        case core::ColliderShape::Box:
            edited |= ImGui::DragFloat3("Half extents", &body->halfExtents.x, 0.01f, 0.001f, 1000.0f, "%.3f");
            edit.track();
            break;
        case core::ColliderShape::Sphere:
            edited |= ImGui::DragFloat("Radius", &body->radius, 0.01f, 0.001f, 1000.0f, "%.3f");
            edit.track();
            break;
        case core::ColliderShape::Capsule:
            edited |= ImGui::DragFloat("Radius", &body->radius, 0.01f, 0.001f, 1000.0f, "%.3f");
            edit.track();
            edited |= ImGui::DragFloat("Half height", &body->halfHeight, 0.01f, 0.001f, 1000.0f, "%.3f");
            edit.track();
            break;
        }
        ImGui::EndDisabled();

        ImGui::BeginDisabled(body->isStatic);
        edited |= ImGui::DragFloat("Mass", &body->mass, 0.1f, 0.0f, 100000.0f, "%.2f kg");
        edit.track();
        if (body->mass <= 0.0f) {
            ImGui::SameLine();
            ImGui::TextDisabled("(from volume)");
        }
        edited |= ImGui::DragFloat("Gravity factor", &body->gravityFactor, 0.01f, -4.0f, 4.0f, "%.2f");
        edit.track();
        ImGui::EndDisabled();

        edited |= ImGui::SliderFloat("Friction", &body->friction, 0.0f, 1.0f, "%.2f");
        edit.track();
        edited |= ImGui::SliderFloat("Restitution", &body->restitution, 0.0f, 1.0f, "%.2f");
        edit.track();

        ImGui::Spacing();
        if (ImGui::Button("Remove Rigid Body", ImVec2(-1.0f, 0.0f))) {
            if (undo) {
                undo->recordRemoval<core::RigidBodyComponent>(entity, *body, "Remove Rigid Body");
            }

            world.remove<core::RigidBodyComponent>(entity);
            edited = true;
        }

        if (edited) scene->markDirty();
    }
}
