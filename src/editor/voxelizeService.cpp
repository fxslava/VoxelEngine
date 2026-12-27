#include "editor/voxelizeService.h"

#include "editor/commands/editorUndo.h"
#include "editor/editorScene.h"
#include "editor/editorUI.h"
#include "editor/proceduralBake.h"
#include "editor/terrainPanel.h"

#include <future>
#include <unordered_set>
#include <imgui_internal.h>
#include "editor/panels/viewportPanel.h"
#ifdef VOXEL_DX12_ONLY
#include "editor/dx12EditorWorld.h"
#else
#include "editor/editorVoxelWorld.h"
#endif

#include "core/logger.h"
#include "scene/uuid.h"

#include <string>

namespace {
    // A terrain-only undo must not expose both a live expression and its bake.
    // The transaction's unique layer id pairs these two undo histories in memory.
    struct BakeCommand final : editor::IEditorCommand {
        uint64_t layer = 0, source = 0;
        std::vector<std::unique_ptr<editor::EntityLifetimeCommand>> removals;
        const char* name() const override { return "Bake to Voxel Layer"; }
        uint64_t targetUuid() const override { return source; }
        bool retryable() const override { return true; }

        bool capture(editor::EditorScene& doc,uint64_t root,uint64_t target) {
            layer = target;
            if (!source) source = root;
            auto plan = doc.planCsgDeletion(doc.findByUUID(root));
            if (plan.slotHolder != entt::null || plan.entities.empty()) return false;
            using Lifetime = editor::EntityLifetimeCommand;
            for (auto e : plan.entities) {
                auto step = Lifetime::capture(name(),Lifetime::Sense::Destroy,doc,e);
                if (!step) return false;
                removals.emplace_back(std::move(step));
            }
            return true;
        }

        void remove(editor::EditorScene& doc) {
            editor::CommandContext ctx{&doc};
            for (auto& step : removals) step->apply(ctx);
        }

        bool apply(editor::CommandContext& ctx) override {
            auto edits = editor::editsOf(ctx.scene->registry());
            if (!edits || !edits->terrain().redo(layer)) {
                ctx.scene->setDiagnostic("Cannot redo bake after a conflicting terrain change.");
                return false;
            }
            remove(*ctx.scene);
            return true;
        }

        bool revert(editor::CommandContext& ctx) override {
            auto edits = editor::editsOf(ctx.scene->registry());
            if (!edits || !edits->terrain().undo(layer)) {
                ctx.scene->setDiagnostic("Undo later terrain edits in Sculpt mode before undoing the bake.");
                return false;
            }
            for (auto it=removals.rbegin(); it!=removals.rend(); ++it) {
                if ((*it)->revert(ctx)) continue;
                remove(*ctx.scene);
                edits->terrain().redo(layer);
                return false;
            }
            return true;
        }
    };

    uint64_t firstProceduralLayer(const entt::registry& registry) {
        uint64_t best = 0;
        const auto view = registry.view<const core::ProceduralLayerComponent,
                                        const core::UUIDComponent>();
        for (const entt::entity entity : view) {
            const uint64_t uuid = view.get<const core::UUIDComponent>(entity).value;
            if (uuid != 0 && (best == 0 || uuid < best)) best = uuid;
        }
        return best;
    }
}

namespace editor {
    void VoxelizeService::initialize(EditorScene* sceneDoc, EditorUndo* undoHistory,
                                      VoxelizeWorld* voxelWorld, EditorUI* userInterface,
                                      const VoxelizeAutoStart& autoStartOptions) {
        scene     = sceneDoc;
        history   = undoHistory;
        world     = voxelWorld;
        ui        = userInterface;
        autoStart = autoStartOptions;
    }

    void VoxelizeService::drawLayers() {
        using namespace compute::svo;
        if(!scene || !world || !ui) return;
        if(auto* outliner=ImGui::FindWindowByName("World Outliner");outliner && outliner->DockId)
            ImGui::SetNextWindowDockID(outliner->DockId,ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize({350,420},ImGuiCond_FirstUseEver);
        if(!ImGui::Begin("Voxel Layers")) { ImGui::End(); return; }
        auto provider=editsOf(scene->registry());
        if(!provider) {
            ImGui::TextDisabled("No voxel journal");
            ImGui::End();
            return;
        }
        auto& store=provider->terrain();
        if (cachedProvider.lock()!=provider) {
            cachedProvider=provider;
            selectedLayer=0;
            cachedGeneration=UINT64_MAX;
        }
        const bool busy=scene->fileBusy() || world->voxelizeRunning() || (terrain && terrain->busy());
        ImGui::BeginDisabled(busy);
        auto selected=scene->selectedLayers();
        ImGui::BeginDisabled(selected.empty());
        if(ImGui::Button("Bake selection to voxel layer")) {
            ui->hierarchy().pendingBakeRoots=selected;
            ui->hierarchy().pendingVoxelize=selected.front();
        }
        ImGui::EndDisabled();
        if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Select live objects or groups in the Outliner.\nInclude overlapping earlier operations to preserve order.");
        ImGui::SameLine();
        const bool refresh=ImGui::SmallButton("Refresh");
        if(refresh || (!busy && (store.generation()!=cachedGeneration || store.layerRevision()!=cachedRevision))) {
            cachedGeneration=store.generation();
            cachedRevision=store.layerRevision();
            cachedRows=store.layerList();
        }
        auto change=[&](uint64_t id,const TerrainLayerSettings& next) {
            if(!store.configureLayer(id,next)) scene->setDiagnostic("Finish current edits before changing this layer.");
            else scene->markDirty();
        };
        auto row=[&](uint64_t id,const std::string& label,const char* type,
                     int order,TerrainLayerSettings props,const TerrainBounds& bounds,
                     uint64_t pages,uint64_t payload,uint64_t resident,bool frozen,bool volume) {
            ImGui::PushID(core::uuidToString(id).c_str());
            const bool active=selectedLayer==id;
            ImGui::BeginDisabled(props.locked);
            if(ImGui::Checkbox("##visible",&props.visible)) change(id,props);
            ImGui::SetItemTooltip("Show layer");
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::TextDisabled("%d",order);
            ImGui::SameLine();
            const auto title=(props.name.empty()?label:props.name)+(props.locked?"  [locked]":"");
            if(ImGui::Selectable(title.c_str(),active)) selectedLayer=id;
            ImGui::TextDisabled("    %s",type);
            if(active) {
                ImGui::Indent(12);
                if(ImGui::Checkbox("Lock",&props.locked)) change(id,props);
                ImGui::BeginDisabled(props.locked);
                bool changed=false;
                char name[513]{};
                std::snprintf(name,sizeof(name),"%s",props.name.empty()?label.c_str():props.name.c_str());
                ImGui::SetNextItemWidth(-64);
                if(ImGui::InputText("Name",name,sizeof(name),ImGuiInputTextFlags_EnterReturnsTrue)) {
                    props.name=name;
                    changed=true;
                }
                ImGui::SetItemTooltip("Press Enter to rename");
                ImGui::SetNextItemWidth(-64);
                if(ImGui::InputInt("Order",&order)) {
                    props.order=order;
                    changed=true;
                }
                ImGui::SetItemTooltip("Larger orders compose later within this section.");
                if(changed) change(id,props);
                if(!frozen && terrain) {
                    ImGui::BeginDisabled(!props.visible);
                    if(ImGui::Button("Use for sculpting")) {
                        terrain->selectSculptLayer(volume,id,order);
                        ui->viewportControls().setSculptMode(true);
                    }
                    ImGui::EndDisabled();
                }
                ImGui::EndDisabled();
                ImGui::TextDisabled("%llu %s",static_cast<unsigned long long>(pages),
                                    frozen?"stored pages":"modified L0 pages");
                ImGui::TextDisabled("Payload %.2f MiB   RAM %.2f MiB",payload/1048576.,resident/1048576.);
                ImGui::SetItemTooltip("Live payload across all levels and resident CPU cache at last refresh.\nExcludes journal history, metadata and GPU resources.");
                const auto& lo=bounds.low;
                const auto& hi=bounds.high;
                ImGui::TextDisabled("Min   %.1f  %.1f  %.1f m",lo[0],lo[1],lo[2]);
                ImGui::TextDisabled("Max  %.1f  %.1f  %.1f m",hi[0],hi[1],hi[2]);
                ImGui::TextDisabled("ID  %llu",static_cast<unsigned long long>(id));
                ImGui::Unindent(12);
            }
            ImGui::PopID();
        };
        ImGui::SeparatorText("Editable density");
        if(cachedRows.empty()) ImGui::TextDisabled("No authored pages");
        for(const auto& item:cachedRows) {
            const bool volume=item.kind==TerrainKind::Voxel;
            const auto label=(volume?"Sculpt ":"Heightfield ")+std::to_string(item.id);
            row(item.id,label,volume?(item.settings.baked?"Baked / masked density":"Sculpt / masked density"):
                "Imported heightfield / float32",item.order,item.settings,item.bounds,item.pages,
                item.payloadBytes,item.residentBytes,false,volume);
        }
        if(terrain && (cachedRows.empty() || cachedRows.front().order<INT32_MAX) &&
           ImGui::Button("Sculpt on new top layer")) {
            const int order=cachedRows.empty()?1:cachedRows.front().order+1;
            selectedLayer=core::makeUUID();
            terrain->selectSculptLayer(true,selectedLayer,order);
            ui->viewportControls().setSculptMode(true);
        }
        ImGui::SetItemTooltip("The first stroke creates the layer.");
        auto& registry=scene->registry();
        auto stored=registry.view<core::VoxelLayerComponent,core::UUIDComponent>();
        if(stored.begin()!=stored.end()) ImGui::SeparatorText("Frozen sources");
        const auto g=store.grid();
        const double span=32.*g.pitch;
        for(auto e:stored) {
            const auto id=scene->uuidOf(e);
            auto props=store.layerSettings(id);
#ifdef VOXEL_DX12_ONLY
            const auto layers=dxcompute::Density::sources(registry);
            const auto it=std::find_if(layers.begin(),layers.end(),[&](const auto& a){return a->source->header().uuid==id;});
            if(it==layers.end()) continue;
            const auto& src=*(*it)->source;
            const auto& h=src.header();
            const auto ram=src.stats().resident*VoxelDataProvider::pageBytes;
#else
            const auto* layer=world->storedLayer(id);
            if(!layer || !layer->isFileBacked()) continue;
            const auto& src=layer->file();
            const auto& h=src.header();
            const auto ram=layer->hostBytes();
#endif
            const TerrainBounds bounds{{g.originX+h.minCx*span,g.originY+h.minCy*span,g.originZ+h.minCz*span},
                {g.originX+(1.+h.maxCx)*span,g.originY+(1.+h.maxCy)*span,g.originZ+(1.+h.maxCz)*span}};
            row(id,scene->displayName(e),h.storage==VoxelStorageMode::Raw?"Raw voxels":"Compressed sectors",
                props.order.value_or(h.order),props,bounds,src.chunks(),src.payloadBytes(),ram,true,true);
        }
        ImGui::EndDisabled();
        ImGui::End();
    }

    void VoxelizeService::update(uint64_t frameCount) {
        if (!scene || !world || !ui) return;

        armFromCommandLine(frameCount);

        if (const uint64_t requested = ui->hierarchy().pendingVoxelize) {
            ui->hierarchy().pendingVoxelize = 0;
            selectedRoots=std::move(ui->hierarchy().pendingBakeRoots);
            if (selectedRoots.empty()) selectedRoots.push_back(requested);
            estimateAndConfirm(requested);
        }

        if (const uint64_t confirmed = ui->consumeVoxelizeConfirmed()) {
            begin(confirmed);
        }
    }

    void VoxelizeService::armFromCommandLine(uint64_t frameCount) {
        if (!autoStart.enabled || autoStartFired || frameCount < autoStart.afterFrame) return;
        autoStartFired = true;

        const uint64_t target = autoStart.layerUuid != 0
                              ? autoStart.layerUuid
                              : firstProceduralLayer(scene->registry());
        if (target == 0) {
            LOG_WARN("[Editor] --voxelize-layer: this scene has no procedural layer to voxelize.");
            return;
        }

        LOG_INFO("[Editor] --voxelize-layer: pressing 'Voxelize Procedural Layer' on {:016x} at "
                 "frame {}.", target, frameCount);
        ui->hierarchy().pendingVoxelize = target;
    }

    void VoxelizeService::estimateAndConfirm(uint64_t layerUuid) {
        if (!autoStart.enabled && sampler) {
            ProceduralBake plan;
            std::string reason;
            if (!plan.capture(scene->registry(),selectedRoots,reason)) {
                scene->setDiagnostic(reason);
                return;
            }
            const auto count = plan.candidates();
            ui->openVoxelizeConfirm(layerUuid,count,count*2*compute::svo::VoxelDataProvider::pageBytes);
            return;
        }
        uint64_t pages = 0;
        uint64_t bytes = 0;
        if (!world->estimateVoxelize(scene->registry(), layerUuid, pages, bytes)) {
            LOG_WARN("[Editor] That layer cannot be voxelized: it has no influence inside the "
                     "world, or this world is not paged.");
            return;
        }

        LOG_INFO("[Editor] Voxelize estimate for {:016x}: {} pages, ~{:.1f} MiB.",
                 layerUuid, pages, bytes / (1024.0 * 1024.0));

        if (autoStart.enabled) {
            ui->confirmVoxelizeWithoutPrompting(layerUuid);
        } else {
            ui->openVoxelizeConfirm(layerUuid, pages, bytes);
        }
    }

    void VoxelizeService::begin(uint64_t sourceUuid) {
        const uint64_t voxelizedUuid = core::makeUUID();

        if (!autoStart.enabled && sampler) {
            auto refuse = [this](const std::string& reason) {
                LOG_WARN("[Bake] {}",reason);
                scene->setDiagnostic(reason);
            };
            if (scene->fileBusy() || world->voxelizeRunning() || (terrain && terrain->busy()))
                return refuse("Finish the current operation before baking.");
            ProceduralBake plan;
            std::string reason;
            auto roots=std::move(selectedRoots);
            selectedRoots.clear();
            if (roots.empty()) roots.push_back(sourceUuid);
            if (!plan.capture(scene->registry(),roots,reason)) return refuse(reason);
            auto command = std::make_unique<BakeCommand>();
            for(auto id:plan.roots) {
                for(auto child:plan.tree.subtree(id))
                    if (scene->locked(scene->findByUUID(child))) return refuse("Unlock the selected group before baking.");
                if (!command->capture(*scene,id,voxelizedUuid))
                    return refuse("Could not preserve the live source for Undo.");
            }
            // Transform groups do not appear in the ordered expression list.
            // Retire one only if every direct child was consumed. Leave empty
            // user groups, hidden siblings and partially baked groups intact.
            std::unordered_set<uint64_t> consumed(plan.roots.begin(),plan.roots.end());
            std::unordered_set<uint64_t> touched, retained;
            const auto& nodes=plan.tree.nodes();
            for(auto it=nodes.rbegin();it!=nodes.rend();++it) {
                if(it->isGroup && touched.count(it->uuid) && !retained.count(it->uuid)) {
                    using Lifetime=EntityLifetimeCommand;
                    auto step=Lifetime::capture(command->name(),Lifetime::Sense::Destroy,*scene,it->entity);
                    if(!step) return refuse("Could not preserve the group for Undo.");
                    command->removals.emplace_back(std::move(step));
                    consumed.insert(it->uuid);
                }
                if(it->parent) (consumed.count(it->uuid)?touched:retained).insert(it->parent);
            }
            compute::svo::TerrainProgress progress;
            try {
                auto composed = world->captureBakeSampler(scene->registry(),plan.tree);
                auto base = sampler(false);
                // Keep scene commands and file snapshots behind the same barrier.
                // All GPU readbacks and journal writes run on the private worker.
                auto worker = std::async(std::launch::async,[&] {
                    return plan.run(composed,base,voxelizedUuid,progress);
                });
                if (!worker.get()) return refuse(progress.message);
            } catch (const std::exception& e) {
                return refuse(e.what());
            }
            compute::svo::TerrainLayerSettings info;
            info.baked=true;
            info.name=scene->displayName(scene->findByUUID(plan.roots.front()));
            if (plan.roots.size()>1) info.name+=" + "+std::to_string(plan.roots.size()-1);
            info.name.resize((std::min)(info.name.size(),size_t(500)));
            plan.edits->terrain().configureLayer(voxelizedUuid,info);
            command->remove(*scene);
            history->recordApplied(std::move(command));
            selectedLayer = bakedLayer = voxelizedUuid;
            bakedOrder = plan.order;
            if (terrain) terrain->selectVoxelLayer(bakedLayer,bakedOrder);
            scene->dismissDiagnostic();
            LOG_INFO("[Bake] source {} layer {} order {} fine {} ancestors {}",
                     sourceUuid,bakedLayer,bakedOrder,progress.finePages,progress.ancestors);
            return;
        }
        EditorScene* doc = scene;
        EditorUndo*  undo = history;

        world->beginVoxelize(scene->registry(), sourceUuid, voxelizedUuid,
            [doc, undo](const VoxelizeWorld::VoxelizeOutcome& outcome) {
                entt::registry& registry = doc->registry();

                const entt::entity voxelized = registry.create();
                registry.emplace<core::UUIDComponent>(voxelized,
                                                      core::UUIDComponent{ outcome.voxelizedUuid });

                auto& layerComponent = registry.emplace<core::VoxelLayerComponent>(voxelized);
                layerComponent.source = core::VoxelLayerSource::Frozen;

                const entt::entity source = doc->findByUUID(outcome.sourceUuid);
                const auto* sourceName = (source != entt::null)
                                       ? registry.try_get<core::NameComponent>(source)
                                       : nullptr;
                registry.emplace<core::NameComponent>(
                    voxelized, sourceName ? sourceName->name + " (Voxelized)"
                                      : std::string("Voxelized Layer"));

                if (source == entt::null) {
                    LOG_WARN("[Editor] The layer that was voxelized ({:016x}) is no longer in the "
                             "scene, so there are no primitives to destroy. The voxelized layer "
                             "{:016x} is registered and kept.",
                             outcome.sourceUuid, outcome.voxelizedUuid);
                    doc->markDirty();
                    return;
                }

                undo->recordDestroyTree(source, "Voxelize Procedural Layer");
                doc->markDirty();
            });
    }
}
