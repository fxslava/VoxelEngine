#include "editor/panels/collectionLayout.h"
#include "editor/voxelizeService.h"

#include "editor/commands/editorUndo.h"
#include "editor/editorScene.h"
#include "editor/editorUI.h"
#include "editor/proceduralBake.h"
#include "editor/terrainPanel.h"
#include "editor/sculptTargets.h"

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
    // Every bake gets its own history token, even on a reused destination.
    struct BakeCommand final : editor::IEditorCommand {
        uint64_t owner = 0, source = 0;
        std::vector<std::unique_ptr<editor::EntityLifetimeCommand>> removals;
        const char* name() const override { return "Bake to Voxel Layer"; }
        uint64_t targetUuid() const override { return source; }
        bool retryable() const override { return true; }

        bool capture(editor::EditorScene& doc,uint64_t root,uint64_t target) {
            owner = target;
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
            if (!edits || !edits->terrain().redo(owner)) {
                ctx.scene->setDiagnostic("Cannot redo bake after a conflicting terrain change.");
                return false;
            }
            remove(*ctx.scene);
            return true;
        }

        bool revert(editor::CommandContext& ctx) override {
            auto edits = editor::editsOf(ctx.scene->registry());
            if (!edits || !edits->terrain().undo(owner)) {
                ctx.scene->setDiagnostic("Undo later terrain edits in Sculpt mode before undoing the bake.");
                return false;
            }
            for (auto it=removals.rbegin(); it!=removals.rend(); ++it) {
                if ((*it)->revert(ctx)) continue;
                remove(*ctx.scene);
                edits->terrain().redo(owner);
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
        if(!scene || !world || !ui || !terrain) return;
        auto& viewport=ui->viewportControls();
        auto& workspace=viewport.workspace;
        auto provider=editsOf(scene->registry());
        if(cachedProvider.lock()!=provider) {
            cachedProvider=provider;
            selectedLayer=removeLayer=0;
            bakeTarget=0;
            mergeSelection.clear();
        }
        selectedLayer=workspace.selection.sculpt;
        const bool inspect=viewport.showDetails && workspace.frameDetails==DetailsKind::Sculpt;
        if(!workspace.showLayers && !inspect) return;
        if(!provider) {
            if(workspace.showLayers) {
                if(ImGui::Begin("Sculpt Layers",&workspace.showLayers)) ImGui::TextDisabled("No voxel journal");
                ImGui::End();
            }
            return;
        }
        auto& store=provider->terrain();
        const bool busy=scene->fileBusy() || world->voxelizeRunning() || terrain->busy() ||
            ui->shortcuts().strokeDown() || ui->shortcuts().modalActive();
        terrain->refreshLayers(*scene,refreshRequested);
        if(!busy) refreshRequested=false;
        const auto& rows=terrain->sculptLayers();
        const auto find=[&](uint64_t id)->const TerrainLayerInfo* {
            for(const auto& item:rows) if(item.id==id) return &item;
            return nullptr;
        };
        auto change=[&](uint64_t id,const TerrainLayerSettings& next) {
            if(!store.configureLayer(id,next)) scene->setDiagnostic("Finish current edits before changing this layer.");
            else scene->markDirty();
        };
        auto select=[&](const TerrainLayerInfo& item) {
            selectedLayer=item.id;
            bakeTarget=item.kind==TerrainKind::Voxel ? item.id : 0;
            terrain->selectSculptLayer(item.kind==TerrainKind::Voxel,item.id,item.order);
            workspace.chooseSculpt(selectedLayer);
            scene->clearSelection();
        };
        // Frozen source files contribute to the stack but cannot own strokes.
        std::vector<TerrainLayerInfo> frozen;
        auto& registry=scene->registry();
        auto stored=registry.view<core::VoxelLayerComponent,core::UUIDComponent>();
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
            if(props.name.empty()) props.name=scene->displayName(e);
            frozen.push_back({id,src.chunks(),src.payloadBytes(),ram,TerrainKind::Voxel,props,
                              props.order.value_or(h.order),bounds});
        }

        // Draw even when the outliner is closed or behind another dock tab.
        if(inspect) {
            if(ImGui::Begin("Details",&viewport.showDetails)) {
                const auto* item=find(selectedLayer);
                const bool immutable=!item;
                if(!item) for(const auto& row:frozen) if(row.id==selectedLayer) item=&row;
                if(!item) {
                    if(selectedLayer && selectedLayer==terrain->sculptTarget() && terrain->brushReady())
                        ImGui::TextWrapped("New sculpt layer. Draw the first stroke to create its pages.");
                    else ImGui::TextWrapped("Select a layer in Sculpt Layers. Use terrain Undo to restore a removed layer.");
                } else {
                    ImGui::PushID(core::uuidToString(item->id).c_str());
                    auto props=item->settings;
                    ImGui::SeparatorText(immutable ? "Frozen source" : item->kind==TerrainKind::Height ?
                        "Heightfield" : props.baked ? "Baked density" : "Sculpt layer");
                    ImGui::BeginDisabled(busy);
                    if(ImGui::Checkbox("Locked",&props.locked)) change(item->id,props);
                    ImGui::BeginDisabled(props.locked);
                    ImGui::SameLine();
                    if(ImGui::Checkbox("Visible",&props.visible)) change(item->id,props);
                    char name[513]{};
                    std::snprintf(name,sizeof(name),"%s",layerLabel(*item).c_str());
                    ImGui::PushItemWidth(-68);
                    if(ImGui::InputText("Name",name,sizeof(name),ImGuiInputTextFlags_EnterReturnsTrue)) {
                        props.name=name;
                        change(item->id,props);
                    }
                    ImGui::SetItemTooltip("Press Enter to rename.");
                    int order=item->order;
                    if(ImGui::InputInt("Order",&order,0,0,ImGuiInputTextFlags_EnterReturnsTrue)) {
                        props.order=order;
                        change(item->id,props);
                    }
                    ImGui::SetItemTooltip("Press Enter to apply. Higher orders compose later.");
                    ImGui::PopItemWidth();
                    ImGui::EndDisabled();
                    ImGui::EndDisabled();
                    if(immutable) ImGui::TextWrapped("Read-only geometry. Create a sculpt layer above this source to edit.");
                    ImGui::SeparatorText("Storage");
                    if(!immutable && !busy && ImGui::SmallButton("Refresh statistics")) {
                        // Defer invalidating the vector until this frame releases its row references.
                        refreshRequested=true;
                    }
                    ImGui::Text("%llu %s",static_cast<unsigned long long>(item->pages),
                                immutable?"stored pages":"modified L0 pages");
                    ImGui::Text("Payload %.2f MiB   RAM %.2f MiB",item->payloadBytes/1048576.,item->residentBytes/1048576.);
                    ImGui::SetItemTooltip("All levels and resident CPU cache at last refresh. Excludes GPU and journal history.");
                    const auto& lo=item->bounds.low;
                    const auto& hi=item->bounds.high;
                    ImGui::TextDisabled("Min   %.1f  %.1f  %.1f m",lo[0],lo[1],lo[2]);
                    ImGui::TextDisabled("Max  %.1f  %.1f  %.1f m",hi[0],hi[1],hi[2]);
                    ImGui::TextDisabled("ID  %llu",static_cast<unsigned long long>(item->id));
                    ImGui::PopID();
                }
            }
            ImGui::End();
        }

        if(!workspace.showLayers) return;
        if(auto* outliner=ImGui::FindWindowByName("World Outliner");outliner && outliner->DockId)
            ImGui::SetNextWindowDockID(outliner->DockId,ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize({350,420},ImGuiCond_FirstUseEver);
        if(!ImGui::Begin("Sculpt Layers",&workspace.showLayers)) { ImGui::End(); return; }
        ImGui::BeginDisabled(busy);
        auto activate=[&] {
            workspace.brushes(false,!viewport.isSculptMode() || viewport.isFieldMode());
            viewport.setSculptMode(true);
        };
        ImGui::BeginDisabled(!rows.empty() && rows.front().order==INT32_MAX);
        if(ImGui::Button("+ New")) {
            const int order=rows.empty()?1:std::max(1,rows.front().order+1);
            bakeTarget=selectedLayer=core::makeUUID();
            terrain->selectSculptLayer(true,selectedLayer,order,true);
            workspace.chooseSculpt(selectedLayer);
            scene->clearSelection();
            activate();
        }
        ImGui::SetItemTooltip("Create a new top layer with the first stroke.");
        ImGui::EndDisabled();
        collection::next("Duplicate");
        const auto* active=find(selectedLayer);
        const auto editable=[](const TerrainLayerInfo* row) {
            return row && !row->settings.locked && row->settings.visible;
        };
        ImGui::BeginDisabled(!editable(active));
        if(ImGui::Button("Duplicate")) terrain->modifyLayer(*scene,selectedLayer,true);
        collection::next("Delete");
        bool remove=ImGui::Button("Delete");
        if(remove) removeLayer=selectedLayer;
        ImGui::EndDisabled();
        collection::next("Bake");
        auto selected=scene->selectedLayers();
        ImGui::BeginDisabled(selected.empty());
        if(ImGui::Button("Bake")) {
            ui->hierarchy().pendingBakeRoots=selected;
            ui->hierarchy().pendingVoxelize=selected.front();
        }
        ImGui::EndDisabled();
        if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Bake live objects or groups selected in World Outliner. Include overlapping earlier operations to preserve order.");
        // A bake destination survives choosing a live object in the World
        // Outliner. Terrain masks, frozen sources and height rows never qualify.
        auto* destination=find(bakeTarget);
        const auto label=!bakeTarget ? std::string("Main sculpt layer") :
            destination ? layerLabel(*destination) : std::string("Pending or removed layer");
        ImGui::SetNextItemWidth(-collection::buttonWidth("Bake into"));
        if(ImGui::BeginCombo("Bake into",label.c_str())) {
            if(ImGui::Selectable("Main sculpt layer",!bakeTarget)) bakeTarget=0;
            for(const auto& item:rows) if(item.kind==TerrainKind::Voxel && editable(&item)) {
                ImGui::PushID(core::uuidToString(item.id).c_str());
                if(ImGui::Selectable(layerLabel(item).c_str(),bakeTarget==item.id)) bakeTarget=item.id;
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        auto voxel=[&](const TerrainLayerInfo* item) {
            return editable(item) && item->kind==TerrainKind::Voxel;
        };
        const auto* lower=active && active!=&rows.back() ? active+1 : nullptr;
        ImGui::BeginDisabled(!voxel(active) || !voxel(lower));
        if(ImGui::Button("Merge down")) {
            select(*lower);
            terrain->mergeLayers(*scene,{active->id,lower->id});
        }
        ImGui::EndDisabled();
        if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Merge into the adjacent lower editable voxel layer. Undo in Sculpt mode.");
        collection::next("Merge selected...");
        if(ImGui::Button("Merge selected...")) {
            mergeSelection.clear();
            if(voxel(active)) mergeSelection.push_back(active->id);
            ImGui::OpenPopup("Merge sculpt layers");
        }
        if(ImGui::BeginPopupModal("Merge sculpt layers",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted("Select layers to merge into the lowest checked layer.");
            ImGui::TextDisabled("Include overlapping layers between them. Undo in Sculpt mode.");
            const TerrainLayerInfo* bottom=nullptr;
            std::vector<uint64_t> checked;
            for(const auto& item:rows) if(voxel(&item)) {
                ImGui::PushID(core::uuidToString(item.id).c_str());
                bool include=std::find(mergeSelection.begin(),mergeSelection.end(),item.id)!=mergeSelection.end();
                ImGui::Checkbox(layerLabel(item).c_str(),&include);
                if(include) { checked.push_back(item.id); bottom=&item; }
                ImGui::PopID();
            }
            mergeSelection=std::move(checked);
            ImGui::BeginDisabled(mergeSelection.size()<2);
            if(ImGui::Button("Merge") && bottom) {
                select(*bottom);
                terrain->mergeLayers(*scene,mergeSelection);
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            if(ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
        {
            collection::Body list("Sculpt",rows.size()+frozen.size(),collection::key(selectedLayer));
            if(list) {
                auto row=[&](const TerrainLayerInfo& item,bool immutable) {
                    auto props=item.settings;
                    ImGui::PushID(core::uuidToString(item.id).c_str());
                    ImGui::BeginDisabled(props.locked);
                    if(ImGui::Checkbox("##visible",&props.visible)) change(item.id,props);
                    ImGui::SetItemTooltip("Show layer");
                    ImGui::EndDisabled();
                    ImGui::SameLine();
                    const auto title=layerLabel(item);
                    const collection::Columns columns;
                    if(!immutable && viewport.sculptEnabled() && item.id==terrain->sculptTarget())
                        ImGui::PushStyleColor(ImGuiCol_Text,IM_COL32(255,172,100,255));
                    const bool clicked=ImGui::Selectable(title.c_str(),item.id==selectedLayer,0,{columns.name,0});
                    list.reveal(item.id==selectedLayer,false,item.id,immutable?"Frozen":"Editable");
                    if(!immutable && viewport.sculptEnabled() && item.id==terrain->sculptTarget()) ImGui::PopStyleColor();
                    if(clicked) {
                        if(item.id==selectedLayer) {
                            selectedLayer=0;
                            viewport.clearPrimary();
                        } else if(immutable) {
                            selectedLayer=item.id;
                            workspace.chooseSculpt(selectedLayer);
                            scene->clearSelection();
                        } else select(item);
                    }
                    ImGui::SetItemTooltip("%s\n%s",title.c_str(),immutable?"Frozen geometry. Inspect only.":
                        item.kind==TerrainKind::Height?"Heightfield":"Masked density");
                    if(!immutable && ImGui::BeginPopupContextItem("Layer")) {
                        if(ImGui::MenuItem("Inspect")) select(item);
                        ImGui::BeginDisabled(!editable(&item));
                        if(ImGui::MenuItem("Use for sculpting")) { select(item); activate(); }
                        if(ImGui::MenuItem("Duplicate")) terrain->modifyLayer(*scene,item.id,true);
                        if(ImGui::MenuItem("Delete...")) { removeLayer=item.id; remove=true; }
                        ImGui::EndDisabled();
                        ImGui::EndPopup();
                    }
                    if(columns.locked(props.locked)) change(item.id,props);
                    ImGui::PopID();
                };
                ImGui::SeparatorText("Editable density");
                if(rows.empty()) ImGui::TextDisabled("Draw to create the first layer.");
                for(const auto& item:rows) row(item,false);
                if(!frozen.empty()) ImGui::SeparatorText("Frozen sources");
                for(const auto& item:frozen) row(item,true);
                if(!busy && Workspace::emptyClick()) viewport.clearPrimary();
            }
        }
        if(remove) ImGui::OpenPopup("Delete sculpt layer?");
        if(ImGui::BeginPopupModal("Delete sculpt layer?",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) {
            const auto* victim=find(removeLayer);
            if(victim) ImGui::Text("Delete %s and all its authored pages?",layerLabel(*victim).c_str());
            ImGui::TextDisabled("Use Undo in Sculpt mode to restore this layer.");
            ImGui::BeginDisabled(!editable(victim));
            if(ImGui::Button("Delete")) {
                terrain->modifyLayer(*scene,removeLayer,false);
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            if(ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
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
            auto rows=plan.edits->terrain().layerList();
            const auto destination=bakeTarget && cachedProvider.lock()==plan.edits ?
                bakeTarget : ProceduralBake::mainTarget(rows);
            const auto current=std::find_if(rows.begin(),rows.end(),[&](const auto& item) {
                return item.id==destination;
            });
            if(current!=rows.end() && (current->kind!=compute::svo::TerrainKind::Voxel ||
                current->settings.locked || !current->settings.visible))
                return refuse("Choose an unlocked, visible voxel sculpt layer.");
            if(current==rows.end() && bakeTarget && destination==bakeTarget &&
               (!terrain || terrain->sculptTarget()!=destination || !terrain->pendingVoxelTarget(destination)))
                return refuse("The chosen bake destination was removed. Choose a layer in Sculpt Layers.");
            if(scene->findByUUID(destination)!=entt::null)
                return refuse("The destination collides with a scene object. Choose another sculpt layer.");
            plan.owner=voxelizedUuid;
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
#ifdef VOXEL_DX12_ONLY
                if(!plan.remaining.layerStack().empty()) {
                    plan.verify=world->captureBakeCheck(scene->registry(),plan.remaining);
                    if(!plan.verify) return refuse("Cannot validate the remaining procedural layers.");
                }
#endif
                // Keep scene commands and file snapshots behind the same barrier.
                // All GPU readbacks and journal writes run on the private worker.
                auto worker = std::async(std::launch::async,[&] {
                    return plan.run(composed,base,destination,progress);
                });
                if (!worker.get()) return refuse(progress.message);
            } catch (const std::exception& e) {
                return refuse(e.what());
            }
            auto info=plan.edits->terrain().layerSettings(destination);
            info.baked=true;
            if(!plan.existing && info.name.empty() && destination==2) info.name="Main sculpt layer";
            plan.edits->terrain().configureLayer(destination,info);
            command->remove(*scene);
            history->recordApplied(std::move(command));
            selectedLayer = bakedLayer = destination;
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
