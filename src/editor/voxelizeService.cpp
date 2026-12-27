#include "editor/voxelizeService.h"

#include "editor/commands/editorUndo.h"
#include "editor/editorScene.h"
#include "editor/editorUI.h"
#include "editor/proceduralBake.h"
#include "editor/terrainPanel.h"

#include <future>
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
            source = root;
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

    void VoxelizeService::update(uint64_t frameCount) {
        if (!scene || !world || !ui) return;

        armFromCommandLine(frameCount);

        if (const uint64_t requested = ui->hierarchy().pendingVoxelize) {
            ui->hierarchy().pendingVoxelize = 0;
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
            if (!plan.capture(scene->registry(),layerUuid,reason)) {
                scene->setDiagnostic(reason);
                return;
            }
            const auto count = plan.footprint.totalPages();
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
            if (!plan.capture(scene->registry(),sourceUuid,reason)) return refuse(reason);
            auto command = std::make_unique<BakeCommand>();
            if (!command->capture(*scene,sourceUuid,voxelizedUuid))
                return refuse("Could not preserve the live source for Undo.");
            compute::svo::TerrainProgress progress;
            try {
                auto composed = sampler(true);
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
            command->remove(*scene);
            history->recordApplied(std::move(command));
            bakedLayer = voxelizedUuid;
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
