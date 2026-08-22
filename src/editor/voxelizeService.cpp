#include "editor/voxelizeService.h"

#include "editor/commands/editorUndo.h"
#include "editor/editorScene.h"
#include "editor/editorUI.h"
#include "editor/editorVoxelWorld.h"

#include "core/logger.h"
#include "scene/uuid.h"

#include <string>

namespace {

    /// The first procedural layer in the scene, by uuid, or 0.
    ///
    /// The LOWEST uuid rather than the first entity entt hands back: entt's
    /// iteration order changes when a component is added or a pool is compacted,
    /// so "the first layer" has to be a property of the scene if two runs of the
    /// same fixture are to voxelize the same thing.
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
                                      EditorVoxelWorld* voxelWorld, EditorUI* userInterface,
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

    /// Arms the same `pendingVoxelize` the outliner's menu item sets, so what
    /// follows is the production path with the mouse taken out.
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
        uint64_t pages = 0;
        uint64_t bytes = 0;
        if (!world->estimateVoxelize(scene->registry(), layerUuid, pages, bytes)) {
            LOG_WARN("[Editor] That layer cannot be voxelized: it has no influence inside the "
                     "world, or this world is not paged.");
            return;
        }

        LOG_INFO("[Editor] Voxelize estimate for {:016x}: {} pages, ~{:.1f} MiB.",
                 layerUuid, pages, bytes / (1024.0 * 1024.0));

        // The modal is SKIPPED, not faked: a headless run has nobody to click it
        // and would stall the pass forever. The estimate above still runs.
        if (autoStart.enabled) {
            ui->confirmVoxelizeWithoutPrompting(layerUuid);
        } else {
            ui->openVoxelizeConfirm(layerUuid, pages, bytes);
        }
    }

    void VoxelizeService::begin(uint64_t sourceUuid) {
        // Minted before anything runs; see the class docstring on why the engine
        // layer and the entity that stands for it must share this uuid.
        const uint64_t voxelizedUuid = core::makeUUID();

        EditorScene* doc = scene;
        EditorUndo*  undo = history;

        world->beginVoxelize(scene->registry(), sourceUuid, voxelizedUuid,
            [doc, undo](const EditorVoxelWorld::VoxelizeOutcome& outcome) {
                entt::registry& registry = doc->registry();

                // Created first and unconditionally. Any path that returns from
                // here without emplacing a UUIDComponent carrying `voxelizedUuid`
                // leaves an engine layer nothing in the scene claims, which
                // EditorVoxelWorld::syncVoxelLayers() collects on the next frame
                // -- the whole voxelize, lost under a tidy-up log line.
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

                // Destroying the primitives is the part allowed to find nothing:
                // the user may have deleted the source while the pass ran, and a
                // voxelized layer with no ancestor is a perfectly good layer.
                if (source == entt::null) {
                    LOG_WARN("[Editor] The layer that was voxelized ({:016x}) is no longer in the "
                             "scene, so there are no primitives to destroy. The voxelized layer "
                             "{:016x} is registered and kept.",
                             outcome.sourceUuid, outcome.voxelizedUuid);
                    doc->markDirty();
                    return;
                }

                // One composite, exactly as a Delete is: the subtree goes
                // together or not at all.
                undo->recordDestroyTree(source, "Voxelize Procedural Layer");
                doc->markDirty();
            });
    }
}
