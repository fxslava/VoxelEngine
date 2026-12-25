#include "editor/voxelizeService.h"

#include "editor/commands/editorUndo.h"
#include "editor/editorScene.h"
#include "editor/editorUI.h"
#ifdef VOXEL_DX12_ONLY
#include "editor/dx12EditorWorld.h"
#else
#include "editor/editorVoxelWorld.h"
#endif

#include "core/logger.h"
#include "scene/uuid.h"

#include <string>

namespace {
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
