#pragma once
#include <cstdint>

namespace editor {

    class EditorScene;
    class EditorUI;
    class EditorUndo;
    class EditorVoxelWorld;

    /// Command-line arming for the voxelize, mirroring the matching fields of
    /// EditorRunOptions. `layerUuid` of 0 means "the first procedural layer in
    /// the scene", which is what `--voxelize-layer` with no argument asks for.
    struct VoxelizeAutoStart {
        bool     enabled    = false;
        uint64_t layerUuid  = 0;
        uint64_t afterFrame = 120;
    };

    /**
     * @brief Drives "Voxelize Procedural Layer" from request to finished layer.
     *
     * The outliner only RECORDS the request (SceneHierarchy::pendingVoxelize):
     * the migration runs against the pagers and spans seconds of ticks, so the
     * state machine belongs neither to a panel nor to the frame loop. One step
     * per frame:
     *
     *   1. arm      -- the outliner's menu item, or `--voxelize-layer` once
     *   2. estimate -- the cost is computed and shown BEFORE anything runs; a
     *                  voxelized layer's bytes are its only copy and are held
     *                  for the session, so it must never be a surprise. An
     *                  unattended run skips the modal, not the estimate.
     *   3. begin    -- mints the voxelized uuid and starts the migration
     *   4. complete -- registers the voxelized entity, then destroys the source
     *                  subtree as one undoable composite
     *
     * @note Two uuids are in play. The engine's VoxelLayer is keyed by the
     *       VOXELIZED uuid, and so is the entity the completion callback creates,
     *       which is what makes the layer nameable and Ctrl+Z able to
     *       unregister it through EditorVoxelWorld::syncVoxelLayers(). Keying
     *       it by the source uuid leaves the two unrelated and composites the
     *       region twice.
     */
    class VoxelizeService {
    public:
        void initialize(EditorScene* scene, EditorUndo* history,
                        EditorVoxelWorld* world, EditorUI* ui,
                        const VoxelizeAutoStart& autoStart);

        /// Advances the state machine by one frame. Call before
        /// EditorVoxelWorld::update(), which is what ticks a running migration.
        void update(uint64_t frameCount);

    private:
        void armFromCommandLine(uint64_t frameCount);
        void estimateAndConfirm(uint64_t layerUuid);
        void begin(uint64_t sourceUuid);

        EditorScene*      scene   = nullptr;
        EditorUndo*       history = nullptr;
        EditorVoxelWorld* world   = nullptr;
        EditorUI*         ui      = nullptr;

        VoxelizeAutoStart autoStart;

        /// The command line fires once. A latch rather than an "is it running"
        /// test: the voxelize takes seconds, and a not-yet-started worker looks
        /// exactly like a finished one for the frame in between.
        bool autoStartFired = false;
    };
}
