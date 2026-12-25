#pragma once
#include <cstdint>

namespace editor {
    class EditorScene;
    class EditorUI;
    class EditorUndo;
#ifdef VOXEL_DX12_ONLY
    class Dx12EditorWorld;
    using VoxelizeWorld = Dx12EditorWorld;
#else
    class EditorVoxelWorld;
    using VoxelizeWorld = EditorVoxelWorld;
#endif

    struct VoxelizeAutoStart {
        bool     enabled    = false;
        uint64_t layerUuid  = 0;
        uint64_t afterFrame = 120;
    };

    class VoxelizeService {
    public:
        void initialize(EditorScene* scene, EditorUndo* history,
                        VoxelizeWorld* world, EditorUI* ui,
                        const VoxelizeAutoStart& autoStart);

        void update(uint64_t frameCount);

    private:
        void armFromCommandLine(uint64_t frameCount);
        void estimateAndConfirm(uint64_t layerUuid);
        void begin(uint64_t sourceUuid);

        EditorScene*      scene   = nullptr;
        EditorUndo*       history = nullptr;
        VoxelizeWorld* world   = nullptr;
        EditorUI*         ui      = nullptr;

        VoxelizeAutoStart autoStart;

        bool autoStartFired = false;
    };
}
