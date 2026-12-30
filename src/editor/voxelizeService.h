#pragma once
#include "compute/svo/terrainAuthoring.h"
#include <cstdint>

namespace editor {
    class EditorScene;
    class TerrainPanel;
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

        using SamplerFactory = std::function<compute::svo::TerrainSampler(bool)>;
        void setSamplerFactory(SamplerFactory factory, TerrainPanel* panel=nullptr) {
            sampler = std::move(factory);
            terrain = panel;
        }
        uint64_t lastBakeLayer() const { return bakedLayer; }
        int32_t lastBakeOrder() const { return bakedOrder; }
        void setBakeRoots(std::vector<uint64_t> roots) { selectedRoots=std::move(roots); }
        void drawLayers();
        void update(uint64_t frameCount);

    private:
        void armFromCommandLine(uint64_t frameCount);
        void estimateAndConfirm(uint64_t layerUuid);
        void begin(uint64_t sourceUuid);

        EditorScene*      scene   = nullptr;
        EditorUndo*       history = nullptr;
        VoxelizeWorld* world   = nullptr;
        EditorUI*         ui      = nullptr;

        std::weak_ptr<compute::svo::VoxelDataProvider> cachedProvider;
        uint64_t selectedLayer=0, removeLayer=0;
        uint64_t bakeTarget=0;
        std::vector<uint64_t> mergeSelection;
        bool refreshRequested=false;
        std::vector<uint64_t> selectedRoots;
        SamplerFactory sampler;
        TerrainPanel* terrain = nullptr;
        uint64_t bakedLayer = 0;
        int32_t bakedOrder = 0;
        VoxelizeAutoStart autoStart;

        bool autoStartFired = false;
    };
}
