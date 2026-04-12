#pragma once
#include "core/window.h"
#include "core/particleSystemManager.h"
#include "renderer/dx12Renderer.h"
#include "assets/assetManager.h"
#include "compute/cudaManager.h"
#include "compute/simulationEngine.h"
#include "compute/svo/voxelRenderManager.h"
#include "renderer/materials/materialManager.h"
#include "scene/iScene.h"
#include "input/inputManager.h"
#include "core/debugUI.h"

namespace core {
    class Engine {
    private:
        window mainWindow;
        renderer::dx12Renderer renderer;
        CudaManager cuda;
        compute::SimulationEngine simEngine;
        AssetManager assetManager;
        MaterialManager materialManager;
        EngineContext context;
        input::InputManager inputManager;
        std::unique_ptr<iScene> currentScene;
        ParticleSystemManager particleSystemManager;

        compute::svo::SvoManager svoManager;
        compute::svo::Voxelizer voxelizer;
        compute::render::VoxelRenderManager voxelRenderer;


        DebugUI debugUI;
        rhi::graphicsSettings currentSettings;

        uint64_t currentSimFenceValue = 0;

        void applyGraphicsSettings(const rhi::graphicsSettings& newSettings);

    public:
        Engine();
        ~Engine();

        bool initialize();
        void run();
    };
}