#pragma once
#include "core/window.h"
#include "core/particleSystemManager.h"
#include "renderer/dx12Renderer.h"
#include "assets/assetManager.h"
#include "compute/cudaManager.h"
#include "compute/simulationEngine.h"
#include "renderer/materials/materialManager.h"
#include "scene/iScene.h"
#include "input/inputManager.h"
#include "core/debugUI.h"
#include "physics/physicsEngine.h"
#include "physics/voxelCollisionBridge.h"
#include "physics/characterController.h"

namespace core {
    struct EngineRunOptions {
        uint64_t exitAfterFrame = 0;
        std::string dumpBuffersNode;
    };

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

        DebugUI debugUI;
        rhi::graphicsSettings currentSettings;

        physics::PhysicsEngine physicsEngine;
        physics::VoxelCollisionBridge voxelCollision;
        physics::CharacterController character;

        float physicsAccumulator = 0.0f;
        float physicsInterpolationAlpha = 0.0f;

        uint64_t currentSimFenceValue = 0;
        EngineRunOptions runOptions;

        void applyGraphicsSettings(const rhi::graphicsSettings& newSettings);
        bool initializePhysics();
        void stepPhysics(float frameDeltaTime);

    public:
        Engine();
        ~Engine();

        void setRunOptions(const EngineRunOptions& options) { runOptions = options; }

        bool initialize();
        void run();
    };
}
