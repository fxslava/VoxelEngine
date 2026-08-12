#include "core/engine.h"
#include <cstdio>
#include "scene/scene.h"
#include "assets/systemAssetFactory.h"
#include "compute/svo/svoManager.h"

namespace core {
    Engine::Engine() : mainWindow(1920, 1080) {}

    Engine::~Engine() {
        currentScene->unload();
        simEngine.destroy();
        cuda.destroy();
        assetManager.destroy();
        renderer.destroy();
    }

    bool Engine::initialize() {
        if (!mainWindow.initialize("DX12 Bindless Engine")) return false;

        inputManager.initialize();
        mainWindow.setInputManager(&inputManager);

        currentSettings.width = mainWindow.getWidth();
        currentSettings.height = mainWindow.getHeight();
        currentSettings.renderWidth = currentSettings.width;
        currentSettings.renderHeight = currentSettings.height;
        currentSettings.vsync = true;
        currentSettings.frameCount = 2;
        currentSettings.fullscreen = false;
        
        // 1. Bring up the "hardware" (Device, Command Lists, SwapChain)
        renderer.initialize(mainWindow.getHandle(), currentSettings);

        // 1.5 Bring up CUDA
        LOG_INFO("Attempting to initialize CUDA...");
        if (cuda.initialize()) {
            LOG_INFO("CUDA is ready for DX12 Interop!");
            
            // [NEW] Bring up the simulation if CUDA is available
            if (simEngine.initialize(&cuda)) {
                LOG_WARN("Simulation Engine Initialized!");
                
                // Pass the DX12 handle over to CUDA
                HANDLE fenceHandle = renderer.getDevice()->getSimFenceHandle();
                simEngine.registerSyncFence(fenceHandle);
            }
        } else {
            LOG_WARN("Running in pure DX12 mode (No CUDA physics).");
        }

        mainWindow.setRenderer(&renderer);
        
        // 2. Bring up the Asset Manager (it receives the ready Device!)
        assetManager.initialize(renderer.getDevice(), renderer.getStager(), 0);

        // 3. Initialize the SVO storage (CUDA-only, before pipeline creation)
        compute::svo::SvoWorldConfig worldConfig;
        worldConfig.gridX = 128;
        worldConfig.gridY = 20;
        worldConfig.gridZ = 128;
        worldConfig.worldMin = DirectX::XMFLOAT3(-1000.0f, -50.0f, -1000.0f);
        worldConfig.worldMax = DirectX::XMFLOAT3(1000.0f, 250.0f, 1000.0f);
        simEngine.initializeSvo(worldConfig);

        // 4. Bring up shaders and pipelines (pass VoxelRenderManager* before its DX12 init)
        renderer.initializePipelines(&assetManager, simEngine.getVoxelRenderer());

        // 5. Initialize the DX12 part of VoxelRenderManager (after the pipelines are created)
        simEngine.initializeSvoRenderer(renderer.getDevice(), renderer.getRtManager());

        // 6. Build the system assets (fallback texture, etc.)
        SystemAssetFactory::buildFallbacks(renderer.getDevice(), renderer.getStager(), &assetManager);
        auto fallbackHandle = assetManager.getAsset("sys://textures/fallback");
        assetManager.setFallbackTextureIndex(fallbackHandle->textureIndex.load());

        // 7. Fill in the context
        context.device = renderer.getDevice();
        context.renderer = &renderer;
        context.pipeline = renderer.getPipelineManager();
        context.assets = &assetManager;
        context.materials = &materialManager;
        context.input = &inputManager;
        context.cuda = &cuda;
        context.sim = &simEngine;
        context.particles = &particleSystemManager;
        context.svoManager = simEngine.getSvoManager();
        context.voxelizer = simEngine.getVoxelizer();
        context.voxelRenderer = simEngine.getVoxelRenderer();

        particleSystemManager.initialize(&context);

        context.cmdApplyGraphics = [this](const rhi::graphicsSettings& s) {
            this->applyGraphicsSettings(s);
        };

        // Voxel rock modifier. The debug panel holds the parameters; this is the
        // only place that knows they end up in the simulation engine.
        context.cmdApplyRock = [this](uint64_t key, const core::VoxelRockComponent& rock,
                                      const core::transform& xf) {
            simEngine.applyRockModifier(key, rock, xf);
        };
        context.cmdRemoveRock = [this](uint64_t key) {
            simEngine.removeRockModifier(key);
        };
        context.cmdClearAllRocks = [this]() {
            simEngine.clearAllRockModifiers();
        };

        debugUI.initialize(&context);

        // 8. Register the material template
        rhi::ShaderDesc psDesc = { core::getAssetFullPath(L"shaders/pbr.hlsl"), L"PSMain", L"ps_6_2", {} };
        const auto* reflector = context.pipeline->getShaderReflector(psDesc);
        if (reflector) {
            materialManager.registerTemplate("StandardPBR", reflector->getMaterialProperties(), reflector->getMaterialBufferSize());
        }

        // 7. Start the scene
        currentScene = std::make_unique<TestScene>();
        currentScene->init(&context);

        // 8. Bring up physics (independent of CUDA and of the device)
        initializePhysics();

        return true;
    }

    // ==========================================================================
    // PHYSICS BRING-UP
    //
    // The planet is derived from the SVO world config rather than hard-coded, so
    // the two stay consistent if the world bounds move. Placing the centre one
    // world-radius below the origin puts the terrain patch on the planet surface:
    // gravity at the world origin points along -Y, matching what the flat-world
    // content already assumes, and curves correctly as you travel away from it.
    //
    // These are bring-up parameters. Once planetary terrain generation lands, the
    // radius and centre should come from the planet definition, not from the
    // bounds of a test heightmap.
    // ==========================================================================
    bool Engine::initializePhysics() {
        if (!physicsEngine.initialize()) {
            LOG_ERROR("[Physics] Initialisation failed — running without physics.");
            return false;
        }

        const compute::svo::SvoWorldConfig world = simEngine.getSvoManager()
                                                 ? simEngine.getSvoManager()->getWorldConfig()
                                                 : compute::svo::SvoWorldConfig{};

        const double planetRadius = 0.5 * static_cast<double>(world.worldMax.x - world.worldMin.x);

        physics::PlanetDesc planet;
        planet.center = { 0.0, -planetRadius, 0.0 };
        planet.surfaceRadius = planetRadius;
        planet.surfaceGravity = 9.81;
        physicsEngine.setPlanet(planet);

        LOG_INFO("[Physics] Planet: centre (0, {:.1f}, 0), radius {:.1f} m, surface g {:.2f} m/s^2",
                 planet.center.y, planet.surfaceRadius, planet.surfaceGravity);

        if (!voxelCollision.initialize(physicsEngine)) {
            LOG_WARN("[Physics] Voxel collision bridge unavailable.");
        }

        physics::CharacterControllerDesc characterDesc;
        characterDesc.position = { 0.0, 5.0, 0.0 };
        if (!character.initialize(physicsEngine, characterDesc)) {
            LOG_WARN("[Physics] Character controller unavailable.");
        }

        context.physics = &physicsEngine;
        context.voxelCollision = &voxelCollision;
        context.character = &character;
        return true;
    }

    // ==========================================================================
    // FIXED TIMESTEP
    //
    // Physics advances in whole steps of physicsEngine.getFixedTimeStep(); the
    // renderer keeps running at whatever rate it manages. The accumulator lives
    // here rather than inside PhysicsEngine because work has to interleave
    // between steps -- the character resolves its up vector and velocity once per
    // step, not once per frame.
    // ==========================================================================
    void Engine::stepPhysics(float frameDeltaTime) {
        if (!physicsEngine.isInitialized() || !(frameDeltaTime > 0.0f)) {
            return;
        }

        const float fixedDeltaTime = physicsEngine.getFixedTimeStep();
        const uint32_t maxSteps = physicsEngine.getMaxStepsPerUpdate();

        // Clamp the frame time before it enters the accumulator. A long stall --
        // an asset load, a device reset, a breakpoint -- would otherwise bank
        // more simulation time than maxSteps can retire, and because each
        // catch-up step costs more than a frame the debt would only grow. This
        // is the spiral of death; dropping the excess makes physics run briefly
        // in slow motion instead, which recovers.
        const float maxFrameTime = fixedDeltaTime * static_cast<float>(maxSteps);
        physicsAccumulator += frameDeltaTime < maxFrameTime ? frameDeltaTime : maxFrameTime;

        uint32_t steps = 0;
        while (physicsAccumulator >= fixedDeltaTime && steps < maxSteps) {
            physicsAccumulator -= fixedDeltaTime;
            ++steps;

            // The character is not tracked by PhysicsSystem, so it is swept
            // explicitly, before the step it belongs to.
            character.update(fixedDeltaTime);
            physicsEngine.step(fixedDeltaTime);
        }

        // Leftover time as a fraction of a step. Rendered transforms driven by
        // physics interpolate by this, so the visible motion is decoupled from
        // the 60 Hz simulation rate.
        physicsInterpolationAlpha = physicsAccumulator / fixedDeltaTime;
        context.physicsInterpolationAlpha = physicsInterpolationAlpha;
    }

    void Engine::applyGraphicsSettings(const rhi::graphicsSettings& newSettings) {
        const auto& actualDeviceSettings = renderer.getDevice()->getSettings();

        renderer.getDevice()->setVsync(newSettings.vsync);

        // 1. If the render resolution changed — tell the renderer to rebuild the pipeline
        if (currentSettings.renderWidth != newSettings.renderWidth || 
            currentSettings.renderHeight != newSettings.renderHeight) {
            
            renderer.setRenderResolution(newSettings.renderWidth, newSettings.renderHeight);
        }

        // 2. Windowed / fullscreen mode
        if (currentSettings.fullscreen != newSettings.fullscreen) {
            mainWindow.setFullscreen(newSettings.fullscreen);
        }

        // 3. Window resize (only when NOT in borderless fullscreen)
        if (!newSettings.fullscreen && 
           (actualDeviceSettings.width != newSettings.width || actualDeviceSettings.height != newSettings.height)) {
            
            RECT rect = { 0, 0, newSettings.width, newSettings.height };
            AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, FALSE);
            
            SetWindowPos(mainWindow.getHandle(), nullptr, 0, 0, 
                rect.right - rect.left, rect.bottom - rect.top, 
                SWP_NOMOVE | SWP_NOZORDER);
        }

        currentSettings = newSettings;
    }

    void Engine::run() {
        auto lastTime = std::chrono::high_resolution_clock::now();
        uint64_t frameIndex = 0;

        while (mainWindow.processMessages()) {

            context.executeCommands();

            if (mainWindow.getIsMinimized() || mainWindow.getIsResizing()) {
                Sleep(10); // Yield CPU time to the OS
                continue;
            }

            // [NEW] Compute the real dt
            auto currentTime = std::chrono::high_resolution_clock::now();
            float dt = std::chrono::duration<float, std::chrono::seconds::period>(currentTime - lastTime).count();
            lastTime = currentTime;
            
            assetManager.update();
            currentScene->update(dt);

            stepPhysics(dt);

            particleSystemManager.update(currentScene->getRegistry());

            if (inputManager.isKeyPressed(VK_F5)) debugUI.toggle();

            // ==========================================
            // SIMULATION & RENDER KICKOFF (GPU Ping-Pong)
            // ==========================================
            
            // 1. Values for CUDA
            uint64_t waitDX12 = currentSimFenceValue;     // Wait until DX12 has drawn the previous frame
            uint64_t signalCUDA = currentSimFenceValue + 1; // Signal that the simulation is complete

            if (cuda.isAvailable()) {
                simEngine.update(currentScene->getRegistry(), dt, waitDX12, signalCUDA);
            } else {
                // If CUDA is absent, just pass the signal through so the renderer doesn't stall
                signalCUDA = waitDX12; 
            }

            // 2. Values for DX12
            uint64_t signalDX12 = signalCUDA + 1; // Signal that rendering is complete

            renderer.beginFrame();
            debugUI.draw();

            if (!renderer.render(currentScene->getRegistry(), signalCUDA, signalDX12)) {
                if (renderer.isDeviceLost()) {
                    renderer.destroy();
                    assetManager.destroy();

                    renderer.initialize(mainWindow.getHandle(), currentSettings);
                    
                    assetManager.initialize(renderer.getDevice(), renderer.getStager(), 0);
                    SystemAssetFactory::buildFallbacks(renderer.getDevice(), renderer.getStager(), &assetManager);
                    
                    auto fallbackHandle = assetManager.getAsset("sys://textures/fallback");
                    assetManager.setFallbackTextureIndex(fallbackHandle->textureIndex.load()); 

                    currentScene->unload();
                    currentScene->init(&context);
                } else {
                    break;
                }
            }

            // Advance the global counter for the next frame
            currentSimFenceValue = signalDX12;

            inputManager.update();

            // [CLI] Headless run: stop cleanly after N rendered frames (--exit-after-frame).
            ++frameIndex;
            if (runOptions.exitAfterFrame > 0 && frameIndex >= runOptions.exitAfterFrame) {
                LOG_INFO("[CLI] Frame limit reached ({}) — shutting down.", frameIndex);
                break;
            }
        }

        // [CLI] --dump-buffers: final-frame snapshot request.
        // TODO: route into compute::debug::dumpIntermediateBuffers for the requested sim node.
        if (!runOptions.dumpBuffersNode.empty()) {
            printf("[Diagnostic] Dump requested for buffer: %s\n", runOptions.dumpBuffersNode.c_str());
            fflush(stdout);
            LOG_INFO("[Diagnostic] Dump requested for buffer: {}", runOptions.dumpBuffersNode);
        }
    }
}