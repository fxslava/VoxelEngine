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

        renderer.initialize(mainWindow.getHandle(), currentSettings);

        LOG_INFO("Attempting to initialize CUDA...");
        if (cuda.initialize()) {
            LOG_INFO("CUDA is ready for DX12 Interop!");

            if (simEngine.initialize(&cuda)) {
                LOG_WARN("Simulation Engine Initialized!");

                HANDLE fenceHandle = renderer.getDevice()->getSimFenceHandle();
                simEngine.registerSyncFence(fenceHandle);
            }
        } else {
            LOG_WARN("Running in pure DX12 mode (No CUDA physics).");
        }

        mainWindow.setRenderer(&renderer);

        assetManager.initialize(renderer.getDevice(), renderer.getStager(), 0);

        compute::svo::SvoWorldConfig worldConfig;
        worldConfig.gridX = 128;
        worldConfig.gridY = 20;
        worldConfig.gridZ = 128;
        worldConfig.worldMin = DirectX::XMFLOAT3(-1000.0f, -50.0f, -1000.0f);
        worldConfig.worldMax = DirectX::XMFLOAT3(1000.0f, 250.0f, 1000.0f);
        simEngine.initializeSvo(worldConfig);

        renderer.initializePipelines(&assetManager, simEngine.getVoxelRenderer());

        simEngine.initializeSvoRenderer(renderer.getDevice(), renderer.getRtManager());

        SystemAssetFactory::buildFallbacks(renderer.getDevice(), renderer.getStager(), &assetManager);
        auto fallbackHandle = assetManager.getAsset("sys://textures/fallback");
        assetManager.setFallbackTextureIndex(fallbackHandle->textureIndex.load());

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

        rhi::ShaderDesc psDesc = { core::getAssetFullPath(L"shaders/pbr.hlsl"), L"PSMain", L"ps_6_2", {} };
        const auto* reflector = context.pipeline->getShaderReflector(psDesc);
        if (reflector) {
            materialManager.registerTemplate("StandardPBR", reflector->getMaterialProperties(), reflector->getMaterialBufferSize());
        }

        currentScene = std::make_unique<TestScene>();
        currentScene->init(&context);

        initializePhysics();

        return true;
    }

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

    void Engine::stepPhysics(float frameDeltaTime) {
        if (!physicsEngine.isInitialized() || !(frameDeltaTime > 0.0f)) {
            return;
        }

        const float fixedDeltaTime = physicsEngine.getFixedTimeStep();
        const uint32_t maxSteps = physicsEngine.getMaxStepsPerUpdate();

        const float maxFrameTime = fixedDeltaTime * static_cast<float>(maxSteps);
        physicsAccumulator += frameDeltaTime < maxFrameTime ? frameDeltaTime : maxFrameTime;

        uint32_t steps = 0;
        while (physicsAccumulator >= fixedDeltaTime && steps < maxSteps) {
            physicsAccumulator -= fixedDeltaTime;
            ++steps;

            character.update(fixedDeltaTime);
            physicsEngine.step(fixedDeltaTime);
        }

        physicsInterpolationAlpha = physicsAccumulator / fixedDeltaTime;
        context.physicsInterpolationAlpha = physicsInterpolationAlpha;
    }

    void Engine::applyGraphicsSettings(const rhi::graphicsSettings& newSettings) {
        const auto& actualDeviceSettings = renderer.getDevice()->getSettings();

        renderer.getDevice()->setVsync(newSettings.vsync);

        if (currentSettings.renderWidth != newSettings.renderWidth ||
            currentSettings.renderHeight != newSettings.renderHeight) {
            renderer.setRenderResolution(newSettings.renderWidth, newSettings.renderHeight);
        }

        if (currentSettings.fullscreen != newSettings.fullscreen) {
            mainWindow.setFullscreen(newSettings.fullscreen);
        }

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
                Sleep(10);
                continue;
            }

            auto currentTime = std::chrono::high_resolution_clock::now();
            float dt = std::chrono::duration<float, std::chrono::seconds::period>(currentTime - lastTime).count();
            lastTime = currentTime;

            assetManager.update();
            currentScene->update(dt);

            stepPhysics(dt);

            particleSystemManager.update(currentScene->getRegistry());

            if (inputManager.isKeyPressed(VK_F5)) debugUI.toggle();

            uint64_t waitDX12 = currentSimFenceValue;
            uint64_t signalCUDA = currentSimFenceValue + 1;

            if (cuda.isAvailable()) {
                simEngine.update(currentScene->getRegistry(), dt, waitDX12, signalCUDA);
            } else {
                signalCUDA = waitDX12;
            }

            uint64_t signalDX12 = signalCUDA + 1;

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

            currentSimFenceValue = signalDX12;

            inputManager.update();

            ++frameIndex;
            if (runOptions.exitAfterFrame > 0 && frameIndex >= runOptions.exitAfterFrame) {
                LOG_INFO("[CLI] Frame limit reached ({}) — shutting down.", frameIndex);
                break;
            }
        }

        if (!runOptions.dumpBuffersNode.empty()) {
            printf("[Diagnostic] Dump requested for buffer: %s\n", runOptions.dumpBuffersNode.c_str());
            fflush(stdout);
            LOG_INFO("[Diagnostic] Dump requested for buffer: {}", runOptions.dumpBuffersNode);
        }
    }
}
