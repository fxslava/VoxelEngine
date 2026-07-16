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
        
        return true;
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