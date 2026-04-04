#include "core/engine.h"
#include "scene/scene.h"
#include "assets/systemAssetFactory.h"

namespace core {
    Engine::Engine() : mainWindow(1920, 1080) {}

    Engine::~Engine() {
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
        
        // 1. Поднимаем "Железо" (Device, Command Lists, SwapChain)
        renderer.initialize(mainWindow.getHandle(), currentSettings);

        // ==========================================
        // [NEW] 1.5 Поднимаем CUDA с поддержкой Delay Load
        // ==========================================
        std::cout << "Attempting to initialize CUDA...\n";
        if (cuda.initialize()) {
            std::cout << "CUDA is ready for DX12 Interop!\n";
        } else {
            std::cout << "Running in pure DX12 mode (No CUDA physics).\n";
        }
        // ==========================================

        mainWindow.setRenderer(&renderer);
        
        // 2. Поднимаем Asset Manager (он получает готовый Device!)
        assetManager.initialize(renderer.getDevice(), renderer.getStager(), 0);

        // 4. [NEW] Поднимаем шейдеры и пайплайны (они получают готовый Asset Manager!)
        renderer.initializePipelines(&assetManager);

        // 3. Собираем системные ассеты (текстура-заглушка и т.д.)
        SystemAssetFactory::buildFallbacks(renderer.getDevice(), renderer.getStager(), &assetManager);
        auto fallbackHandle = assetManager.getAsset("sys://textures/fallback");
        assetManager.setFallbackTextureIndex(fallbackHandle->textureIndex.load());

        // 5. Заполняем контекст
        context.device = renderer.getDevice();
        context.pipeline = renderer.getPipelineManager();
        context.assets = &assetManager;
        context.materials = &materialManager;
        context.input = &inputManager;
        context.cuda = &cuda;

        context.cmdApplyGraphics = [this](const rhi::graphicsSettings& s) {
            this->applyGraphicsSettings(s);
        };

        debugUI.initialize(&context);

        // 6. Регистрируем шаблон материала
        rhi::ShaderDesc psDesc = { core::getAssetFullPath(L"shaders/pbr.hlsl"), L"PSMain", L"ps_6_2", {} };
        const auto* reflector = context.pipeline->getShaderReflector(psDesc);
        if (reflector) {
            materialManager.registerTemplate("StandardPBR", reflector->getMaterialProperties(), reflector->getMaterialBufferSize());
        }

        // 7. Запускаем сцену
        currentScene = std::make_unique<TestScene>();
        currentScene->init(&context); 
        
        return true;
    }

    void Engine::applyGraphicsSettings(const rhi::graphicsSettings& newSettings) {
        const auto& actualDeviceSettings = renderer.getDevice()->getSettings();

        renderer.getDevice()->setVsync(newSettings.vsync);

        // 1. Если изменилось разрешение рендера — командуем рендереру перестроить конвейер
        if (currentSettings.renderWidth != newSettings.renderWidth || 
            currentSettings.renderHeight != newSettings.renderHeight) {
            
            renderer.setRenderResolution(newSettings.renderWidth, newSettings.renderHeight);
        }

        // 2. Оконный / Полноэкранный режим
        if (currentSettings.fullscreen != newSettings.fullscreen) {
            mainWindow.setFullscreen(newSettings.fullscreen);
        }

        // 3. Ресайз окна (Только если мы НЕ в Borderless Fullscreen)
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
        while (mainWindow.processMessages()) {

            context.executeCommands();

            if (mainWindow.getIsMinimized() || mainWindow.getIsResizing()) {
                Sleep(10); // Отдаем процессорное время ОС
                continue;
            }
            
            assetManager.update(); 
            currentScene->update(0.016f);

            if (inputManager.isKeyPressed(VK_F5)) debugUI.toggle();

            renderer.beginFrame();

            debugUI.draw();

            if (!renderer.render(currentScene->getRegistry())) {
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

            inputManager.update();
        }
    }
}