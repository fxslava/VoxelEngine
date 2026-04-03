#include "core/engine.h"
#include "scene/scene.h"
#include "assets/systemAssetFactory.h"

namespace core {
    Engine::Engine() : mainWindow(1280, 720) {}

    Engine::~Engine() {
        assetManager.destroy();
        renderer.destroy();
    }

    bool Engine::initialize() {
        if (!mainWindow.initialize("DX12 Bindless Engine")) return false;

        inputManager.initialize();
        mainWindow.setInputManager(&inputManager);

        currentSettings.width = mainWindow.getWidth();
        currentSettings.height = mainWindow.getHeight();
        currentSettings.vsync = true;
        currentSettings.frameCount = 2;
        currentSettings.fullscreen = false;
        
        // 1. Поднимаем "Железо" (Device, Command Lists, SwapChain)
        renderer.initialize(mainWindow.getHandle(), currentSettings);
        
        // 2. Поднимаем Asset Manager (он получает готовый Device!)
        assetManager.initialize(renderer.getDevice(), renderer.getStager(), 0);
        
        // 3. Собираем системные ассеты (текстура-заглушка и т.д.)
        SystemAssetFactory::buildFallbacks(renderer.getDevice(), renderer.getStager(), &assetManager);
        auto fallbackHandle = assetManager.getAsset("sys://textures/fallback");
        assetManager.setFallbackTextureIndex(fallbackHandle->textureIndex.load()); 

        // 4. [NEW] Поднимаем шейдеры и пайплайны (они получают готовый Asset Manager!)
        renderer.initializePipelines(&assetManager);

        // 5. Заполняем контекст
        context.device = renderer.getDevice();
        context.pipeline = renderer.getPipelineManager();
        context.assets = &assetManager;
        context.materials = &materialManager;
        context.input = &inputManager;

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

    void Engine::run() {
        while (mainWindow.processMessages()) {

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