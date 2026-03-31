#include "core/engine.h"
#include "core/scene.h"
#include "core/systemAssetFactory.h"

namespace core {
    Engine::Engine() : mainWindow(1280, 720) {}

    Engine::~Engine() {
        assetManager.destroy();
        renderer.destroy();
    }

    bool Engine::initialize() {
        if (!mainWindow.initialize("DX12 Bindless Engine")) return false;
        
        // 1. Инициализируем рендерер (железо)
        renderer.initialize(mainWindow.getHandle(), mainWindow.getWidth(), mainWindow.getHeight());
        
        // 2. Инициализируем Asset Manager (пока с fallback индексом 0)
        assetManager.initialize(renderer.getDevice(), renderer.getStager(), 0);
        
        // 3. Генерируем системные ресурсы и инжектим их в менеджер
        SystemAssetFactory::buildFallbacks(renderer.getDevice(), renderer.getStager(), &assetManager);
        
        // Обновляем Fallback индекс в AssetManager теперь, когда текстура создана
        auto fallbackHandle = assetManager.getAsset("sys://textures/fallback");
        assetManager.setFallbackTextureIndex(fallbackHandle->textureIndex.load()); 

        // 4. Запускаем сцену
        currentScene = std::make_unique<TestScene>();
        currentScene->init(assetManager); 
        
        return true;
    }

    void Engine::run() {
        while (mainWindow.processMessages()) {
            
            assetManager.update(); 
            currentScene->update(0.016f);

            if (!renderer.render(currentScene->getRegistry())) {
                if (renderer.isDeviceLost()) {
                    renderer.destroy();
                    assetManager.destroy();

                    renderer.initialize(mainWindow.getHandle(), mainWindow.getWidth(), mainWindow.getHeight());
                    
                    assetManager.initialize(renderer.getDevice(), renderer.getStager(), 0);
                    SystemAssetFactory::buildFallbacks(renderer.getDevice(), renderer.getStager(), &assetManager);
                    
                    auto fallbackHandle = assetManager.getAsset("sys://textures/fallback");
                    assetManager.setFallbackTextureIndex(fallbackHandle->textureIndex.load()); 

                    currentScene->unload();
                    currentScene->init(assetManager);
                } else {
                    break;
                }
            }
        }
    }
}