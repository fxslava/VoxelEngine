#include "core/engine.h"
#include "core/scene.h"

namespace core {
    Engine::Engine() : mainWindow(1280, 720) {}

    Engine::~Engine() {
        renderer.destroy();
    }

    bool Engine::initialize() {
        if (!mainWindow.initialize("DX12 Bindless Engine")) return false;
        
        renderer.initialize(mainWindow.getHandle(), mainWindow.getWidth(), mainWindow.getHeight());
        
        resourceManager.initialize(&renderer);
        
        currentScene = std::make_unique<TestScene>();
        currentScene->init(resourceManager);
        
        return true;
    }

    void Engine::run() {
        while (mainWindow.processMessages()) {
            
            currentScene->update(0.016f);

            if (!renderer.render(currentScene->getRegistry())) {
                if (renderer.isDeviceLost()) {
                    renderer.destroy();
                    renderer.initialize(mainWindow.getHandle(), mainWindow.getWidth(), mainWindow.getHeight());
                    resourceManager.initialize(&renderer);

                    currentScene->unload();
                    currentScene->init(resourceManager);
                } else {
                    break;
                }
            }
        }
    }
}