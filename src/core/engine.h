#pragma once
#include "core/window.h"
#include "renderer/dx12Renderer.h"
#include "assets/assetManager.h"
#include "renderer/materials/materialManager.h"
#include "scene/iScene.h"

namespace core {
    class Engine {
    private:
        window mainWindow;
        renderer::dx12Renderer renderer;
        AssetManager assetManager;
        MaterialManager materialManager; // [NEW]
        EngineContext context;           // [NEW]
        std::unique_ptr<iScene> currentScene;

    public:
        Engine();
        ~Engine();

        bool initialize();
        void run();
    };
}