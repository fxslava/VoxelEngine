#pragma once
#include "core/window.h"
#include "renderer/dx12Renderer.h"
#include "core/assetManager.h"
#include "core/materialManager.h"
#include "core/iScene.h"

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