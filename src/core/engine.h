#pragma once
#include "core/window.h"
#include "renderer/dx12Renderer.h"
#include "assets/assetManager.h"
#include "compute/cudaManager.h"
#include "renderer/materials/materialManager.h"
#include "scene/iScene.h"
#include "input/inputManager.h"
#include "core/debugUI.h"

namespace core {
    class Engine {
    private:
        window mainWindow;
        renderer::dx12Renderer renderer;
        CudaManager cuda;
        AssetManager assetManager;
        MaterialManager materialManager;
        EngineContext context;
        input::InputManager inputManager;
        std::unique_ptr<iScene> currentScene;

        DebugUI debugUI;
        rhi::graphicsSettings currentSettings;

        void applyGraphicsSettings(const rhi::graphicsSettings& newSettings);

    public:
        Engine();
        ~Engine();

        bool initialize();
        void run();
    };
}