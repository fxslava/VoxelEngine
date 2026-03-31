#pragma once
#include "core/window.h"
#include "renderer/dx12Renderer.h"
#include "core/resourceManager.h"
#include "core/iScene.h"

namespace core {
    class Engine {
    private:
        window mainWindow;
        renderer::dx12Renderer renderer;
        ResourceManager resourceManager;


        std::unique_ptr<iScene> currentScene;

    public:
        Engine();
        ~Engine();

        bool initialize();
        void run();
    };
}