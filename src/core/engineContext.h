#pragma once

namespace rhi {
    class graphicsDevice;
    class PipelineManager;
}

namespace input {
    class InputManager;
}

class CudaManager;

namespace core {
    class AssetManager;
    class MaterialManager;

    struct EngineContext {
        rhi::graphicsDevice* device = nullptr;
        rhi::PipelineManager* pipeline = nullptr;
        AssetManager* assets = nullptr;
        MaterialManager* materials = nullptr;
        input::InputManager* input = nullptr;
        CudaManager* cuda = nullptr;
        compute::SimulationEngine* sim = nullptr;

        std::vector<std::function<void()>> commandQueue;
        std::mutex commandMutex;

        void enqueueCommand(std::function<void()> cmd) {
            std::lock_guard<std::mutex> lock(commandMutex);
            commandQueue.push_back(std::move(cmd));
        }

        void executeCommands() {
            std::lock_guard<std::mutex> lock(commandMutex);
            for (auto& cmd : commandQueue) {
                cmd();
            }
            commandQueue.clear();
        }

        std::function<void(const rhi::graphicsSettings&)> cmdApplyGraphics;
    };
}