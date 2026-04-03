#pragma once

namespace rhi {
    class graphicsDevice;
    class PipelineManager;
}

namespace input {
    class InputManager;
}

namespace core {
    class AssetManager;
    class MaterialManager;

    struct EngineContext {
        rhi::graphicsDevice* device = nullptr;
        rhi::PipelineManager* pipeline = nullptr;
        
        AssetManager* assets = nullptr;
        MaterialManager* materials = nullptr;
        input::InputManager* input = nullptr;
    };
}