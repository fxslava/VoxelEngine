#pragma once
// This header is included by application composition roots (core::Engine, and
// the standalone editor) before anything else, so it has to stand on its own
// rather than rely on whatever its includer happened to pull in first.
#include <functional>
#include <mutex>
#include <vector>

namespace compute::render
{
	class VoxelRenderManager;
}

// Handed out as opaque pointers only -- the context must not drag the CUDA
// headers behind svoManager.h / voxelizer.h into every consumer.
namespace compute::svo
{
	class SvoManager;
	class Voxelizer;
}

namespace rhi {
    class graphicsDevice;
    class PipelineManager;
    struct graphicsSettings;
}

namespace input {
    class InputManager;
}

namespace renderer
{
	class dx12Renderer;
}

namespace compute
{
	class SimulationEngine;
}

// Forward declarations only: engine_physics keeps every Jolt type behind a
// pimpl, so the context can hand these out without engine_renderer ever seeing
// a Jolt header.
namespace physics
{
	class PhysicsEngine;
	class VoxelCollisionBridge;
	class CharacterController;
}

class CudaManager;

namespace core {
    class AssetManager;
    class MaterialManager;
    class ParticleSystemManager;

    struct EngineContext {
        rhi::graphicsDevice* device = nullptr;
        renderer::dx12Renderer* renderer = nullptr;
        rhi::PipelineManager* pipeline = nullptr;
        AssetManager* assets = nullptr;
        MaterialManager* materials = nullptr;
        input::InputManager* input = nullptr;
        CudaManager* cuda = nullptr;
        compute::SimulationEngine* sim = nullptr;
        ParticleSystemManager* particles = nullptr;
        compute::svo::SvoManager* svoManager = nullptr;
        compute::svo::Voxelizer* voxelizer = nullptr;
        compute::render::VoxelRenderManager* voxelRenderer = nullptr;

        physics::PhysicsEngine* physics = nullptr;
        physics::VoxelCollisionBridge* voxelCollision = nullptr;
        physics::CharacterController* character = nullptr;

        // Fraction of a fixed physics step left unconsumed by the last frame,
        // in [0, 1). Rendered transforms driven by physics should blend by this.
        float physicsInterpolationAlpha = 0.0f;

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