#pragma once
#include <entt/entt.hpp>
#include <DirectXMath.h>
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/dynamicBufferManager.h"
#include "rhi/resources/gpuResource.h"
#include "core/camera.h"

namespace renderer {
    struct RenderContext {
        graphicsDevice* device;
        dynamicBufferManager* dynamicBuffers;
        entt::registry* registry;
        
        DirectX::XMMATRIX viewMatrix;
        DirectX::XMMATRIX projMatrix;
        
        uint32_t frameIndex;
        uint32_t screenWidth;
        uint32_t screenHeight;

        gpuResource* currentBackBuffer;
        D3D12_CPU_DESCRIPTOR_HANDLE currentRtv;
    };
}