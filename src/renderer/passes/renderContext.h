#pragma once
#include <entt/entt.hpp>
#include <DirectXMath.h>
#include "scene/camera.h"
#include "scene/components.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/dynamicBufferManager.h"
#include "rhi/resources/gpuResource.h"
#include "core/renderContracts.h"

namespace core {
    class MaterialLibrary;
}

namespace renderer {
    struct RenderContext {
        graphicsDevice* device;
        dynamicBufferManager* dynamicBuffers;
        entt::registry* registry;

        // Resolves a MaterialAssetComponent's texture URIs into the bindless
        // indices MaterialData carries. Forward declared rather than included:
        // only the passes that draw geometry need the definition, and pulling
        // assetManager.h in through this header would put it in front of every
        // pass in the graph.
        //
        // May be null -- a pipeline can be driven without an asset system at all
        // (the tests do exactly that), and the geometry pass falls back to the
        // reflected MaterialComponent when it is.
        core::MaterialLibrary* materials = nullptr;

        DirectX::XMMATRIX viewMatrix;
        DirectX::XMMATRIX projMatrix;

        DirectX::XMMATRIX prevViewMatrix = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX prevProjMatrix = DirectX::XMMatrixIdentity();
        
        uint32_t frameIndex;
        uint64_t absoluteFrameCount;

        uint32_t renderWidth;
        uint32_t renderHeight;
        
        uint32_t displayWidth;
        uint32_t displayHeight;

        gpuResource* currentBackBuffer;
        D3D12_CPU_DESCRIPTOR_HANDLE currentRtv;

        // Authored editor-grid state, republished every frame by the renderer.
        // Passes read it; nothing in the graph owns it.
        GridSettings grid;

        template<typename T>
        inline void bindSceneData(rhi::d3d12CommandList& cmdList, const T& data) const {
            uint32_t alignedSize = (sizeof(T) + 255) & ~255;
            rhi::dynamicAllocation alloc = dynamicBuffers->allocate(frameIndex, alignedSize);
            memcpy(alloc.cpuAddress, &data, sizeof(T));
            cmdList.bindGraphicsSceneData(alloc.gpuAddress);
        }

        template<typename T>
        inline void bindMaterialData(rhi::d3d12CommandList& cmdList, const T& data) const {
            auto alloc = dynamicBuffers->allocate(frameIndex, sizeof(T), 256);
            memcpy(alloc.cpuAddress, &data, sizeof(T));
            cmdList.getGraphicsCommandList()->SetGraphicsRootConstantBufferView(
                (UINT)rhi::GlobalRootSignatureSlot::MaterialDataCBV, 
                alloc.resource->GetGPUVirtualAddress() + alloc.offset
            );
        }

        template<typename T>
		inline void bindLightingData(rhi::d3d12CommandList& cmdList, const T& data) const {
		    auto alloc = dynamicBuffers->allocate(frameIndex, sizeof(T), 256);
		    memcpy(alloc.cpuAddress, &data, sizeof(T));
		    cmdList.getGraphicsCommandList()->SetGraphicsRootConstantBufferView(
		        (UINT)rhi::GlobalRootSignatureSlot::LightingDataCBV, 
		        alloc.resource->GetGPUVirtualAddress() + alloc.offset
		    );
		}

        template<typename T>
        inline void bindVoxelWorldData(rhi::d3d12CommandList& cmdList, const T& data) const {
            auto alloc = dynamicBuffers->allocate(frameIndex, sizeof(T), 256);
            memcpy(alloc.cpuAddress, &data, sizeof(T));
            cmdList.getGraphicsCommandList()->SetGraphicsRootConstantBufferView(
                (UINT)rhi::GlobalRootSignatureSlot::VoxelWorldDataCBV, 
                alloc.resource->GetGPUVirtualAddress() + alloc.offset
            );
        }

        inline void bindMaterial(rhi::d3d12CommandList& cmdList, const core::MaterialComponent& material) const {
            if (material.getSize() > 0) {
                uint32_t alignedSize = (material.getSize() + 255) & ~255;
                rhi::dynamicAllocation alloc = dynamicBuffers->allocate(frameIndex, alignedSize);
                memcpy(alloc.cpuAddress, material.getData(), material.getSize());
                cmdList.bindGraphicsMaterialData(alloc.gpuAddress);
            }
        }
    };
}