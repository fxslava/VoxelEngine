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
    // ==========================================================================
    // RENDER CONTEXT
    //
    // Everything a pass may read about the frame it is being asked to record.
    // Built fresh by whichever renderer is driving -- dx12Renderer for the game,
    // EditorRenderer for the viewport -- and handed to every pass unchanged.
    //
    // EVERY FIELD HAS AN INITIALISER, and that is not tidiness. Both renderers
    // declare this on the stack and then assign the fields one at a time; a field
    // one of them forgets is indeterminate, and reading it is undefined behaviour
    // that a debug build usually survives (the stack slot happens to be zero, or
    // /RTC catches it) and an optimised build usually does not. A pass added
    // later that consults a field only one renderer sets is the exact shape of a
    // bug that reproduces in Release and nowhere else -- so the defaults below
    // make "forgot to set it" mean identity matrices and zero sizes, which is
    // visibly wrong rather than randomly wrong.
    // ==========================================================================
    struct RenderContext {
        graphicsDevice* device = nullptr;
        dynamicBufferManager* dynamicBuffers = nullptr;
        entt::registry* registry = nullptr;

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

        DirectX::XMMATRIX viewMatrix = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX projMatrix = DirectX::XMMatrixIdentity();

        DirectX::XMMATRIX prevViewMatrix = DirectX::XMMatrixIdentity();
        DirectX::XMMATRIX prevProjMatrix = DirectX::XMMatrixIdentity();

        uint32_t frameIndex = 0;
        uint64_t absoluteFrameCount = 0;

        uint32_t renderWidth = 0;
        uint32_t renderHeight = 0;

        uint32_t displayWidth = 0;
        uint32_t displayHeight = 0;

        gpuResource* currentBackBuffer = nullptr;
        D3D12_CPU_DESCRIPTOR_HANDLE currentRtv{ 0 };

        // Authored editor-grid state, republished every frame by the renderer.
        // Passes read it; nothing in the graph owns it.
        GridSettings grid;

        // What the viewport is being asked to show. Read in three places: the
        // G-buffer passes pick a wireframe PSO off it, DebugViewPass and
        // LightingPass use it to decide which of the two resolves SceneColor,
        // and TAAPass stands down for the debug modes.
        //
        // Lit by default, so a renderer that never sets it draws the shipping
        // pipeline rather than something surprising.
        ViewportRenderMode viewMode = ViewportRenderMode::Lit;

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

        /// The same block, on the compute root signature. A separate function
        /// rather than a flag because the two D3D12 calls are genuinely
        /// different entry points and the wrong one binds nothing at all --
        /// silently, with the shader reading whatever the last graphics pass
        /// left in that slot.
        template<typename T>
        inline void bindComputeVoxelWorldData(rhi::d3d12CommandList& cmdList, const T& data) const {
            auto alloc = dynamicBuffers->allocate(frameIndex, sizeof(T), 256);
            memcpy(alloc.cpuAddress, &data, sizeof(T));
            cmdList.getGraphicsCommandList()->SetComputeRootConstantBufferView(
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