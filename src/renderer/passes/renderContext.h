#pragma once
#include <entt/entt.hpp>
#include <DirectXMath.h>
#include "scene/camera.h"
#include "scene/components.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/dynamicBufferManager.h"
#include "rhi/resources/gpuResource.h"
#include "core/renderContracts.h"
#include "core/grassSettings.h"

namespace core {
    class MaterialLibrary;
}

namespace renderer {
    struct RenderContext {
        graphicsDevice* device = nullptr;
        dynamicBufferManager* dynamicBuffers = nullptr;
        entt::registry* registry = nullptr;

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

        // Optional capture sink. Valid only while recording this graph.
        const std::string* captureOutput = nullptr;
        gpuResource** captureSunDepth = nullptr;
        gpuResource* currentBackBuffer = nullptr;
        D3D12_CPU_DESCRIPTOR_HANDLE currentRtv{ 0 };

        GridSettings grid;
        GrassSettings grass;

        CursorBoxSettings cursor;

        // Batched world-space boxes, for the toroidal clipmap view and anything else that
        // needs more than one. Copied per frame like every other setting here; a few
        // hundred boxes is ~10 KiB, and a pointer would put a lifetime on a debug view.
        DebugBoxSettings debugBoxes;

        // What the editor wants one texel of GBuffer_WorldPos for. Inactive on almost every
        // frame -- it is set by a click, served once, and the pass matches answers back to
        // it by id.
        WorldPosProbeRequest worldPosProbe;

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
