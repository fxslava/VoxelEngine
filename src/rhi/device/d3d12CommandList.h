#pragma once
#include "rhi/resources/gpuResource.h"
#include "rhi/memory/descriptorInterfaces.h"
#include "core/dxHelper.h"
#include <vector>

namespace rhi {

    // [NEW] Жесткий контракт нашей Глобальной Root Signature
	enum class GlobalRootSignatureSlot : UINT {
        PushConstants     = 0, // b0
        SceneDataCBV      = 1, // b1 (Матрицы камеры, время)
        MaterialDataCBV   = 2, // b2 (Параметры PBR)
        LightingDataCBV   = 3, // b3 (Конфигурация света)
        VoxelWorldDataCBV = 4, // b4 (Данные воксельного мира) [NEW]
        BindlessSRV       = 5, // ВСЕ текстуры и буферы на чтение (t0, spaces 0-10) [SHIFTED]
        BindlessUAV       = 6  // ВСЕ текстуры и буферы на запись (u0, spaces 0-10) [SHIFTED]
    };

    class d3d12CommandList {
    private:
        Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commandList;
        std::vector<Microsoft::WRL::ComPtr<ID3D12CommandAllocator>> commandAllocators;

    public:
        bool initialize(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type, uint32_t frameCount);

        void reset(uint32_t frameIndex);
        void close();
        
        void transitionBarrier(gpuResource* resource, D3D12_RESOURCE_STATES stateAfter);
        void clearRenderTarget(const descriptorHandle& rtvHandle, const float color[4]);
        void clearDepthStencil(const descriptorHandle& dsvHandle, float depth = 1.0f, uint8_t stencil = 0);

        // ==========================================
        // [NEW] СЕМАНТИЧЕСКИЙ BINDING API
        // ==========================================
        void bindGraphicsBindlessHeaps(ID3D12DescriptorHeap* heap);
        void bindComputeBindlessHeaps(ID3D12DescriptorHeap* heap);
        void bindGraphicsSceneData(D3D12_GPU_VIRTUAL_ADDRESS cbvAddress);
        void bindGraphicsMaterialData(D3D12_GPU_VIRTUAL_ADDRESS cbvAddress);

        template<typename T>
        void pushGraphicsConstants(const T& constants) {
            static_assert(sizeof(T) % 4 == 0, "Constants size must be multiple of 4 bytes");
            commandList->SetGraphicsRoot32BitConstants(
                static_cast<UINT>(GlobalRootSignatureSlot::PushConstants), 
                sizeof(T) / 4, &constants, 0);
        }

        template<typename T>
        void pushComputeConstants(const T& constants) {
            static_assert(sizeof(T) % 4 == 0, "Constants size must be multiple of 4 bytes");
            commandList->SetComputeRoot32BitConstants(
                static_cast<UINT>(GlobalRootSignatureSlot::PushConstants), 
                sizeof(T) / 4, &constants, 0);
        }
        // ==========================================

        // Pipeline setup (старые методы оставляем для внутренней работы)
        void setPipelineState(ID3D12PipelineState* pso);
        void setGraphicsRootSignature(ID3D12RootSignature* rootSig);
        void setGraphicsRoot32BitConstants(UINT rootParam, UINT count, const void* data, UINT offset);
        void setGraphicsRootConstantBufferView(uint32_t rootParameterIndex, D3D12_GPU_VIRTUAL_ADDRESS bufferLocation);
        void setViewport(const D3D12_VIEWPORT& viewport);
        void setScissorRect(const D3D12_RECT& rect);
        void setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY topology);

        // Rendering
        void setRenderTarget(const descriptorHandle& rtvHandle, const descriptorHandle* dsvHandle = nullptr);
        void setVertexBuffers(uint32_t startSlot, uint32_t numViews, const D3D12_VERTEX_BUFFER_VIEW* views);
        void setIndexBuffer(const D3D12_INDEX_BUFFER_VIEW* view);
        void drawIndexedInstanced(uint32_t indexCount, uint32_t instanceCount, uint32_t startIndex, int32_t baseVertex, uint32_t startInstance);
        void drawInstanced(uint32_t vertexCount, uint32_t instanceCount, uint32_t startVertex, uint32_t startInstance);

        void setDescriptorHeaps(ID3D12DescriptorHeap* const* ppHeaps, uint32_t count);
        void setGraphicsRoot32BitConstant(uint32_t rootParameterIndex, uint32_t srcData, uint32_t destOffsetIn32BitValues);
        void setGraphicsRootDescriptorTable(uint32_t rootParameterIndex, D3D12_GPU_DESCRIPTOR_HANDLE baseDescriptor);

        // Compute
        void setComputeRootSignature(ID3D12RootSignature* rootSig);
        void setComputeRoot32BitConstants(UINT rootParam, UINT count, const void* data, UINT offset);
        void setComputeRootConstantBufferView(UINT rootParam, D3D12_GPU_VIRTUAL_ADDRESS address);
        void setComputeRootDescriptorTable(UINT rootParam, D3D12_GPU_DESCRIPTOR_HANDLE baseDescriptor);
        void dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ);

        void executeIndirect(ID3D12CommandSignature* commandSignature, uint32_t maxCommandCount, 
                     gpuResource* argumentBuffer, uint64_t argumentBufferOffset, 
                     gpuResource* countBuffer = nullptr, uint64_t countBufferOffset = 0);

        ID3D12CommandList* getNativeList() const;
        ID3D12GraphicsCommandList* getGraphicsCommandList() const; 

        // Debugging / Profiling
        void beginEvent(uint8_t r, uint8_t g, uint8_t b, const char* name);
        void endEvent();
        void setMarker(uint8_t r, uint8_t g, uint8_t b, const char* name);
    };
}