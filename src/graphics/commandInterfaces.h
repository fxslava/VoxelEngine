#pragma once
#include <cstdint>
#include "graphics/descriptorInterfaces.h" // For descriptorHandle

// Forward declarations to avoid including d3d12.h everywhere
struct ID3D12Resource;
struct ID3D12CommandList;

namespace graphics {

    class gpuResource;

    // =========================================
    // Command List Interface
    // =========================================
    class iCommandList {
    public:
        virtual ~iCommandList() = default;

        // Prepares the list for recording commands for a specific frame
        virtual void reset(uint32_t frameIndex) = 0;
        
        // Ends recording
        virtual void close() = 0;

        // Resource state transitions (Barriers)
        virtual void transitionBarrier(gpuResource* resource, D3D12_RESOURCE_STATES stateAfter) = 0;
        
        // Basic rendering commands
        virtual void clearRenderTarget(const descriptorHandle& rtvHandle, const float color[4]) = 0;
        virtual void clearDepthStencil(const descriptorHandle& dsvHandle, float depth = 1.0f, uint8_t stencil = 0) = 0;

    	// Pipeline setup
		virtual void setPipelineState(ID3D12PipelineState* pso) = 0;
		virtual void setGraphicsRootSignature(ID3D12RootSignature* rootSig) = 0;
        virtual void setGraphicsRootConstantBufferView(uint32_t rootParameterIndex, D3D12_GPU_VIRTUAL_ADDRESS bufferLocation) = 0;
		virtual void setViewport(const D3D12_VIEWPORT& viewport) = 0;
		virtual void setScissorRect(const D3D12_RECT& rect) = 0;
		virtual void setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY topology) = 0;

		// Rendering
        virtual void setRenderTarget(const descriptorHandle& rtvHandle, const descriptorHandle* dsvHandle = nullptr) = 0;
        virtual void setVertexBuffers(uint32_t startSlot, uint32_t numViews, const D3D12_VERTEX_BUFFER_VIEW* views) = 0;
        virtual void setIndexBuffer(const D3D12_INDEX_BUFFER_VIEW* view) = 0;
        virtual void drawIndexedInstanced(uint32_t indexCount, uint32_t instanceCount, uint32_t startIndex, int32_t baseVertex, uint32_t startInstance) = 0;
        virtual void drawInstanced(uint32_t vertexCount, uint32_t instanceCount, uint32_t startVertex, uint32_t startInstance) = 0;

        // Compute
        virtual void setComputeRootSignature(ID3D12RootSignature* rootSig) = 0;
        virtual void setComputeRoot32BitConstants(UINT rootParam, UINT count, const void* data, UINT offset) = 0;
        virtual void setComputeRootConstantBufferView(UINT rootParam, D3D12_GPU_VIRTUAL_ADDRESS address) = 0;
        virtual void setComputeRootDescriptorTable(UINT rootParam, D3D12_GPU_DESCRIPTOR_HANDLE baseDescriptor) = 0;
        virtual void dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) = 0;

        // Returns raw underlying API object for execution
        virtual ID3D12CommandList* getNativeList() const = 0;

        // Debugging / Profiling
        virtual void beginEvent(uint8_t r, uint8_t g, uint8_t b, const char* name) = 0;
        virtual void endEvent() = 0;
        virtual void setMarker(uint8_t r, uint8_t g, uint8_t b, const char* name) = 0;
    };

    // =========================================
    // Command Queue Interface
    // =========================================
    class iCommandQueue {
    public:
        virtual ~iCommandQueue() = default;

        // Executes a recorded command list
        virtual void executeCommandList(iCommandList* commandList) = 0;

        // Inserts a signal into the queue and returns the fence value to wait for
        virtual uint64_t signal() = 0;

        // Blocks the CPU until the queue reaches the specified fence value
        virtual void waitForFenceValue(uint64_t fenceValue) = 0;

        // Blocks the CPU until ALL commands in the queue are finished
        virtual void flush() = 0;
    };
}