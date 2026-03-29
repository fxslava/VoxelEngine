#pragma once
#include "graphics/commandInterfaces.h"
#include <d3d12.h>
#include <wrl.h>
#include <vector>

namespace graphics {
    class d3d12CommandList : public iCommandList {
    private:
        Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commandList;
        std::vector<Microsoft::WRL::ComPtr<ID3D12CommandAllocator>> commandAllocators;

    public:
        bool initialize(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type, uint32_t frameCount);

        void reset(uint32_t frameIndex) override;
        void close() override;
        
        void transitionBarrier(gpuResource* resource, D3D12_RESOURCE_STATES stateAfter) override;
        void clearRenderTarget(const descriptorHandle& rtvHandle, const float color[4]) override;
        void clearDepthStencil(const descriptorHandle& dsvHandle, float depth = 1.0f, uint8_t stencil = 0) override;

		// Pipeline setup
		void setPipelineState(ID3D12PipelineState* pso) override;
		void setGraphicsRootSignature(ID3D12RootSignature* rootSig) override;
        void setGraphicsRootConstantBufferView(uint32_t rootParameterIndex, D3D12_GPU_VIRTUAL_ADDRESS bufferLocation) override;
		void setViewport(const D3D12_VIEWPORT& viewport) override;
		void setScissorRect(const D3D12_RECT& rect) override;
		void setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY topology) override;

		// Rendering
    	void setRenderTarget(const descriptorHandle& rtvHandle, const descriptorHandle* dsvHandle = nullptr) override;
		void setVertexBuffers(uint32_t startSlot, uint32_t numViews, const D3D12_VERTEX_BUFFER_VIEW* views) override;
        void setIndexBuffer(const D3D12_INDEX_BUFFER_VIEW* view) override;
        void drawIndexedInstanced(uint32_t indexCount, uint32_t instanceCount, uint32_t startIndex, int32_t baseVertex, uint32_t startInstance) override;
		void drawInstanced(uint32_t vertexCount, uint32_t instanceCount, uint32_t startVertex, uint32_t startInstance) override;

        void setDescriptorHeaps(ID3D12DescriptorHeap* const* ppHeaps, uint32_t count);
        void setGraphicsRoot32BitConstant(uint32_t rootParameterIndex, uint32_t srcData, uint32_t destOffsetIn32BitValues);
        void setGraphicsRootDescriptorTable(uint32_t rootParameterIndex, D3D12_GPU_DESCRIPTOR_HANDLE baseDescriptor);

        // Compute
        void setComputeRootSignature(ID3D12RootSignature* rootSig) override;
        void setComputeRoot32BitConstants(UINT rootParam, UINT count, const void* data, UINT offset) override;
        void setComputeRootConstantBufferView(UINT rootParam, D3D12_GPU_VIRTUAL_ADDRESS address) override;
        void setComputeRootDescriptorTable(UINT rootParam, D3D12_GPU_DESCRIPTOR_HANDLE baseDescriptor) override;
        void dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) override;

        ID3D12CommandList* getNativeList() const override;
        ID3D12GraphicsCommandList* getGraphicsCommandList() const; // For internal DX12 specific logic

        // Debugging / Profiling
        void beginEvent(uint8_t r, uint8_t g, uint8_t b, const char* name) override;
        void endEvent() override;
        void setMarker(uint8_t r, uint8_t g, uint8_t b, const char* name) override;
    };
}