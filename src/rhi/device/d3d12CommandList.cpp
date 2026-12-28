#include "core/vgTrace.h"
﻿#include "rhi/device/d3d12CommandList.h"
#include "rhi/resources/gpuResource.h"

#if defined(USE_PROFILING)
    #include <pix3.h>
#endif

namespace rhi {
    bool d3d12CommandList::initialize(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type, uint32_t frameCount) {
        commandAllocators.resize(frameCount);

        for (uint32_t i = 0; i < frameCount; i++) {
            if (FAILED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&commandAllocators[i])))) {
                return false;
            }
        }

        if (FAILED(device->CreateCommandList(0, type, commandAllocators[0].Get(), nullptr, IID_PPV_ARGS(&commandList)))) {
            return false;
        }

        return SUCCEEDED(commandList->Close());
    }

    void d3d12CommandList::reset(uint32_t frameIndex) {
        auto& allocator = commandAllocators.at(frameIndex);
        DX_CHECK(allocator->Reset());
        DX_CHECK(commandList->Reset(allocator.Get(), nullptr));
    }

    void d3d12CommandList::close() {
        DX_CHECK(commandList->Close());
    }

    void d3d12CommandList::transitionBarrier(gpuResource* resource, D3D12_RESOURCE_STATES stateAfter) {
        if (!resource || !resource->isValid() || resource->getState() == stateAfter) {
            return;
        }

        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        barrier.Transition.pResource = resource->getNative();
        barrier.Transition.StateBefore = resource->getState();
        barrier.Transition.StateAfter = stateAfter;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

        vgtrace::barriers(commandList.Get(),1, &barrier);

        resource->setState(stateAfter);
    }

    void d3d12CommandList::clearRenderTarget(const descriptorHandle& rtvHandle, const float color[4]) {
        commandList->ClearRenderTargetView(rtvHandle.cpuHandle, color, 0, nullptr);
    }

	void d3d12CommandList::clearDepthStencil(const descriptorHandle& dsvHandle, float depth, uint8_t stencil) {
        commandList->ClearDepthStencilView(dsvHandle.cpuHandle, D3D12_CLEAR_FLAG_DEPTH, depth, stencil, 0, nullptr);
    }

    void d3d12CommandList::bindGraphicsBindlessHeaps(ID3D12DescriptorHeap* heap) {
	    auto heapStart = heap->GetGPUDescriptorHandleForHeapStart();
	    commandList->SetGraphicsRootDescriptorTable((UINT)GlobalRootSignatureSlot::BindlessSRV, heapStart);
	    commandList->SetGraphicsRootDescriptorTable((UINT)GlobalRootSignatureSlot::BindlessUAV, heapStart);
	}

	void d3d12CommandList::bindComputeBindlessHeaps(ID3D12DescriptorHeap* heap) {
	    auto heapStart = heap->GetGPUDescriptorHandleForHeapStart();
	    commandList->SetComputeRootDescriptorTable((UINT)GlobalRootSignatureSlot::BindlessSRV, heapStart);
	    commandList->SetComputeRootDescriptorTable((UINT)GlobalRootSignatureSlot::BindlessUAV, heapStart);
	}

    void d3d12CommandList::bindGraphicsSceneData(D3D12_GPU_VIRTUAL_ADDRESS cbvAddress) {
        commandList->SetGraphicsRootConstantBufferView((UINT)GlobalRootSignatureSlot::SceneDataCBV, cbvAddress);
    }

    void d3d12CommandList::bindGraphicsMaterialData(D3D12_GPU_VIRTUAL_ADDRESS cbvAddress) {
        commandList->SetGraphicsRootConstantBufferView((UINT)GlobalRootSignatureSlot::MaterialDataCBV, cbvAddress);
    }

    void d3d12CommandList::setRenderTarget(const descriptorHandle& rtvHandle, const descriptorHandle* dsvHandle) {
        D3D12_CPU_DESCRIPTOR_HANDLE dsvHandleRaw = {};
        if (dsvHandle) {
            dsvHandleRaw = dsvHandle->cpuHandle;
            commandList->OMSetRenderTargets(1, &rtvHandle.cpuHandle, FALSE, &dsvHandleRaw);
        } else {
            commandList->OMSetRenderTargets(1, &rtvHandle.cpuHandle, FALSE, nullptr);
        }
    }

	void d3d12CommandList::setPipelineState(ID3D12PipelineState* pso) {
	    commandList->SetPipelineState(pso);
	}

	void d3d12CommandList::setGraphicsRootSignature(ID3D12RootSignature* rootSig) {
	    commandList->SetGraphicsRootSignature(rootSig);
	}

    void d3d12CommandList::setGraphicsRoot32BitConstants(UINT rootParam, UINT count, const void* data, UINT offset = 0) {
        commandList->SetGraphicsRoot32BitConstants(rootParam, count, data, offset);
    }

    void d3d12CommandList::setGraphicsRootConstantBufferView(uint32_t rootParameterIndex, D3D12_GPU_VIRTUAL_ADDRESS bufferLocation) {
        commandList->SetGraphicsRootConstantBufferView(rootParameterIndex, bufferLocation);
    }

	void d3d12CommandList::setViewport(const D3D12_VIEWPORT& viewport) {
	    commandList->RSSetViewports(1, &viewport);
	}

	void d3d12CommandList::setScissorRect(const D3D12_RECT& rect) {
	    commandList->RSSetScissorRects(1, &rect);
	}

	void d3d12CommandList::setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY topology) {
	    commandList->IASetPrimitiveTopology(topology);
	}

	void d3d12CommandList::setVertexBuffers(uint32_t startSlot, uint32_t numViews, const D3D12_VERTEX_BUFFER_VIEW* views) {
	    commandList->IASetVertexBuffers(startSlot, numViews, views);
	}

    void d3d12CommandList::setIndexBuffer(const D3D12_INDEX_BUFFER_VIEW* view) {
        commandList->IASetIndexBuffer(view);
    }

    void d3d12CommandList::drawIndexedInstanced(uint32_t indexCount, uint32_t instanceCount, uint32_t startIndex, int32_t baseVertex, uint32_t startInstance) {
        if (vgtrace::recording) ++vgtrace::recording->draws;
        commandList->DrawIndexedInstanced(indexCount, instanceCount, startIndex, baseVertex, startInstance);
    }

	void d3d12CommandList::drawInstanced(uint32_t vertexCount, uint32_t instanceCount, uint32_t startVertex, uint32_t startInstance) {
        if (vgtrace::recording) ++vgtrace::recording->draws;
        commandList->DrawInstanced(vertexCount, instanceCount, startVertex, startInstance);
	}

    ID3D12CommandList* d3d12CommandList::getNativeList() const {
        return commandList.Get();
    }

    ID3D12GraphicsCommandList* d3d12CommandList::getGraphicsCommandList() const {
        return commandList.Get();
    }

    void d3d12CommandList::setDescriptorHeaps(ID3D12DescriptorHeap* const* ppHeaps, uint32_t count) {
        commandList->SetDescriptorHeaps(count, ppHeaps);
    }

    void d3d12CommandList::setGraphicsRoot32BitConstant(uint32_t rootParameterIndex, uint32_t srcData, uint32_t destOffsetIn32BitValues) {
        commandList->SetGraphicsRoot32BitConstant(rootParameterIndex, srcData, destOffsetIn32BitValues);
    }

    void d3d12CommandList::setGraphicsRootDescriptorTable(uint32_t rootParameterIndex, D3D12_GPU_DESCRIPTOR_HANDLE baseDescriptor) {
        commandList->SetGraphicsRootDescriptorTable(rootParameterIndex, baseDescriptor);
    }

    void d3d12CommandList::setComputeRootSignature(ID3D12RootSignature* rootSig) {
        commandList->SetComputeRootSignature(rootSig);
    }

    void d3d12CommandList::setComputeRoot32BitConstants(UINT rootParam, UINT count, const void* data, UINT offset = 0) {
        commandList->SetComputeRoot32BitConstants(rootParam, count, data, offset);
    }

    void d3d12CommandList::setComputeRootConstantBufferView(UINT rootParam, D3D12_GPU_VIRTUAL_ADDRESS address) {
        commandList->SetComputeRootConstantBufferView(rootParam, address);
    }

    void d3d12CommandList::setComputeRootDescriptorTable(UINT rootParam, D3D12_GPU_DESCRIPTOR_HANDLE baseDescriptor) {
        commandList->SetComputeRootDescriptorTable(rootParam, baseDescriptor);
    }

    void d3d12CommandList::dispatch(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ) {
        vgtrace::dispatch(commandList.Get(),groupsX, groupsY, groupsZ);
    }

    void d3d12CommandList::executeIndirect(ID3D12CommandSignature* commandSignature, uint32_t maxCommandCount, gpuResource* argumentBuffer, uint64_t argumentBufferOffset, gpuResource* countBuffer, uint64_t countBufferOffset) {
	    ID3D12Resource* argNative = argumentBuffer ? argumentBuffer->getNative() : nullptr;
	    ID3D12Resource* countNative = countBuffer ? countBuffer->getNative() : nullptr;

        if (vgtrace::recording) {
            ++vgtrace::recording->indirect;
            vgtrace::recording->limit += maxCommandCount;
        }
        commandList->ExecuteIndirect(
	        commandSignature,
	        maxCommandCount,
	        argNative,
	        argumentBufferOffset,
	        countNative,
	        countBufferOffset
	    );
	}

    void d3d12CommandList::beginEvent(uint8_t r, uint8_t g, uint8_t b, const char* name) {
#if defined(USE_PROFILING)
        PIXBeginEvent(commandList.Get(), PIX_COLOR(r, g, b), name);
#endif
    }

    void d3d12CommandList::endEvent() {
#if defined(USE_PROFILING)
        PIXEndEvent(commandList.Get());
#endif
    }

    void d3d12CommandList::setMarker(uint8_t r, uint8_t g, uint8_t b, const char* name) {
#if defined(USE_PROFILING)
        PIXSetMarker(commandList.Get(), PIX_COLOR(r, g, b), name);
#endif
    }
}
