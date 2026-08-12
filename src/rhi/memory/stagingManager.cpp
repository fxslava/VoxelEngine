#include "rhi/memory/stagingManager.h"
#include "rhi/pipeline/pipelineManager.h"
#include <d3dx12/d3dx12.h>

#include "core/logger.h"
#include "core/renderContracts.h"

namespace rhi {
    size_t stagingManager::alignOffset(size_t offset, size_t alignment) {
        return (offset + (alignment - 1)) & ~(alignment - 1);
    }

    bool stagingManager::initialize(graphicsDevice* dev, PipelineManager* pm, size_t poolSizeInBytes) {
        device = dev;
        pManager = pm;
        capacity = poolSizeInBytes;
        
        auto native = device->getNativeDevice();
        native->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&commandAllocator));
        native->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, commandAllocator.Get(), nullptr, IID_PPV_ARGS(&commandList));
        commandList->Close(); // Start closed

        stagingBuffer.create(device->getAllocator(), capacity, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        mappedPtr = static_cast<uint8_t*>(stagingBuffer.map());

        std::wstring computePath = core::getAssetFullPath(L"shaders/generate_mips.hlsl"); 

        ShaderDesc csDesc = { computePath, L"CSMain", L"cs_6_5", {} };
        mipGenPSO = pManager->getComputePSO("MipGenPSO", csDesc);

        return true;
    }

    bool stagingManager::uploadBuffer(gpuBuffer* dest, const void* data, size_t size) {
        if (!dest || !data || size == 0) return false;

        // Bounds first. Without this the memcpy below writes past the end of the
        // mapped upload heap whenever the pool is nearly full -- silent heap
        // corruption whose symptom is a wrong mesh somewhere else entirely.
        if (size > capacity) {
            LOG_ERROR("[Staging] Buffer upload of {} MiB exceeds the {} MiB staging pool; "
                      "the resource will be left empty.",
                      size / (1024ull * 1024ull), capacity / (1024ull * 1024ull));
            return false;
        }

        if (currentOffset == 0) {
            commandAllocator->Reset();
            commandList->Reset(commandAllocator.Get(), nullptr);
        }

        currentOffset = alignOffset(currentOffset, 256);

        if (currentOffset + size > capacity) {
            submitAndWait();

            // submit() closed the list and zeroed the offset; reopen it, since
            // this upload still has to be recorded.
            commandAllocator->Reset();
            commandList->Reset(commandAllocator.Get(), nullptr);
        }

        memcpy(mappedPtr + currentOffset, data, size);

        // Explicit barriers to prevent data corruption
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = dest->getNative();
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = dest->getState();
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        
        commandList->ResourceBarrier(1, &b);
        commandList->CopyBufferRegion(dest->getNative(), 0, stagingBuffer.getNative(), currentOffset, size);
        
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_GENERIC_READ;
        commandList->ResourceBarrier(1, &b);
        
        dest->setState(D3D12_RESOURCE_STATE_GENERIC_READ);
        currentOffset += size;
        return true;
    }

    bool stagingManager::uploadTexture(gpuTexture* destResource, const void* data, uint32_t width, uint32_t height, uint32_t bytesPerPixel) {
        if (!destResource || !data || width == 0 || height == 0) return false;

        ID3D12Resource* nativeTex = destResource->getNative();

        UINT64 requiredSize = GetRequiredIntermediateSize(nativeTex, 0, 1);

        D3D12_SUBRESOURCE_DATA texData = {};
        texData.pData = data;
        texData.RowPitch = static_cast<LONG_PTR>(width) * bytesPerPixel;
        texData.SlicePitch = texData.RowPitch * height;

        // Larger than the pool will ever be able to hold, so no amount of
        // flushing helps. Handled rather than refused -- see the header.
        if (requiredSize > capacity) {
            return uploadOversizedTexture(destResource, texData, requiredSize);
        }

        if (currentOffset == 0) {
            commandAllocator->Reset();
            commandList->Reset(commandAllocator.Get(), nullptr);
        }

        currentOffset = alignOffset(currentOffset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);

        // Fits, but not alongside what is already staged: flush and start over
        // at offset zero. submit() waits, so the pool is free afterwards.
        if (currentOffset + requiredSize > capacity) {
            submitAndWait();

            // The flush left the list closed; reopen it for this copy.
            commandAllocator->Reset();
            commandList->Reset(commandAllocator.Get(), nullptr);
        }

        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = nativeTex;
        barrier.Transition.StateBefore = destResource->getState();
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

        if (barrier.Transition.StateBefore != barrier.Transition.StateAfter) {
            commandList->ResourceBarrier(1, &barrier);
            destResource->setState(D3D12_RESOURCE_STATE_COPY_DEST);
        }

        UpdateSubresources(
            commandList.Get(), 
            nativeTex, 
            stagingBuffer.getNative(), 
            currentOffset, 
            0, 1, &texData
        );

        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        commandList->ResourceBarrier(1, &barrier);
        destResource->setState(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

        currentOffset += requiredSize;

        return true;
    }

    // ==========================================================================
    // OVERSIZED TEXTURES
    //
    // Leaves the manager exactly as submit() would: pool empty, command list
    // closed, GPU idle. That is what lets generateMips() -- which the caller
    // runs straight afterwards -- reopen the list through its own
    // `currentOffset == 0` guard and carry on as if nothing unusual happened.
    // ==========================================================================
    bool stagingManager::uploadOversizedTexture(gpuTexture* destResource,
                                                const D3D12_SUBRESOURCE_DATA& source,
                                                uint64_t requiredSize) {
        // Anything already staged goes out first, so uploads still complete in
        // the order they were requested, and so the list is closed and the
        // allocator is free for us to reset below.
        submit();

        gpuBuffer oneShot;
        if (!oneShot.create(device->getAllocator(),
                            static_cast<size_t>(requiredSize),
                            D3D12_HEAP_TYPE_UPLOAD,
                            D3D12_RESOURCE_STATE_GENERIC_READ)) {
            // Reported rather than thrown. This is reachable from a UI action --
            // hovering an asset tile is enough -- and a std::terminate is not an
            // acceptable answer to "that texture is bigger than your free VRAM".
            LOG_ERROR("[Staging] Could not allocate a {} MiB upload buffer for an oversized texture; "
                      "the asset will not be uploaded.", requiredSize / (1024ull * 1024ull));
            return false;
        }

        LOG_WARN("[Staging] Texture needs {} MiB, larger than the {} MiB staging pool — uploading it "
                 "through a dedicated buffer. This blocks; consider downsizing the source asset.",
                 requiredSize / (1024ull * 1024ull), capacity / (1024ull * 1024ull));

        commandAllocator->Reset();
        commandList->Reset(commandAllocator.Get(), nullptr);

        ID3D12Resource* nativeTex = destResource->getNative();

        D3D12_RESOURCE_BARRIER barrier = {};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = nativeTex;
        barrier.Transition.StateBefore = destResource->getState();
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

        if (barrier.Transition.StateBefore != barrier.Transition.StateAfter) {
            commandList->ResourceBarrier(1, &barrier);
            destResource->setState(D3D12_RESOURCE_STATE_COPY_DEST);
        }

        UpdateSubresources(commandList.Get(), nativeTex, oneShot.getNative(), 0, 0, 1, &source);

        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        commandList->ResourceBarrier(1, &barrier);
        destResource->setState(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

        // Submitted here rather than through submit(), which early-returns while
        // currentOffset is zero -- the pool was deliberately not used.
        commandList->Close();
        ID3D12CommandList* lists[] = { commandList.Get() };
        device->getMainQueue()->getNativeQueue()->ExecuteCommandLists(1, lists);

        lastSubmittedFence = device->getMainQueue()->signal();
        device->getMainQueue()->waitForFence(lastSubmittedFence);

        // Only safe because of the wait above: the copy source cannot be freed
        // while the GPU may still be reading it.
        oneShot.destroy();
        return true;
    }

    void stagingManager::generateMips(gpuTexture* texture) {
        uint32_t mips = texture->getMipLevels(); 
        if (mips <= 1) return;

        if (currentOffset == 0) {
            commandAllocator->Reset();
            commandList->Reset(commandAllocator.Get(), nullptr);
        }

        commandList->SetPipelineState(mipGenPSO.Get());
        commandList->SetComputeRootSignature(pManager->getGlobalRootSignature());
        
        ID3D12DescriptorHeap* heaps[] = { device->getRegistry()->getHeap() };
        commandList->SetDescriptorHeaps(1, heaps);

        D3D12_GPU_DESCRIPTOR_HANDLE heapStart = device->getRegistry()->getHeap()->GetGPUDescriptorHandleForHeapStart();

        commandList->SetComputeRootDescriptorTable((UINT)GlobalRootSignatureSlot::BindlessSRV, heapStart);
        commandList->SetComputeRootDescriptorTable((UINT)GlobalRootSignatureSlot::BindlessUAV, heapStart);

        uint32_t srcWidth = texture->getWidth();
        uint32_t srcHeight = texture->getHeight();

        for (uint32_t i = 1; i < mips; ++i) {
            uint32_t dstWidth = std::max(1u, srcWidth >> 1);
            uint32_t dstHeight = std::max(1u, srcHeight >> 1);

            // 1. Transition ONLY the target mip (i) into the UAV (write) state
            D3D12_RESOURCE_BARRIER uavBarrier = {};
            uavBarrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            uavBarrier.Transition.pResource = texture->getNative();
            uavBarrier.Transition.Subresource = i; // Target the specific mip!
            uavBarrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            uavBarrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            commandList->ResourceBarrier(1, &uavBarrier);

            renderer::PushConstants constants = {};
            constants.vbIdx = texture->getSrv().index;
            constants.chunkId = texture->getMipUav(i).index;
            constants.materialId = i - 1; // Read from the previous mip
            constants.extraData = 0;

            commandList->SetComputeRoot32BitConstants(0, sizeof(renderer::PushConstants) / 4, &constants, 0);

            uint32_t groupsX = (dstWidth + 7) / 8;
            uint32_t groupsY = (dstHeight + 7) / 8;
            commandList->Dispatch(groupsX, groupsY, 1);

            // 2. Right after writing, transition THIS SAME mip (i) back to the READ state.
            // Why? Because on the next loop iteration (when i becomes i+1),
            // we will be reading from it!
            uavBarrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            uavBarrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            commandList->ResourceBarrier(1, &uavBarrier);

            srcWidth = dstWidth;
            srcHeight = dstHeight;
        }

        // =========================================================
        // REMOVED: the global transition of the texture back to PIXEL_SHADER_RESOURCE.
        // We no longer need it, because inside the loop we already
        // returned every touched mip back to the read state!
        // =========================================================
    }

    uint64_t stagingManager::submit() {
        if (currentOffset == 0) return lastSubmittedFence;
        
        commandList->Close();
        ID3D12CommandList* lists[] = { commandList.Get() };
        device->getMainQueue()->getNativeQueue()->ExecuteCommandLists(1, lists);
        
        // Signal the queue but DO NOT wait!
        lastSubmittedFence = device->getMainQueue()->signal(); 
        
        // IMPORTANT ARCHITECTURAL RULE:
        // Since we don't wait, we cannot reset currentOffset here.
        // If we reset it, the next upload would overwrite data the GPU is still copying!
        // Safe async upload will require a ring buffer, or waiting before the NEXT allocation.
        // For now we use the simple approach: block the CPU only when trying to upload something new
        // while the old data hasn't left yet (works 90% of the time since uploads come in blocks).
        
        device->getMainQueue()->waitForFence(lastSubmittedFence); // TEMPORARILY keep the block to avoid memory corruption until we build a ring buffer!
        currentOffset = 0;
        
        return lastSubmittedFence;
    }

    void stagingManager::submitAndWait() {
        submit();
        device->getMainQueue()->waitForFence(lastSubmittedFence);
    }

    void stagingManager::destroy() {
        if (mappedPtr) {
            stagingBuffer.unmap();
            mappedPtr = nullptr;
        }
        stagingBuffer.attach(nullptr, D3D12_RESOURCE_STATE_COMMON);
        commandList.Reset();
        commandAllocator.Reset();
    }
}
