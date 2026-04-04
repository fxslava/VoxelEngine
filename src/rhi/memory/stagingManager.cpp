#include "rhi/memory/stagingManager.h"
#include "rhi/pipeline/pipelineManager.h"
#include <stdexcept>
#include <d3dx12/d3dx12.h>

#include "renderer/renderContracts.h"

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
        if (currentOffset == 0) {
            commandAllocator->Reset();
            commandList->Reset(commandAllocator.Get(), nullptr);
        }

        currentOffset = alignOffset(currentOffset, 256);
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

        if (currentOffset == 0) {
            commandAllocator->Reset();
            commandList->Reset(commandAllocator.Get(), nullptr);
        }

        currentOffset = alignOffset(currentOffset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);

        if (currentOffset + requiredSize > capacity) {
            submitAndWait();
            if (requiredSize > capacity) {
                throw std::runtime_error("Texture is too large for the current Staging Buffer pool size!");
            }
        }

        D3D12_SUBRESOURCE_DATA texData = {};
        texData.pData = data;
        texData.RowPitch = static_cast<LONG_PTR>(width * bytesPerPixel); 
        texData.SlicePitch = texData.RowPitch * height;                  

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

        // Слот 3: t0, space0 (Отсюда шейдер будет читать bindlessSRVs)
        commandList->SetComputeRootDescriptorTable(3, heapStart);
        
        // Слот 6: u0, space0 (Сюда шейдер будет писать bindlessUAVs)
        commandList->SetComputeRootDescriptorTable(6, heapStart);

        uint32_t srcWidth = texture->getWidth();
        uint32_t srcHeight = texture->getHeight();

        for (uint32_t i = 1; i < mips; ++i) {
            uint32_t dstWidth = std::max(1u, srcWidth >> 1);
            uint32_t dstHeight = std::max(1u, srcHeight >> 1);

            // 1. Переводим ТОЛЬКО целевой мип (i) в состояние UAV (Запись)
            D3D12_RESOURCE_BARRIER uavBarrier = {};
            uavBarrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            uavBarrier.Transition.pResource = texture->getNative();
            uavBarrier.Transition.Subresource = i; // Указываем конкретный мип!
            uavBarrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            uavBarrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            commandList->ResourceBarrier(1, &uavBarrier);

            renderer::PushConstants constants = {};
            constants.vbIdx = texture->getSrv().index;
            constants.chunkId = texture->getMipUav(i).index;
            constants.materialId = i - 1; // Читаем из предыдущего мипа
            constants.extraData = 0;

            commandList->SetComputeRoot32BitConstants(0, sizeof(renderer::PushConstants) / 4, &constants, 0);

            uint32_t groupsX = (dstWidth + 7) / 8;
            uint32_t groupsY = (dstHeight + 7) / 8;
            commandList->Dispatch(groupsX, groupsY, 1);

            // 2. Сразу после записи переводим ЭТОТ ЖЕ мип (i) обратно в режим ЧТЕНИЯ.
            // Зачем? Потому что на следующей итерации цикла (когда i станет i+1),
            // мы будем из него читать!
            uavBarrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            uavBarrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            commandList->ResourceBarrier(1, &uavBarrier);

            srcWidth = dstWidth;
            srcHeight = dstHeight;
        }

        // =========================================================
        // УДАЛЕНО: Глобальный возврат текстуры в PIXEL_SHADER_RESOURCE.
        // Нам это больше не нужно, так как внутри цикла мы уже 
        // вернули каждый затронутый мип обратно в чтение!
        // =========================================================
    }

    uint64_t stagingManager::submit() {
        if (currentOffset == 0) return lastSubmittedFence;
        
        commandList->Close();
        ID3D12CommandList* lists[] = { commandList.Get() };
        device->getMainQueue()->getNativeQueue()->ExecuteCommandLists(1, lists);
        
        // Сигнализируем очередь, но НЕ ЖДЕМ!
        lastSubmittedFence = device->getMainQueue()->signal(); 
        
        // ВАЖНОЕ АРХИТЕКТУРНОЕ ПРАВИЛО:
        // Так как мы не ждем, мы не можем обнулить currentOffset здесь.
        // Если мы его обнулим, следующая загрузка затрет данные, которые GPU еще копирует!
        // Для безопасного async upload нам нужно будет сделать Ring Buffer или ждать перед СЛЕДУЮЩЕЙ аллокацией.
        // Пока мы используем простой подход: блокируем CPU только если пытаемся загрузить что-то новое, 
        // а старое еще не ушло (это будет работать 90% времени, так как загрузка идет блоками).
        
        device->getMainQueue()->waitForFence(lastSubmittedFence); // ВРЕМЕННО оставим блок, чтобы не сломать память, пока не сделаем Ring Buffer!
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
