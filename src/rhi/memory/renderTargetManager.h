#pragma once
#include "rhi/device/d3d12CommandQueue.h"
#include "rhi/memory/bindlessRegistry.h"
#include "rhi/memory/bufferDesc.h"
#include "rhi/memory/poolDescriptorAllocator.h"
#include "rhi/memory/textureDesc.h"
#include "rhi/resources/gpuResource.h"
#include "rhi/resources/gpuTexture.h"

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <memory>
#include <string>
#include <vector>

namespace renderer {
    using namespace rhi;

    struct managedRenderTarget {
        gpuTexture* texture = nullptr;
        bindlessIndex srv;
        bindlessIndex uav;
    };

    struct managedBuffer {
        gpuBuffer* buffer = nullptr;
        bindlessIndex srv;
        bindlessIndex uav;
    };

    class renderTargetManager {
    private:
        ID3D12Device* device = nullptr;
        D3D12MA::Allocator* allocator = nullptr;
        d3d12CommandQueue* queue = nullptr;
        poolDescriptorAllocator* rtvHeap = nullptr;
        bindlessRegistry* registry = nullptr;

        struct PooledTexture {
            std::unique_ptr<gpuTexture> texture;
            textureDesc desc;
            std::string name;

            uint64_t lastUsedFrame = 0;
            bool isFree = true;
            bool isPersistent = false;
        };

        struct PooledBuffer {
            std::unique_ptr<gpuBuffer> buffer;
            bufferDesc desc;
            std::string name;

            uint64_t lastUsedFrame = 0;
            bool isFree = true;
            bool isPersistent = false;
        };

        struct RetiredResource {
            std::unique_ptr<gpuTexture> texture;
            std::unique_ptr<gpuBuffer> buffer;
            uint64_t fenceValue = 0;
        };

        std::vector<PooledTexture> texturePool;
        std::vector<PooledBuffer> bufferPool;
        std::vector<RetiredResource> retiredResources;

        uint64_t frameCounter = 1;

        PooledTexture createTextureInternal(const textureDesc& desc, const std::string& name);

        PooledBuffer createBufferInternal(const bufferDesc& desc, const std::string& name);

        bool allocationFits(uint64_t bytes, const std::string& name) const;

        static constexpr uint64_t kBudgetHeadroomBytes = 256ull * 1024ull * 1024ull;

        uint64_t retirementFence();

        void retireTexture(PooledTexture& entry, uint64_t fence);
        void retireBuffer(PooledBuffer& entry, uint64_t fence);

        uint32_t retireFreeTextures(uint64_t minIdleFrames);
        uint32_t retireFreeBuffers(uint64_t minIdleFrames);

    public:
        static constexpr uint64_t kRetentionFrames = 2;

        static constexpr uint32_t kRtvHeadroom = 8;

        static constexpr uint32_t suggestedRtvBudget(uint32_t rtvsPerFrame) {
            return rtvsPerFrame * static_cast<uint32_t>(kRetentionFrames + 2);
        }

        void initialize(ID3D12Device* dev,
                        D3D12MA::Allocator* memoryAllocator,
                        d3d12CommandQueue* mainQueue,
                        poolDescriptorAllocator* rtvAllocator,
                        bindlessRegistry* bindlessReg);
        void destroy();

        void clearAll();

        gpuTexture* acquire(const textureDesc& desc, const std::string& name);

        gpuTexture* getPersistentTarget(const textureDesc& desc, const std::string& name);
        void release(gpuTexture* texture);
        void clearPersistent();

        gpuBuffer* acquireBuffer(const bufferDesc& desc, const std::string& name);

        gpuBuffer* getPersistentBuffer(const bufferDesc& desc, const std::string& name);

        bool releasePersistentBuffer(const std::string& name);

        void releaseBuffer(gpuBuffer* buffer);

        void endFrame();

        void retireAllTransients();

        void flushRetired(bool waitForGpu);

        size_t getPooledTextureCount() const { return texturePool.size(); }
        size_t getPooledBufferCount() const { return bufferPool.size(); }
        size_t getRetiredCount() const { return retiredResources.size(); }
        uint64_t getFrameCounter() const { return frameCounter; }
    };
}
