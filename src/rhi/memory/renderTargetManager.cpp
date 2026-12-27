#include "rhi/memory/renderTargetManager.h"
#include "core/logger.h"

#include <algorithm>
#include <exception>
#include <new>

namespace renderer {
    bool renderTargetManager::allocationFits(uint64_t bytes, const std::string& name) const {
        if (bytes == 0) {
            LOG_ERROR("[RenderTargets] '{}' was asked for at zero bytes; refusing.", name);
            return false;
        }

        constexpr uint64_t kAbsurd = 64ull * 1024ull * 1024ull * 1024ull;
        if (bytes >= kAbsurd) {
            LOG_ERROR("[RenderTargets] '{}' asked for {:.2f} GiB, which is past anything this "
                      "engine allocates; refusing without troubling the driver.",
                      name, bytes / (1024.0 * 1024.0 * 1024.0));
            return false;
        }

        if (!allocator) return true;

        D3D12MA::Budget local = {};
        allocator->GetBudget(&local, nullptr);

        if (local.BudgetBytes == 0) return true;

        const uint64_t used = local.UsageBytes;
        const uint64_t ceiling = (local.BudgetBytes > kBudgetHeadroomBytes)
                               ? (local.BudgetBytes - kBudgetHeadroomBytes) : 0ull;

        if (used >= ceiling || bytes > (ceiling - used)) {
            LOG_ERROR("[RenderTargets] '{}' wants {:.1f} MiB but only {:.1f} MiB of the "
                      "adapter's {:.1f} MiB budget is unclaimed (headroom {:.0f} MiB reserved for "
                      "the swap chain and descriptor heaps). Refusing -- the caller is expected "
                      "to fall back to a smaller budget rather than to run without this.",
                      name,
                      bytes / (1024.0 * 1024.0),
                      (ceiling > used ? ceiling - used : 0ull) / (1024.0 * 1024.0),
                      local.BudgetBytes / (1024.0 * 1024.0),
                      kBudgetHeadroomBytes / (1024.0 * 1024.0));
            return false;
        }

        return true;
    }

    renderTargetManager::PooledTexture renderTargetManager::createTextureInternal(const textureDesc& desc, const std::string& name) {
        PooledTexture newPt;
        newPt.desc = desc;
        newPt.name = name;
        newPt.isFree = false;
        newPt.lastUsedFrame = frameCounter;

        if (desc.width == 0 || desc.height == 0) {
            LOG_ERROR("[RenderTargets] '{}' was asked for at {}x{}; refusing.",
                      name, desc.width, desc.height);
            return newPt;
        }

        try {
            bool ok = false;
            newPt.texture = std::make_unique<gpuTexture>();

            if (!desc.isDepthStencil) {
                D3D12_CLEAR_VALUE clearVal = {};
                clearVal.Format = desc.format;
                std::copy(std::begin(desc.clearColor), std::end(desc.clearColor), clearVal.Color);

                ok = newPt.texture->createTexture2DWithViews(
                    device,
                    allocator,
                    registry,
                    rtvHeap,
                    desc.width, desc.height,
                    desc.format,
                    desc.allowUAV,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_FLAG_NONE,
                    &clearVal,
                    desc.mipLevels,
                    desc.shared
                );
            } else {
                ok = newPt.texture->createDepthWithViews(
                    device,
                    allocator,
                    nullptr,
                    desc.width, desc.height, desc.format
                );
            }

            if (!ok || !newPt.texture->isValid()) {
                LOG_ERROR("[RenderTargets] Could not create '{}' ({}x{}, DXGI format {}, {} mip(s)); "
                          "the caller gets nullptr rather than a target with no resource behind it.",
                          name, desc.width, desc.height,
                          static_cast<uint32_t>(desc.format), desc.mipLevels);
                newPt.texture.reset();
                return newPt;
            }

            newPt.texture->setName(name);
        } catch (const std::exception& e) {
            LOG_ERROR("[RenderTargets] Creating '{}' ({}x{}) threw: {}. Treated as an allocation "
                      "failure.", name, desc.width, desc.height, e.what());
            newPt.texture.reset();
        } catch (...) {
            LOG_ERROR("[RenderTargets] Creating '{}' ({}x{}) threw a non-standard exception. "
                      "Treated as an allocation failure.", name, desc.width, desc.height);
            newPt.texture.reset();
        }

        return newPt;
    }

    renderTargetManager::PooledBuffer renderTargetManager::createBufferInternal(const bufferDesc& desc, const std::string& name) {
        PooledBuffer newPb;
        newPb.desc = desc;
        newPb.name = name;
        newPb.isFree = false;
        newPb.lastUsedFrame = frameCounter;

        if (desc.numElements == 0 || desc.elementStride == 0) {
            LOG_ERROR("[RenderTargets] '{}' was asked for at {} x {} bytes; refusing.",
                      name, desc.numElements, desc.elementStride);
            return newPb;
        }

        const uint64_t bufferSize = static_cast<uint64_t>(desc.numElements)
                                  * static_cast<uint64_t>(desc.elementStride);

        if (!allocationFits(bufferSize, name)) return newPb;

        try {
            newPb.buffer = std::make_unique<gpuBuffer>();

            const bool ok = newPb.buffer->createWithViews(
                device,
                allocator,
                registry,
                static_cast<size_t>(bufferSize),
                desc.elementStride,
                desc.isUAV,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_NONE,
                desc.isShared
            );

            if (!ok || !newPb.buffer->isValid()) {
                LOG_ERROR("[RenderTargets] Could not create '{}' ({} x {} B = {:.1f} MiB{}); "
                          "the caller gets nullptr rather than a buffer with no resource behind it.",
                          name, desc.numElements, desc.elementStride,
                          bufferSize / (1024.0 * 1024.0),
                          desc.isShared ? ", CUDA-shared" : "");
                newPb.buffer.reset();
                return newPb;
            }

            newPb.buffer->setName(name);
        } catch (const std::bad_alloc&) {
            LOG_ERROR("[RenderTargets] Host memory exhausted creating '{}' ({:.1f} MiB).",
                      name, bufferSize / (1024.0 * 1024.0));
            newPb.buffer.reset();
        } catch (const std::exception& e) {
            LOG_ERROR("[RenderTargets] Creating '{}' ({:.1f} MiB) threw: {}. Treated as an "
                      "allocation failure.", name, bufferSize / (1024.0 * 1024.0), e.what());
            newPb.buffer.reset();
        } catch (...) {
            LOG_ERROR("[RenderTargets] Creating '{}' ({:.1f} MiB) threw a non-standard exception. "
                      "Treated as an allocation failure.", name, bufferSize / (1024.0 * 1024.0));
            newPb.buffer.reset();
        }

        return newPb;
    }

    void renderTargetManager::initialize(ID3D12Device* dev,
                                         D3D12MA::Allocator* memoryAllocator,
                                         d3d12CommandQueue* mainQueue,
                                         poolDescriptorAllocator* rtvAllocator,
                                         bindlessRegistry* bindlessReg) {
        device    = dev;
        allocator = memoryAllocator;
        queue     = mainQueue;
        rtvHeap   = rtvAllocator;
        registry  = bindlessReg;

        frameCounter = 1;
    }

    void renderTargetManager::destroy() {
        clearAll();
    }

    void renderTargetManager::clearAll() {
        if (queue) queue->flush();

        retiredResources.clear();
        texturePool.clear();
        bufferPool.clear();
    }

    void renderTargetManager::clearPersistent() {
        const uint64_t fence = retirementFence();

        for (auto& pt : texturePool) {
            if (pt.isPersistent) retireTexture(pt, fence);
        }
        for (auto& pb : bufferPool) {
            if (pb.isPersistent) retireBuffer(pb, fence);
        }

        texturePool.erase(std::remove_if(texturePool.begin(), texturePool.end(),
            [](const PooledTexture& pt) { return pt.texture == nullptr; }), texturePool.end());
        bufferPool.erase(std::remove_if(bufferPool.begin(), bufferPool.end(),
            [](const PooledBuffer& pb) { return pb.buffer == nullptr; }), bufferPool.end());

        flushRetired( false);
    }

    uint64_t renderTargetManager::retirementFence() {
        if (!queue) return 0;

        return queue->signal();
    }

    void renderTargetManager::retireTexture(PooledTexture& entry, uint64_t fence) {
        if (!entry.texture) return;

        RetiredResource retired;
        retired.texture = std::move(entry.texture);
        retired.fenceValue = fence;
        retiredResources.push_back(std::move(retired));
    }

    void renderTargetManager::retireBuffer(PooledBuffer& entry, uint64_t fence) {
        if (!entry.buffer) return;

        RetiredResource retired;
        retired.buffer = std::move(entry.buffer);
        retired.fenceValue = fence;
        retiredResources.push_back(std::move(retired));
    }

    uint32_t renderTargetManager::retireFreeTextures(uint64_t minIdleFrames) {
        uint32_t retiredCount = 0;
        uint64_t fence = 0;
        bool haveFence = false;

        for (auto& pt : texturePool) {
            if (!pt.isFree || pt.isPersistent || !pt.texture) continue;
            if (frameCounter - pt.lastUsedFrame < minIdleFrames) continue;

            if (!haveFence) {
                fence = retirementFence();
                haveFence = true;
            }
            retireTexture(pt, fence);
            ++retiredCount;
        }

        if (retiredCount > 0) {
            texturePool.erase(std::remove_if(texturePool.begin(), texturePool.end(),
                [](const PooledTexture& pt) { return pt.texture == nullptr; }), texturePool.end());
        }
        return retiredCount;
    }

    uint32_t renderTargetManager::retireFreeBuffers(uint64_t minIdleFrames) {
        uint32_t retiredCount = 0;
        uint64_t fence = 0;
        bool haveFence = false;

        for (auto& pb : bufferPool) {
            if (!pb.isFree || pb.isPersistent || !pb.buffer) continue;
            if (frameCounter - pb.lastUsedFrame < minIdleFrames) continue;

            if (!haveFence) {
                fence = retirementFence();
                haveFence = true;
            }
            retireBuffer(pb, fence);
            ++retiredCount;
        }

        if (retiredCount > 0) {
            bufferPool.erase(std::remove_if(bufferPool.begin(), bufferPool.end(),
                [](const PooledBuffer& pb) { return pb.buffer == nullptr; }), bufferPool.end());
        }
        return retiredCount;
    }

    void renderTargetManager::flushRetired(bool waitForGpu) {
        if (retiredResources.empty()) return;

        if (waitForGpu && queue) {
            uint64_t highest = 0;
            for (const auto& retired : retiredResources) {
                highest = std::max(highest, retired.fenceValue);
            }
            queue->waitForFence(highest);
        }

        retiredResources.erase(std::remove_if(retiredResources.begin(), retiredResources.end(),
            [&](const RetiredResource& retired) {
                return !queue || queue->isFenceComplete(retired.fenceValue);
            }), retiredResources.end());
    }

    void renderTargetManager::endFrame() {
        retireFreeTextures(kRetentionFrames);
        retireFreeBuffers(kRetentionFrames);

        if (frameCounter % 30 == 0 && allocator) {
            uint64_t transient=0, persistent=0, histories=0;
            for (const auto& t:texturePool) {
                if (!t.texture) continue;
                auto bytes=t.texture->getAllocationSize();
                (t.isPersistent ? persistent : transient)+=bytes;
                if (t.name.rfind("TAA_History_",0)==0 || t.name.rfind("EyeState",0)==0) histories+=bytes;
            }
            D3D12MA::Budget local{};
            allocator->GetBudget(&local,nullptr);
            LOG_INFO("[GraphMemory] frame {} transient {} persistent {} histories {} local {}",
                     frameCounter,transient,persistent,histories,local.UsageBytes);
        }
        ++frameCounter;

        flushRetired( false);
    }

    void renderTargetManager::retireAllTransients() {
        const uint32_t textures = retireFreeTextures(0);
        const uint32_t buffers  = retireFreeBuffers(0);

        if (textures > 0 || buffers > 0) {
            LOG_TRACE("[RenderTargets] Retired {} texture(s) and {} buffer(s) after a resolution change.",
                      textures, buffers);
        }

        flushRetired( false);
    }

    gpuTexture* renderTargetManager::acquire(const textureDesc& desc, const std::string& name) {
        for (auto& pt : texturePool) {
            if (pt.isFree && !pt.isPersistent && pt.desc == desc) {
                pt.isFree = false;
                pt.name = name;
                pt.lastUsedFrame = frameCounter;
                pt.texture->setName(name);
                return pt.texture.get();
            }
        }

        if (!desc.isDepthStencil && rtvHeap && rtvHeap->getFreeCount() <= kRtvHeadroom) {
            const uint32_t reclaimed = retireFreeTextures(1);
            flushRetired( true);

            LOG_WARN("[RenderTargets] RTV heap down to {} free slot(s) while acquiring '{}' "
                     "({}x{}); reclaimed {} pooled target(s).",
                     rtvHeap->getFreeCount(), name, desc.width, desc.height, reclaimed);
        }

        PooledTexture newPt = createTextureInternal(desc, name);
        if (!newPt.texture) return nullptr;

        gpuTexture* result = newPt.texture.get();
        texturePool.push_back(std::move(newPt));
        return result;
    }

    gpuTexture* renderTargetManager::getPersistentTarget(const textureDesc& desc, const std::string& name) {
        for (size_t i = 0; i < texturePool.size(); ++i) {
            PooledTexture& pt = texturePool[i];
            if (!pt.isPersistent || pt.name != name) continue;

            if (pt.desc == desc) {
                pt.lastUsedFrame = frameCounter;
                return pt.texture.get();
            }

            retireTexture(pt, retirementFence());

            PooledTexture rebuilt = createTextureInternal(desc, name);

            if (!rebuilt.texture) {
                texturePool.erase(texturePool.begin() + static_cast<ptrdiff_t>(i));
                return nullptr;
            }

            rebuilt.isPersistent = true;
            pt = std::move(rebuilt);
            return pt.texture.get();
        }

        PooledTexture newPt = createTextureInternal(desc, name);
        if (!newPt.texture) return nullptr;

        newPt.isPersistent = true;
        gpuTexture* result = newPt.texture.get();
        texturePool.push_back(std::move(newPt));
        return result;
    }

    void renderTargetManager::release(gpuTexture* texture) {
        if (!texture) return;
        for (auto& pt : texturePool) {
            if (pt.texture.get() == texture) {
                pt.isFree = true;
                pt.lastUsedFrame = frameCounter;
                return;
            }
        }
    }

    gpuBuffer* renderTargetManager::acquireBuffer(const bufferDesc& desc, const std::string& name) {
        for (auto& pb : bufferPool) {
            if (pb.isFree && !pb.isPersistent && pb.desc == desc) {
                pb.isFree = false;
                pb.name = name;
                pb.lastUsedFrame = frameCounter;
                pb.buffer->setName(name);
                return pb.buffer.get();
            }
        }

        PooledBuffer newPb = createBufferInternal(desc, name);
        if (!newPb.buffer) return nullptr;

        gpuBuffer* result = newPb.buffer.get();
        bufferPool.push_back(std::move(newPb));
        return result;
    }

    gpuBuffer* renderTargetManager::getPersistentBuffer(const bufferDesc& desc, const std::string& name) {
        for (size_t i = 0; i < bufferPool.size(); ++i) {
            PooledBuffer& pb = bufferPool[i];
            if (!pb.isPersistent || pb.name != name) continue;

            if (pb.desc == desc) {
                pb.lastUsedFrame = frameCounter;
                return pb.buffer.get();
            }

            retireBuffer(pb, retirementFence());

            PooledBuffer rebuilt = createBufferInternal(desc, name);

            if (!rebuilt.buffer) {
                bufferPool.erase(bufferPool.begin() + static_cast<ptrdiff_t>(i));
                return nullptr;
            }

            rebuilt.isPersistent = true;
            pb = std::move(rebuilt);
            return pb.buffer.get();
        }

        PooledBuffer newPb = createBufferInternal(desc, name);
        if (!newPb.buffer) return nullptr;

        newPb.isPersistent = true;
        gpuBuffer* result = newPb.buffer.get();
        bufferPool.push_back(std::move(newPb));
        return result;
    }

    bool renderTargetManager::releasePersistentBuffer(const std::string& name) {
        for (auto it = bufferPool.begin(); it != bufferPool.end(); ++it) {
            if (!it->isPersistent || it->name != name) continue;

            retireBuffer(*it, retirementFence());
            bufferPool.erase(it);
            return true;
        }
        return false;
    }

    void renderTargetManager::releaseBuffer(gpuBuffer* buffer) {
        if (!buffer) return;
        for (auto& pb : bufferPool) {
            if (pb.buffer.get() == buffer) {
                pb.isFree = true;
                pb.lastUsedFrame = frameCounter;
                return;
            }
        }
    }
}
