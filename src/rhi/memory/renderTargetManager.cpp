#include "rhi/memory/renderTargetManager.h"
#include "core/logger.h"

#include <algorithm>

namespace renderer {

    renderTargetManager::PooledTexture renderTargetManager::createTextureInternal(const textureDesc& desc, const std::string& name) {
        PooledTexture newPt;
        newPt.texture = std::make_unique<gpuTexture>();
        newPt.desc = desc;
        newPt.name = name;
        newPt.isFree = false;
        newPt.lastUsedFrame = frameCounter;

        if (!desc.isDepthStencil) {
            D3D12_CLEAR_VALUE clearVal = {};
            clearVal.Format = desc.format;
            std::copy(std::begin(desc.clearColor), std::end(desc.clearColor), clearVal.Color);

            newPt.texture->createTexture2DWithViews(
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
            newPt.texture->createDepthWithViews(
                device,
                allocator,
                nullptr,
                desc.width, desc.height, desc.format
            );
        }

        newPt.texture->setName(name);
        return newPt;
    }

    renderTargetManager::PooledBuffer renderTargetManager::createBufferInternal(const bufferDesc& desc, const std::string& name) {
        PooledBuffer newPb;
        newPb.buffer = std::make_unique<gpuBuffer>();
        newPb.desc = desc;
        newPb.name = name;
        newPb.isFree = false;
        newPb.lastUsedFrame = frameCounter;

        size_t bufferSize = static_cast<size_t>(desc.numElements) * desc.elementStride;

        newPb.buffer->createWithViews(
            device,
            allocator,
            registry,
            bufferSize,
            desc.elementStride,
            desc.isUAV,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_NONE,
            desc.isShared
        );
        newPb.buffer->setName(name);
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

        // Starts at 1 rather than 0 so that a freshly created entry, stamped
        // with the current frame, is never mistaken for one that has been idle
        // since before the manager existed.
        frameCounter = 1;
    }

    void renderTargetManager::destroy() {
        clearAll();
    }

    void renderTargetManager::clearAll() {
        // Everything goes, including resources the GPU may still be reading, so
        // the flush is not optional. This is a shutdown / device-reset path.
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

        flushRetired(/*waitForGpu*/ false);
    }

    // ==========================================================================
    // RETIREMENT
    // ==========================================================================

    uint64_t renderTargetManager::retirementFence() {
        // No queue means no GPU timeline to wait on -- the resource can be
        // destroyed as soon as the pool lets go of it. Only tests are in that
        // position; every renderer passes its main queue.
        if (!queue) return 0;

        // signal() enqueues after everything already submitted, which is exactly
        // the set of command lists that can still reference a free entry. The
        // list currently being recorded cannot: acquire() and release() never
        // move an entry that this frame has touched.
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

            // One signal for the whole sweep rather than one per entry: they are
            // all being retired at the same point on the queue's timeline.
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
        // Order matters. Idle time is measured against the frame that has just
        // ended, so the retirement sweep runs before the counter moves; the
        // drain then runs last, so anything retired a moment ago whose fence has
        // already completed is freed in the same call.
        retireFreeTextures(kRetentionFrames);
        retireFreeBuffers(kRetentionFrames);

        ++frameCounter;

        flushRetired(/*waitForGpu*/ false);
    }

    void renderTargetManager::retireAllTransients() {
        // Idle time zero: everything free and non-persistent goes, however
        // recently it was used. Entries still marked in-use belong to a graph
        // that has not been cleared, and retiring those would free a resource
        // its own pass still holds a pointer to.
        const uint32_t textures = retireFreeTextures(0);
        const uint32_t buffers  = retireFreeBuffers(0);

        if (textures > 0 || buffers > 0) {
            LOG_TRACE("[RenderTargets] Retired {} texture(s) and {} buffer(s) after a resolution change.",
                      textures, buffers);
        }

        flushRetired(/*waitForGpu*/ false);
    }

    // ==========================================================================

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

        // A miss means a new target, which means a new RTV. If the heap is close
        // to full, reclaim before minting rather than after: allocate() throws on
        // an empty heap, and the point of this whole class is that a viewport
        // drag can never reach that.
        if (!desc.isDepthStencil && rtvHeap && rtvHeap->getFreeCount() <= kRtvHeadroom) {
            // Idle time 1, not 0: an entry released earlier in *this* frame may
            // still be referenced by the command list being recorded right now.
            // Everything released by a previous frame is fair game, and blocking
            // on the fence below is what makes destroying it safe.
            const uint32_t reclaimed = retireFreeTextures(1);
            flushRetired(/*waitForGpu*/ true);

            LOG_WARN("[RenderTargets] RTV heap down to {} free slot(s) while acquiring '{}' "
                     "({}x{}); reclaimed {} pooled target(s).",
                     rtvHeap->getFreeCount(), name, desc.width, desc.height, reclaimed);
        }

        PooledTexture newPt = createTextureInternal(desc, name);
        gpuTexture* result = newPt.texture.get();
        texturePool.push_back(std::move(newPt));
        return result;
    }

    gpuTexture* renderTargetManager::getPersistentTarget(const textureDesc& desc, const std::string& name) {
        for (auto& pt : texturePool) {
            if (!pt.isPersistent || pt.name != name) continue;

            // Matched by name, but a persistent target is still sized. The TAA
            // histories are looked up this way and are sized to the render
            // resolution, so returning the existing one after that resolution
            // changed hands back a target of the wrong size -- which is bound
            // alongside correctly sized ones and removes the device. Rebuilding
            // in place keeps the name stable for the next lookup.
            if (pt.desc == desc) {
                pt.lastUsedFrame = frameCounter;
                return pt.texture.get();
            }

            // The old one is not destroyed here. It carries an RTV and a
            // bindless SRV that the previous frame's command list may still be
            // reading through, and this call happens while the next frame is
            // being declared -- so it goes through the retirement queue like
            // everything else.
            retireTexture(pt, retirementFence());

            PooledTexture rebuilt = createTextureInternal(desc, name);
            rebuilt.isPersistent = true;
            pt = std::move(rebuilt);
            return pt.texture.get();
        }

        PooledTexture newPt = createTextureInternal(desc, name);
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
        gpuBuffer* result = newPb.buffer.get();
        bufferPool.push_back(std::move(newPb));
        return result;
    }

    gpuBuffer* renderTargetManager::getPersistentBuffer(const bufferDesc& desc, const std::string& name) {
        for (auto& pb : bufferPool) {
            if (!pb.isPersistent || pb.name != name) continue;

            if (pb.desc == desc) {
                pb.lastUsedFrame = frameCounter;
                return pb.buffer.get();
            }

            // SAME NAME, DIFFERENT SIZE -- rebuild, exactly as getPersistentTarget
            // does above and for the same reason. This used to return the old
            // buffer and ignore the desc entirely, which was harmless only while
            // every persistent buffer was created once at a size fixed in the
            // source. The geometry cache's pools are now sized from a setting the
            // user can change at runtime, and handing back the previous buffer
            // there is not a stale-size bug that shows up on screen: the caller
            // imports it into CUDA for the number of bytes it ASKED for, so a
            // grown pool writes past the end of the allocation it was given.
            //
            // The old buffer goes through the retirement queue rather than being
            // destroyed here -- a command list recorded this frame may still name
            // it, and its CUDA import is the caller's to drop before it asks for
            // the new size.
            retireBuffer(pb, retirementFence());

            PooledBuffer rebuilt = createBufferInternal(desc, name);
            rebuilt.isPersistent = true;
            pb = std::move(rebuilt);
            return pb.buffer.get();
        }

        PooledBuffer newPb = createBufferInternal(desc, name);
        newPb.isPersistent = true;
        gpuBuffer* result = newPb.buffer.get();
        bufferPool.push_back(std::move(newPb));
        return result;
    }

    bool renderTargetManager::releasePersistentBuffer(const std::string& name) {
        for (auto it = bufferPool.begin(); it != bufferPool.end(); ++it) {
            if (!it->isPersistent || it->name != name) continue;

            // Through the retirement queue, like every other release here: the
            // caller has dropped its CUDA import, but a command list recorded
            // this frame may still name the resource.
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
