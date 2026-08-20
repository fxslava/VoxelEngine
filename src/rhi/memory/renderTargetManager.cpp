#include "rhi/memory/renderTargetManager.h"
#include "core/logger.h"

#include <algorithm>
#include <exception>
#include <new>

namespace renderer {

    // ==========================================================================
    // ALLOCATION FAILURE -- THE CONTRACT FOR THIS WHOLE FILE
    //
    // (Section note, not a comment on allocationFits() alone. It governs both
    // create*Internal() functions and the four public accessors below.)
    //
    // ⚠️ EVERY CREATION PATH BELOW USED TO IGNORE ITS OWN RETURN VALUE, and that
    // is the whole of the "raising a pool size crashes on boot" bug.
    //
    // gpuBuffer::create() reports an out-of-memory D3D12MA::CreateResource by
    // returning false and leaving `resource` null. createBufferInternal()
    // discarded that bool, so the pool gained an entry holding a gpuBuffer with
    // no D3D12 resource behind it, and getPersistentBuffer() handed back a
    // PERFECTLY NON-NULL pointer to it. Every caller in the engine guards with
    // `if (!buffer) return false;` -- and every one of those guards passed.
    //
    // What the null resource then did depended on which caller got it:
    //
    //   getSharedHandle()  -> nullptr -> CudaManager::importDx12Buffer() returns
    //                         0, which IS checked, so the voxel cache degraded
    //                         politely. This is why the failure looked
    //                         intermittent rather than universal.
    //   getGpuAddress()    -> 0, bound as a vertex buffer / root UAV address.
    //                         That is a device removal a frame or two later,
    //                         with a call stack pointing at the draw rather than
    //                         at the allocation, which is why it never got
    //                         traced back to here.
    //
    // So the contract is now spelled out and enforced in one place: a creation
    // that cannot be met returns an entry with a NULL smart pointer, the public
    // acquire/getPersistent* functions return nullptr, and NOTHING BROKEN IS
    // EVER PUT IN THE POOL -- a subsequent request at a smaller size has to find
    // no entry and mint a fresh one, which is exactly how a caller falls back to
    // a safe default budget.
    // ==========================================================================
    bool renderTargetManager::allocationFits(uint64_t bytes, const std::string& name) const {
        if (bytes == 0) {
            LOG_ERROR("[RenderTargets] '{}' was asked for at zero bytes; refusing.", name);
            return false;
        }

        // D3D12 caps a single buffer resource well below this, but the multiply
        // that produces `bytes` is the caller's and a 32-bit overflow upstream
        // shows up here as an absurd width. Cheaper to name it than to let
        // CreateResource report E_INVALIDARG with no size in the message.
        constexpr uint64_t kAbsurd = 64ull * 1024ull * 1024ull * 1024ull;   // 64 GiB
        if (bytes >= kAbsurd) {
            LOG_ERROR("[RenderTargets] '{}' asked for {:.2f} GiB, which is past anything this "
                      "engine allocates; refusing without troubling the driver.",
                      name, bytes / (1024.0 * 1024.0 * 1024.0));
            return false;
        }

        if (!allocator) return true;   // tests and headless paths

        D3D12MA::Budget local = {};
        allocator->GetBudget(&local, nullptr);

        // No budget reported means no IDXGIAdapter3 underneath -- a WARP device
        // or an old runtime. Pass, rather than refusing every allocation on a
        // machine where the question cannot be asked.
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
            return newPt;   // .texture stays null
        }

        // The try/catch is not decoration: a texture's views come out of
        // poolDescriptorAllocator::allocate(), which THROWS on an exhausted heap
        // -- see acquire()'s reclaim path, which exists precisely because of it.
        // Under memory pressure that unwind would otherwise pass through the
        // render graph's pass declaration, which has no handler.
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
            return newPb;   // .buffer stays null
        }

        // 64-bit throughout. The pool sizes are user-settable now, and 286
        // million vertices at 60 bytes is past what a 32-bit product holds.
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

            // isValid() as well as the bool: createWithViews() reports the
            // allocation, and this also catches the CreateSharedHandle half of
            // it, which fails after the resource itself exists.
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
        if (!newPt.texture) return nullptr;   // refused; nothing broken enters the pool

        gpuTexture* result = newPt.texture.get();
        texturePool.push_back(std::move(newPt));
        return result;
    }

    gpuTexture* renderTargetManager::getPersistentTarget(const textureDesc& desc, const std::string& name) {
        for (size_t i = 0; i < texturePool.size(); ++i) {
            PooledTexture& pt = texturePool[i];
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

            // ⚠️ THE ENTRY IS ERASED, NOT LEFT HOLDING A NULL. The old resource
            // is already retired, so this slot names nothing either way -- but a
            // surviving entry would be MATCHED BY NAME by the next call and,
            // because its desc is the one that just failed, would keep failing
            // the `pt.desc == desc` test and retire-and-refuse forever. Erasing
            // it means a caller retrying at a smaller size finds no entry and
            // mints a fresh one, which is what makes a fallback budget work.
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
        if (!newPb.buffer) return nullptr;   // refused; nothing broken enters the pool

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

            // Erased rather than left holding a null -- see the same case in
            // getPersistentTarget() above for why a surviving entry would make
            // the failure permanent instead of recoverable. This is the path a
            // pool resize takes, so it is the one that has to let the caller
            // come back at a smaller budget.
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
