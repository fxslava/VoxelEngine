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

    // ==========================================================================
    // RENDER TARGET MANAGER
    //
    // The pool the render graph acquires its transients from, and -- because
    // every target it hands out carries an RTV and a bindless SRV -- the thing
    // that decides how long a descriptor stays occupied.
    //
    // TWO CLOCKS, AND THEY ARE NOT THE SAME CLOCK
    //
    // Retirement used to be driven by graphicsDevice::getFrameIndex(), which is
    // the swap chain's *ring* index: 0, 1, 0, 1. Ages were then computed as
    // `currentFrame - lastUsedFrame` over unsigned values, so half the
    // subtractions wrapped to ~1.8e19 and the other half never reached the
    // threshold. The practical effect was that a target released on an odd frame
    // was never collected at all, and a viewport resize -- which orphans a whole
    // GBuffer's worth of targets at the old size on every mouse-move event --
    // walked the RTV heap to exhaustion in a few dozen pixels of drag.
    //
    // So there are two clocks here now and they are kept apart deliberately:
    //
    //   * frameCounter -- monotonic, owned here, advanced by endFrame(). It
    //     answers "has this entry gone unused for a while", which is a question
    //     about the CPU's declaration of the graph.
    //   * the queue's fence -- answers "is the GPU still reading this", which is
    //     the only thing that makes destruction safe. A retired resource is held
    //     in retiredResources until its recorded fence value has been passed.
    //
    // Nothing here assumes present() flushes the queue. It does today, which is
    // what kept the old code from crashing more often than it did; the moment
    // that changes, an age-based scheme frees memory out from under a frame in
    // flight and this one does not.
    //
    // WHY THE POOL CANNOT SIMPLY GROW
    //
    // acquire() matches by description, so a resized viewport stops matching the
    // previous size's entries and mints new ones. Those orphans are correct to
    // keep for a frame or two -- a drag that jitters back to a size it just left
    // reuses them -- and fatal to keep forever. retireStaleTextures() draws that
    // line at kRetentionFrames, and acquire() escalates to a synchronous
    // reclaim when the descriptor heap is nearly full, so descriptor pressure
    // costs a stall instead of a crash.
    // ==========================================================================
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

        // A resource the pool has given up on, held until the GPU has passed
        // `fenceValue`. Exactly one of the two pointers is set.
        struct RetiredResource {
            std::unique_ptr<gpuTexture> texture;
            std::unique_ptr<gpuBuffer> buffer;
            uint64_t fenceValue = 0;
        };

        std::vector<PooledTexture> texturePool;
        std::vector<PooledBuffer> bufferPool;
        std::vector<RetiredResource> retiredResources;

        uint64_t frameCounter = 1;

        /// Mints a texture, or an entry whose `texture` is NULL when the
        /// allocation was refused. See the note on allocationFits().
        PooledTexture createTextureInternal(const textureDesc& desc, const std::string& name);

        /// The same for a buffer.
        PooledBuffer createBufferInternal(const bufferDesc& desc, const std::string& name);

        // ======================================================================
        // ⚠️ THE BOUNDS CHECK THAT RUNS *BEFORE* D3D12MA IS ASKED
        //
        // A request past the adapter's budget is refused here rather than
        // attempted, for two reasons that are not the same reason:
        //
        //   * An attempt that succeeds by spilling into system memory is worse
        //     than a refusal. The pools this class hands out are read by CUDA
        //     kernels over PCIe; a "successful" 8 GiB vertex pool on a 6 GiB
        //     card is a frame time nobody can diagnose from a counter.
        //   * An attempt that fails hard can take the DEVICE with it rather than
        //     just the allocation, and a removed device is not something the
        //     caller's `if (!buffer)` can fall back from.
        //
        // Deliberately advisory-conservative: it uses D3D12MA's own budget,
        // which is IDXGIAdapter3::QueryVideoMemoryInfo when the runtime provides
        // it, and passes everything when it is not available. It is a guard
        // against an order-of-magnitude mistake (a hand-edited config asking for
        // 16 GiB), not a precise accountant.
        //
        // ⚠️ BUFFERS ONLY, AND THE ASYMMETRY IS THE POINT. The buffers this
        // guards are the pools sized from a USER SETTING -- a hand-edited
        // engineConfig.json can ask for 16 GiB -- and their callers have a
        // smaller budget to fall back to. Render targets are sized by the
        // VIEWPORT: there is no smaller one to ask for, and refusing the frame's
        // G-buffer to avoid paging would trade a slow frame for no frame. They
        // are attempted and their failure is handled, not predicted.
        //
        // @return false when @p bytes cannot plausibly be met, having logged why.
        // ======================================================================
        bool allocationFits(uint64_t bytes, const std::string& name) const;

        /// Headroom, in bytes, the guard insists on leaving unclaimed. The swap
        /// chain, the descriptor heaps and every driver-side object live outside
        /// D3D12MA's accounting, so an allocation that exactly fills the budget
        /// is already over it.
        static constexpr uint64_t kBudgetHeadroomBytes = 256ull * 1024ull * 1024ull;

        /// Fence value a resource retired right now must be held past. Signals
        /// the queue, so everything submitted before this call is covered.
        /// Returns 0 when there is no queue, which means "safe to destroy now".
        uint64_t retirementFence();

        void retireTexture(PooledTexture& entry, uint64_t fence);
        void retireBuffer(PooledBuffer& entry, uint64_t fence);

        /// Moves free, non-persistent entries that have been idle for at least
        /// `minIdleFrames` into the retirement queue. Zero means "every free
        /// entry"; one means "every free entry the current frame has not
        /// touched". Returns how many were moved.
        uint32_t retireFreeTextures(uint64_t minIdleFrames);
        uint32_t retireFreeBuffers(uint64_t minIdleFrames);

    public:
        // How many frames a free transient is kept warm before it is retired.
        // Two is enough for a drag that oscillates between neighbouring sizes to
        // keep reusing the same entries, and short enough that a drag which
        // walks steadily through sizes holds no more than a few sets at once.
        static constexpr uint64_t kRetentionFrames = 2;

        // Slack the RTV heap must still have for acquire() to mint a target
        // without first forcing a reclaim. One deferred frame declares five
        // GBuffer targets plus SceneColor, so this is a little over one set.
        static constexpr uint32_t kRtvHeadroom = 8;

        /// How large an RTV heap a graph declaring `rtvsPerFrame` render targets
        /// needs, given this pool's retention policy: one set for the generation
        /// being built, one per frame of retention, and one more for the set
        /// still sitting in the retirement queue waiting on its fence.
        ///
        /// This is the number a viewport resize walks through -- each new size
        /// mints a fresh set and orphans the previous one -- so it is a budget
        /// rather than a guess. Sizing below it turns a fast drag into a
        /// descriptor-heap overflow; the reclaim path in acquire() then has to
        /// stall the GPU to stay inside it, which is correct but slow.
        static constexpr uint32_t suggestedRtvBudget(uint32_t rtvsPerFrame) {
            return rtvsPerFrame * static_cast<uint32_t>(kRetentionFrames + 2);
        }

        void initialize(ID3D12Device* dev,
                        D3D12MA::Allocator* memoryAllocator,
                        d3d12CommandQueue* mainQueue,
                        poolDescriptorAllocator* rtvAllocator,
                        bindlessRegistry* bindlessReg);
        void destroy();

        /// Drops everything, persistent entries included, after a full GPU
        /// flush. Only correct at shutdown or across a device reset: persistent
        /// buffers here are shared with CUDA and imported by pointer elsewhere.
        void clearAll();

        /// @return nullptr when the allocation was refused or failed. Callers
        ///         must check: an out-of-memory target used to come back as a
        ///         non-null object with no D3D12 resource inside it, which
        ///         every guard in the engine let through -- see the note at the
        ///         top of the .cpp.
        gpuTexture* acquire(const textureDesc& desc, const std::string& name);

        /// @return nullptr on failure, as acquire() does. A failed REBUILD also
        ///         forgets the name, so the next call at a smaller size mints a
        ///         fresh target rather than re-failing forever.
        gpuTexture* getPersistentTarget(const textureDesc& desc, const std::string& name);
        void release(gpuTexture* texture);
        void clearPersistent();

        /// @return nullptr on failure. See acquire().
        gpuBuffer* acquireBuffer(const bufferDesc& desc, const std::string& name);

        /// Looked up by NAME, but the description still has to match: a request
        /// under an existing name at a different size retires the old buffer and
        /// mints a new one, exactly as getPersistentTarget() does.
        ///
        /// ⚠️ A CUDA-SHARED BUFFER IS THE CALLER'S TO RE-IMPORT. The pointer
        /// returned after a rebuild is a different resource with a different
        /// shared handle, so anything holding a CUexternalMemory over the old
        /// one must destroy it BEFORE asking for the new size. PingPongMeshCache
        /// does this by destroy()-ing before it re-initialises.
        ///
        /// @return nullptr when the allocation was refused or failed -- which
        ///         for THIS function is the load-bearing case, because it is the
        ///         one a user-settable pool size flows through. A failed rebuild
        ///         forgets the name, so a caller that comes back with a smaller
        ///         budget gets a fresh buffer instead of the same refusal.
        gpuBuffer* getPersistentBuffer(const bufferDesc& desc, const std::string& name);

        /// Gives up a persistent buffer entirely: it is retired against the
        /// queue and its name is forgotten, so the next getPersistentBuffer()
        /// under that name mints a fresh one.
        ///
        /// Nothing else needs this, because a persistent buffer normally lives
        /// as long as the process. The geometry cache does: it holds ONE of two
        /// pools and the other's memory has to actually go away when the render
        /// mode switches, which a lookup that is simply never repeated does not
        /// achieve -- the entry would sit in the pool, allocated, forever.
        ///
        /// @return false if no persistent buffer of that name was held.
        bool releasePersistentBuffer(const std::string& name);

        void releaseBuffer(gpuBuffer* buffer);

        /// Ends the frame: advances the monotonic clock, retires transients that
        /// have gone unused, and destroys whatever the GPU has finished with.
        ///
        /// MUST be called after the frame's command list has been submitted. Any
        /// earlier and the fence taken here does not cover the commands that
        /// reference the resources being retired.
        void endFrame();

        /// Retires every transient regardless of age -- the resolution changed,
        /// so none of them will ever be matched again. Persistent entries are
        /// left alone: getPersistentTarget() and getPersistentBuffer() rebuild
        /// those in place when their description no longer matches, which is the
        /// only point at which a CUDA-shared buffer may be replaced -- there the
        /// caller is asking for the new size and knows to re-import it.
        void retireAllTransients();

        /// Blocks until the GPU has passed every recorded retirement fence and
        /// then destroys the retired resources. Called by acquire() under
        /// descriptor pressure, and available to tests that need the pool's
        /// occupancy to be settled before they assert on it.
        void flushRetired(bool waitForGpu);

        // --- introspection ----------------------------------------------------
        size_t getPooledTextureCount() const { return texturePool.size(); }
        size_t getPooledBufferCount() const { return bufferPool.size(); }
        size_t getRetiredCount() const { return retiredResources.size(); }
        uint64_t getFrameCounter() const { return frameCounter; }
    };
}
