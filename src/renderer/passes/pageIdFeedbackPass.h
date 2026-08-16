#pragma once
/**
 * @file pageIdFeedbackPass.h
 * @brief Reads back which macro-chunks are on screen, so eviction can be about
 *        what is being LOOKED AT rather than what is far away.
 *
 * ══ WHY THE PAGER NEEDS THIS AND A FRUSTUM TEST WOULD NOT DO ═══════════════
 *
 * `DensityArena` has to choose a victim when it runs out of slots. Until this
 * existed it used a round-robin cursor, whose own comment admitted the reason:
 * the arena's occupants were "a job's working set, which turns over completely
 * between jobs, so recency carries almost no signal". Once the arena is the
 * world's residency manager rather than a bake's scratch that stops being true,
 * and the victim has to be the chunk least likely to be wanted next.
 *
 * The cheap approximations are all wrong in the same expensive way:
 *
 *   * DISTANCE evicts a chunk you are staring at across a valley before one
 *     directly behind your head.
 *   * A FRUSTUM TEST evicts everything off screen, including the chunk you will
 *     be looking at again in 200 ms when you turn back -- and it evicts it even
 *     when the arena has room to spare, which is pure loss.
 *   * OCCLUSION is what actually decides, and nothing on the CPU knows it.
 *
 * A screen-space read of what was drawn answers all three at once, because a
 * chunk that contributed a pixel is by definition inside the frustum, unoccluded
 * and near enough to matter. What comes back is not "should this be evicted" but
 * "when was this last seen", which is the input to a policy rather than a policy.
 *
 * ⚠️ VISIBILITY IS A HEAT SOURCE, NOT AN EVICTION TRIGGER. Nothing here causes an
 * eviction. The arena evicts when it is FULL and uses this only to rank the
 * candidates; a chunk that has not been seen for ten minutes stays resident for
 * as long as nobody needs its slot. Decoupling those two is half the point of
 * the exercise -- see DensityArena::findEvictionVictim().
 *
 * ── THE COST, WHICH IS THE REASON IT IS DOWNSAMPLED ─────────────────────────
 *
 * One thread and one uint per 8x8 tile: at 1920x1080 that is 240x135 = 32,400
 * threads and 127 KiB copied to host memory per frame. Full resolution would be
 * 8 MiB a frame to answer a question whose granularity is a 32-metre chunk.
 *
 * The tiles' sample points are jittered by a Halton (2,3) sequence so the union
 * over successive frames covers every pixel -- see the shader for why that
 * matters specifically for the small, distant chunks paging cares most about.
 *
 * ── LATENCY IS FREE HERE AND A STALL IS NOT ─────────────────────────────────
 *
 * The readback ring holds one buffer per frame in flight and this pass reads the
 * slot it is about to overwrite. The renderer has already waited on that slot's
 * fence before recording into it, so the bytes are complete and the CPU never
 * blocks. What it costs is that the heatmap is a couple of frames stale, which
 * for a signal feeding an LRU is not a cost at all.
 */

#include "renderer/passes/iRenderPass.h"
#include "rhi/pipeline/pipelineManager.h"
#include "rhi/resources/gpuResource.h"
#include "compute/svo/voxelRenderManager.h"

#include <cstdint>
#include <memory>
#include <vector>
#include <wrl.h>

namespace renderer {

    class PageIdFeedbackPass : public iRenderPass {
    public:
        explicit PageIdFeedbackPass(compute::render::VoxelRenderManager* voxelRenderer);

        bool isEnabled(const RenderContext& ctx) const override;

        void initialize(graphicsDevice* device, ID3D12RootSignature* globalRS,
                        rhi::PipelineManager* pManager) override;
        void addToGraph(renderGraph& graph, const RenderContext& ctx) override;
        void destroy() override;

        /// Screen pixels per feedback sample, on each axis. 8 gives the 1/64th
        /// of the frame the header describes. Not configurable: the jitter
        /// period, the buffer sizing and the shader's thread mapping all assume
        /// it, and the shader's copy is the one that would be missed.
        static constexpr uint32_t kTileSize = 8;

    private:
        /// Halton, for @p index, in the given base. Returns [0, 1).
        static float halton(uint32_t index, uint32_t base);

        /// Grows the readback ring to hold one compact list per slot. A no-op
        /// when it is already big enough.
        ///
        /// ⚠️ FIXED SIZE NOW, and that is the point of the dedup pass: the
        /// readback used to be one uint per screen TILE, so it grew with the
        /// viewport and copied 127 KiB of mostly duplicates at 1080p. It is now
        /// core::kPageIdUniqueBufferUints whatever the resolution.
        bool ensureReadback(graphicsDevice* device, uint32_t frameCount);

        /// Reads slot @p index and hands the compact list to the voxel manager.
        /// Reads the slot ABOUT TO BE OVERWRITTEN, whose fence the renderer has
        /// already waited on -- see the header on why that costs nothing.
        void drainReadback(uint32_t index);

        Microsoft::WRL::ComPtr<ID3D12PipelineState> pso;

        /// The two halves of the deduplication: clear the probe table and the
        /// output count, then fold every tile into it. Separate dispatches
        /// rather than separate passes -- see addToGraph() for why the barriers
        /// between them are spelled out by hand.
        Microsoft::WRL::ComPtr<ID3D12PipelineState> dedupClearPso;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> dedupPso;
        ID3D12RootSignature* rootSignature = nullptr;
        graphicsDevice* gfxDevice = nullptr;

        compute::render::VoxelRenderManager* voxelManager = nullptr;

        /// One per frame in flight. unique_ptr because gpuBuffer is not movable
        /// and the ring is rebuilt on a viewport resize.
        std::vector<std::unique_ptr<rhi::gpuBuffer>> readbackRing;

        /// Uints each ring slot can hold. Zero until the first ensureReadback().
        uint32_t readbackCapacity = 0;

        /// Set once a slot has been written at least once. Reading a ring slot
        /// before anything has been copied into it would hand the arena a
        /// buffer of uninitialised memory, every value of which is a plausible
        /// macro index.
        std::vector<bool> ringPrimed;

        /// Scratch for the ids read out of a mapped slot, so the drain does not
        /// allocate per frame.
        std::vector<uint32_t> scratchIds;

        /// Microseconds the last drainReadback() took, and the worst so far.
        /// See the note on the timer: the drain cannot stall by construction,
        /// and this is what turns that argument into a fact.
        uint64_t lastDrainMicros = 0;
        uint64_t peakDrainMicros = 0;
        uint64_t drainCount      = 0;

    public:
        /// For the editor's heartbeat. Non-zero and growing would mean the
        /// readback is waiting on the GPU, which is the failure this whole ring
        /// exists to avoid.
        uint64_t readbackDrainMicros() const { return lastDrainMicros; }
        uint64_t readbackDrainMicrosPeak() const { return peakDrainMicros; }

    private:
        /// Warned once when a frame named more unique (chunk, cascade) pairs
        /// than the compact list holds. Once, because it is a sizing statement
        /// and not an event -- a per-frame log would be the whole log.
        bool warnedOverflow = false;
    };

}
