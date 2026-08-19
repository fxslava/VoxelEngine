#pragma once
/**
 * @file svoScout.h
 * @brief The host side of the SVO scout pass: one ray per screen tile, marched
 *        through the cascade chain, reporting what the camera needs and does
 *        not have.
 *
 * Read src/kernels/svo_scout.cu first -- it carries the march itself and the
 * reasoning for every decision inside it. What lives here is the buffers, the
 * per-tick upload, the non-blocking readback and the split of the result into
 * the two populations that are served by completely different machinery.
 *
 * ══ WHY THIS EXISTS: THE BOOTSTRAP SHELL COULD NOT REACH THE FAR FIELD ══════
 *
 * `PageIdFeedbackPass` reads the G-buffer, so it can only ever ask for chunks
 * that are ALREADY being drawn. A purely feedback-driven L1 therefore has
 * "empty world" as a fixed point, and shift 23 broke that fixed point with
 * `l1BootstrapRadius`: a small sphere of LOD0 chunks around the camera, made
 * resident by distance so that something is standing there for the raster
 * feedback to see.
 *
 * ⚠️ IT WORKED AND IT COULD NOT SCALE, FOR A REASON THAT IS ARITHMETIC. A
 * radius in metres names a number of chunks that depends on the world's grid --
 * `voxelStreamer.h` measured the same 96 m at 534 chunks in one world and ~110
 * in another -- and whatever it names, it names FINE chunks. The thing a camera
 * looking at a mountain two kilometres away needs is not more LOD0 near its
 * feet; it is one LOD6 page out there, which no affordable radius reaches.
 *
 * The scout asks the camera instead. Its request list is bounded by the SCREEN
 * (one ray per 8x8 pixels, deduplicated on the device) and its contents are
 * bounded by what is actually in front of the viewer, at the cascade the ray
 * cone justifies. That is the same question the shell was standing in for,
 * answered by looking rather than by guessing.
 *
 * ══ THE TWO POPULATIONS, AND WHY THEY ARE HANDED OUT SEPARATELY ═════════════
 *
 * A packed request is `(lod << 28) | pageIndex` -- the same wire format
 * `core::pageIdFeedback.h` defines and `pageid_feedback.hlsl` produces. What is
 * behind the two halves of it could not be less alike:
 *
 *   | | cascade 0 | cascade 1..10 |
 *   |---|---|---|
 *   | the index is | a MACRO CHUNK index | a GROUP index |
 *   | residency is | `DensityPager`, an arena slot, possibly a decode | `CoarsePager`, a slot and a CSG re-evaluation |
 *   | geometry is | a bake job on the chunk | a bake job on the group's ANCHOR |
 *   | who serves it | `VoxelStreamer`, on its own stream | the bake pipeline, from its dirty set |
 *
 * Handing back one list and letting each consumer filter it would mean every
 * consumer knowing the packing AND the index-space rule, which is precisely how
 * `DensityPager::notePageVisibility()` once fed a LOD2 GROUP index to an arena
 * keyed by chunks and held an unrelated region of the world resident. So the
 * split is made HERE, once, and the two are handed out through separate calls
 * that cannot be confused for one another.
 *
 * ══ THE READBACK IS ONE TICK LATE, AND THAT IS DELIBERATE ═══════════════════
 *
 * Synchronising on the march to read its result would put a stall in the middle
 * of the streaming tick for a 16 KiB copy. So the pass double-buffers exactly
 * as `PageIdFeedbackPass` does: dispatch into slot N, and consume slot N-1's
 * copy if its event has landed. A request that is one tick stale is a request
 * for a page that was missing one tick ago, which is almost certainly still
 * missing -- and if it is not, serving it is a hash lookup that answers
 * "already resident".
 */

#include "compute/cudaManager.h"
#include "compute/svo/svoManager.h"

#include <DirectXMath.h>
#include <cstdint>
#include <vector>

namespace compute::svo {

    /**
     * @brief Where the camera is and what it can see, as the march needs it.
     *
     * A basis rather than a matrix: the kernel wants one direction per tile and
     * an inverse view-projection would mean a 4x4 multiply and a perspective
     * divide per ray to recover what the caller already has in three vectors.
     *
     * `right` and `up` are the UNIT axes; the scout scales them by the field of
     * view itself, so a caller cannot supply one pre-scaled and the other not.
     */
    struct ScoutView {
        DirectX::XMFLOAT3 eye{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 forward{ 0.0f, 0.0f, 1.0f };
        DirectX::XMFLOAT3 right{ 1.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 up{ 0.0f, 1.0f, 0.0f };

        float fovY   = 1.0f;    ///< vertical field of view, radians
        float aspect = 16.0f / 9.0f;
        float nearZ  = 0.1f;

        /// How far the march may reach, in world metres.
        ///
        /// ⚠️ NOT THE CAMERA'S FAR PLANE, AND THE DIFFERENCE IS THE WHOLE
        /// POINT. The far plane bounds what is RASTERISED; this bounds what is
        /// REQUESTED, and the deep cascades exist precisely so that something
        /// thirty kilometres away can be asked for at a cascade that costs
        /// almost nothing. Zero means "the world's diagonal", which is what a
        /// caller who has not thought about it should get.
        float scoutDistance = 0.0f;

        bool valid() const {
            return fovY > 0.0f && aspect > 0.0f && nearZ >= 0.0f;
        }
    };

    struct SvoScoutConfig {
        // ══ THE RAY GRID IS FIXED, NOT DERIVED FROM THE VIEWPORT ════════════
        //
        // The brief for this pass is "one ray per 8x8 pixels", and at 1080p
        // that is 240x135. Those numbers are what `rayRows` encodes -- but as a
        // CONSTANT rather than as a function of the window, and the difference
        // is deliberate.
        //
        // A scout whose ray count followed the viewport would cost four times as
        // much on a 4K monitor as on a 1080p one, for a job that has nothing to
        // do with how many pixels are shaded: it decides RESIDENCY, and the set
        // of pages a camera can see does not change when the window is
        // maximised. Worse, the ray count feeds the cone slope, so resizing the
        // window would silently change which CASCADE the scout asks for -- a
        // residency policy that moves when you drag a window edge.
        //
        // ⚠️ RAISING THIS DOES NOT ONLY CAST MORE RAYS. Each ray stands for less
        // of the screen, so the cone is narrower and a finer cascade is
        // justified sooner. That coupling is correct -- a finer scout should ask
        // for finer pages -- and it is why this is one number and not two.
        uint32_t rayRows = 135;

        /// Hard ceiling on steps per ray. A ray that runs out reports nothing,
        /// which is safe: the next tick starts from a world with more in it. It
        /// exists because a kernel that can loop forever is a hung display
        /// driver, not a slow frame.
        uint32_t maxSteps = 512;

        /// Density at or above which the march calls a voxel opaque and stops.
        /// The mesher's own iso level.
        uint32_t solidThreshold = 128;

        /// Fine-cascade requests handed to the streamer per tick. Bounded for
        /// the same reason every other queue here is: a teleport must cost a few
        /// ticks of streaming rather than one tick of stall.
        uint32_t maxFineRequestsPerTick = 64;

        /// ...and coarse ones handed to the bake. Larger, because a coarse
        /// request is cheap on both sides -- one slot and one CSG evaluation,
        /// covering 8 to a million chunks.
        uint32_t maxCoarseRequestsPerTick = 128;
    };

    struct SvoScoutStats {
        uint64_t dispatches = 0;
        uint64_t requestsFound = 0;   ///< unique (cascade, page) pairs, cumulative
        uint64_t fineServed = 0;      ///< handed to the streamer
        uint64_t coarseServed = 0;    ///< handed to the bake

        uint32_t rays = 0;            ///< cast by the last dispatch
        uint32_t lastFound = 0;       ///< unique pairs in the last readback

        /// ⚠️ NON-ZERO MEANS THE OUTPUT LIST WAS TOO SMALL FOR THE FRAME, not
        /// that anything failed. The surplus is dropped and the next tick's rays
        /// find it again; the counter exists so "the scout is saturated" can be
        /// told from "the scout found nothing", which look identical in every
        /// other number here.
        uint64_t overflowed = 0;

        /// Where the last readback's requests fell. The one reading that says
        /// whether the deep cascades are being reached at all.
        uint32_t foundByLod[SVO_MAX_LODS] = {};
    };

    /**
     * @brief Marches the cascade chain from the camera and reports what is
     *        missing.
     *
     * Not thread-safe, and driven from the tick that owns the streamer -- like
     * everything else in this layer. It only ever READS the page tables and the
     * pools; nothing here makes anything resident, which is what keeps it off
     * the `CsgEvaluator` single-scratch hazard that cost shift 23 a session
     * (see voxelStreamer.h).
     */
    class SvoScout {
    public:
        bool initialize(CudaManager* cuda, SvoManager* svo, const SvoScoutConfig& config = {});
        void destroy();

        bool isReady() const { return m_cuda != nullptr && m_svo != nullptr && m_dOutList[0] != 0; }

        void setConfig(const SvoScoutConfig& config) { m_config = config; }
        const SvoScoutConfig& config() const { return m_config; }

        /**
         * @brief One tick: consume the previous dispatch's result, then issue a
         *        new march.
         *
         * All device work goes on @p stream and nothing is waited on. The
         * requests published by this call are the PREVIOUS call's -- see the
         * header on why one tick of staleness is the right trade.
         */
        void update(const ScoutView& view, CUstream stream);

        /**
         * @brief Takes up to `maxFineRequestsPerTick` cascade-0 requests.
         *
         * @param out cleared and filled with MACRO CHUNK indices. Cascade 0's
         *        page table is indexed by chunk, so these need no translation --
         *        and that is exactly why they are separated from the coarse ones
         *        rather than handed over as packed ids the caller must decode.
         * @return how many were taken. Consumed entries are removed, so the
         *         remainder is offered again next tick.
         */
        uint32_t takeFineRequests(std::vector<uint32_t>& out);

        /// One coarse request: a GROUP of @ref lod, by index into that cascade's
        /// own page table. Never a chunk -- see the table in this file's header.
        struct CoarseRequest {
            uint32_t lod = 0;
            uint32_t groupIndex = 0;
        };

        /// Takes up to `maxCoarseRequestsPerTick` cascade-1-and-deeper requests.
        uint32_t takeCoarseRequests(std::vector<CoarseRequest>& out);

        const SvoScoutStats& stats() const { return m_stats; }

        /// Slots in the device probe table and entries in its output list.
        /// ⚠️ MIRRORED IN src/kernels/svo_scout.cu, which cannot include this
        /// header. Same discipline as the page-state sentinels: matching
        /// literals on both sides, checked by a static_assert nowhere -- because
        /// nothing can check it -- so they are written next to each other in
        /// both files and changed together.
        static constexpr uint32_t kHashSlots = 8192u;
        static constexpr uint32_t kMaxUnique = 4096u;

        /// Uints the output list occupies: the count, then the ids.
        static constexpr uint32_t kOutListUints = kMaxUnique + 1u;

    private:
        /// Double buffering, so the readback never stalls the tick that issued
        /// the march. See the header.
        static constexpr uint32_t kSlots = 2;

        void dispatch(const ScoutView& view, uint32_t slot, CUstream stream);
        void harvest(uint32_t slot);

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;
        SvoScoutConfig m_config;
        SvoScoutStats  m_stats;

        CUdeviceptr m_dCascades = 0;    ///< ScoutCascade[SVO_MAX_LODS]
        CUdeviceptr m_dHashTable[kSlots] = { 0, 0 };
        CUdeviceptr m_dOutList[kSlots]   = { 0, 0 };

        /// Pinned, so the copy off the device is a DMA the stream can carry
        /// rather than a staged one the driver has to bounce.
        uint32_t*   m_hostOutList[kSlots] = { nullptr, nullptr };
        CUevent     m_copyDone[kSlots]    = { nullptr, nullptr };
        bool        m_slotInFlight[kSlots] = { false, false };

        uint32_t m_slot = 0;

        /// The last harvest's requests, split. Members rather than locals so the
        /// steady state allocates nothing.
        std::vector<uint32_t>      m_fine;
        std::vector<CoarseRequest> m_coarse;
    };

} // namespace compute::svo
