/**
 * @file densityPager.h
 * @brief Pages a chunk's density in from its bitstream and back out again.
 *
 * The device-side half of the arena, and the piece that finally closes step 4 of
 * docs/virtualVoxelPaging/design.md: `DensityArena` decides WHO may hold a slot,
 * this decides what actually happens when one is taken or given up.
 *
 *     acquire  ->  decode bitstream into the slot's page  ->  page table = pageIndex
 *     evict    ->  encode the page into a bitstream       ->  page table = COMPRESSED
 *
 * ── SLOTS OWN PAGES FOR LIFE ─────────────────────────────────────────────────
 *
 * The pager allocates one SvoManager page per arena slot at startup and never
 * gives it back. A chunk moving into a slot does not allocate; the page table
 * entry for that chunk is simply re-pointed at the slot's page, and the entry
 * for whoever was there becomes SVO_PAGE_COMPRESSED.
 *
 * This is worth the up-front allocation because it deletes an entire class of
 * bug. `SvoManager` splits retirePage() from releasePageIndex() precisely
 * because a page index handed back too early lands inside kernels launched two
 * frames ago (design.md R3), and `VoxelStreamer` carries a four-tick delay list
 * for it. A pager that churned pages would need the same machinery and would get
 * it wrong in a way that only shows up under load. Pages that never move cannot
 * be reused early by construction.
 *
 * The cost is that the pool must be sized for the arena rather than the world --
 * which is the entire point of the exercise: `slotCount` pages instead of 32,768.
 *
 * ── WHY ENCODES ARE ONE CHUNK AT A TIME, AND WHAT THAT COSTS ─────────────────
 *
 * `VoxelEncoder` is not reentrant -- one bitstream buffer, one scratch set
 * (design.md R4) -- so `DensityArena::maxEncodesPerTick` is 1 and each encode is
 * a batch of exactly one chunk. That has a real consequence worth stating rather
 * than discovering: a one-chunk container pays 36 bytes of header and TOC for
 * ~2.7 KiB of payload, and `packetSpace.h` opens by explaining that per-chunk
 * encoding is "close to the worst thing you can do with" this codec.
 *
 * It is correct, and it is temporary. The right granularity is the PACKET -- 64
 * chunks, one container, which is what the waterfall already stores and moves.
 * Getting there needs the arena to hold a whole packet's worth of chunks at once
 * and the debounce to be per-packet rather than per-chunk. That is a design
 * change, not a tuning one, so it is called out in SESSION_HANDOFF.md rather
 * than smuggled in here.
 *
 * ── THE BITSTREAM STORE IS DELIBERATELY DUMB ─────────────────────────────────
 *
 * The OWNED one is. Encoded chunks land in a host-side
 * `unordered_map<macroIdx, vector<uint8_t>>` -- design.md 3.1's "host RAM is the
 * authority" with none of the packet hierarchy behind it, and a placeholder with
 * a known shape: one allocation per chunk is exactly what 3.1 says is a
 * non-starter at world scale. It is here so the round trip can be proved end to
 * end, and `IBitstreamStore` is the seam a real one is installed through.
 *
 * Two real ones exist. `WaterfallBitstreamStore` is the SAVE: packet-backed,
 * written through to disk, and it pins every packet it touches because losing
 * sight of a sculpted chunk is destroyed work. `BitstreamArena` is the L2 WARM
 * CACHE: pooled, budgeted, and allowed to forget, which makes it the only one of
 * the three that can hold a chunk whose entire value is "a decode is cheaper than
 * a CSG re-evaluation".
 *
 * ── WHICH OF THE TWO A CHUNK GOES TO IS DECIDED HERE, ONCE ───────────────────
 *
 * `pollEncode()` asks the arena whether the chunk is EDITED and files the bytes
 * as Durable or Warm accordingly. That is the whole of the routing, and it is one
 * line because the question was already answered: `edited` has decided since
 * shift 18 whether a chunk is worth STORING, and it turns out to be the same
 * question as whether the store may forget it.
 *
 * What the warm half needs beyond that is one thing, and it is not in this file's
 * eviction path: procedural slots have to become encode CANDIDATES, so that the
 * banking happens in the background BEFORE a slot is wanted rather than inside
 * the acquire that wants it. See DensityArenaConfig::bankProceduralBitstreams for
 * why compressing at eviction time is the design that cannot work here.
 *
 * ── LOD1/LOD2 ARE REBUILT HERE ───────────────────────────────────────────────
 *
 * The decoder reconstructs 32^3 only, so a page that has just been decoded
 * holds LOD1/LOD2 belonging to whatever chunk last occupied the slot.
 * `regenerateMips()` therefore runs as part of `decodeInto()`, on the caller's
 * stream, immediately after the decode.
 *
 * This used to be the caller's responsibility, on the grounds that the mip
 * kernel lives in RockModifierSystem. That was true of the kernel and false of
 * the work: every caller that decodes must do it, at once, on the same stream,
 * and none of RockModifierSystem is actually required to launch it. A chunk
 * left coarse-stale is correct up close and wrong at distance, which reads as a
 * mesher or LOD-selection bug precisely because the near view it gets compared
 * against is right.
 */

#pragma once

#include "compute/cuda/voxelDecoder.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cudaManager.h"
#include "compute/svo/bitstreamStore.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/coordinatorResidency.h"
#include "compute/svo/rockContracts.h"   // RockChunkParams, for the mip pass
#include "compute/svo/sectorBitstreamStore.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace compute::svo {

    /// The placeholder. See the header note -- one allocation per chunk.
    class HostBitstreamStore final : public IBitstreamStore {
    public:
        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) override;
        const std::vector<uint8_t>* get(uint32_t macroIdx) const override;
        bool has(uint32_t macroIdx) const override;
        size_t totalBytes() const override { return m_bytes; }
        void clear() override { m_streams.clear(); m_bytes = 0; }
        size_t count() const { return m_streams.size(); }

    private:
        std::unordered_map<uint32_t, std::vector<uint8_t>> m_streams;
        size_t m_bytes = 0;
    };

    enum class ResidencyStatus : uint8_t {
        /// Already resident; nothing was issued.
        AlreadyResident = 0,
        /// A slot was taken and the chunk's bitstream decoded into it.
        Decoded,
        /// A slot was taken but no bitstream existed, so the page was cleared.
        /// The caller must fill it -- stamp from the CSG registry, or seed the
        /// canvas. THIS IS NOT AN ERROR: it is what a chunk being authored for
        /// the first time looks like.
        Cleared,
        /// A slot was taken, no bitstream existed, and the REGENERATOR rebuilt
        /// the chunk's procedural density into the page. The caller has nothing
        /// left to do -- unlike Cleared, the page is already correct.
        Regenerated,
        /// No slot could be taken without breaking the arena's one rule. The
        /// caller should run update() to drain encodes and retry next tick.
        ArenaFull,
        /// The pager is not initialised, or the chunk is outside the grid.
        Invalid,
    };

    const char* toString(ResidencyStatus status);

    struct DensityPagerStats {
        uint64_t decodes = 0;
        uint64_t clears  = 0;
        uint64_t regenerations = 0;  ///< chunks rebuilt from the scene instead of decoded
        uint64_t encodes = 0;
        uint64_t encodeFailures = 0;
        uint64_t evictions = 0;      ///< chunks flipped to SVO_PAGE_COMPRESSED
        uint64_t arenaFull = 0;

        /// Evictions that threw the density away because it was purely
        /// procedural -- no encode, no bitstream, no save-file bytes. Together
        /// with `encodes` this is the whole claim of the source tagging: the two
        /// numbers should differ by orders of magnitude in a session where the
        /// user flew a long way and sculpted a little.
        uint64_t discards = 0;

        /// Chunks handed to the streamer because the SCREEN asked for them.
        /// Under shift 24 this is very nearly the whole of L1's fill rate --
        /// everything else is edits and the bootstrap shell -- so a zero here in
        /// a scene that is visibly streaming means the feedback loop is not
        /// closing and something else is doing the work. What was actually made
        /// resident is `VoxelStreamingStats::visibleLoaded`, because the streamer
        /// is what does it; see takeVisibilityRequests().
        uint64_t visibilityRequests = 0;

        // `warmBanked` was here, and it counted procedural chunks banked into the
        // warm cache. Removed rather than left reading zero forever: the hybrid
        // rule stopped banking procedural density (§0.12.10 measured it returning
        // 0.09%), so there is no longer anything for it to count, and a metric
        // that is structurally zero is worse than an absent one -- somebody reads
        // it as evidence the path is idle rather than gone.

        // ══ THE SECTOR PATH -- WHAT THE BATCH ACTUALLY BOUGHT ═════════════════

        /// Sector encodes started, and the chunks they carried. `sectorChunks /
        /// sectorEncodes` IS THE FIX, AS A NUMBER: 1.0 is shift 21's per-chunk
        /// banking, which §0.12.10 measured losing to eviction by two orders of
        /// magnitude, and anything approaching 64 is the batch working.
        uint64_t sectorEncodes = 0;
        uint64_t sectorChunks  = 0;

        /// Fault-ins served by decoding a 4x4x4 sector out of L2, and the chunks
        /// those decodes produced. `sectorPrefetched / sectorFaultIns` is the
        /// asymmetric fault-in's leverage: one PageID request paying for up to 64
        /// chunks of unpacked neighbourhood, which is what makes a camera
        /// rotating in place cost nothing.
        uint64_t sectorFaultIns   = 0;
        uint64_t sectorPrefetched = 0;

        /// Sector fault-ins the arena could not give a full sector's slots to, so
        /// only part of the sector was unpacked. Not an error -- the prefetch is
        /// best effort and the chunk that was ASKED for is always included -- but
        /// a figure that stays near sectorFaultIns means the arena is too small
        /// for the design to pay.
        uint64_t sectorPartials = 0;

        /// Acquires that only succeeded because a dirty slot was encoded
        /// synchronously first. Each one is a stall on the edit path, and a
        /// number that climbs during ordinary brushing means the arena is
        /// smaller than a stroke's footprint.
        uint64_t forcedEvictions = 0;
        size_t   storedBytes = 0;

        /// Fault-ins that gained density and were NOT announced as meshable,
        /// because they were taken only so a neighbour's mesh could read across
        /// them. THE GHOST-NEIGHBOUR CASCADE, counted -- see
        /// ResidencyPurpose::BoundarySample. Each one is a chunk that would
        /// previously have entered the bake queue and dragged its own halo in
        /// behind it.
        uint64_t boundarySampleFaults = 0;

        /// ...and the ones that were later asked for properly and announced
        /// after all. The pair is what says the suppression is DEFERRAL and not
        /// LOSS: if this were always zero, either nothing ever wants a chunk it
        /// first met as a neighbour (plausible) or the debt is never being paid
        /// (a world with holes in it, and the two look identical from one
        /// number).
        uint64_t deferredAnnouncements = 0;
    };

    class DensityPager {
    public:
        /**
         * @param svo   must have been initialised with at least
         *              `config.slotCount` pages, because the pager takes one per
         *              slot and holds it forever.
         */
        bool initialize(CudaManager* cuda, SvoManager* svo,
                        const DensityArenaConfig& config = {},
                        IBitstreamStore* store = nullptr);
        void destroy();

        bool isReady() const { return m_cuda != nullptr; }

        /**
         * @brief Rebuilds a chunk's PROCEDURAL density into a page, on a stream.
         *
         * Called when a chunk is made resident and has no stored bitstream --
         * which, once source tagging is on, is the normal case rather than the
         * exceptional one: procedural chunks are discarded on eviction precisely
         * because this can put them back.
         *
         * The page has already been zeroed when this is called, and the call
         * must issue its work on the given stream and not synchronise. Return
         * false if the chunk cannot be rebuilt (outside the authored region,
         * say); the page is then simply left empty, which is what the pager did
         * for every un-stored chunk before this existed.
         *
         * @param cx,cy,cz  chunk coordinates.
         * @param pageIndex the page to fill, already zeroed.
         */
        using Regenerator = std::function<bool(int32_t cx, int32_t cy, int32_t cz,
                                               uint32_t pageIndex, CUstream stream)>;

        /**
         * @brief Installs the procedural rebuild path, and with it permission to
         *        discard procedural density.
         *
         * ⚠️ THE TWO ARE ONE DECISION AND ARE DELIBERATELY ONE CALL. Discarding
         * an unencoded chunk is only safe because something can put it back; with
         * no regenerator, a discarded chunk returns as air and the world grows a
         * hole where the terrain used to be. So `allowsDiscard()` is false until
         * this is set, and until then the arena is told to treat every write as
         * irreproducible -- the behaviour this class shipped with.
         *
         * Passing nullptr turns discarding back off.
         */
        void setRegenerator(Regenerator regenerator);

        /// True when procedural density may be thrown away rather than encoded.
        /// Equivalent to "a regenerator is installed", and named for the
        /// consequence rather than the mechanism because that is what every
        /// caller actually wants to know.
        bool allowsDiscard() const { return static_cast<bool>(m_regenerate); }

        /**
         * @brief Makes a chunk's density readable by kernels.
         *
         * Decodes its bitstream into an arena page and points the page table at
         * that page. If eviction was needed, the displaced chunk is encoded
         * beforehand when dirty -- and if it cannot be, this returns ArenaFull
         * rather than losing it.
         *
         * ASYNCHRONOUS. Work is issued on @p stream and not waited on. The page
         * table flush is issued on the same stream, so a kernel queued after
         * this on that stream sees a consistent view.
         *
         * @param outPageIndex the page the chunk now occupies.
         */
        /// What a caller is willing to pay to get its chunk resident.
        enum class ResidencyMode : uint8_t {
            /// Refuse rather than block. The bake path: a job that cannot be made
            /// resident is deferred to the next tick and nothing is lost.
            NonBlocking,

            /// Encode dirty slots synchronously until there is room. The EDIT
            /// path, where "come back later" is not an available answer -- a
            /// brush larger than the arena would otherwise be applied to some of
            /// its chunks and not others.
            ///
            /// Forces the ENCODE, never the eviction: a dirty slot holds the only
            /// copy of somebody's density, and a pinned one is being read right
            /// now. Neither is ever taken by force.
            Forced
        };

        /**
         * @brief WHY the caller wants this chunk resident -- and therefore
         *        whether making it resident should also make it BAKE.
         *
         * ══ THE GHOST NEIGHBOUR, AND THE CASCADE IT SET OFF ════════════════════
         *
         * Meshing chunk N samples gx+1 in each axis, so it reads into N's
         * positive neighbours; VoxelBakePipeline::acquireResidency() faults those
         * in so the read lands on real density instead of on the zeros a
         * COMPRESSED page answers with (§0.7.3 -- the overlap is a READ, there is
         * no padding buffer).
         *
         * A fault-in used to announce the chunk as newly meshable, uncondition-
         * ally. So each of a job's chunks queued up to seven MORE chunks for
         * meshing, each of which on being baked faulted in seven of its own, and
         * the bake queue grew as a spreading wavefront over density nobody had
         * asked to see. Every chunk in it then cost a slot, a regeneration, a
         * table flush and eventually a mesh -- work proportional to the halo of
         * the halo rather than to what is on screen. The same shape as shift 17's
         * air treadmill and shift 18's fault-in storm, arriving by a third route.
         *
         * ⚠️ SUPPRESSING THE ANNOUNCEMENT IS NOT ENOUGH ON ITS OWN, and getting
         * only that half is how this turns into holes in the world. A chunk
         * faulted in as a neighbour is AlreadyResident when its real owner asks
         * for it, and AlreadyResident writes no page-table entry -- so the
         * announcement would never happen at all, and the chunk would hold
         * density forever without ever being meshed. m_slotOwesAnnounce carries
         * the debt across that gap.
         */
        enum class ResidencyPurpose : uint8_t {
            /// Somebody wants THIS CHUNK: the streamer's desired set, an edit,
            /// a PageID request. A fault-in that gains density announces it.
            Requested = 0,

            /// Only the chunk's border voxels will be read, by a mesh job that
            /// belongs to a NEIGHBOUR. Takes a slot, announces nothing, and
            /// leaves the debt behind in case somebody asks properly later.
            BoundarySample,
        };

        ResidencyStatus makeResident(int32_t cx, int32_t cy, int32_t cz,
                                     uint32_t& outPageIndex, CUstream stream,
                                     ResidencyMode mode = ResidencyMode::NonBlocking,
                                     ResidencyPurpose purpose = ResidencyPurpose::Requested);

        /**
         * @brief True when @p slot holds a chunk that has only ever been faulted
         *        in for boundary sampling -- a GHOST NEIGHBOUR.
         *
         * Exactly the slots the decoupling is buying: density the arena is
         * holding so that somebody else's mesh is correct at its seams, which
         * nothing has asked to draw. The editor's Density Cache window colours
         * them separately, which is what makes the fix visible rather than
         * merely measured.
         */
        bool slotIsGhostNeighbour(uint32_t slot) const {
            return slot < m_slotOwesAnnounce.size() && m_slotOwesAnnounce[slot] != 0;
        }

        /// Forwarded to the arena. See densityArena.h for the pin contract.
        bool pin(int32_t cx, int32_t cy, int32_t cz);
        bool unpin(int32_t cx, int32_t cy, int32_t cz);

        /**
         * @brief Feeds the arena a frame's worth of screen-space PageID samples.
         *
         * @param packedIds PACKED (chunk, cascade) pairs -- core::packPageId(),
         *        and see core/pageIdFeedback.h for the layout. They arrive
         *        DEDUPLICATED, by a compute pass that runs before the readback:
         *        a few thousand distinct requests rather than one entry per
         *        screen tile, with the sky already dropped.
         *
         * A macro index the arena is not holding is still counted and dropped,
         * and that is still common -- a chunk can be on screen at a coarse
         * cascade with no LOD0 density resident at all.
         *
         * ⚠️ NOTHING IS EVICTED BY THIS. See DensityArena::noteVisible().
         */
        void notePageVisibility(const uint32_t* packedIds, uint32_t count);

        // ═══════════════════════════════════════════════════════════════════
        // ⚠️ THE FEEDBACK IS NOW A RESIDENCY DRIVER, NOT ONLY A HEAT SOURCE
        //
        // It used to do one thing: refresh the eviction rank of chunks the frame
        // had drawn. It could not do more, because something else -- the radius
        // streamer -- decided what was resident, and the feedback's job was to
        // stop that decision throwing away what was on screen.
        //
        // With the radius aimed at L2 (voxelStreamer.h) nothing else fills L1 at
        // all, so the same signal has to ASK as well as rank:
        //
        //     notePageVisibility()          the frame wants these chunks
        //     serviceVisibilityRequests()   ...and this is a tick of getting them
        //
        // The two are separate calls because they run at different points and on
        // different streams: the note is a readback drain with no device work in
        // it, and the service issues fault-ins. Folding them together would put
        // a decode inside a readback callback.
        //
        // ⚠️ AND THE REQUEST IS REBUILT EACH FRAME RATHER THAN QUEUED. The
        // feedback re-reports a chunk for as long as it is on screen, so a
        // pending list is the CURRENT frame's visible-and-not-resident set and
        // nothing else. That is what makes a refusal self-correcting -- an
        // arena-full tick simply leaves the chunk in next frame's set -- and it
        // is what stops a fast camera accumulating a queue of chunks nobody can
        // see any more.
        // ═══════════════════════════════════════════════════════════════════

        struct VisibilityResidencyConfig {
            /// False restores the pre-shift-23 behaviour exactly: the feedback
            /// ranks and nothing else. Only sane alongside a radius streamer
            /// aimed at L1 -- with both off, nothing fills the arena.
            bool enabled = true;

            /// Fault-ins issued per service tick. The ceiling on what a camera
            /// turning to face an unstreamed region costs in one frame; the rest
            /// of its requests survive into the next frame's set for free.
            uint32_t maxRequestsPerTick = 192;
        };

        void setVisibilityResidency(const VisibilityResidencyConfig& config) {
            m_visibility = config;
        }
        const VisibilityResidencyConfig& visibilityResidency() const { return m_visibility; }

        /**
         * @brief Hands out up to @p max of what the last readback said was on
         *        screen and not resident. THE CALLER faults them in.
         *
         * ══ ⚠️ WHY THIS HANDS OUT INSTEAD OF SERVING, WHICH IT DID FIRST ═════
         *
         * The obvious shape is `serviceVisibilityRequests(stream)` -- this class
         * has the pending set and `makeResident()` is right here. It was written
         * that way, driven from `tickDensityPaging()` on the async stream, and it
         * produced a **CUDA_ERROR_ILLEGAL_ADDRESS** on `Big.scene` within a few
         * hundred frames.
         *
         * The reason is not in this file. A fault-in that has to rebuild a chunk
         * runs the regenerator, which reaches `CsgEvaluator::evaluateChunks()` --
         * and that uses ONE device program buffer and ONE device chunk list,
         * reused across every group, on the argument (its own comment) that
         * "every copy and every launch is on `stream`, and a stream serialises".
         *
         * That argument is exactly true and it is per stream. Adding a driver on
         * a FOURTH stream -- the bake, the streamer and the edit path were
         * already three -- means one stream's `cuMemcpyHtoDAsync` into those
         * buffers can land while another stream's kernel is still reading them,
         * and `ensureProgramCapacity()` can free and reallocate the buffer a
         * queued launch already names. The second is an illegal address by
         * construction.
         *
         * So the requests are handed to `VoxelStreamer`, which already owns a
         * stream, already calls `makeResident()` on it, and already pins for the
         * tick. The feedback becomes another SOURCE of what to ask for, which is
         * what the streamer is for, rather than a second engine for asking.
         *
         * ⚠️ AND THE CALLER MUST ANNOUNCE THEM AS `Requested`, not
         * `BoundarySample`. These chunks are on screen; the announcement is the
         * entire mechanism by which the screen drives meshing.
         *
         * @return how many were handed out. They are REMOVED from the pending
         *         set -- a request the caller then refuses is not lost, because
         *         the next readback rebuilds the set from what is still visible
         *         and still not resident.
         */
        uint32_t takeVisibilityRequests(std::vector<uint32_t>& outMacroIdx, uint32_t max);

        /// Chunks the last readback named that the arena is not holding. The
        /// honest reading of "how far behind is the screen-space loop"; a figure
        /// that stays high while `visibilityDeferred` climbs is an arena smaller
        /// than one frame's visible set.
        uint32_t pendingVisibilityRequests() const {
            return static_cast<uint32_t>(m_visibleWanted.size());
        }

        /// How many of the last frame's requests named each cascade. Purely
        /// diagnostic -- the arena's policy does not read the cascade yet -- and
        /// it is what the editor's feedback histogram plots. The shape of it is
        /// the cheapest answer to "is the world being drawn at the detail the
        /// bands ask for", which nothing else in the engine could previously
        /// answer at all.
        const uint32_t* visibleByLod() const { return m_visibleByLod; }

        /// The last readback's packed (chunk, cascade) requests, exactly as the
        /// feedback pass produced them. For the diagnostic dump: the histogram
        /// above says how many, and only this says WHICH.
        const std::vector<uint32_t>& lastVisiblePacked() const { return m_lastVisiblePacked; }

        /// Records that a kernel wrote this chunk, making it dirty. MUST be
        /// called after any density write, or the write is invisible to the
        /// encode policy and will be dropped on eviction.
        ///
        /// @param source whether the write can be rebuilt from the scene. The
        ///        default assumes it cannot, because that assumption costs bytes
        ///        and the other one costs data -- see densityArena.h. A caller
        ///        stamping the CSG stack should pass Procedural by name.
        ///
        /// A Procedural write is only honoured as such when a regenerator is
        /// installed. Without one there is nothing that could rebuild the chunk,
        /// so the tag is quietly upgraded to UserEdit rather than believed.
        void markWritten(int32_t cx, int32_t cy, int32_t cz,
                         WriteSource source = WriteSource::UserEdit);

        /**
         * @brief One tick: poll the encode in flight, advance the debounce, and
         *        start a new encode if one is due.
         *
         * NEVER BLOCKS ON THE DEVICE. No cuStreamSynchronize anywhere in this
         * path -- completion is detected with cuEventQuery, exactly as
         * VoxelBakePipeline detects its own stages. That is the whole point of
         * the two-hop readback described on encodeInFlight() below.
         *
         * @param underPressure skip the debounce -- pass true when an acquire
         *        has just been refused.
         */
        void update(CUstream stream, bool underPressure = false);

        /// True while an encode is mid-flight. At most one ever is: VoxelEncoder
        /// has a single bitstream buffer and a single scratch set (design.md R4).
        /// It now carries up to 64 chunks rather than one -- see sectorCodec.h.
        bool encodeInFlight() const { return !m_encoding.empty(); }

        /// Encodes every dirty resident chunk, ignoring the debounce. For a save
        /// or a teardown -- with the bitstream as the save format, quitting
        /// without this loses whatever was still only in the arena.
        void flushAllDirty(CUstream stream);

        /// Blocks until at least one slot is evictable, by encoding dirty
        /// unpinned slots. Stops at the FIRST slot it frees -- see its
        /// definition for why that differs from flushAllDirty().
        void flushDirtyForSpace(CUstream stream);

        /**
         * @brief Forgets which chunk is in which slot, KEEPING the slots and
         *        their pages.
         *
         * For a world wipe or a grid change, both of which make every macro
         * index this holds meaningless. The pages are NOT given back: an arena
         * slot owns its page for the session, and handing them to SvoManager
         * here would be the early-reuse hazard the whole design avoids by
         * construction -- as well as leaving the pager with a pool it no longer
         * has any claim on.
         *
         * ⚠️ THE CALLER MUST HAVE DRAINED THE DEVICE. Encodes in flight are not
         * waited on, because their source slots are about to be declared free;
         * SimulationEngine::clearVoxelWorld() satisfies this with a full context
         * synchronise before it calls.
         *
         * Whatever was still dirty is LOST, which is correct for a wipe and is
         * why the save path is flushAllDirty() and not this.
         */
        void resetResidency();

        const DensityArena& arena() const { return m_arena; }
        const DensityPagerStats& stats() const { return m_stats; }
        IBitstreamStore* store() const { return m_store; }

        /**
         * @brief Swaps the bitstream store. Null restores the owned placeholder.
         *
         * ⚠️ NOTHING IS MIGRATED and nothing is checked, because there is
         * nothing this class could check: it does not know which chunks the old
         * store held, and copying them across would mean decoding and re-encoding
         * every one. Whatever was in the old store is orphaned.
         *
         * That makes this safe in exactly two situations, and both are the
         * caller's to establish: the old store is empty, or every chunk index it
         * was filed under has just stopped meaning anything (a grid change).
         * SimulationEngine::setDensityBitstreamStore() is the intended caller and
         * refuses while an encode is in flight, which is the one condition this
         * class CAN see.
         */
        void setStore(IBitstreamStore* store) { m_store = store ? store : &m_ownedStore; }

        /**
         * @brief Attaches L2's sector tier, and with it the whole voxelized half
         *        of the hybrid.
         *
         * Null -- the default -- is the purely procedural engine: nothing is ever
         * banked in sectors, every fault-in is a decode of a sculpted chunk or a
         * CSG re-evaluation, and this class behaves as it did before shift 22.
         *
         * ⚠️ BOTH ARGUMENTS OR NEITHER. The store maps a page index to a sector
         * and the space is how; a store with no space cannot answer `hasPage()`
         * and would report every voxelized chunk as absent, which is a world of
         * holes rather than a degraded cache.
         */
        void setSectorStore(SectorBitstreamStore* store, const CascadeSectorSpace* space) {
            m_sectorStore = (store && space) ? store : nullptr;
            m_sectorSpace = (store && space) ? space : nullptr;
        }

        SectorBitstreamStore* sectorStore() const { return m_sectorStore; }


        /**
         * @brief Encodes one sector of ANY cascade and files it, blocking until
         *        the bytes land.
         *
         * ══ WHY THIS IS PUBLIC, AND WHY IT BLOCKS ══════════════════════════════
         *
         * The background path (update()) banks the FINE cascade, one sector a tick,
         * without ever stalling -- that is what the two-hop readback is for. The
         * coarse cascades have no background path at all, because they have no edit
         * path: a coarse page is only ever written by the voxelize pass, once, and
         * `coarsePager.h`'s "no codec, no bitstream, no debounce" stays true of
         * every other route into it.
         *
         * So rather than give `CoarsePager` a second three-state encode machine to
         * drive a producer that runs once, the voxelize job hands its coarse
         * sectors here. This class owns the encoder -- design.md R4 makes it
         * single-flight anyway -- so the ownership is unchanged and there is one
         * driver, which is the property that stops two callers polling each other's
         * completions.
         *
         * It blocks for one sector's encode (~a millisecond), and the job calls it
         * at most once a tick, which is why the pass is incremental rather than a
         * loop that owns the frame.
         *
         * @return false when the encoder refused, the encode was lossy, or the
         *         store rejected the container. Nothing is stored in any of those.
         */
        /// @param destination where the container is filed. Null means this
        ///        pager's own sector store -- the historical behaviour, and what
        ///        the global L2 wants.
        ///
        /// ⚠️ A VOXELIZE PASS PASSES THE LAYER'S STORE, and that is the whole
        /// ownership change of shift 23. The bytes of a voxelized layer belong
        /// to the layer, not to the engine's one global tier: filed globally
        /// they were keyed by macro index, shared a budget with every other
        /// layer, and outlived nothing -- which is why deleting the primitives
        /// looked like data loss. Filed into the layer they are the layer.
        ///
        /// The ENCODER is still this pager's, and still single-flight for the
        /// whole engine (design.md R4). Only the filing moves.
        bool encodeSectorNow(const SectorEncodeRequest& request, CUstream stream,
                             SectorBitstreamStore* destination = nullptr);

        /// The batched encoder, so a caller driving encodeSectorNow() can report
        /// what it cost. Never null once initialised.
        const SectorEncoder& sectorEncoder() const { return m_encoder; }

        /// The page a given arena slot permanently owns.
        uint32_t pageForSlot(uint32_t slot) const {
            return slot < m_slotPages.size() ? m_slotPages[slot] : UINT32_MAX;
        }

        /**
         * @brief Tells this pager that the coarse cascades are addressed by
         *        GROUP, so their feedback entries are not its to consume.
         *
         * Set by whoever brings the coarse cascades up. False -- the default --
         * is the pre-migration world, where every PageID entry at every cascade
         * is a macro index and all of them are this arena's heat.
         *
         * See notePageVisibility() for what consuming a group index as a macro
         * index would do.
         */
        void setCoarseKeyed(bool coarseKeyed) { m_coarseKeyed = coarseKeyed; }
        bool coarseKeyed() const { return m_coarseKeyed; }

    private:
        uint32_t macroIndex(int32_t cx, int32_t cy, int32_t cz) const {
            return static_cast<uint32_t>((size_t)cy * m_gridX * m_gridZ + (size_t)cz * m_gridX + cx);
        }
        bool inGrid(int32_t cx, int32_t cy, int32_t cz) const {
            return cx >= 0 && cy >= 0 && cz >= 0 &&
                   cx < (int32_t)m_gridX && cy < (int32_t)m_gridY && cz < (int32_t)m_gridZ;
        }
        void macroToCoord(uint32_t macroIdx, int32_t& cx, int32_t& cy, int32_t& cz) const;

        // ====================================================================
        // ⚠️ THE DEGRADED MAPPING, AND WHY IT IS NOT AN `if (!space) return`
        //
        // A pager with no sector space is a legitimate configuration: it is the
        // engine before setSectorStore(), and it is every fixture that only cares
        // about the sculpt path. Such a pager still has to ENCODE -- a brush
        // stroke's bytes are the save format -- so refusing to collect candidates
        // without a space would silently stop the save working, which is the
        // shape of bug that took a shift to find in §0.12.3.
        //
        // So the mapping degrades instead: every chunk becomes its own sector at
        // slot 0, batches come out one chunk long, and the behaviour is exactly
        // the per-chunk encoding that shipped before this shift.
        // ====================================================================

        /// The sector key a chunk's encode is filed under.
        uint32_t sectorKeyOfChunk(uint32_t macroIdx) const {
            return m_sectorSpace ? m_sectorSpace->keyFor(0, macroIdx)
                                 : makeSectorKey(0, macroIdx & (kMaxSectorsPerCascade - 1u));
        }

        /// Which slot of that sector it occupies. Zero in the degraded mapping,
        /// which is consistent with it: a sector of one chunk has one slot.
        uint32_t slotOfChunk(uint32_t macroIdx) const {
            return m_sectorSpace ? m_sectorSpace->slotFor(0, macroIdx) : 0u;
        }

        /**
         * @brief The chunks of the sector encode in flight, and what each of them
         *        was when the encode read it.
         *
         * ⚠️ THE GENERATIONS ARE PER CHUNK AND THAT IS THE WHOLE POINT. The arena
         * cleans a chunk AS OF the generation the encode captured, so an edit that
         * lands mid-flight leaves that chunk dirty while its 63 siblings go clean
         * -- which is exactly the case a per-batch flag gets wrong, and it is the
         * case that loses a brush stroke. One generation for the batch would clean
         * all 64 against the newest of them.
         */
        struct EncodedChunk {
            uint32_t macroIdx = UINT32_MAX;
            uint64_t generation = 0;
        };

        /// Starts a SECTOR encode over @p macroIdx if none is in flight. Returns
        /// false when nothing in that batch is encodable right now.
        bool beginEncodeAsync(const std::vector<uint32_t>& batch, uint32_t sectorKey,
                              WriteSource cls, CUstream stream);

        /// Advances the in-flight encode by at most one hop. Non-blocking.
        void pollEncode();

        /// Drives whatever is in flight to completion, BLOCKING. The one place
        /// the synchronous paths share -- getting the finish/store/endEncode
        /// order wrong in one of them strands slots in SlotState::Encoding,
        /// which is not evictable, so the arena silently shrinks.
        void drainEncode(CUstream stream);

        /// Ends the in-flight encode, telling the arena whether it worked. On
        /// failure the chunks stay dirty and therefore stay un-evictable.
        void finishEncode(bool ok);

        /// Files a finished container in whichever tier its class names.
        void storeEncoded(const uint8_t* bytes, uint32_t byteCount);

        /// Decodes @p macroIdx's stored single-chunk bitstream into @p pageIndex.
        /// The SCULPT path -- see makeResident() for the order it sits in.
        bool decodeInto(uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        /**
         * @brief THE ASYMMETRIC FAULT-IN. Unpacks @p macroIdx's whole 4x4x4 sector
         *        out of L2 into the arena, in one decode.
         *
         * Called only when the sector store holds the chunk. The requested chunk's
         * slot is already taken by the caller; this acquires slots for as many of
         * its 63 siblings as the arena will part with, publishes their page-table
         * entries, and issues ONE decode for the lot.
         *
         * @param slot,pageIndex the requested chunk's, already acquired.
         * @return false when even the requested chunk could not be decoded, in
         *         which case nothing was issued and the caller falls through to the
         *         regenerator exactly as before.
         */
        bool faultInSector(uint32_t macroIdx, uint32_t slot, uint32_t pageIndex,
                           CUstream stream);

        /// Optional. See setRegenerator() -- and note that its presence is also
        /// what permits discarding, which is why nothing else reads it directly.
        Regenerator m_regenerate;

        /// Rebuilds LOD1/LOD2 for a freshly decoded page. Called by decodeInto
        /// on the same stream, so a decoded chunk is never handed out coarse-
        /// stale. See its definition for why this stopped being the caller's job.
        void regenerateMips(uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        /// The same pass over a whole sector, in two launches rather than 2*count.
        void regenerateMipsBatch(const uint32_t* pageIndices, uint32_t count, CUstream stream);

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        /// The batched codec. OWNED -- see encodeSectorNow() on why one driver
        /// rather than one per cascade, and sectorCodec.h on why the decoder is
        /// per-caller while the encoder is single-flight for the whole engine.
        SectorEncoder m_encoder;
        SectorDecoder m_decoder;

        DensityArena m_arena;

        /// LOD0's slot choice, delegated. Declared AFTER m_arena so it outlives
        /// nothing it points at during teardown.
        CoordinatorResidency m_residencyPolicy;
        DensityPagerStats m_stats;

        IBitstreamStore* m_store = nullptr;
        HostBitstreamStore m_ownedStore;

        /// L2's sector tier, and the addressing it is keyed by. Null until
        /// setSectorStore(), which is the purely procedural engine.
        SectorBitstreamStore* m_sectorStore = nullptr;
        const CascadeSectorSpace* m_sectorSpace = nullptr;

        /// Slot -> the page it owns for life. Also the decoder's page-index
        /// argument, staged on the device.
        std::vector<uint32_t> m_slotPages;

        // ====================================================================
        // THE DEFERRED ANNOUNCEMENT -- ONE BYTE PER SLOT, AND IT IS WHAT KEEPS
        // ResidencyPurpose::BoundarySample FROM PUTTING HOLES IN THE WORLD.
        //
        // Set when a fault-in GAINED density (the chunk was not merely coming
        // home from COMPRESSED) but was taken for boundary sampling, so nothing
        // was announced. Cleared the moment somebody asks for the chunk on its
        // own account -- at which point the announcement is made late instead of
        // never.
        //
        // ⚠️ PER SLOT AND NOT PER CHUNK, deliberately. The debt belongs to one
        // OCCUPANCY: a chunk evicted and faulted back in is a fresh question,
        // and a map keyed by macro index would carry a stale debt across the
        // gap and re-announce a chunk whose geometry is already cached -- which
        // is precisely the §0.9.4 storm this shift is not reintroducing. The
        // slot's occupant changing is exactly when the flag must be re-decided,
        // and that is the one event acquire() reports.
        // ====================================================================
        std::vector<uint8_t> m_slotOwesAnnounce;

        /// kPagesPerSector RockChunkParams, reused per mip pass, with a host
        /// staging vector so a fault-in does not allocate.
        CUdeviceptr m_dMipChunk = 0;
        std::vector<RockChunkParams> m_mipParams;

        /// The chunks of the encode in flight. Empty when none is.
        std::vector<EncodedChunk> m_encoding;

        /// Which sector those chunks belong to, and which tier their bytes go to.
        uint32_t m_encodingSectorKey = kInvalidSector;
        BitstreamClass m_encodingClass = BitstreamClass::Voxelized;

        /// Scratch for a sector fault-in, members so a fault-in does not allocate:
        /// the slots being filled, their pages in container order, and the
        /// sub-container when only part of a sector could be taken.
        std::vector<uint32_t> m_faultSlots;
        std::vector<uint32_t> m_faultPages;
        std::vector<uint32_t> m_faultMacros;
        std::vector<uint8_t>  m_faultContainer;

        // The pinned staging buffers moved into SectorEncoder with the two-hop
        // readback they belong to -- see sectorCodec.h. They were never the
        // pager's to own; they were the encoder's, held here because there was
        // only one encoder and it was here.

        std::vector<uint32_t> m_encodeCandidates;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        /// See setCoarseKeyed(). False is the pre-migration behaviour.
        bool m_coarseKeyed = false;

        /// See setVisibilityResidency(). Non-const because a service tick
        /// consumes from the pending set.
        VisibilityResidencyConfig m_visibility;

        /// This frame's visible-and-not-resident chunks, rebuilt by every
        /// notePageVisibility() and consumed by serviceVisibilityRequests().
        /// A vector rather than a set: it is written once and walked once, and
        /// the dedup was already done on the GPU (pageid_feedback.hlsl).
        std::vector<uint32_t> m_visibleWanted;

        /// Per-cascade request counts from the LAST notePageVisibility(), not
        /// accumulated: the histogram is a picture of the frame on screen, and a
        /// running total would flatten into whatever the session's average was
        /// and stop responding to the camera. Sized by SVO_MAX_LODS, filled from
        /// core::pageIdLod().
        uint32_t m_visibleByLod[SVO_MAX_LODS] = {};

        /// The last readback verbatim. Only the diagnostic dump reads it; the
        /// copy is a few thousand uints on the frames a readback lands.
        std::vector<uint32_t> m_lastVisiblePacked;
    };

} // namespace compute::svo
