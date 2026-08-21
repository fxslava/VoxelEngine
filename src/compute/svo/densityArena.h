/**
 * @file densityArena.h
 * @brief The transient home of decoded density, and the policy deciding who keeps it.
 *
 * Step 4 of docs/virtualVoxelPaging/design.md. The page pool stops being world
 * storage -- 1.14 GiB of resident density at the shipping defaults -- and becomes
 * a small arena that only holds the chunks some job is working on right now.
 * Everything else lives compressed in the packet hierarchy and is decoded back on
 * demand.
 *
 * This file is the BOOKKEEPING half and has no CUDA in it at all: slots, who
 * holds them, who has written to them, and which ones may be taken away. The
 * device half is a single contiguous allocation of `slotCount * 32768` bytes,
 * which the caller owns; slotOffsetBytes() is the only thing tying the two
 * together. That split is deliberate and follows compute::streaming's -- the
 * residency policy is the part that is provable rather than observable, and a
 * test of it must not need a GPU.
 *
 * THE LAYOUT IS THE ENCODER'S INPUT FORMAT. Slots are `32768` bytes, contiguous,
 * in slot order. That is exactly what encodeVolumetric() consumes for a batch, so
 * a run of slots can be handed to the encoder with no gather pass, and a decode
 * can target them densely with no page-index array. design.md 3.2 calls this free
 * if designed in now and expensive to retrofit, which is why the arena is laid
 * out this way before anything depends on it.
 *
 * ══ THE ONE RULE THAT IS ABOUT DATA AND NOT PERFORMANCE ══════════════════════
 *
 *   > A SLOT WHOSE DENSITY IS THE ONLY COPY OF USER DATA IS NEVER RECYCLED.
 *
 * This is a harder rule than the design document originally assumed, and the
 * reason is the answer to its own open question 6.3: **a freeform sculpt brush is
 * planned, so the compressed bitstream IS the save format.** While the CSG
 * registry was the sole authority, any chunk could be regenerated from it and a
 * discarded page cost only the time to rebuild it. Once a brush can write density
 * the registry does not describe, an evicted dirty page that was never encoded is
 * *user work, gone*, with no error and nothing to reconstruct it from.
 *
 * So eviction is not a ranking problem with a cheap worst case. A dirty slot is
 * not a worse eviction candidate than a clean one -- it is INELIGIBLE, and stays
 * ineligible until its encode has completed. Under pressure the arena's answer is
 * "encode first, then ask again", never "spill the oldest". `AcquireStatus::Full`
 * exists to say exactly that, and `dirtyEvictionsRefused` counts how often the
 * rule actually fired, because a policy that silently never triggers is
 * indistinguishable from one that is not there.
 *
 * ── DIRTY IS A GENERATION COMPARISON, NOT A FLAG ─────────────────────────────
 *
 * `dirty == generation != encodedGeneration`, the same idiom VoxelPacket uses
 * against its disk generation. A bool cleared when an encode completes gets one
 * case wrong, and it is the case that loses data: an edit that lands WHILE the
 * encode is in flight is captured by neither -- the encode read the old density,
 * the flag clears on completion, and the newer edit is now clean and evictable.
 * Comparing generations makes that chunk dirty again the moment it is written,
 * whatever the encode is doing.
 *
 * ── PINNING, AND WHY A DRAG DOES NOT PAY FOR THE CODEC ───────────────────────
 *
 * A chunk being actively edited holds a pin (design.md 3.4a). While pinned it is
 * never decoded (its density is already there), never encoded and never evicted,
 * so a gizmo drag is CSG -> mesh and nothing else. The encode is DEBOUNCED: it
 * fires when the chunk is unpinned, or after `encodeDebounceTicks` with no writes,
 * or immediately under arena pressure. A two-second drag then costs one encode
 * rather than one per frame, and the encode is by a wide margin the most
 * expensive stage in the chain.
 *
 * Pressure overrides the debounce but NOT the pin. A pinned chunk is one the user
 * is holding a gizmo over; encoding it mid-drag would pay the cost repeatedly for
 * a result that is stale before it lands.
 *
 * ── DIRTY AND EDITED ARE DIFFERENT AXES, AND ONLY ONE OF THEM IS ABOUT DATA ──
 *
 * The rule above says a slot holding the only copy of USER data is never
 * recycled. Until now the arena had no way to tell user data from anything else,
 * so it treated every write as user data and every dirty slot as ineligible.
 * That is safe and it is also wrong in the expensive direction: the vast
 * majority of the world's density is not user data at all. It is the result of
 * evaluating the CSG layer stack over a chunk -- the terrain canvas, the
 * placements, the caves -- all of which the scene file already describes exactly.
 *
 *   * DIRTY   asks "does this slot differ from its stored bitstream?"
 *             It decides whether an encode is OWED.
 *   * EDITED  asks "is any of this density irreproducible from the scene?"
 *             It decides whether the chunk is worth STORING AT ALL.
 *
 * A dirty UNEDITED slot is therefore not a hostage. It is the cheapest eviction
 * candidate there is: throw the density away, mark the chunk compressed-but-
 * absent, and let it be re-evaluated the next time somebody needs it. No encode,
 * no bitstream, no bytes in the save file. Chunks reach the codec only by way of
 * a brush stroke, so the save grows with what the user actually made rather than
 * with how far they have flown.
 *
 * ⚠️ THE DEFAULT LEANS TOWARDS KEEPING. `WriteSource::UserEdit` is the default
 * argument of markWritten() and `Procedural` has to be asked for by name. A
 * caller that forgets therefore pays bytes it did not have to, which is a
 * recoverable mistake; the opposite default would silently discard a brush
 * stroke, which is not. `edited` is likewise STICKY for the life of a slot's
 * occupancy: once a chunk holds something irreproducible, a later procedural
 * write over the same chunk does not make it discardable again.
 *
 * ⚠️ AND IT ONLY WORKS IF THE PROCEDURAL RESULT CAN ACTUALLY BE REBUILT. Discard
 * is only safe because acquiring a chunk with no bitstream re-evaluates it -- see
 * DensityPager::setRegenerator(). With no regenerator installed, a discarded
 * chunk comes back as air, which is a hole in the world rather than lost work.
 * The pager refuses to discard in that case and says so.
 */

#pragma once

#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace compute::svo {

    /// No slot. Distinct from slot 0, which is a perfectly good slot.
    static constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;

    /// Bytes one slot holds: one LOD0 page, which is the encoder's chunk stride.
    static constexpr uint32_t kArenaSlotBytes = SVO_PAGE_VOXELS;

    struct DensityArenaConfig {
        /// Slots, and therefore the arena's whole VRAM cost:
        /// `slotCount * 32768` bytes. 256 is 8 MiB against the 1024 MiB of LOD0
        /// pool it replaces. Sized by the largest job plus its halo, not by the
        /// world -- that is the entire point of the arena.
        uint32_t slotCount = 256;

        /// Ticks a chunk must go without a write before its encode fires. At 60 Hz
        /// 15 ticks is ~250 ms, which is design.md 3.4b's figure: long enough that
        /// a continuous drag never encodes, short enough that letting go feels
        /// immediate.
        uint32_t encodeDebounceTicks = 15;

        /// Encodes that may be started in one tick. ONE, and this is not a
        /// throughput choice: VoxelEncoder has a single bitstream buffer and a
        /// single scratch set, so two concurrent encodes corrupt each other --
        /// and the corruption surfaces as a decode failure in a different chunk,
        /// minutes later (design.md R4). Raising this requires instancing the
        /// encoder first.
        uint32_t maxEncodesPerTick = 1;

        // ======================================================================
        // THE WORKING SET LOCK -- HOW RECENTLY SEEN IS TOO RECENTLY TO EVICT
        //
        // A chunk reported on screen within this many ticks is not merely the
        // WORST eviction candidate, it is not a candidate at all. Heat alone is
        // not enough here and the failure it leaves open is the expensive one:
        // if the camera can see more chunks than the arena holds, ranking by
        // heat picks the coldest of a set that is ENTIRELY on screen, evicts it,
        // and needs it back on the very next frame. That is a bake-evict loop
        // that saturates the encoder, the mesher and the bus while making no
        // progress, and it looks like a frame-rate collapse rather than like a
        // budget being exceeded.
        //
        // With the lock, the arena instead REFUSES the acquire (AcquireStatus::
        // Full). The bake defers the job, the streamer leaves the chunk in its
        // queue, and the world draws with the coarse LODs it already has or with
        // nothing where it has nothing. Degraded, obviously so, and stable.
        //
        // 2 ticks, not 1, because the visibility signal arrives by readback and
        // is a frame or two old by the time noteVisible() sees it -- a one-tick
        // window would expire between the readback that set it and the next one,
        // and the lock would protect nothing about half the time.
        //
        // ⚠️ THE EDIT PATH IGNORES THIS. See findEvictionVictim(): an edit that
        // cannot get a slot loses user work, which is worse than any amount of
        // thrashing, so ResidencyMode::Forced is allowed to take a visible
        // chunk. It comes back on the next frame's fault-in.
        uint32_t workingSetLockTicks = 2;

        // ======================================================================
        // ⚠️ `bankProceduralBitstreams` IS GONE, AND IT WAS MEASURED OUT RATHER
        //    THAN DESIGNED OUT.
        //
        // Shift 21 added it, wired it on, and §0.12.10 ran it: **7 decodes out of
        // 7,669 recoveries -- 0.09%** -- while making the victim search 2.8x
        // dearer and spending the pipeline's most expensive stage on every entry.
        // The premise ("a decode is cheaper than csg_eval_chunk_kernel") was never
        // refuted; it was never REACHED, because eviction runs at thousands of
        // chunks a second and banking ran at one chunk per tick.
        //
        // Shift 22's answer is not to make banking faster and keep aiming it at
        // the same population. It is that the population was wrong:
        //
        //     procedural density is DISCARDED. Always. No codec, no L2, no bytes.
        //     irreproducible density is BANKED. Always. In 4x4x4 sectors.
        //
        // A live CSG layer is math and evaporates; it costs one
        // csg_eval_chunk_kernel to get back and that is cheaper than the codec
        // measured against it. A voxelized layer or a brush stroke has no math to
        // go back to, so the codec is not an optimisation for it -- it is the only
        // thing holding the data. The two are no longer the same question with a
        // flag between them, so there is no flag.
        //
        // What made banking affordable for the population that DOES need it is the
        // batch: see sectorSpace.h, and collectSectorEncodeCandidates() below.
        // ======================================================================

        // ======================================================================
        // (historical) THE L2 WARM CACHE -- WHETHER PROCEDURAL DENSITY IS WORTH
        // COMPRESSING. Kept because the reasoning is still the reasoning, and the
        // conclusion it reached is what the block above overturned with a number.
        //
        // The header above says an unedited slot is "the cheapest eviction
        // candidate there is: throw the density away and let it be re-evaluated".
        // That is a statement about the SAVE FILE and it is still true: those
        // bytes must never reach the disk, because the scene describes them
        // exactly and storing them would grow the save with how far the user flew.
        //
        // It is NOT a statement about what re-acquiring costs, and there the
        // numbers are the other way round:
        //
        //     re-evaluate a chunk  ->  csg_eval_chunk_kernel over 32^3
        //     decode a chunk       ->  the 4x4x4 decompressor
        //
        // So a chunk that is about to be discarded is worth ENCODING FIRST and
        // keeping the bytes in RAM -- an L2 warm cache (bitstreamArena.h), which
        // is a cache and not a record: bounded, never written to disk, and free to
        // forget anything, because a forgotten chunk falls back to exactly the
        // re-evaluation that would have happened anyway.
        //
        // With this on, a resident slot holding only procedural density becomes an
        // encode candidate. Nothing else changes here: the encode is the same
        // encode, it still runs one at a time in the background, and the chunk is
        // still discardable the whole time -- so this buys latency on the way back
        // in and costs encoder throughput on the way out, and NOTHING about the
        // one rule moves.
        //
        // ⚠️ AND THE ENCODE HAPPENS BEFORE THE EVICTION, NOT DURING IT. That is
        // the entire reason this is a candidate policy rather than a hook in
        // acquire(): a victim is chosen at the instant its slot is needed, and
        // VoxelEncoder is neither reentrant nor synchronous (design.md R4), so
        // compressing at eviction time would mean a stall on the fault-in path for
        // a saving that is only ever collected later. Banking the coldest
        // procedural slots in the background instead means the eviction itself
        // stays free: by the time the slot is taken, its bytes are already in L2
        // and the slot is CLEAN, which is a state the existing eviction path
        // already handles without knowing any of this exists.
        //
        // ⚠️ OFF BY DEFAULT, and that is a decision about measurement rather than
        // about confidence. It trades encoder throughput -- the single most
        // expensive stage in the pipeline, and the one §0.9.2 showed to be the
        // choke -- for decode latency on revisits. Which way that comes out
        // depends on how often the camera returns to a region, so it is a number
        // to be measured in the editor and not a default to be assumed.
        //
        // Requires a regenerator, and gets one for free: without one,
        // DensityPager::markWritten() upgrades every Procedural tag to UserEdit,
        // so there are no unedited dirty slots for this to offer.

        // ======================================================================
        // HOW MANY PAGES ONE SECTOR FAULT-IN MAY PREFETCH INTO L1
        //
        // A voxelized chunk's bytes live in a 4x4x4 sector container, so decoding
        // one chunk out of it and decoding all sixty-four cost the same host work
        // and one launch either way -- the difference is 63 extra arena slots and
        // 63 chunks of decode. Taking them is the point (a camera rotating in
        // place then finds its neighbours already unpacked); taking them
        // unconditionally is how a 512-slot arena spends its whole residency on
        // one sector.
        //
        // 64 -- the whole sector -- is the default because that is the behaviour
        // the design is for. It is a knob rather than a constant so that an arena
        // too small to hold a sector's worth of anything else can be measured
        // rather than argued about, and because the prefetch is BEST EFFORT
        // regardless: DensityPager stops at the first slot the arena refuses, so a
        // full arena degrades to the single chunk that was actually asked for.
        uint32_t sectorPrefetchPages = kPagesPerSector;
    };

    /// What a slot is doing. Orthogonal to dirty and to the pin count, both of
    /// which are tracked separately -- see the header note on generations.
    enum class SlotState : uint8_t {
        Free = 0,   ///< Nothing lives here.
        Resident,   ///< Holds a chunk's density.
        Encoding,   ///< Holds a chunk's density AND an encode is reading it.
    };

    const char* toString(SlotState state);

    /**
     * @brief Where a density write came from, and therefore whether it has to be
     *        stored or can be thrown away and rebuilt.
     *
     * See the header note. The distinction is not a hint or an optimisation
     * flag: it is the difference between an eviction that costs microseconds and
     * one that destroys somebody's work.
     */
    enum class WriteSource : uint8_t {
        /// Reproducible from the scene: the CSG layer stack, the terrain canvas,
        /// a placement's stamp, a voxelisation. Evicting it costs the time to
        /// evaluate it again and nothing else, so it is never encoded and never
        /// written to the save.
        Procedural = 0,

        /// Irreproducible. A freeform sculpt stroke, or anything else whose only
        /// record is the density itself. THE BITSTREAM IS THE SAVE FORMAT for
        /// these, so they are encoded before eviction and never discarded.
        UserEdit,

        /// Irreproducible, and produced in BULK by an explicit voxelize pass.
        ///
        /// ══ WHY THE THIRD VALUE EARNS ITS PLACE ════════════════════════════
        ///
        /// It agrees with UserEdit about the only thing the ONE RULE cares about
        /// -- nothing can rebuild it, so it is never discarded and never evicted
        /// unencoded -- and disagrees about everything downstream:
        ///
        ///   | | UserEdit | Voxelized |
        ///   |---|---|---|
        ///   | arrives | a chunk at a time, at a gizmo's pace | 64 at a time, as fast as the pass runs |
        ///   | goes to | the save file (durable tier) | the L2 sector cache |
        ///   | encoded | per chunk, debounced | per SECTOR, under pressure |
        ///   | cascades | LOD0; the mips are derived | all three, each stored separately |
        ///
        /// Folding it into UserEdit would be *safe* -- it is the conservative
        /// default and nothing would be lost -- and it would put a whole
        /// voxelized layer into the save file one chunk at a time, pinning a
        /// waterfall packet per chunk. That is §0.4.2's failure (a save that
        /// grows with how far the user flew) reached by the one route §0.4.2 did
        /// not consider: density that is genuinely irreproducible AND bulk.
        ///
        /// ⚠️ STICKY, LIKE `edited`, AND FOR THE SAME REASON. A procedural write
        /// over a voxelized chunk does not make it rebuildable again -- there is
        /// no CSG left to rebuild it from, which is the entire point of having
        /// voxelized it.
        Voxelized,
    };

    const char* toString(WriteSource source);

    enum class AcquireStatus : uint8_t {
        /// The chunk was already resident; @p outSlot is where.
        AlreadyResident = 0,
        /// A slot was assigned. Its contents are undefined and the caller must
        /// fill it -- by decoding, or by stamping from the CSG registry.
        Acquired,
        /// Nothing could be freed WITHOUT BREAKING THE ONE RULE. The caller
        /// should drain encodes and try again next tick, not force it.
        Full,
    };

    const char* toString(AcquireStatus status);

    struct DensityArenaStats {
        uint32_t slotsInUse = 0;
        uint32_t freeSlots  = 0;
        uint32_t pinnedSlots = 0;
        uint32_t dirtySlots  = 0;
        uint32_t encodingSlots = 0;

        /// Resident slots holding at least one irreproducible write. These are
        /// the only ones that can ever cost a byte of save file, so this figure
        /// against slotsInUse is the compression the source tagging is buying.
        uint32_t editedSlots = 0;

        /// Resident slots holding a VOXELIZED layer's density. Against
        /// slotsInUse this is how much of L1 belongs to the codec's half of the
        /// hybrid; the remainder is live CSG, which evaporates on eviction and
        /// costs the codec nothing. The two figures moving in opposite directions
        /// as a layer is voxelized is the paradigm shift, measured.
        uint32_t voxelizedSlots = 0;

        uint64_t acquires        = 0;
        uint64_t evictions       = 0;
        uint64_t encodesStarted  = 0;
        uint64_t encodesFinished = 0;
        uint64_t encodesFailed   = 0;

        /// Acquires that returned Full. Non-zero means the arena is too small for
        /// the job size, or encodes are not being drained.
        uint64_t acquireFailures = 0;

        /// Acquires refused because every candidate was inside the WORKING SET
        /// LOCK -- i.e. the arena is smaller than what the camera can see, and
        /// the refusal is what stopped a bake-evict loop. A subset of
        /// acquireFailures, separated because the two mean different things and
        /// call for different fixes: this one says RAISE densityArenaSlots,
        /// while a plain acquireFailure says drain the encodes.
        uint64_t workingSetRefusals = 0;

        // ══ WHAT THE VICTIM SEARCH COSTS, AS A NUMBER RATHER THAN A WORRY ═══
        //
        // Shift 17 measured this at `8192 slots avg over 58,474 searches` -- a
        // full linear pass per acquire that missed, ~8.2M slot visits a second
        // in the editor -- and left it alone on the grounds that the index was
        // not yet justified. It is now built (see findEvictionVictim), and these
        // two numbers are how you tell whether it is working: steps/searches is
        // the LRU walk length, and it should sit in the low single digits. Back
        // near slotCount means the cold end of the list is full of candidates
        // the working-set lock is refusing, which is a sizing problem and not an
        // indexing one -- read it together with workingSetRefusals.
        uint64_t evictionSearches  = 0;
        uint64_t evictionScanSteps = 0;

        /// Macro ids handed to noteVisible() that the arena was holding. Against
        /// slotsInUse this is how much of the arena is actually on screen, which
        /// is the figure that says whether the arena is the right size: near
        /// 100% means it is too small to hold what the camera can see, near zero
        /// means the readback is not arriving at all.
        uint64_t visibleHits = 0;

        /// ...and the ones it was not holding. Expected to dwarf the above --
        /// most of a frame's tiles name chunks nothing has ever paged in, or the
        /// sky. Here so that "the readback is running but nothing matches" is
        /// distinguishable from "the readback is not running".
        uint64_t visibleMisses = 0;

        /// Chunks acquired again within kRefaultWindowTicks of being evicted.
        ///
        /// THE THRASH NUMBER. The working-set lock stops the tight bake-evict
        /// loop by refusing rather than taking a visible chunk, but it cannot
        /// stop a slower cycle: a chunk leaves the screen, its lock expires, it
        /// is evicted, and the bake asks for it back two ticks later. Against
        /// `evictions` this is the fraction of eviction work that was undone
        /// immediately, which no other counter here can distinguish from an
        /// arena doing exactly what it should.
        uint64_t refaults = 0;

        /// How often a dirty EDITED slot was passed over as an eviction victim.
        /// THE SAFETY RULE FIRING. Zero forever is suspicious rather than
        /// reassuring: it means either nothing is ever edited or the rule is not
        /// reached.
        ///
        /// Note what it no longer counts. A dirty slot holding only procedural
        /// density is not refused -- it is discarded, and counted below.
        uint64_t dirtyEvictionsRefused = 0;

        /// Evictions that threw unencoded density away because it was entirely
        /// procedural. Each one is a chunk that will be re-evaluated rather than
        /// decoded, and a chunk that costs the save file nothing. THE POINT OF
        /// THE SOURCE TAGGING, measured.
        uint64_t uneditedDiscards = 0;
    };

    /**
     * @brief Which slot holds which chunk, and who is allowed to take it away.
     *
     * Not thread-safe. Driven from the tick that owns the bake pipeline, like
     * everything else in this layer.
     */
    /**
     * @brief Whether an acquire may take a slot away from somebody else.
     *
     * Required is the ordinary path: a free slot, or the policy's victim.
     *
     * Opportunistic is for chunks NOBODY ASKED FOR -- the siblings one packet
     * happens to bring back with the chunk that was wanted. They are free to
     * keep and worthless to fight for, so they take a free slot or they are
     * dropped, and they never evict.
     *
     * ⚠️ THE FAILURE THIS PREVENTS IS NOT A MISS, IT IS CORRUPTION. A fault-in
     * that evicts to make room for its own siblings hands out slots it is still
     * decoding into, and the operation overwrites density it unpacked moments
     * earlier -- measured at 2,469 mismatched voxels in the chunk the fault-in
     * was for.
     */
    enum class AcquireMode : uint8_t {
        Required = 0,

        /// A free slot or nothing.
        Opportunistic,

        /**
         * @brief A free slot, or one holding a chunk that is not on screen.
         *
         * What a batch fault-in uses for the siblings it got for free. A packet
         * is a 4x4x4 spatial cube, so those siblings are the movement horizon and
         * are worth a cold slot -- and never worth a slot the player is looking
         * through.
         *
         * ⚠️ The built-in LRU treats this as Required. Its working-set lock
         * already refuses slots reported visible inside the last few ticks, which
         * is the nearest thing it has to the same rule; an injected policy that
         * tracks visibility per frame can be stricter.
         */
        ReplaceInvisible,
    };

    /**
     * @brief Who chooses the slot an acquire lands in.
     *
     * The arena's built-in choice -- the free stack, then the coldest lawful
     * slot off the LRU list -- is the DEFAULT and stays first class. Leaving the
     * policy null selects it, and two of the three clients keep it forever:
     * VoxelLayerCache operates in an isolated per-layer coordinate space that
     * never joins the camera's streaming budget and has no PageKey at all, and
     * CoarsePager has not migrated.
     *
     * ⚠️ AN INJECTED POLICY REPLACES THE CHOICE AND NOTHING ELSE. Everything the
     * arena does once it holds a slot -- unbinding the previous occupant,
     * refault accounting, the generation reset a recycled slot needs, the LRU
     * and encode indices, THE ONE RULE -- is state, is unchanged, and is not the
     * policy's to reimplement. A policy that starts deciding what a slot MEANS
     * rather than which slot to take has taken the arena's job.
     */
    class IArenaResidency {
    public:
        virtual ~IArenaResidency() = default;

        /**
         * @brief The slot to bind @p macroIdx into.
         * @return a FREE slot, or an OCCUPIED one whose tenant the arena then
         *         evicts, or kInvalidSlot to refuse. Refusing is lawful and is
         *         not a failure: the caller degrades rather than forcing.
         */
        virtual uint32_t chooseSlot(uint32_t macroIdx, bool ignoreWorkingSetLock,
                                    AcquireMode mode) = 0;

        /// The arena has bound @p macroIdx into @p slot.
        virtual void onBound(uint32_t macroIdx, uint32_t slot) = 0;

        /// The arena no longer holds @p macroIdx.
        ///
        /// ⚠️ EVERY unbind, not merely evictions. A policy told only about the
        /// evictions it caused would drift from the arena the first time
        /// anything gave a slot back by another route, and a policy that
        /// disagrees with the arena about who is resident hands out a slot that
        /// is already occupied.
        virtual void onUnbound(uint32_t macroIdx, uint32_t slot) = 0;
    };

    class DensityArena {
    public:
        void initialize(const DensityArenaConfig& config = {});

        /// Drops all residency without touching device memory. For a world wipe
        /// or a grid change. Encodes in flight are NOT waited on -- the caller
        /// must have drained them, because their source slots are about to be
        /// declared free.
        void reset();

        const DensityArenaConfig& config() const { return m_config; }
        const DensityArenaStats& stats() const { return m_stats; }

        /// Byte offset of @p slot within the arena allocation.
        static size_t slotOffsetBytes(uint32_t slot) {
            return static_cast<size_t>(slot) * kArenaSlotBytes;
        }

        /// Total bytes the caller must allocate on the device.
        size_t arenaBytes() const {
            return static_cast<size_t>(m_config.slotCount) * kArenaSlotBytes;
        }

        // ── Residency ────────────────────────────────────────────────────────

        /// The slot holding @p macroIdx, or kInvalidSlot.
        uint32_t slotOf(uint32_t macroIdx) const;

        bool isResident(uint32_t macroIdx) const { return slotOf(macroIdx) != kInvalidSlot; }

        /**
         * @brief Makes @p macroIdx resident, evicting if it has to.
         *
         * @param outSlot        set on AlreadyResident and Acquired.
         * @param outEvictedMacro the chunk that was evicted to make room, or
         *                        UINT32_MAX. The caller must mark that chunk
         *                        SVO_PAGE_COMPRESSED -- NOT empty. An evicted
         *                        chunk still has density; it is merely elsewhere,
         *                        and marking it EMPTY tells every later pass there
         *                        was never anything there, so nothing ever asks
         *                        for it back.
         *
         *                        "Elsewhere" now means one of two places: a
         *                        bitstream, or the scene the chunk can be
         *                        re-evaluated from. COMPRESSED covers both --
         *                        which is exactly why the state was never named
         *                        after the bitstream.
         *
         * @param outEvictedWasDiscarded true when the evicted chunk's density
         *                        was DROPPED UNENCODED because it was purely
         *                        procedural. Null when the caller does not care.
         *                        Worth caring about: it is the difference between
         *                        "there is a bitstream waiting" and "somebody has
         *                        to run the CSG again", and only the caller can
         *                        act on the second.
         */
        /// @param ignoreWorkingSetLock lets an acquire take a chunk that is on
        ///        screen right now. FALSE for every path that can be deferred --
        ///        the bake, the streamer -- because refusing is what turns a
        ///        working set larger than the arena into degraded rendering
        ///        instead of a bake-evict loop. TRUE only for the EDIT path,
        ///        where "come back later" is not an available answer and a
        ///        dropped chunk is lost user work. See workingSetLockTicks.
        /// Installs an external slot-choice policy, or nullptr for the built-in
        /// LRU. Set once at bring-up; swapping it while slots are bound would
        /// leave the new policy with no idea what is resident.
        void setResidencyPolicy(IArenaResidency* policy) { m_policy = policy; }

        /// THE ONE RULE, asked about one slot. An injected policy ranks victims
        /// its own way but does not get to re-derive ELIGIBILITY: a slot holding
        /// the only copy of user work is not a worse candidate, it is not a
        /// candidate, and that judgement stays here.
        bool mayEvictSlot(uint32_t slot) const {
            return slot < m_slots.size() && m_slots[slot].evictable();
        }

        IArenaResidency* residencyPolicy() const { return m_policy; }

        AcquireStatus acquire(uint32_t macroIdx, uint32_t& outSlot, uint32_t& outEvictedMacro,
                              bool* outEvictedWasDiscarded = nullptr,
                              bool ignoreWorkingSetLock = false,
                              AcquireMode mode = AcquireMode::Required);

        /// True when the next acquire() of a NEW chunk can be served -- a free
        /// slot, or a resident one that may be taken (unpinned, and either clean
        /// or holding nothing but procedural density).
        ///
        /// Exists so a caller draining encodes to make room knows when to stop
        /// without having to attempt an acquire it may not want to commit to.
        /// See DensityPager::flushDirtyForSpace().
        ///
        /// DELIBERATELY BLIND TO THE WORKING SET LOCK, because its only caller
        /// is the edit path, which is the one path allowed past it. A
        /// lock-aware version would have flushDirtyForSpace() encode the whole
        /// resident set looking for a slot the acquire was going to take
        /// regardless.
        bool hasEvictableSlot() const;

        /// Resident slots the working set lock is currently protecting. Against
        /// slotsInUse this is the figure that says whether the arena is too
        /// small for what the camera can see: at 100% every acquire is refused
        /// and the world is rendering with whatever it already had.
        uint32_t lockedSlots() const;

        // ── Pinning ──────────────────────────────────────────────────────────

        /// Takes a pin. Refcounted: an edit and a bake may hold one at once.
        /// @return false if the chunk is not resident.
        bool pin(uint32_t macroIdx);

        /// Drops a pin, and starts the debounce clock when the last one goes.
        /// @return false if not resident, or if no pin was held.
        bool unpin(uint32_t macroIdx);

        uint32_t pinCount(uint32_t macroIdx) const;

        // ── Writes and the encode lifecycle ──────────────────────────────────

        /// Records that a kernel wrote this chunk's density. Bumps its generation,
        /// which is what makes it dirty and restarts its debounce.
        ///
        /// @param source what kind of write it was. Defaults to UserEdit because
        ///        that is the assumption that cannot lose anything -- see the
        ///        header's note on the polarity of this default. A caller whose
        ///        write is reproducible from the scene must say so by name.
        void markWritten(uint32_t macroIdx, WriteSource source = WriteSource::UserEdit);

        bool isDirty(uint32_t macroIdx) const;

        /// True when the chunk holds at least one write that cannot be rebuilt
        /// from the scene, and therefore has to be encoded before it is evicted.
        bool isEdited(uint32_t macroIdx) const;

        /// True when the chunk holds voxelized-layer density.
        bool isVoxelized(uint32_t macroIdx) const;

        /// True when NOTHING can rebuild this chunk -- edited or voxelized. THE
        /// HYBRID RULE'S PREDICATE, and what every "may this be discarded" test
        /// must ask; see Slot::irreproducible().
        bool isIrreproducible(uint32_t macroIdx) const;

        /**
         * @brief Chunks whose density should be encoded now, nearest thing first.
         *
         * A chunk qualifies when it is resident, EDITED, dirty, UNPINNED, not
         * already encoding, and either its debounce has expired or
         * @p underPressure. Capped at maxEncodesPerTick.
         *
         * Pressure overrides the debounce and never the pin: see the header.
         *
         * UNEDITED CHUNKS ARE NEVER CANDIDATES, however dirty they are -- unless
         * `bankProceduralBitstreams` is set. Encoding one otherwise spends the
         * most expensive stage in the pipeline producing bytes whose only purpose
         * is to reconstruct something the scene already describes, and then
         * writes them to the save file. With the warm cache on, those bytes have
         * a second purpose (they make the fault-in a decode instead of a
         * re-evaluation) and a different destination (RAM, never the disk), so
         * they are offered -- see bankProceduralBitstreams.
         *
         * ⚠️ EDITED CHUNKS COME FIRST, ALWAYS. With the warm cache on, the
         * candidate set gains every cold procedural slot in the arena -- which in
         * a world nobody has sculpted is nearly all of them -- while
         * maxEncodesPerTick stays 1 because the encoder is not reentrant. An
         * unordered set would then leave the ONE chunk holding the only copy of
         * somebody's brush stroke waiting behind an arbitrary number of cache
         * fills, so a stroke could sit unencoded for as long as the arena keeps
         * finding procedural work. Two passes rather than one: the safety-critical
         * encodes are drained before an optimisation is allowed to start.
         */
        void collectEncodeCandidates(bool underPressure, std::vector<uint32_t>& outMacroIdx) const;

        /**
         * @brief One SECTOR's worth of encode candidates -- the batch the codec
         *        was built for, and the fix §0.12.10 pointed straight at.
         *
         * ══ WHY THIS REPLACES THE CALL ABOVE ON THE BANKING PATH ═══════════════
         *
         * `maxEncodesPerTick` is 1 and cannot be raised: `VoxelEncoder` has one
         * bitstream buffer and one scratch set, so two concurrent encodes corrupt
         * each other (design.md R4). What CAN be raised is how much one encode
         * carries. `packetSpace.h` says per-chunk encoding is "roughly the worst
         * thing you can do with" this codec -- 44 bytes of fixed overhead and a
         * launch of one block for ~2 KiB of payload -- and the batch it was
         * designed for is 64. So one encode a tick becomes 64 chunks a tick, and
         * §0.12.10's two-orders-of-magnitude shortfall is closed by arithmetic
         * rather than by tuning.
         *
         * ⚠️ THE BATCH IS (SECTOR, CLASS), NOT JUST SECTOR. A sector can hold
         * both a brush stroke and voxelized bulk, and those bytes go to different
         * tiers -- one `put()` cannot file both. So the first eligible candidate
         * SEEDS the batch with its sector and its class, and only chunks matching
         * both join it. A mixed sector therefore takes two encodes instead of one,
         * which is correct and rare.
         *
         * ⚠️ AND EDITED STILL OUTRANKS VOXELIZED, for exactly the reason §0.12.7
         * gives about procedural banking: with one encode a tick and a voxelize
         * pass filling the arena with thousands of dirty voxelized slots, an
         * unordered seed would leave the one chunk holding the only copy of
         * somebody's brush stroke waiting behind an arbitrary number of them. The
         * seed search is two passes, edited first.
         *
         * @param sectorKeyOf maps a macro index to the key of the sector holding
         *        it. The arena is KEY-AGNOSTIC by design -- it does not know the
         *        world grid, which is what lets CoarsePager run one of these per
         *        cascade over group indices -- so the caller supplies the mapping.
         *        Must be non-null and total.
         * @param outSectorKey the seed's sector, or kInvalidSector when nothing
         *        is eligible.
         * @param outClass     the seed's class, so the caller knows which tier.
         * @param outMacroIdx  the batch, ascending, at most kPagesPerSector long.
         */
        void collectSectorEncodeCandidates(bool underPressure,
                                           const std::function<uint32_t(uint32_t)>& sectorKeyOf,
                                           uint32_t& outSectorKey,
                                           WriteSource& outClass,
                                           std::vector<uint32_t>& outMacroIdx) const;

        /**
         * @brief Marks an encode as started and captures the generation it reads.
         *
         * @param outGeneration what the chunk's generation was at this instant.
         *        Pass it back to endEncode(); an edit landing meanwhile bumps the
         *        live generation and the mismatch is what keeps the chunk dirty.
         * @return false if the chunk is not resident, or is already encoding.
         */
        bool beginEncode(uint32_t macroIdx, uint64_t& outGeneration);

        /**
         * @brief Reports an encode finished.
         *
         * On success the chunk is clean AS OF @p generation. If it was written
         * while the encode ran, its generation has moved past that and it stays
         * dirty -- which is the case a boolean flag gets wrong, and the case that
         * loses a stroke of the brush.
         *
         * On failure nothing is cleaned. The chunk stays dirty and therefore
         * stays ineligible for eviction, which is the safe direction: a failed
         * encode costs a retry, and pretending it succeeded costs the data.
         */
        void endEncode(uint32_t macroIdx, uint64_t generation, bool ok);

        /**
         * @brief Records that @p macroIdx was on screen, so eviction ranks it
         *        as hot. Ignored for chunks the arena is not holding.
         *
         * ⚠️ THIS NEVER CAUSES ANYTHING TO BE EVICTED, and the absence of a
         * counterpart is the design rather than an omission. There is no
         * noteInvisible(): a chunk leaving the screen does not become a victim,
         * it merely stops being refreshed, and it is taken only if and when some
         * other chunk needs its slot. Decoupling visibility from eviction is the
         * point -- a frustum test that evicted on sight would throw away the
         * world behind you while the arena had room to spare, and charge you a
         * decode for every glance over your shoulder.
         *
         * Fed from PageIdFeedbackPass's readback, which is a few frames stale
         * and downsampled 64:1. Both are fine here: the question is which chunks
         * are warm, not which pixels are.
         */
        void noteVisible(uint32_t macroIdx);

        /// Ticks within which a re-acquire of an evicted chunk counts as a
        /// refault. Four times the lock window: long enough to catch the cycle
        /// the lock's expiry opens, short enough that a chunk legitimately
        /// revisited after the camera comes back around is not counted.
        static constexpr uint64_t kRefaultWindowTicks = 8;

        /// The tick @p macroIdx was last used, or 0 if it is not resident. For
        /// the metrics panel and for tests -- nothing in the policy reads it
        /// from outside.
        uint64_t lastSeenTick(uint32_t macroIdx) const;

        /// The arena's tick counter, as findEvictionVictim() compares against.
        uint64_t currentTick() const { return m_tick; }

        /// Advances the debounce clock. Call once per tick.
        void tick();

        /// Every resident chunk, for diagnostics and for the metrics panel.
        void collectResident(std::vector<uint32_t>& outMacroIdx) const;

        /**
         * @brief One slot's whole state, for a view that is about SLOTS rather
         *        than about chunks.
         *
         * ══ WHY THIS IS NOT collectResident() WITH EXTRA FIELDS ════════════════
         *
         * collectResident() answers "what is the arena holding", which is a set
         * of chunks and says nothing about the pool's SHAPE. The pool's shape is
         * the thing the uniform-page design made worth looking at: every slot is
         * the same 32768 bytes at every cascade, allocation is a pop off a free
         * list and eviction is an unlink from an LRU list, so the arena really is
         * a flat array of interchangeable cells -- and a flat array is something
         * a picture can show completely.
         *
         * What that picture makes visible is what no counter does: WHERE the free
         * slots are (a free list that has fragmented into a checkerboard behaves
         * differently from one that hands out a contiguous run), and how much of
         * the arena is being held by pins and locks rather than by anything the
         * camera is looking at.
         *
         * Fills a caller-owned vector, indexed BY SLOT and always slotCount long,
         * so a viewer can address cell i without a search. Free slots are present
         * and are the point.
         */
        struct SlotView {
            uint32_t  macroIdx = UINT32_MAX;   ///< UINT32_MAX when free.
            SlotState state = SlotState::Free;
            uint32_t  pins = 0;
            bool      dirty  = false;
            bool      edited = false;
            bool      voxelized = false;

            /// Inside the working-set lock window -- i.e. reported on screen
            /// recently enough that eviction will not consider it at all.
            bool      workingSetLocked = false;

            uint64_t  lastSeenTick = 0;
        };

        void collectSlots(std::vector<SlotView>& out) const;

        /**
         * @brief Recomputes every derived counter and index from the slots and
         *        reports whether the incrementally-maintained ones agreed.
         *
         * ⚠️ EXISTS BECAUSE THE COUNTERS STOPPED BEING DERIVED. They used to be
         * recomputed by a full pass after every mutation, which was O(slots) per
         * acquire/pin/write -- at 8,192 slots the dominant cost in this class,
         * larger than the victim search that was being complained about. They
         * are now adjusted in place, and an adjustment that is missed at one
         * mutation site is invisible: the numbers merely drift, and the first
         * thing anyone notices is a metrics panel that disagrees with itself.
         *
         * So the brute-force version is kept as a checkable oracle rather than
         * deleted. Device-free and const-ish; for tests and for a debug key.
         *
         * @return true when everything agreed. False means a mutation path is
         *         not going through DensityArena::SlotEdit.
         */
        bool validateIndices() const;

    private:
        struct Slot {
            uint32_t macroIdx = UINT32_MAX;
            SlotState state = SlotState::Free;
            uint32_t pins = 0;

            /// Bumped on every write. Compared against encodedGeneration to get
            /// dirty; see the header.
            uint64_t generation = 0;
            uint64_t encodedGeneration = 0;

            /// Tick of the last write, for the debounce.
            uint64_t lastWriteTick = 0;

            /// Tick this chunk was last USED: acquired, pinned, written, or seen
            /// on screen. The eviction ranking, and the reason the arena is no
            /// longer a round-robin -- see findEvictionVictim().
            ///
            /// Deliberately NOT the same field as lastWriteTick, which asks a
            /// different question and is read by the debounce: a chunk being
            /// looked at but not edited is hot and owes no encode, and a chunk
            /// edited off screen owes an encode and is cold. Merging them would
            /// have every visible chunk restart its debounce forever.
            uint64_t lastSeenTick = 0;

            /// Tick this chunk was last reported ON SCREEN, and ONLY that --
            /// never touched by acquire, pin or markWritten. It drives the
            /// WORKING SET LOCK (see workingSetLockTicks), which is a much
            /// stronger claim than heat and therefore needs a much narrower
            /// source.
            ///
            /// ⚠️ MERGING THIS WITH lastSeenTick ABOVE BREAKS LARGE EDITS, and
            /// not subtly. An edit bigger than the arena works by writing one
            /// pass, unpinning it, and letting the next pass take those slots --
            /// all inside ONE tick. If acquiring a slot also locked it, every
            /// chunk of pass N would be locked when pass N+1 asked, the acquire
            /// would fail, and the surplus of every large brush stroke would be
            /// dropped again. The lock exists to protect what the user is
            /// LOOKING AT, and a chunk being written is not that.
            ///
            /// 0 means "never seen", which is correctly the opposite of locked.
            uint64_t lastVisibleTick = 0;

            /// Set by the first UserEdit write and never cleared while this
            /// chunk occupies the slot. See the header on why it is sticky.
            bool edited = false;

            /// Set by the first Voxelized write, sticky for the same reason.
            /// Separate from `edited` because the two send their bytes to
            /// different tiers -- see WriteSource::Voxelized.
            bool voxelized = false;

            /// THE HYBRID RULE'S HALF THAT IS ABOUT DATA. True when this slot's
            /// density cannot be produced again by evaluating the scene, whoever
            /// wrote it and wherever the bytes are destined.
            ///
            /// Read this and not `edited` anywhere the question is "may this be
            /// thrown away": a voxelized chunk's CSG primitives have been
            /// DESTROYED, so discarding it is exactly as final as discarding a
            /// brush stroke, and the two must never be allowed to drift apart.
            bool irreproducible() const { return edited || voxelized; }

            bool dirty() const { return generation != encodedGeneration; }

            /// True when taking this slot would throw density away that nothing
            /// can rebuild. The narrow reading of the one rule, and the reason
            /// `edited` had to exist: `dirty` on its own said "unencoded", which
            /// is a superset -- most unencoded density is also unremarkable.
            bool holdsOnlyCopy() const { return irreproducible() && dirty(); }

            /// THE ONE RULE, in one place so it cannot be spelled two ways.
            bool evictable() const {
                return state == SlotState::Resident && pins == 0 && !holdsOnlyCopy();
            }
        };

        uint32_t findFreeSlot();
        uint32_t findEvictionVictim(bool ignoreWorkingSetLock);

        /// Membership of m_encodeSlots, IN ONE PLACE. Spelled at two mutation
        /// sites before the warm cache existed, which was survivable while the
        /// predicate was a fixed three-way test and is not now that it reads a
        /// config flag: an index built by one spelling and maintained by the other
        /// does not crash, it silently stops offering candidates.
        /// ⚠️ THE HYBRID RULE, AND IT NO LONGER READS A FLAG. Purely procedural
        /// density is never a candidate however dirty it is: it is discarded on
        /// eviction and re-evaluated on the way back in, which §0.12.10 measured
        /// to be the cheaper answer by two orders of magnitude. What owes an
        /// encode is exactly what nothing can rebuild.
        bool owesEncode(const Slot& slot) const {
            return slot.state == SlotState::Resident && slot.dirty()
                && slot.irreproducible();
        }

        /// True while @p slot is inside the working set lock window. Never true
        /// for a slot that has not been reported visible at all.
        bool isWorkingSetLocked(const Slot& slot) const {
            return slot.lastVisibleTick != 0
                && (m_tick - slot.lastVisibleTick) < m_config.workingSetLockTicks;
        }

        // ====================================================================
        // THE INDICES, AND THE ONE PLACE THAT KEEPS THEM TRUE
        //
        // Four questions used to be answered by walking all 8,192 slots, three
        // of them on EVERY mutation:
        //
        //   findFreeSlot()      -- per acquire
        //   findEvictionVictim()-- per acquire that missed  (~8.2M visits/s)
        //   hasEvictableSlot()  -- per flushDirtyForSpace() probe
        //   refreshCounters()   -- per acquire, pin, unpin, write, encode edge
        //
        // The last one was quietly the worst: a bake pinning and unpinning 32
        // chunks a job paid two full passes per chunk to keep six integers up
        // to date. All four are now O(1), and the cost of that is that the
        // answers are MAINTAINED rather than DERIVED -- so every mutation of a
        // Slot has to go through SlotEdit, whose destructor is the single place
        // that reconciles the indices with the slot's new shape. A write that
        // skips it does not crash; it makes the numbers drift, which is why
        // validateIndices() exists.
        //
        // ── WHY THE LINKS LIVE OUTSIDE Slot ─────────────────────────────────
        //
        // acquire() recycles a slot with `s = Slot{}` -- deliberately, so a new
        // occupant cannot inherit the previous one's generations. Links stored
        // inside Slot would be zeroed by that assignment while the neighbours
        // still pointed at this node, which is a corrupted list produced by a
        // line that reads as obviously correct. Parallel arrays cannot be
        // clobbered that way.
        // ====================================================================

        /// Free slots, used as a stack. Filled in reverse at initialize() so
        /// the first acquires take slots 0, 1, 2... which is what every test
        /// (and every log line) reads as the obvious behaviour.
        std::vector<uint32_t> m_freeSlots;

        /// Intrusive doubly-linked list over the EVICTABLE slots only, coldest
        /// (head) to hottest (tail). Membership is exactly Slot::evictable(),
        /// so pinned slots, encoding slots and slots holding the only copy of
        /// user data are not merely ranked last -- they are not in the list, and
        /// the victim walk never touches them.
        ///
        /// ⚠️ ORDER IS AN APPROXIMATION OF lastSeenTick, NOT A SORT. A slot is
        /// moved to the tail when its lastSeenTick is refreshed, which keeps
        /// the list exactly sorted for the case that matters (the visibility
        /// readback, which only ever writes the current tick). A slot that
        /// re-enters the list by becoming eligible again -- an unpin, or an
        /// encode completing -- also goes to the tail, though its lastSeenTick
        /// may be a few ticks old. That is deliberate and matches what pin()
        /// already claims: a chunk a job has just let go of was in use until
        /// now, and treating it as cold is what the pin's lastSeenTick refresh
        /// exists to prevent.
        std::vector<uint32_t> m_lruPrev;
        std::vector<uint32_t> m_lruNext;
        std::vector<uint8_t>  m_inLru;
        uint32_t m_lruHead = kInvalidSlot;
        uint32_t m_lruTail = kInvalidSlot;

        /// Slots that are Resident, dirty and edited -- i.e. the only ones
        /// collectEncodeCandidates() can ever return. In a purely procedural
        /// world this is empty, so the per-tick candidate sweep costs nothing
        /// instead of walking every slot to discover that.
        std::vector<uint32_t> m_encodeSlots;
        std::vector<int32_t>  m_encodeSlotPos;   ///< slot -> index in m_encodeSlots, or -1

        /// Slots the ONE RULE would refuse as eviction victims: resident,
        /// unpinned, and holding the only copy of user data. Kept as a count so
        /// dirtyEvictionsRefused can still be charged per search now that the
        /// search does not visit them. See findEvictionVictim().
        uint32_t m_onlyCopyUnpinned = 0;

        /// Null selects the built-in LRU. See IArenaResidency.
        IArenaResidency* m_policy = nullptr;

        /// Removes @p slot from the free stack wherever it sits, for a policy
        /// that named a free slot rather than popping one. Swap-erased: the
        /// stack has no order worth preserving.
        void takeFreeSlot(uint32_t slot);

        void lruUnlink(uint32_t slot);
        void lruPushBack(uint32_t slot);
        void encodeIndexInsert(uint32_t slot);
        void encodeIndexErase(uint32_t slot);

        /// Rebuilds every index from m_slots. initialize(), reset(), and the
        /// oracle half of validateIndices().
        void rebuildIndices();

        /**
         * @brief Scope guard around any mutation of one Slot.
         *
         * Snapshots the slot's contribution to the counters and indices on
         * entry and re-applies it on exit, so a mutation site only has to
         * change the Slot's fields and never has to remember which of six
         * counters and three indices that affects.
         */
        struct SlotEdit {
            SlotEdit(DensityArena& arena, uint32_t slot);
            ~SlotEdit();
            SlotEdit(const SlotEdit&) = delete;
            SlotEdit& operator=(const SlotEdit&) = delete;

            DensityArena& a;
            uint32_t      i;
            uint64_t      seenTickBefore;
        };

        /// The counter/index delta for one slot, applied with @p sign +1 or -1.
        /// Only the membership-free half; SlotEdit does the lists.
        void applySlotCounters(const Slot& slot, int sign);

        DensityArenaConfig m_config;
        DensityArenaStats  m_stats;

        std::vector<Slot> m_slots;
        std::unordered_map<uint32_t, uint32_t> m_residency;  ///< macroIdx -> slot

        /// macroIdx -> the tick it was evicted on, for the refault counter.
        /// Pruned in tick(), so it holds at most kRefaultWindowTicks ticks of
        /// evictions rather than growing for the life of the session.
        std::unordered_map<uint32_t, uint64_t> m_recentlyEvicted;

        // ====================================================================
        // ⚠️ THE CLOCK STARTS AT 1, AND THAT IS LOAD-BEARING.
        //
        // lastVisibleTick uses 0 as "never reported on screen", which is what
        // isWorkingSetLocked() tests before anything else. With the clock
        // starting at 0, the FIRST tick is also 0 -- so noteVisible() during it
        // writes the sentinel, and a chunk that was just reported visible reads
        // back as one that never has been. The lock is then inert for exactly as
        // long as the arena has not ticked.
        //
        // In a running editor that is one frame and invisible. In anything that
        // drives the arena without a frame loop -- every device-free test, and
        // any tool that acquires a batch and inspects it -- it is the whole
        // session, and the lock silently does not exist. Four of
        // DensityArenaTest's cases are exactly that: they acquire, note visible,
        // and never tick.
        //
        // Fixed here rather than by giving Slot a second `everVisible` flag,
        // because the comment on lastVisibleTick already states the invariant
        // ("0 means never seen, which is correctly the opposite of locked") and
        // this is what makes it true rather than nearly true.
        // ====================================================================
        static constexpr uint64_t kFirstTick = 1;

        uint64_t m_tick = kFirstTick;

        // The round-robin eviction cursor is GONE, and its job is now done by
        // the shape of the LRU list rather than by a separate counter. It
        // existed so that slots of EQUAL heat were taken in rotation instead of
        // the lowest-numbered one every time -- the degenerate case being a
        // headless run or a frame before the first readback lands, where every
        // slot carries the tick it was acquired on.
        //
        // A list gives that for free: equal-heat slots sit in the order they
        // entered, the victim is taken from the head and its slot re-enters at
        // the tail, so the next search cannot pick it again until everything
        // else has had a turn. That is a stronger guarantee than the cursor's,
        // and DensityArenaTest.WithNoVisibilitySignalVictimsStillRotate is the
        // test that was written for the cursor and now covers this.
    };

} // namespace compute::svo
