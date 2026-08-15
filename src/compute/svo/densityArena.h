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

#include "compute/svo/svoManager.h"

#include <cstdint>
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

        uint64_t acquires        = 0;
        uint64_t evictions       = 0;
        uint64_t encodesStarted  = 0;
        uint64_t encodesFinished = 0;
        uint64_t encodesFailed   = 0;

        /// Acquires that returned Full. Non-zero means the arena is too small for
        /// the job size, or encodes are not being drained.
        uint64_t acquireFailures = 0;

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
        AcquireStatus acquire(uint32_t macroIdx, uint32_t& outSlot, uint32_t& outEvictedMacro,
                              bool* outEvictedWasDiscarded = nullptr);

        /// True when the next acquire() of a NEW chunk can be served -- a free
        /// slot, or a resident one that may be taken (unpinned, and either clean
        /// or holding nothing but procedural density).
        ///
        /// Exists so a caller draining encodes to make room knows when to stop
        /// without having to attempt an acquire it may not want to commit to.
        /// See DensityPager::flushDirtyForSpace().
        bool hasEvictableSlot() const;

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

        /**
         * @brief Chunks whose density should be encoded now, nearest thing first.
         *
         * A chunk qualifies when it is resident, EDITED, dirty, UNPINNED, not
         * already encoding, and either its debounce has expired or
         * @p underPressure. Capped at maxEncodesPerTick.
         *
         * Pressure overrides the debounce and never the pin: see the header.
         *
         * UNEDITED CHUNKS ARE NEVER CANDIDATES, however dirty they are. Encoding
         * one would spend the most expensive stage in the pipeline producing
         * bytes whose only purpose is to reconstruct something the scene already
         * describes -- and then write them to the save file.
         */
        void collectEncodeCandidates(bool underPressure, std::vector<uint32_t>& outMacroIdx) const;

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

        /// Advances the debounce clock. Call once per tick.
        void tick();

        /// Every resident chunk, for diagnostics and for the metrics panel.
        void collectResident(std::vector<uint32_t>& outMacroIdx) const;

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

            /// Set by the first UserEdit write and never cleared while this
            /// chunk occupies the slot. See the header on why it is sticky.
            bool edited = false;

            bool dirty() const { return generation != encodedGeneration; }

            /// True when taking this slot would throw density away that nothing
            /// can rebuild. The narrow reading of the one rule, and the reason
            /// `edited` had to exist: `dirty` on its own said "unencoded", which
            /// is a superset -- most unencoded density is also unremarkable.
            bool holdsOnlyCopy() const { return edited && dirty(); }

            /// THE ONE RULE, in one place so it cannot be spelled two ways.
            bool evictable() const {
                return state == SlotState::Resident && pins == 0 && !holdsOnlyCopy();
            }
        };

        uint32_t findFreeSlot() const;
        uint32_t findEvictionVictim();
        void refreshCounters();

        DensityArenaConfig m_config;
        DensityArenaStats  m_stats;

        std::vector<Slot> m_slots;
        std::unordered_map<uint32_t, uint32_t> m_residency;  ///< macroIdx -> slot

        uint64_t m_tick = 0;

        /// Round-robin cursor for eviction, so victims are spread rather than
        /// always taken from the low slots. Not an LRU -- the arena's occupants
        /// are a job's working set, which turns over completely between jobs, so
        /// recency carries almost no signal and a clock costs a field per slot.
        uint32_t m_evictCursor = 0;
    };

} // namespace compute::svo
