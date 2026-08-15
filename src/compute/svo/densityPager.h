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
 * Encoded chunks land in a host-side `unordered_map<macroIdx, vector<uint8_t>>`.
 * That is design.md 3.1's "host RAM is the authority" with none of the packet
 * hierarchy behind it, and it is a placeholder with a known shape: one
 * allocation per chunk is exactly what 3.1 says is a non-starter at world scale.
 * It is here so the round trip can be proved end to end before the store is
 * swapped for `WaterfallStreamer`, and `IBitstreamStore` is the seam that swap
 * goes through.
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
#include "compute/svo/rockContracts.h"   // RockChunkParams, for the mip pass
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

        /// Acquires that only succeeded because a dirty slot was encoded
        /// synchronously first. Each one is a stall on the edit path, and a
        /// number that climbs during ordinary brushing means the arena is
        /// smaller than a stroke's footprint.
        uint64_t forcedEvictions = 0;
        size_t   storedBytes = 0;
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

        ResidencyStatus makeResident(int32_t cx, int32_t cy, int32_t cz,
                                     uint32_t& outPageIndex, CUstream stream,
                                     ResidencyMode mode = ResidencyMode::NonBlocking);

        /// Forwarded to the arena. See densityArena.h for the pin contract.
        bool pin(int32_t cx, int32_t cy, int32_t cz);
        bool unpin(int32_t cx, int32_t cy, int32_t cz);

        /**
         * @brief Feeds the arena a frame's worth of screen-space PageID samples.
         *
         * Takes the readback buffer whole, sentinels and duplicates included,
         * because filtering it costs a pass over the same data the arena's
         * residency map has to be consulted for anyway -- and because the caller
         * (a render pass) has no idea which of these ids the arena is holding.
         *
         * A macro index the arena is not holding is counted and dropped. That is
         * the common case by a wide margin: most of a frame's tiles see sky, or
         * a chunk that has never been paged in.
         *
         * ⚠️ NOTHING IS EVICTED BY THIS. See DensityArena::noteVisible().
         */
        void notePageVisibility(const uint32_t* macroIds, uint32_t count);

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
        bool encodeInFlight() const { return m_encode.stage != EncodeStage::Idle; }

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

        /// The page a given arena slot permanently owns.
        uint32_t pageForSlot(uint32_t slot) const {
            return slot < m_slotPages.size() ? m_slotPages[slot] : UINT32_MAX;
        }

    private:
        uint32_t macroIndex(int32_t cx, int32_t cy, int32_t cz) const {
            return static_cast<uint32_t>((size_t)cy * m_gridX * m_gridZ + (size_t)cz * m_gridX + cx);
        }
        bool inGrid(int32_t cx, int32_t cy, int32_t cz) const {
            return cx >= 0 && cy >= 0 && cz >= 0 &&
                   cx < (int32_t)m_gridX && cy < (int32_t)m_gridY && cz < (int32_t)m_gridZ;
        }
        void macroToCoord(uint32_t macroIdx, int32_t& cx, int32_t& cy, int32_t& cz) const;

        /**
         * @brief Where the single in-flight encode has got to.
         *
         * The payload's SIZE is itself a device-side result, so the readback
         * cannot be one hop: the header has to land before anybody knows how
         * many bytes to ask for. Hence three states rather than two.
         *
         *   Idle    -> ReadingHeader : kernels + header/counter copies issued
         *   ReadingHeader -> ReadingPayload : size known, payload copy issued
         *   ReadingPayload -> Idle   : bytes in the store, arena told
         *
         * Each arrow is taken only when a cuEventQuery on the previous hop
         * reports success, so an encode costs two extra ticks of latency and
         * zero microseconds of CPU stall. Encodes are background work; latency
         * is free here and a stall is not.
         */
        enum class EncodeStage : uint8_t { Idle = 0, ReadingHeader, ReadingPayload };

        struct EncodeInFlight {
            EncodeStage stage = EncodeStage::Idle;
            uint32_t macroIdx = UINT32_MAX;
            uint64_t generation = 0;
            uint32_t payloadBytes = 0;
            CUevent  event = nullptr;
            CUstream stream = nullptr;
        };

        /// Starts an encode if none is in flight. Returns false if the chunk is
        /// not encodable right now.
        bool beginEncodeAsync(uint32_t macroIdx, CUstream stream);

        /// Advances the in-flight encode by at most one hop. Non-blocking.
        void pollEncode();

        /// Ends the in-flight encode, telling the arena whether it worked. On
        /// failure the chunk stays dirty and therefore stays un-evictable.
        void finishEncode(bool ok);

        /// Decodes @p macroIdx's stored bitstream into @p pageIndex.
        bool decodeInto(uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        /// Optional. See setRegenerator() -- and note that its presence is also
        /// what permits discarding, which is why nothing else reads it directly.
        Regenerator m_regenerate;

        /// Rebuilds LOD1/LOD2 for a freshly decoded page. Called by decodeInto
        /// on the same stream, so a decoded chunk is never handed out coarse-
        /// stale. See its definition for why this stopped being the caller's job.
        void regenerateMips(uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

        CudaManager* m_cuda = nullptr;
        SvoManager*  m_svo  = nullptr;

        VoxelEncoder m_encoder;
        VoxelDecoder m_decoder;

        DensityArena m_arena;
        DensityPagerStats m_stats;

        IBitstreamStore* m_store = nullptr;
        HostBitstreamStore m_ownedStore;

        /// Slot -> the page it owns for life. Also the decoder's page-index
        /// argument, staged on the device.
        std::vector<uint32_t> m_slotPages;
        CUdeviceptr m_dPageIndex = 0;   ///< one uint32, reused per decode
        CUdeviceptr m_dMipChunk  = 0;   ///< one RockChunkParams, reused per mip pass
        CUdeviceptr m_dBitstream = 0;   ///< device copy of the container to decode
        size_t      m_bitstreamCapacity = 0;

        EncodeInFlight m_encode;

        /// PINNED. A device-to-host copy into pageable memory is staged through
        /// a driver bounce buffer and is not truly asynchronous, which would
        /// quietly put back the stall the two-hop readback exists to remove.
        VoxelBitstreamHeader* m_pinnedHeader = nullptr;
        uint32_t* m_pinnedCounters = nullptr;   ///< [0]=seed [1]=payload [2]=volume
        uint8_t*  m_pinnedPayload  = nullptr;
        size_t    m_pinnedPayloadCapacity = 0;

        std::vector<uint32_t> m_encodeCandidates;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;
    };

} // namespace compute::svo
