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
 * ── WHAT THIS DOES NOT DO ────────────────────────────────────────────────────
 *
 * It does not touch LOD1/LOD2. The decoder reconstructs 32^3 only, so
 * `regenerateMips()` must run on a page after it is decoded, and the caller owns
 * that because the mip kernel lives in RockModifierSystem. Until it does, a
 * decoded chunk is correct at LOD0 and stale at the coarser levels.
 */

#pragma once

#include "compute/cuda/voxelDecoder.h"
#include "compute/cuda/voxelEncoder.h"
#include "compute/cudaManager.h"
#include "compute/svo/densityArena.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {

    /**
     * @brief Where encoded chunks live between eviction and the next decode.
     *
     * The seam the placeholder store is swapped out through. A real
     * implementation forwards to the packet hierarchy; the one here keeps a
     * vector per chunk, which is fine for a few hundred and wrong for a world.
     */
    class IBitstreamStore {
    public:
        virtual ~IBitstreamStore() = default;

        /// Stores (or replaces) @p macroIdx's compressed container.
        virtual void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) = 0;

        /// @return nullptr when nothing is stored for @p macroIdx.
        virtual const std::vector<uint8_t>* get(uint32_t macroIdx) const = 0;

        virtual bool has(uint32_t macroIdx) const = 0;
        virtual size_t totalBytes() const = 0;
        virtual void clear() = 0;
    };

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
        uint64_t encodes = 0;
        uint64_t encodeFailures = 0;
        uint64_t evictions = 0;      ///< chunks flipped to SVO_PAGE_COMPRESSED
        uint64_t arenaFull = 0;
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
        ResidencyStatus makeResident(int32_t cx, int32_t cy, int32_t cz,
                                     uint32_t& outPageIndex, CUstream stream);

        /// Forwarded to the arena. See densityArena.h for the pin contract.
        bool pin(int32_t cx, int32_t cy, int32_t cz);
        bool unpin(int32_t cx, int32_t cy, int32_t cz);

        /// Records that a kernel wrote this chunk, making it dirty. MUST be
        /// called after any density write, or the write is invisible to the
        /// encode policy and will be dropped on eviction.
        void markWritten(int32_t cx, int32_t cy, int32_t cz);

        /**
         * @brief One tick: advance the debounce and run at most
         *        `maxEncodesPerTick` encodes.
         *
         * @param underPressure skip the debounce -- pass true when an acquire
         *        has just been refused.
         *
         * SYNCHRONOUS IN ONE PLACE, and it is not hidden: reading the encoded
         * size back to the host is a device-to-host copy the encoder performs
         * with a stream synchronise. Until VoxelEncoder grows a pipelined size
         * readback (design.md 2.4 lists it), an encode costs one drain of
         * @p stream. This is why encodes are budgeted per tick rather than run
         * to exhaustion.
         */
        void update(CUstream stream, bool underPressure = false);

        /// Encodes every dirty resident chunk, ignoring the debounce. For a save
        /// or a teardown -- with the bitstream as the save format, quitting
        /// without this loses whatever was still only in the arena.
        void flushAllDirty(CUstream stream);

        const DensityArena& arena() const { return m_arena; }
        const DensityPagerStats& stats() const { return m_stats; }
        IBitstreamStore* store() const { return m_store; }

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

        /// Encodes one resident chunk into the store. Returns false on any
        /// failure, in which case the arena is told the encode failed and the
        /// chunk stays dirty -- and therefore stays un-evictable.
        bool encodeChunk(uint32_t macroIdx, CUstream stream);

        /// Decodes @p macroIdx's stored bitstream into @p pageIndex.
        bool decodeInto(uint32_t macroIdx, uint32_t pageIndex, CUstream stream);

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
        CUdeviceptr m_dBitstream = 0;   ///< device copy of the container to decode
        size_t      m_bitstreamCapacity = 0;

        std::vector<uint8_t> m_encodeScratch;
        std::vector<uint32_t> m_encodeCandidates;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;
    };

} // namespace compute::svo
