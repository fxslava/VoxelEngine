#pragma once
/**
 * @file sectorBitstreamStore.h
 * @brief L2, addressed by 4x4x4 SECTOR and by CASCADE, over a BitstreamArena's pool.
 *
 * ============================================================================
 * WHAT THIS IS, AGAINST THE THREE STORES THAT ALREADY EXIST
 * ============================================================================
 *
 *   HostBitstreamStore        one heap vector per chunk. design.md 3.1's
 *                             non-starter, kept as the pager's fallback.
 *   WaterfallBitstreamStore   the SAVE, per chunk, spliced into disk-backed
 *                             packets and pinned.
 *   BitstreamArena            a pooled, budgeted BLOB STORE keyed by a uint32.
 *                             It does not know what a chunk is.
 *   SectorBitstreamStore      this. The addressing and the splice, on top of
 *                             that pool.
 *
 * The arena is the allocator; this is the schema. Keeping them apart is what let
 * the arena's size classes, budget and eviction stay proved by their own tests
 * while the unit of storage changed underneath them from a chunk to a sector.
 *
 * ============================================================================
 * ONE ENTRY IS ONE SECTOR OF ONE CASCADE, AND BOTH HALVES MATTER
 * ============================================================================
 *
 * An entry is keyed by `makeSectorKey(lod, sectorIndex)` and holds ONE container
 * carrying up to 64 chunks -- exactly what a batched `encodeVolumetric()` emits
 * and exactly what a batched `decodeBatchAsync()` consumes. That kills the two
 * costs §0.12 was paying:
 *
 *   * 44 bytes of header and TOC per ~2 KiB chunk becomes 24 + 20*64 per ~126 KiB
 *     sector -- the fixed overhead amortises 64x, which is what packetSpace.h
 *     says the codec was designed for;
 *   * one encode a tick (design.md R4, unfixable) becomes 64 CHUNKS a tick, which
 *     is the two orders of magnitude §0.12.10 was short by.
 *
 * And the cascade in the key is what makes objective 3 fall out rather than be
 * built: LOD2's sectors are stored under their own keys over their own group
 * grid, so asking for a coarse page is a lookup and never a downsample of LOD0.
 *
 * ⚠️ THE OCCUPANCY IS MIRRORED HERE AND NOT READ FROM THE BYTES. Every "do you
 * hold this page" question would otherwise cost a `get()`, and `get()` on the
 * arena COPIES the container into a scratch vector -- 126 KiB to answer a
 * one-bit question, on a path the bake calls per chunk. The mirror is 8 bytes a
 * sector and `validate()` checks it against the containers themselves.
 *
 * ============================================================================
 * ⚠️ A PARTIAL SECTOR IS THE NORMAL CASE, WHICH IS WHY put() MERGES
 * ============================================================================
 *
 * The arena holds what is resident, and a sector's 64 pages are almost never all
 * resident at once. So a sector encode carries whichever subset was dirty, and
 * storing it must not discard the slots stored by the previous one --
 * `mergeContainers()` splices them, with NO decode and NO re-encode, and the
 * bytes of a chunk that is not being replaced are copied through bit-identical
 * however many times its sector is rewritten around it.
 *
 * That is the whole reason `packetContainer` exists (§0.4.4), reused rather than
 * re-derived.
 *
 * ============================================================================
 * DEVICE-FREE
 * ============================================================================
 *
 * Not a line of CUDA. Containers arrive from the encoder's readback already in
 * host memory and leave on their way to an upload. Same discipline as
 * packetContainer, packetSpace, sectorSpace and densityArena, and for the same
 * reason: a store that pairs the right bytes with the wrong slot produces real
 * geometry in a cell nobody authored, and the test for that must not need a card.
 */

#include "compute/svo/bitstreamArena.h"
#include "compute/svo/sectorSpace.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {

    struct SectorStoreStats {
        /// Sectors holding at least one chunk, per cascade.
        uint32_t sectors[SVO_MAX_LODS] = { 0, 0, 0 };

        /// Chunks held across all sectors, per cascade. THE FIGURE THAT SAYS HOW
        /// MUCH WORLD IS VOXELIZED -- against the cascade's page count it is the
        /// fraction of the world that has left the CSG stack.
        uint32_t pages[SVO_MAX_LODS] = { 0, 0, 0 };

        uint64_t sectorPuts = 0;      ///< putSector() calls that stored something.
        uint64_t chunksStored = 0;    ///< chunks carried by those calls.
        uint64_t merges = 0;          ///< puts that spliced into an existing sector.
        uint64_t mergeFailures = 0;   ///< ...and could not. MUST STAY ZERO.

        uint64_t sectorHits = 0;      ///< getSector() found it.
        uint64_t sectorMisses = 0;
        uint64_t pageExtracts = 0;    ///< single-chunk lifts out of a sector.
        uint64_t pageErases = 0;      ///< slots dropped because an edit superseded them.

        /// Puts refused because the container could not be parsed, or named a
        /// sector this space does not have. MUST STAY ZERO -- each one is
        /// voxelized density that nothing can rebuild, discarded.
        uint64_t rejects = 0;

        /// Sectors the POOL dropped for budget, behind this class's back. Zero
        /// unless a file-backed layer is filing Warm entries; non-zero is the L2
        /// residency doing its job, not an error. See notePoolEvicted().
        uint64_t poolEvictions = 0;
    };

    /**
     * @brief Sector-keyed, cascade-aware L2 over a BitstreamArena.
     *
     * Owns neither the pool nor the space. Not thread-safe, like everything else
     * in this layer: driven from the tick that owns the pager.
     */
    class SectorBitstreamStore {
    public:
        /**
         * @param pool  where the bytes live. The budget, the size classes and the
         *              eviction policy are all its; this class only decides what a
         *              key means.
         * @param space the cascades' sector grids. Must outlive this.
         */
        bool initialize(BitstreamArena* pool, const CascadeSectorSpace* space);
        void shutdown();

        bool isReady() const { return m_pool != nullptr && m_space != nullptr; }

        SectorStoreStats stats() const { return m_counters; }

        // ── Writing ──────────────────────────────────────────────────────────

        /**
         * @brief Splices a freshly encoded container into @p sectorIndex's stored
         *        one, incoming winning on a shared slot.
         *
         * @param container what `encodeVolumetric()` produced, WITH ITS OCCUPANCY
         *        ALREADY DECLARING THE REAL SLOTS. The batched encoder is handed
         *        the mask, so unlike the single-chunk path there is no retag step
         *        here -- and if a caller ever passes a container whose occupancy is
         *        zero ("dense", meaning slots 0..n-1), this stores it as slots
         *        0..n-1 and the geometry lands in the wrong cells. Refusing that
         *        is not possible: zero is a legal, meaningful occupancy. The
         *        batched encode path is the only caller and it always passes a
         *        real mask.
         * @param cls Voxelized for a layer that exists only in memory, Durable for
         *        save-format bytes, Warm ONLY when something can produce the bytes
         *        again -- which for a layer means its `.voxel` file is on disk and
         *        `VoxelLayer` has a backing attached. A sector nobody can rebuild
         *        must not be forgettable, and this class does not check that for
         *        the caller: it cannot see whether a file exists.
         *
         * @return false when the container could not be read or the sector does
         *         not exist, in which case `rejects` moves and NOTHING is stored.
         */
        bool putSector(uint32_t lod, uint32_t sectorIndex,
                       const uint8_t* container, size_t bytes,
                       BitstreamClass cls);

        // ── Reading ──────────────────────────────────────────────────────────

        /**
         * @brief The sector's whole container, for a 64-chunk scatter decode.
         *
         * ⚠️ VALID UNTIL THE NEXT CALL TO THIS OR TO THE POOL'S get(). It is a
         * view into the arena's one scratch vector -- the same contract
         * `BitstreamArena::get()` and `WaterfallBitstreamStore::get()` both have.
         * The pager uploads it and is finished before anything else runs.
         */
        const std::vector<uint8_t>* getSector(uint32_t lod, uint32_t sectorIndex) const;

        /// Which of the sector's 64 slots are stored. Zero for an absent sector,
        /// which is the same answer as "stored but empty" and correctly so --
        /// neither has anything to decode.
        uint64_t occupancyOf(uint32_t lod, uint32_t sectorIndex) const;

        /// True when this cascade's @p pageIndex has bytes here. O(1), and it does
        /// NOT touch the container -- see the header on why that matters.
        bool hasPage(uint32_t lod, uint32_t pageIndex) const;

        /// True when the cascade holds anything at all. The cheap "is this layer
        /// voxelized" test, for a fault-in that would otherwise pay a hash lookup
        /// per chunk in a world where nothing has ever been voxelized.
        bool cascadeHasAny(uint32_t lod) const {
            return lod < SVO_MAX_LODS && m_counters.sectors[lod] > 0;
        }

        /// True when @p sectorIndex's container is in the pool right now. NOT
        /// the same question as hasPage(): this is about the SECTOR and it is
        /// what the L2 residency check asks before deciding to read a `.voxel`
        /// off disk.
        bool hasSector(uint32_t lod, uint32_t sectorIndex) const;

        /**
         * @brief Every sector key this store holds, in unspecified order.
         *
         * For the serializer -- which has to walk what a layer owns and write it
         * -- and for the L2 debug view. The KEY rather than the pair, because
         * `sectorKeyLod()`/`sectorKeyIndex()` decompose it and a vector of pairs
         * would make the two spaces sectorSpace.h keeps apart look like one.
         */
        void collectSectors(std::vector<uint32_t>& outKeys) const;

        /**
         * @brief Lifts one page's bytes out into a container of its own.
         *
         * For the degraded fault-in: the sector is stored, but the arena could not
         * spare slots for its 64 pages, so only the page actually asked for is
         * decoded. Costs a host-side rebuild of one block -- `extractChunk()`.
         *
         * @return false when the page is not stored.
         */
        bool extractPage(uint32_t lod, uint32_t pageIndex, std::vector<uint8_t>& out) const;

        // ── Invalidation ─────────────────────────────────────────────────────

        /**
         * @brief Drops one page's slot from its sector.
         *
         * ⚠️ THE STALENESS GUARD, AND IT IS THE SAME ONE §0.12.9 NEEDED. A
         * voxelized chunk that is then SCULPTED has its new density stored by the
         * durable tier, while this one still holds the version from before the
         * stroke -- a valid container with the wrong answer, which is the worst
         * kind of wrong. `DensityPager` reads durable first so it would not be
         * handed back, but a read order is a rule somebody can change; dropping it
         * means the stale bytes do not exist to be found.
         *
         * @return false when nothing was stored for that page.
         */
        bool erasePage(uint32_t lod, uint32_t pageIndex);

        /**
         * @brief The pool dropped @p key for budget; forget the mirror entry.
         *
         * ⚠️ WITHOUT THIS A BOUNDED L2 MAKES `hasPage()` LIE HIGH, which is the
         * failure this file's header calls "asking the decoder for a slot that is
         * not there". Wired by whoever owns both halves -- `VoxelLayer` does it in
         * initialize() -- through `BitstreamArena::setEvictionCallback()`.
         *
         * Keys that are not ours are ignored: the pool may be shared with the
         * chunk-keyed tier, and an eviction there is none of this class's
         * business.
         *
         * ⚠️ AND THE PAGES ARE STILL THE LAYER'S. This says the BYTES are gone,
         * not that the layer stopped covering those chunks -- the durable answer
         * to "does this layer hold chunk k" is the `.voxel` file's directory, and
         * `VoxelLayer::holds()` asks both. A caller that treated this as "the
         * layer no longer covers it" would punch a hole in the world every time
         * the camera flew far enough for the budget to bite.
         */
        void notePoolEvicted(uint32_t key);

        /**
         * @brief Re-files every sector this store holds under @p cls.
         *
         * The one caller is `VoxelLayer::saveTo()`, at the instant the layer's
         * bytes stop being their own only copy. See
         * `BitstreamArena::setClass()` for what the promise means and why making
         * it wrongly is data loss rather than a policy slip.
         */
        void reclassify(BitstreamClass cls);

        /// Forgets every sector of every cascade. For a world wipe -- every index
        /// this holds has stopped meaning anything, and §0.12.11 is what happens
        /// when that is not done.
        void clear();

        /**
         * @brief Recomputes the occupancy mirror and the counters from the stored
         *        containers and reports whether the maintained ones agreed.
         *
         * Same role as `DensityArena::validateIndices()` and
         * `BitstreamArena::validate()`: the mirror is MAINTAINED rather than
         * derived, so a missed update does not crash -- it makes `hasPage()` lie,
         * and a `hasPage()` that lies low turns a voxelized chunk into air while a
         * `hasPage()` that lies high asks the decoder for a slot that is not there.
         */
        bool validate() const;

    private:
        /// What is known about a sector without touching its bytes.
        struct SectorEntry {
            uint64_t occupancy = 0;
            BitstreamClass cls = BitstreamClass::Voxelized;
        };

        BitstreamArena* m_pool = nullptr;
        const CascadeSectorSpace* m_space = nullptr;

        std::unordered_map<uint32_t, SectorEntry> m_sectors;   ///< sector KEY -> mirror

        /// Scratch for the merge, a member so a put does not allocate per call.
        mutable std::vector<uint8_t> m_merged;

        mutable SectorStoreStats m_counters;
    };

} // namespace compute::svo
