#pragma once

#include "compute/streaming/sectorStreamKeys.h"
#include "compute/streaming/toroidalTable.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::streaming {
    inline constexpr uint32_t kNoSectorSlot = 0xFFFFFFFFu;

    // ---- WHAT A SLOT IS, AND WHY IT IS A SECTOR ---------------------------------------
    //
    // One slot is one SECTOR: 4x4x4 = 64 contiguous 32 KiB pages, 2 MiB, and it is
    // allocated and released as one unit. Nothing here ever names a single chunk.
    //
    // That is the whole point of the granularity. A decode already writes 64 destinations
    // in one launch, and a container already carries 64 chunks, so a cache that allocated
    // per chunk was tracking 64 objects whose lifetimes were provably identical -- 64 map
    // entries, 64 eviction decisions and 64 chances for the destinations to stop being
    // contiguous, to describe one indivisible transfer.
    //
    // ---- WHY A POOL AND NOT A TORUS ---------------------------------------------------
    //
    // A toroidal table addresses a slot as `cell mod dim`, which is O(1) with no map at
    // all -- but it ties residency to the WINDOW exactly: dim^3 cells, no more, and a cell
    // the window has left is not merely evicted, it is unaddressable. A pool decouples the
    // two. The cache can hold sectors the camera has walked past (the turn-back case, which
    // costs a decode and no disk read), it can let a cascade that needs more slots take
    // them from one that needs fewer, and its size is a VRAM budget rather than a geometric
    // consequence of the window dimension.
    //
    // The price is one hash probe per lookup instead of three modulos, and this class is
    // where that price is paid -- so it is paid once, on the CPU, in the pager's own
    // resolve step, and never on the device.
    //
    // ---- THE INVARIANT THE MESHER DEPENDS ON ------------------------------------------
    //
    // A SECTOR THAT IS NEITHER ADDED NOR EVICTED KEEPS ITS SLOT INDEX, FOREVER.
    //
    // Nothing in this class moves a resident sector. planSwap() reassigns only the exact
    // slots the eviction queue named; every other entry in the map and every other page in
    // the pool is untouched, so a spatial mapping the mesher built last tick is still
    // correct this tick for everything that survived. There is no compaction pass, no
    // relocation and no back-buffer flip, because there is nothing variable-length to
    // fragment: every slot is 2 MiB.

    enum class SectorSlotState : uint8_t {
        // Nothing bound. In m_free, and the only state planSwap may take without evicting.
        Free = 0,

        // Bound to a cell whose decode has been queued and has NOT landed. Reads must
        // report a HOLE here.
        //
        // ⚠️ THIS STATE IS NOT AN OPTIMISATION, IT IS THE CORRECTNESS OF THE SWAP. The
        // instant a slot is reassigned it holds neither sector: not the new one, whose
        // bytes are still in flight, and not the old one, whose cell has already been
        // unbound. A two-state pool has to answer such a read as one of the two, and both
        // answers are wrong -- the first reports density that has not arrived, the second
        // serves the evicted sector's density under the new sector's name, which is the
        // failure that reads as terrain teleporting rather than as a decode that failed.
        Pending,

        // Bound, decoded, readable.
        Resident,
    };

    // A sector cell: a cascade and a SECTOR coordinate at that cascade. Multiply by
    // kSectorEdge for units, and again by (1 << lod) for LOD0 chunks.
    struct SectorCell {
        uint32_t lod = 0;
        int32_t  sx = 0, sy = 0, sz = 0;

        bool operator==(const SectorCell& o) const {
            return lod == o.lod && sx == o.sx && sy == o.sy && sz == o.sz;
        }
    };

    // One reassignment: decode `cell` into `slot`. The caller turns this into a
    // SectorDecodeRequest, whose 64 destination page indices are basePageOf(slot) + n.
    struct SectorSwapJob {
        SectorCell cell;
        uint32_t   slot = kNoSectorSlot;

        // What was in the slot, for a debug view and for the log line that explains a
        // thrash. lod == UINT32_MAX means the slot came off the free list rather than out
        // of the eviction queue -- no sector paid for this job.
        SectorCell evicted{ UINT32_MAX, 0, 0, 0 };
        bool       tookFromFreeList = false;
    };

    // What planSwap() is handed. Both key arrays are ALREADY SORTED ASCENDING -- this class
    // does not sort, because on the device the sort is a radix pass over these very arrays
    // and on the host it is one std::sort, and either way it belongs to the caller that
    // owns the buffers.
    struct SectorSwapPlan {
        // Addition queue. Keys from makeAdditionKey(); each payload indexes `cells`.
        const uint64_t*   additionKeys  = nullptr;
        uint32_t          additionCount = 0;
        const SectorCell* cells         = nullptr;
        uint32_t          cellCount     = 0;

        // Eviction queue. Keys from makeEvictionKey(); each payload IS a slot index.
        const uint64_t* evictionKeys  = nullptr;
        uint32_t        evictionCount = 0;

        // The tick's decode budget. num_jobs never exceeds it, however much both queues
        // hold -- a cold window would otherwise queue the entire pool into one stream and
        // push every later launch behind it.
        uint32_t maxJobs = 0;
    };

    struct SectorIndexPoolStats {
        uint64_t jobs             = 0;
        uint64_t jobsFromFree     = 0;
        uint64_t jobsFromEviction = 0;

        uint64_t published = 0;
        uint64_t abandoned = 0;

        // An addition the pool already holds (resident OR pending). Skipped without
        // spending a slot. A number that climbs steadily means the caller is rebuilding
        // the addition queue from cells it has already been given.
        uint64_t additionsAlreadyHeld = 0;

        // An eviction key naming a slot that is no longer resident. Impossible within one
        // tick and counted anyway: if it is ever non-zero the queue is outliving the tick
        // that built it, and the next thing to go wrong is a live sector being reassigned.
        uint64_t evictionsStale = 0;

        // Additions the pool could not seat: both the free list and the eviction queue were
        // exhausted. THE CAPACITY SIGNAL. In a correctly sized pool this is 0 in the steady
        // state and non-zero only while a cold window is filling.
        uint64_t additionsStarved = 0;
    };

    // THE UNIFIED DENSITY CACHE'S ALLOCATOR. Bookkeeping only -- it owns no VRAM and makes
    // no CUDA call, so the whole of the swap is testable on a machine with no device. The
    // owner holds the pool base and turns basePageOf(slot) into an address.
    class SectorIndexPool {
    public:
        // `sectorSlots` is the number of SECTORS, not pages: the VRAM cost is
        // sectorSlots * 64 * 32 KiB, which vramBytesFor() spells out.
        bool initialize(uint32_t cascades, uint32_t sectorSlots);
        void destroy();

        bool isValid() const { return m_sectorSlots != 0; }

        static constexpr size_t vramBytesFor(uint32_t sectorSlots) {
            return static_cast<size_t>(sectorSlots)
                 * compute::svo::kPagesPerSector
                 * compute::svo::SVO_PAGE_VOXELS;
        }

        uint32_t cascades()    const { return m_cascades; }
        uint32_t sectorSlots() const { return m_sectorSlots; }
        uint32_t freeSlots()   const { return static_cast<uint32_t>(m_free.size()); }
        uint32_t residentSectors() const { return m_resident; }
        uint32_t pendingSectors()  const { return m_pending; }

        // The first flat page index of a slot. The 64 pages of a sector are contiguous and
        // in ascending sector-slot order, which is the order SectorDecodeRequest::
        // pageIndices is indexed in -- so a decode's destinations are an arithmetic
        // sequence rather than a list to be gathered.
        static constexpr uint32_t basePageOf(uint32_t slot) {
            return slot * compute::svo::kPagesPerSector;
        }

        // ---- lookup ------------------------------------------------------------------

        // THE O(1) READ. kNoSectorSlot unless the sector is RESIDENT -- a pending slot
        // answers as absent, which the caller must read as a hole and never as empty space.
        uint32_t find(uint32_t lod, int32_t sx, int32_t sy, int32_t sz) const;

        bool holds(uint32_t lod, int32_t sx, int32_t sy, int32_t sz) const {
            return find(lod, sx, sy, sz) != kNoSectorSlot;
        }

        // Resident OR pending: "the pool has dealt with this cell". What the sweep must ask
        // before proposing an addition -- asking holds() instead re-proposes every sector
        // whose decode is still in flight, once per tick until it lands.
        bool claimed(uint32_t lod, int32_t sx, int32_t sy, int32_t sz) const;

        SectorSlotState stateOf(uint32_t slot) const {
            return slot < m_sectorSlots ? m_slot[slot].state : SectorSlotState::Free;
        }

        bool cellOf(uint32_t slot, SectorCell& out) const;

        // What the BAKE wrote into this sector: one bit per sector slot, in the same
        // ascending order claimSector() and SectorDecodeRequest::pageIndices use. 0 for a
        // slot that is not resident.
        uint64_t occupancyOf(uint32_t slot) const {
            return (slot < m_sectorSlots && m_slot[slot].state == SectorSlotState::Resident)
                 ? m_slot[slot].occupancy : 0ull;
        }

        // ---- THE THREE ANSWERS, AND THERE ARE NOT TWO OF THEM ------------------------
        //
        // A sector slot is allocated whole -- all 64 pages -- but a container is often
        // SPARSE, so a chunk inside a resident sector may have had nothing written to it.
        // That is a different fact from the sector not being here yet, and collapsing the
        // two has cost this engine a hole in one direction and a re-request loop in the
        // other:
        //
        //   Hole   -- the sector is not resident. The traversal must draw a coarser
        //             ancestor, and the streamer still owes this cell.
        //   Absent -- resident, and the bake wrote nothing at this chunk. PROVED empty
        //             space. Drawing an ancestor over it is wrong (it double-draws), and
        //             re-requesting it is wrong (nothing will ever arrive).
        //   Page   -- resident and written; `outPage` is the flat page index.
        enum class ChunkResidency : uint8_t { Hole = 0, Absent, Page };

        // `slotBit` is the chunk's index within its sector: x fastest, then z, then y,
        // matching SectorSpace::pageAt.
        ChunkResidency findChunk(uint32_t lod, int32_t sx, int32_t sy, int32_t sz,
                                 uint32_t slotBit, uint32_t& outPage) const;

        // ---- the swap ----------------------------------------------------------------

        // O(1) INDEX SWAPPING, AND THE ONLY PLACE A SLOT CHANGES HANDS.
        //
        //   num_jobs = min(additions we can seat, free + evictable, maxJobs)
        //
        // For each job, in addition-queue order: take a free slot if there is one, else pop
        // the front of the eviction queue; unbind whatever it held; bind the new cell as
        // PENDING; emit the job. Everything not named by either queue keeps its index.
        //
        // FREE BEFORE EVICT, always. The user-facing rule is "pop the first num_jobs
        // indices from the eviction queue", and the free list is that queue's zeroth
        // segment: a slot holding nothing is strictly cheaper to reuse than one holding a
        // sector, so spending an eviction while the pool has room is pure loss.
        //
        // Returns the number of jobs emitted.
        uint32_t planSwap(const SectorSwapPlan& plan, std::vector<SectorSwapJob>& outJobs);

        // The decode landed. Pending -> Resident, and the cell becomes findable.
        //
        // ⚠️ `occupancy` HAS NO DEFAULT ON PURPOSE. It is the container's own slot mask,
        // and both plausible defaults are a silent bug: ~0 makes a sparse sector's unwritten
        // pages read as density, which serves whatever the evicted sector left there, and 0
        // makes every chunk read as proved-empty, which deletes the world the instant a
        // publish lands. Pass the mask the header carried.
        bool publish(uint32_t slot, uint64_t occupancy);

        // The decode was refused or its container turned out to be unusable. The slot goes
        // back to the free list and the cell is forgotten -- leaving it bound would report
        // density that is never going to arrive, and leaving it pending would make the cell
        // unaskable forever because claimed() would keep saying it was dealt with.
        bool abandon(uint32_t slot);

        // Drop one cell, wherever it is and whatever state it is in. For an edit or a
        // re-bake: the pages hold decoded OUTPUT, and output whose source changed is wrong
        // rather than merely old.
        bool release(uint32_t lod, int32_t sx, int32_t sy, int32_t sz);

        // Everything, back to free. Same reason, at whole-world scale.
        void clear();

        // ---- building the eviction queue ---------------------------------------------
        //
        // Walks the resident set and emits one makeEvictionKey() per candidate. O(slots),
        // taken once a tick, and only when the addition queue is non-empty and the free
        // list cannot cover it -- there is nothing to rank when nothing has to go.
        //
        // ⚠️ `protect` IS WHAT KEEPS THE TWO QUEUES FROM FIGHTING. A sector inside its own
        // cascade's window is a sector the addition queue will propose again the moment it
        // is evicted, and a cache that evicts what it is about to re-request does not
        // thrash slowly -- it spends its entire decode budget on one cell, forever, with
        // every counter reading healthy. Pass a predicate that returns true for cells the
        // window still covers, and candidates are drawn from what the camera has actually
        // left. `fn` is called as fn(const SectorCell&) -> bool.
        //
        // When the camera has left nothing and the pool is still short, the caller may call
        // again with no predicate: the eviction key's own order then decides, and it
        // sacrifices the furthest LOD0 sector -- which is the correct last resort and the
        // reason the key is shaped the way it is.
        template <class Protect>
        uint32_t collectEvictionCandidates(
                const int32_t (&cameraSector)[compute::svo::SVO_MAX_LODS][3],
                Protect&& protect, std::vector<uint64_t>& outKeys) const {
            outKeys.clear();
            uint32_t emitted = 0;

            for (uint32_t slot = 0; slot < m_sectorSlots; ++slot) {
                const Slot& s = m_slot[slot];

                // PENDING IS NOT EVICTABLE. Its decode is already queued against these very
                // pages; handing the slot to a second decode races two kernels into one
                // 2 MiB region and the winner is whichever the driver happens to run last.
                if (s.state != SectorSlotState::Resident) continue;
                if (s.cell.lod >= m_cascades) continue;
                if (protect(s.cell)) continue;

                const int32_t* cam = cameraSector[s.cell.lod];
                const uint32_t distance = sectorDistance(s.cell.sx, s.cell.sy, s.cell.sz,
                                                         cam[0], cam[1], cam[2]);

                outKeys.push_back(makeEvictionKey(s.cell.lod, distance, slot));
                ++emitted;
            }
            return emitted;
        }

        const SectorIndexPoolStats& stats() const { return m_stats; }

        // Every resident and pending slot, copied out for a debug view. O(slots), and the
        // caller (a panel that may be closed) is the only thing that knows whether it is
        // worth taking.
        struct SlotSnapshot {
            uint32_t        slot = kNoSectorSlot;
            SectorSlotState state = SectorSlotState::Free;
            SectorCell      cell{};
        };
        void snapshot(std::vector<SlotSnapshot>& out) const;

    private:
        struct Slot {
            SectorSlotState state = SectorSlotState::Free;
            SectorCell      cell{};

            // Set at publish time, from the container header. Meaningless while Pending --
            // nothing has been written yet, and findChunk() answers Hole regardless.
            uint64_t occupancy = 0;
        };

        // Bind/unbind are the only two writers of the map, the slot array and the counters,
        // so the three cannot drift apart.
        void bindSlot(uint32_t slot, const SectorCell& cell, SectorSlotState state);
        void unbindSlot(uint32_t slot);

        uint32_t lookup(uint32_t lod, uint64_t cellKey) const;

        uint32_t m_cascades    = 0;
        uint32_t m_sectorSlots = 0;

        uint32_t m_resident = 0;
        uint32_t m_pending  = 0;

        std::vector<Slot>     m_slot;
        std::vector<uint32_t> m_free;

        // ONE MAP PER CASCADE, keyed by toroidalCellKey(). Per cascade because that key
        // already spends all 64 of its bits on the coordinate and the occupied flag, so
        // there is nowhere to put a LOD -- and because every query already knows its
        // cascade, so the split costs an index and saves a rehash of the whole world when
        // one cascade churns.
        std::vector<std::unordered_map<uint64_t, uint32_t>> m_bySector;

        SectorIndexPoolStats m_stats;
    };

}
