#pragma once

#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    class VoxelLayerRegistry;
    class CoarsePager;

    // Who asked, and therefore who waits. Demand is the render path: something on screen
    // needs this sector and is drawing a coarser ancestor -- or nothing -- until it lands.
    // Prefetch is the radial sweep guessing at where the camera could turn next.
    enum class StreamPriority : uint8_t {
        Demand   = 0,
        Prefetch = 1,
    };

    struct SectorStreamStats {
        uint64_t demandRequested   = 0;
        uint64_t prefetchRequested = 0;

        // A request for a sector already queued. Not waste: it is what keeps one sector
        // wanted by sixty-four groups from becoming sixty-four reads.
        uint64_t coalesced = 0;

        // A request for a sector L2 already holds, answered without touching the disk.
        uint64_t alreadyResident = 0;

        // Requests for a sector that exists in neither L2 nor the file. Not a failure and
        // never queued: the bake wrote nothing there. A large number here at a coarse
        // cascade means the LAYER is missing that cascade, not the streamer.
        uint64_t absent = 0;

        // Demand reads taken inline, and demand reads the tick's allowance pushed onto the
        // queue instead. The second number is the one that costs detail: the page that
        // asked is filled without its layer for at least a tick.
        uint64_t demandServedInline = 0;
        uint64_t demandDeferred     = 0;

        // A prefetch ticket the render path then asked for. The queue does not re-file it,
        // it raises it -- the read was already going to happen, just later than needed.
        uint64_t promoted = 0;

        uint64_t served = 0;
        uint64_t failed = 0;

        // Coarse pages whose fill was marked stale because the sector under them landed.
        // Without this the page keeps the air it was filled with while the bytes were
        // still on disk, and nothing ever asks again.
        uint64_t refills = 0;

        uint32_t queuedDemand   = 0;
        uint32_t queuedPrefetch = 0;

        // Reads the tick's budget refused. Deferred, never dropped: the ticket stays.
        uint32_t deferredThisTick = 0;

        uint32_t servedThisTick = 0;

        uint64_t requestedByLod[SVO_MAX_LODS] = {};
        uint64_t servedByLod[SVO_MAX_LODS]    = {};
    };

    // The one way a layer's compressed sector gets off disk.
    //
    // It replaces a radius. The old path faulted sectors for whatever fell inside
    // `streamingRadius`, at LOD0 only, and stopped entirely when "Stream by distance" was
    // off -- so a coarse cascade could only get its bytes through a blocking read taken
    // inline by whoever happened to need it, and a scene bigger than the radius had no
    // way at all. Distance is now one CONTRIBUTOR of low-priority tickets rather than the
    // gate on the tier.
    //
    // Not thread-safe by design: everything here runs on the tick that owns the layers.
    class SectorStreamQueue {
    public:
        void setRegistry(VoxelLayerRegistry* layers) { m_layers = layers; }

        // The coarse pager is told when a sector it was waiting on arrives, so the pages
        // over that sector can be refilled. Optional -- a world with no coarse cascades
        // still streams.
        void setCoarsePager(CoarsePager* pager) { m_coarse = pager; }

        void setMaxQueued(uint32_t demand, uint32_t prefetch) {
            m_maxDemand   = demand;
            m_maxPrefetch = prefetch;
        }

        // Open a tick and hand it its demand allowance. Demand reads are taken INLINE,
        // inside requestDemand, because the caller is a fill that would otherwise stamp a
        // page of air over density that is sitting on disk -- and a page stamped as a
        // completed fill is one the mesher measures as empty and never asks about again.
        // The allowance is what keeps a cold burst from turning that correctness into an
        // unbounded stall: past it, requestDemand queues and says no.
        void beginTick(uint32_t demandReadBudget) { m_demandBudget = demandReadBudget; }

        // Returns true when the sector is in L2 and the caller may read it NOW -- either
        // it already was, or this call read it against the tick's allowance. False means
        // it is queued: the caller must not treat the absence as emptiness.
        bool requestDemand(uint64_t layerUuid, uint32_t lod, uint32_t sectorIndex);

        bool requestPrefetch(uint64_t layerUuid, uint32_t lod, uint32_t sectorIndex);

        // Drain queued tickets, demand before prefetch, up to `maxReads`.
        uint32_t service(uint32_t maxReads);

        void clear();

        bool empty() const { return m_demand.empty() && m_prefetch.empty(); }

        const SectorStreamStats& stats() const { return m_stats; }
        void resetStats() { m_stats = SectorStreamStats{}; }

    private:
        struct Ticket {
            uint64_t       layerUuid = 0;
            uint32_t       lod       = 0;
            uint32_t       sector    = kInvalidSector;
            StreamPriority priority  = StreamPriority::Prefetch;

            // Set when the ticket is raised to Demand while still sitting in the prefetch
            // deque; the prefetch entry is then skipped rather than searched for.
            bool retired = false;
        };

        struct Key {
            uint64_t layerUuid = 0;
            uint32_t packed    = 0;

            bool operator==(const Key& other) const {
                return layerUuid == other.layerUuid && packed == other.packed;
            }
        };

        struct KeyHash {
            size_t operator()(const Key& k) const {
                const uint64_t mixed = k.layerUuid * 1099511628211ull
                                     ^ (uint64_t(k.packed) + 0x9e3779b97f4a7c15ull);
                return static_cast<size_t>(mixed ^ (mixed >> 29));
            }
        };

        bool enqueue(uint64_t layerUuid, uint32_t lod, uint32_t sectorIndex,
                     StreamPriority priority);

        bool serviceOne(Ticket& ticket);

        // Mark every coarse page over this sector as needing a refill.
        void announceLanded(uint64_t layerUuid, uint32_t lod, uint32_t sectorIndex);

        VoxelLayerRegistry* m_layers = nullptr;
        CoarsePager*        m_coarse = nullptr;

        std::deque<Ticket> m_demand;
        std::deque<Ticket> m_prefetch;

        // One entry per queued sector. The value is the priority it is queued at, which is
        // what lets a demand request raise a prefetch already in flight instead of filing
        // a second read for the same bytes.
        std::unordered_map<Key, StreamPriority, KeyHash> m_queued;

        uint32_t m_demandBudget = 0;

        uint32_t m_maxDemand   = 4096;
        uint32_t m_maxPrefetch = 8192;

        SectorStreamStats m_stats;
    };

}
