#pragma once

#include "compute/memory/unifiedPagePool.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    using PageKey = uint64_t;

    inline constexpr uint32_t kPageKeyCoordBits = 20u;
    inline constexpr int32_t  kPageKeyCoordMin  = -(1 << (kPageKeyCoordBits - 1));
    inline constexpr int32_t  kPageKeyCoordMax  =  (1 << (kPageKeyCoordBits - 1)) - 1;
    inline constexpr uint64_t kPageKeyCoordMask = (1ull << kPageKeyCoordBits) - 1ull;

    inline constexpr PageKey kInvalidPageKey = 0xFFFFFFFFFFFFFFFFull;

    inline constexpr int32_t signExtend20(uint64_t field) {
        const int32_t raw = static_cast<int32_t>(field & kPageKeyCoordMask);
        return (raw & (1 << (kPageKeyCoordBits - 1)))
                   ? (raw | ~static_cast<int32_t>(kPageKeyCoordMask))
                   : raw;
    }

    inline constexpr PageKey makePageKey(int32_t cx, int32_t cy, int32_t cz, uint32_t lod) {
        return  ((static_cast<PageKey>(cx) & kPageKeyCoordMask)      )
             |  ((static_cast<PageKey>(cy) & kPageKeyCoordMask) << 20)
             |  ((static_cast<PageKey>(cz) & kPageKeyCoordMask) << 40)
             |  ((static_cast<PageKey>(lod) & 0xFull)           << 60);
    }

    inline constexpr int32_t  pageKeyX(PageKey k)   { return signExtend20(k); }
    inline constexpr int32_t  pageKeyY(PageKey k)   { return signExtend20(k >> 20); }
    inline constexpr int32_t  pageKeyZ(PageKey k)   { return signExtend20(k >> 40); }
    inline constexpr uint32_t pageKeyLod(PageKey k) { return static_cast<uint32_t>((k >> 60) & 0xFull); }

    inline constexpr PageKey parentKeyOf(PageKey k) {
        return makePageKey(pageKeyX(k) >> 1, pageKeyY(k) >> 1, pageKeyZ(k) >> 1,
                           pageKeyLod(k) + 1u);
    }

    inline constexpr bool pageKeyCoordInRange(int32_t c) {
        return c >= kPageKeyCoordMin && c <= kPageKeyCoordMax;
    }

    class ICascadePageOwner {
    public:
        virtual ~ICascadePageOwner() = default;

        virtual bool mayEvict(PageKey key) const = 0;

        virtual void onPageRevoked(PageKey key, uint32_t pageIndex) = 0;
    };

    struct CascadeBudgetConfig {
        uint32_t maxLod = SVO_MAX_LODS;
    };

    struct PageOperation {
        PageKey evictKey = kInvalidPageKey;
        PageKey addKey   = kInvalidPageKey;

        uint32_t page    = memory::kInvalidPage;
        bool     granted = false;
        bool     evicted = false;

        bool evicts() const { return evictKey != kInvalidPageKey; }
    };

    struct ResidentPage {
        PageKey  key              = kInvalidPageKey;
        uint32_t pageIndex        = memory::kInvalidPage;
        uint64_t visibleFrame     = 0;
        uint32_t residentChildren = 0;

        bool ownerAllowsEviction = true;
    };

    struct CascadeBudgetStats {
        uint64_t requests[SVO_MAX_LODS] = { 0 };
        uint64_t grants[SVO_MAX_LODS]   = { 0 };
        uint64_t denials[SVO_MAX_LODS]  = { 0 };

        uint64_t hits = 0;
        uint64_t temperatureUpdates = 0;

        uint64_t evictions[SVO_MAX_LODS] = { 0 };

        uint64_t orphanRefusals = 0;

        uint64_t victimRefusals = 0;

        uint32_t residentPages[SVO_MAX_LODS] = { 0 };
        uint32_t visiblePages[SVO_MAX_LODS]  = { 0 };
    };

    class CascadeBudgetCoordinator {
    public:
        void initialize(memory::UnifiedPagePool* pool, const CascadeBudgetConfig& config = {});

        void reset();

        void setOwner(uint32_t lod, ICascadePageOwner* owner);

        void beginFrame();

        bool noteVisible(PageKey key);

        bool isVisible(PageKey key) const;

        uint32_t applyOperations(std::vector<PageOperation>& ops);

        bool releasePage(PageKey key);
        bool retireLeaf(PageKey key) { return !isVisible(key) && revoke(key); }

        uint32_t pageOf(PageKey key) const;

        bool isResident(PageKey key) const { return pageOf(key) != memory::kInvalidPage; }

        uint32_t residentChildren(PageKey key) const;

        // Resident pages whose PARENT is absent -- the mirror of residentChildren, and the
        // thing that breaks the fallback walk: a puller that cannot find a chunk climbs to
        // its ancestors, and a gap in that chain is a hole no cascade above it will fill.
        // Coarse-to-fine addition order and the eviction queue's refusal to take a page
        // with resident children are what make this zero; it is counted, not assumed.
        // O(resident pages) -- for telemetry, not for the frame.
        uint32_t brokenMipChains() const;

        uint64_t lastVisibleFrame(PageKey key) const;

        uint32_t residentPages(uint32_t lod) const;
        uint32_t visiblePages(uint32_t lod) const;

        void collectResident(uint32_t lod, std::vector<PageKey>& outKeys) const;

        void collectResidentPages(std::vector<ResidentPage>& out) const;

        bool hasHeadroom() const;

        uint32_t freePages() const;

        uint64_t frame() const { return m_frame; }
        uint32_t maxLod() const { return m_config.maxLod; }
        const CascadeBudgetConfig& config() const { return m_config; }
        const CascadeBudgetStats&  stats()  const { return m_stats; }

        bool isRootLod(uint32_t lod) const { return lod + 1u >= m_config.maxLod; }

        bool validate() const;

    private:
        struct Entry {
            PageKey  key              = kInvalidPageKey;
            uint32_t pageIndex        = memory::kInvalidPage;
            uint64_t visibleFrame     = 0;
            uint32_t residentChildren = 0;
        };

        struct Cascade {
            std::vector<Entry> ring;
            std::unordered_map<PageKey, uint32_t> index;
            uint32_t cursor = 0;
            ICascadePageOwner* owner = nullptr;
        };

        Entry*       find(PageKey key);
        const Entry* find(PageKey key) const;


        void insertEntry(PageKey key, uint32_t page);

        void eraseAt(uint32_t lod, uint32_t pos);

        bool revoke(PageKey key);

        void markVisible(Entry& e, uint32_t lod);

        memory::UnifiedPagePool* m_pool = nullptr;
        CascadeBudgetConfig m_config;
        CascadeBudgetStats  m_stats;
        Cascade  m_cascade[SVO_MAX_LODS];

        uint64_t m_frame = 1;
    };

}
