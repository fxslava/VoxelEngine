#pragma once

#include "compute/svo/cascadeBudgetCoordinator.h"
#include "core/virtualResidency.h"

#include <cstdint>
#include <unordered_set>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    inline constexpr unsigned kCameraAdmissionsPerFrame = 24;
    inline constexpr unsigned kRefreshesPerFrame = 8;
    inline constexpr uint32_t kInvalidGeometrySlot = 0xFFFFFFFFu;

    // Priority is inherited only by prerequisites. Camera visibility never
    // changes this value, and explicit demand never heats a page.
    struct VistaDemand {
        unsigned priority = 255, target = 0, effective = 0;
        uint64_t owner = 0, revision = 0;
    };

    inline VistaDemand stronger(VistaDemand a, VistaDemand b) {
        if (a.priority != b.priority) return a.priority < b.priority ? a : b;
        if (a.target != b.target) return a.target < b.target ? a : b;
        if (a.effective != b.effective) return a.effective < b.effective ? a : b;
        if (a.owner != b.owner) return a.owner < b.owner ? a : b;
        return a.revision >= b.revision ? a : b;
    }

    struct NeededChunk {
        PageKey key    = kInvalidPageKey;
        float   distSq = 0.0f;

        bool guaranteed = false;
        VistaDemand demand{};
    };

    struct AdditionCandidate {
        PageKey key    = kInvalidPageKey;
        float   distSq = 0.0f;

        bool guaranteed = false;
        // The current run stays drawable until its replacement has been published.
        bool refresh = false;
        VistaDemand demand{};
        uint64_t batch = 0;
        bool drawn = false, handoff = false, fallback = false, focusFamily = false, siblings = false;
    };

    struct EvictionCandidate {
        PageKey  key              = kInvalidPageKey;
        uint32_t slot             = kInvalidGeometrySlot;
        uint64_t lastVisibleFrame = 0;
        unsigned retention = 255;
    };

    // Unused supply can temporarily retain a recently selected leaf. Never
    // extend a dependency's age just because an adjacent page sampled it.
    inline bool retireCold(uint64_t last, uint64_t retainSince) {
        return core::virtualPages::cold(last, retainSince);
    }

    struct ResidentPageView {
        PageKey  key              = kInvalidPageKey;
        uint32_t slot             = kInvalidGeometrySlot;
        uint64_t lastVisibleFrame = 0;
        uint32_t residentChildren = 0;
        unsigned retention = 255;
    };

    struct GeometryOperation {
        uint32_t slot     = kInvalidGeometrySlot;
        PageKey  evictKey = kInvalidPageKey;
        PageKey  addKey   = kInvalidPageKey;

        bool refresh = false; // reserved run, no allocation or victim

        VistaDemand demand{};
        bool evicts() const { return evictKey != kInvalidPageKey; }
    };

    // A free camera admission may use the same immutable, version-tagged
    // stroke packet as a refresh. Victim exchanges require the live revision.
    inline bool canLatchPreview(const GeometryOperation& op, uint64_t baked, uint64_t sampled) {
        return !op.evicts() && (op.refresh || op.slot != kInvalidGeometrySlot) && baked < sampled;
    }

    // An estimate can cross a camera move or edit. Recheck both sides of
    // the match before committing a victim, a run or an empty memo.
    inline bool estimateStillWanted(const GeometryOperation& operation,
                                    const std::unordered_set<PageKey>& needed,
                                    uint64_t generation, uint64_t currentGeneration,
                                    uint64_t revision, uint64_t currentRevision) {
        return generation == currentGeneration && revision == currentRevision
            && needed.count(operation.addKey) != 0
            && (!operation.evicts() || needed.count(operation.evictKey) == 0);
    }

    // The sample set is eight corner pages plus three low faces. Reversing
    // these exact offsets gives all consumers of a modified page.
    template<class Visit>
    void visitDensityHalo(int32_t x, int32_t y, int32_t z, bool reverse, Visit visit) {
        const int32_t step = reverse ? -1 : 1;
        for (int32_t dz = 0; dz <= 1; ++dz)
            for (int32_t dy = 0; dy <= 1; ++dy)
                for (int32_t dx = 0; dx <= 1; ++dx)
                    visit(x + dx * step, y + dy * step, z + dz * step);
        visit(x - step, y, z);
        visit(x, y - step, z);
        visit(x, y, z - step);
    }

    class IGeometryLedger {
    public:
        virtual ~IGeometryLedger() = default;

        virtual bool isResident(PageKey key) const = 0;
        virtual bool needsRefresh(PageKey) const { return false; }

        virtual void collectResidentPages(std::vector<ResidentPageView>& out) const = 0;
    };

    class IGeometryPhaseSink {
    public:
        virtual ~IGeometryPhaseSink() = default;

        virtual void applyOperations(const std::vector<GeometryOperation>& ops) = 0;

        virtual void meshOperations(const std::vector<GeometryOperation>& ops) = 0;

        virtual void flipTables() = 0;
    };

    void expandNeededAncestors(std::vector<NeededChunk>& needed, uint32_t maxLod);

    void sortAdditionQueue(std::vector<AdditionCandidate>& queue);

    void sortEvictionQueue(std::vector<EvictionCandidate>& queue);

    void buildAdditionQueue(const std::vector<NeededChunk>& needed, const IGeometryLedger& ledger,
                            std::vector<AdditionCandidate>& out);

    void buildEvictionQueue(const std::vector<ResidentPageView>& resident,
                            const std::unordered_set<PageKey>& needed,
                            std::vector<EvictionCandidate>& out);

    size_t zipDensity(const std::vector<AdditionCandidate>& additions,
                      const std::vector<EvictionCandidate>& evictions,
                      uint32_t freePages, uint32_t budget,
                      std::vector<PageOperation>& out);

    size_t matchQueues(const std::vector<AdditionCandidate>& additions,
                       const std::vector<EvictionCandidate>& evictions,
                       const std::vector<uint32_t>& freeSlots, uint32_t meshBudget,
                       std::vector<GeometryOperation>& out);

    enum class MatchBound : uint8_t {
        Additions = 0,
        Supply,
        Budget,
    };

    const char* toString(MatchBound bound);

    struct VirtualGeometryFrameStats {
        uint32_t   neededChunks = 0;
        uint32_t   additions    = 0;
        uint32_t   refreshes    = 0;
        uint32_t   evictions    = 0;
        uint32_t   matched      = 0;
        MatchBound bound        = MatchBound::Additions;
    };

    class VirtualGeometryFrame {
    public:
        void phase1(const std::vector<NeededChunk>& needed, const IGeometryLedger& ledger);

        // Match admissions first. A sink with independent refresh staging (DX)
        // consumes takeRefresh() itself. The generic sink appends to the same
        // dispatch, up to its remaining request capacity.
        size_t phase2(const std::vector<uint32_t>& freeSlots, uint32_t meshBudget,
                      uint32_t dispatchCapacity = UINT32_MAX, PageKey focus = kInvalidPageKey,
                      uint32_t macroAnchorMask = UINT32_MAX, size_t refreshLimit = SIZE_MAX,
                      const std::unordered_set<PageKey>* selected = nullptr);
        // UINT32_MAX uses cascade-local keys. Otherwise bits select grouped
        // macro anchors. Unset bits use the original L0 chunk coordinates.
        size_t takeRefresh(size_t limit, PageKey focus = kInvalidPageKey,
                           uint32_t macroAnchorMask = UINT32_MAX,
                           const std::unordered_set<PageKey>* selected = nullptr,
                           const std::unordered_set<PageKey>* handoff = nullptr,
                           bool groupFocus = false,
                           const std::unordered_set<PageKey>* coverage = nullptr);
        const std::vector<AdditionCandidate>& refreshes() const { return m_refreshes; }

        // A nonblocking source can decline a grant after matching. Preserve
        // its original FIFO epoch on retry, never its priority or eligibility.
        // phase1 still drops work no longer present in the camera frontier.
        void deferRefresh(PageKey key) {
            for (size_t i = 0; i < m_refreshGranted; ++i) {
                if (m_refreshes[i].key != key) continue;
                m_waiting.emplace(key, m_refreshes[i].batch);
                return;
            }
        }

        size_t refreshGranted() const { return m_refreshGranted; }
        uint64_t epoch() const { return m_epoch; }
        PageKey progressException() const { return m_progress; }

        void phase3(IGeometryPhaseSink& sink);

        void phase4(IGeometryPhaseSink& sink);

        void reset();

        const std::vector<AdditionCandidate>& additions() const { return m_additions; }
        const std::vector<EvictionCandidate>& evictions() const { return m_evictions; }
        const std::vector<GeometryOperation>& batch() const { return m_batch; }

        const VirtualGeometryFrameStats& stats() const { return m_stats; }

    private:
        std::vector<AdditionCandidate> m_additions, m_refreshes;
        std::unordered_map<PageKey, size_t> m_waiting;
        bool m_regional = false;
        uint64_t m_epoch = 0;
        size_t m_refreshGranted = 0;
        PageKey m_progress = kInvalidPageKey;
        uint32_t m_nextFocusLod = 0;
        std::vector<EvictionCandidate> m_evictions;
        std::vector<GeometryOperation> m_batch;

        std::unordered_set<PageKey>   m_needed;
        std::vector<ResidentPageView> m_resident;

        VirtualGeometryFrameStats m_stats;
    };

}
