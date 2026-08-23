#pragma once

#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    static constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;

    static constexpr uint32_t kArenaSlotBytes = SVO_PAGE_VOXELS;

    struct DensityArenaConfig {
        uint32_t slotCount = 256;

        uint32_t encodeDebounceTicks = 15;

        uint32_t maxEncodesPerTick = 1;

        uint32_t workingSetLockTicks = 2;

        uint32_t sectorPrefetchPages = kPagesPerSector;
    };

    enum class SlotState : uint8_t {
        Free = 0,
        Resident,
        Encoding,
    };

    const char* toString(SlotState state);

    enum class WriteSource : uint8_t {
        Procedural = 0,
        UserEdit,
        Voxelized,
    };

    const char* toString(WriteSource source);

    enum class AcquireStatus : uint8_t {
        AlreadyResident = 0,
        Acquired,
        Full,
    };

    const char* toString(AcquireStatus status);

    struct DensityArenaStats {
        uint32_t slotsInUse = 0;
        uint32_t freeSlots  = 0;
        uint32_t pinnedSlots = 0;
        uint32_t dirtySlots  = 0;
        uint32_t encodingSlots = 0;

        uint32_t editedSlots = 0;

        uint32_t voxelizedSlots = 0;

        uint64_t acquires        = 0;
        uint64_t evictions       = 0;
        uint64_t encodesStarted  = 0;
        uint64_t encodesFinished = 0;
        uint64_t encodesFailed   = 0;

        uint64_t acquireFailures = 0;

        uint64_t workingSetRefusals = 0;

        uint64_t evictionSearches  = 0;
        uint64_t evictionScanSteps = 0;

        uint64_t visibleHits = 0;

        uint64_t visibleMisses = 0;

        uint64_t refaults = 0;

        uint64_t dirtyEvictionsRefused = 0;

        uint64_t uneditedDiscards = 0;
    };

    enum class AcquireMode : uint8_t {
        Required = 0,
        Opportunistic,
        ReplaceInvisible,
    };

    class IArenaResidency {
    public:
        virtual ~IArenaResidency() = default;

        virtual uint32_t chooseSlot(uint32_t macroIdx, bool ignoreWorkingSetLock,
                                    AcquireMode mode) = 0;

        virtual void onBound(uint32_t macroIdx, uint32_t slot) = 0;

        virtual void onUnbound(uint32_t macroIdx, uint32_t slot) = 0;
    };

    class DensityArena {
    public:
        void initialize(const DensityArenaConfig& config = {});

        void reset();

        const DensityArenaConfig& config() const { return m_config; }
        const DensityArenaStats& stats() const { return m_stats; }

        static size_t slotOffsetBytes(uint32_t slot) {
            return static_cast<size_t>(slot) * kArenaSlotBytes;
        }

        size_t arenaBytes() const {
            return static_cast<size_t>(m_config.slotCount) * kArenaSlotBytes;
        }

        uint32_t slotOf(uint32_t macroIdx) const;

        bool isResident(uint32_t macroIdx) const { return slotOf(macroIdx) != kInvalidSlot; }

        void setResidencyPolicy(IArenaResidency* policy) { m_policy = policy; }

        bool mayEvictSlot(uint32_t slot) const {
            return slot < m_slots.size() && m_slots[slot].evictable();
        }

        IArenaResidency* residencyPolicy() const { return m_policy; }

        AcquireStatus acquire(uint32_t macroIdx, uint32_t& outSlot, uint32_t& outEvictedMacro,
                              bool* outEvictedWasDiscarded = nullptr,
                              bool ignoreWorkingSetLock = false,
                              AcquireMode mode = AcquireMode::Required);

        bool hasEvictableSlot() const;

        bool hasEvictableResident() const;

        bool releaseSlotFor(uint32_t macroIdx, bool* outWasDirty = nullptr);

        uint32_t lockedSlots() const;

        bool pin(uint32_t macroIdx);

        bool unpin(uint32_t macroIdx);

        uint32_t pinCount(uint32_t macroIdx) const;

        void markWritten(uint32_t macroIdx, WriteSource source = WriteSource::UserEdit);

        bool isDirty(uint32_t macroIdx) const;

        bool isEdited(uint32_t macroIdx) const;

        bool isVoxelized(uint32_t macroIdx) const;

        bool isIrreproducible(uint32_t macroIdx) const;

        void collectEncodeCandidates(bool underPressure, std::vector<uint32_t>& outMacroIdx) const;

        void collectSectorEncodeCandidates(bool underPressure,
                                           const std::function<uint32_t(uint32_t)>& sectorKeyOf,
                                           uint32_t& outSectorKey,
                                           WriteSource& outClass,
                                           std::vector<uint32_t>& outMacroIdx) const;

        bool beginEncode(uint32_t macroIdx, uint64_t& outGeneration);

        void endEncode(uint32_t macroIdx, uint64_t generation, bool ok);

        void noteVisible(uint32_t macroIdx);

        static constexpr uint64_t kRefaultWindowTicks = 8;

        uint64_t lastSeenTick(uint32_t macroIdx) const;

        uint64_t currentTick() const { return m_tick; }

        void tick();

        void collectResident(std::vector<uint32_t>& outMacroIdx) const;

        struct SlotView {
            uint32_t  macroIdx = UINT32_MAX;
            SlotState state = SlotState::Free;
            uint32_t  pins = 0;
            bool      dirty  = false;
            bool      edited = false;
            bool      voxelized = false;

            bool      workingSetLocked = false;

            uint64_t  lastSeenTick = 0;
        };

        void collectSlots(std::vector<SlotView>& out) const;

        bool validateIndices() const;

    private:
        struct Slot {
            uint32_t macroIdx = UINT32_MAX;
            SlotState state = SlotState::Free;
            uint32_t pins = 0;

            uint64_t generation = 0;
            uint64_t encodedGeneration = 0;

            uint64_t lastWriteTick = 0;

            uint64_t lastSeenTick = 0;

            uint64_t lastVisibleTick = 0;

            bool edited = false;

            bool voxelized = false;

            bool irreproducible() const { return edited || voxelized; }

            bool dirty() const { return generation != encodedGeneration; }

            bool holdsOnlyCopy() const { return irreproducible() && dirty(); }

            bool evictable() const {
                return state == SlotState::Resident && pins == 0 && !holdsOnlyCopy();
            }
        };

        uint32_t findFreeSlot();
        uint32_t findEvictionVictim(bool ignoreWorkingSetLock);

        bool owesEncode(const Slot& slot) const {
            return slot.state == SlotState::Resident && slot.dirty()
                && slot.irreproducible();
        }

        bool isWorkingSetLocked(const Slot& slot) const {
            return slot.lastVisibleTick != 0
                && (m_tick - slot.lastVisibleTick) < m_config.workingSetLockTicks;
        }

        std::vector<uint32_t> m_freeSlots;

        std::vector<uint32_t> m_lruPrev;
        std::vector<uint32_t> m_lruNext;
        std::vector<uint8_t>  m_inLru;
        uint32_t m_lruHead = kInvalidSlot;
        uint32_t m_lruTail = kInvalidSlot;

        std::vector<uint32_t> m_encodeSlots;
        std::vector<int32_t>  m_encodeSlotPos;

        uint32_t m_onlyCopyUnpinned = 0;

        IArenaResidency* m_policy = nullptr;

        void takeFreeSlot(uint32_t slot);

        void lruUnlink(uint32_t slot);
        void lruPushBack(uint32_t slot);
        void encodeIndexInsert(uint32_t slot);
        void encodeIndexErase(uint32_t slot);

        void rebuildIndices();

        struct SlotEdit {
            SlotEdit(DensityArena& arena, uint32_t slot);
            ~SlotEdit();
            SlotEdit(const SlotEdit&) = delete;
            SlotEdit& operator=(const SlotEdit&) = delete;

            DensityArena& a;
            uint32_t      i;
            uint64_t      seenTickBefore;
        };

        void applySlotCounters(const Slot& slot, int sign);

        DensityArenaConfig m_config;
        DensityArenaStats  m_stats;

        std::vector<Slot> m_slots;
        std::unordered_map<uint32_t, uint32_t> m_residency;

        std::unordered_map<uint32_t, uint64_t> m_recentlyEvicted;

        static constexpr uint64_t kFirstTick = 1;

        uint64_t m_tick = kFirstTick;

    };

}
