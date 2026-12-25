#pragma once

#include "compute/svo/bitstreamStore.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    static constexpr uint32_t kBitstreamSizeClasses  = 15;
    static constexpr size_t   kBitstreamMinBlockBytes = 512;
    static constexpr size_t   kBitstreamMaxBlockBytes =
        kBitstreamMinBlockBytes << (kBitstreamSizeClasses - 1);

    struct BitstreamArenaConfig {
        size_t budgetBytes = 1024ull * 1024 * 1024;

        size_t segmentBytes = 256ull * 1024;
    };

    struct BitstreamArenaStats {
        uint32_t entries = 0;
        uint32_t warmEntries = 0;
        uint32_t durableEntries = 0;

        uint32_t voxelizedEntries = 0;

        size_t storedBytes = 0;

        size_t heldBytes = 0;

        size_t pooledBytes = 0;

        uint64_t puts = 0;
        uint64_t replacements = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;

        uint64_t warmEvictions = 0;

        uint64_t budgetOverruns = 0;

        uint64_t oversizeRejects = 0;
    };

    class BitstreamArena final : public IBitstreamStore {
    public:
        BitstreamArena() = default;
        ~BitstreamArena() override = default;

        BitstreamArena(const BitstreamArena&) = delete;
        BitstreamArena& operator=(const BitstreamArena&) = delete;

        void initialize(const BitstreamArenaConfig& config = {});

        void shutdown();

        const BitstreamArenaConfig& config() const { return m_config; }
        BitstreamArenaStats stats() const;

        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) override;

        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes,
                 BitstreamClass cls) override;

        const std::vector<uint8_t>* get(uint32_t macroIdx) const override;

        // Copy immutable world data without taking the shared view or touching
        // cache policy. File-backed Warm entries must be read from their file.
        bool copyDurable(uint32_t key, std::vector<uint8_t>& out) const;

        bool has(uint32_t macroIdx) const override;

        size_t totalBytes() const override;

        void clear() override;

        bool erase(uint32_t macroIdx);

        bool classOf(uint32_t macroIdx, BitstreamClass& outClass) const;

        bool setClass(uint32_t macroIdx, BitstreamClass cls);

        size_t bytesOf(uint32_t macroIdx) const;

        std::vector<uint32_t> heldChunks() const;

        void setEvictionCallback(std::function<void(uint32_t)> callback) {
            m_onEvict = std::move(callback);
        }

        bool validate() const;

        static uint32_t sizeClassFor(size_t bytes);

        static size_t blockBytesFor(uint32_t sizeClass);

    private:
        struct Segment {
            std::vector<uint8_t> bytes;
        };

        struct SizeClass {
            size_t blockBytes = 0;
            uint32_t blocksPerSegment = 0;

            std::vector<std::unique_ptr<Segment>> segments;

            std::vector<uint32_t> freeBlocks;

            uint32_t blocksTotal = 0;
        };

        struct Entry {
            uint32_t sizeClass = UINT32_MAX;
            uint32_t block = UINT32_MAX;
            uint32_t bytes = 0;
            BitstreamClass cls = BitstreamClass::Durable;

            uint32_t lruPrev = UINT32_MAX;
            uint32_t lruNext = UINT32_MAX;
        };

        static constexpr uint32_t kNoChunk = UINT32_MAX;

        uint8_t* blockPtr(const SizeClass& sc, uint32_t block) const;

        uint32_t allocBlock(uint32_t sizeClass);
        void releaseBlock(uint32_t sizeClass, uint32_t block);

        void growClass(uint32_t sizeClass);

        bool evictColdestWarm();

        void lruUnlink(uint32_t macroIdx, Entry& e);
        void lruPushBack(uint32_t macroIdx, Entry& e);
        void lruTouch(uint32_t macroIdx, Entry& e) const;

        void dropEntry(uint32_t macroIdx);

        BitstreamArenaConfig m_config;

        std::vector<SizeClass> m_classes;

        mutable std::unordered_map<uint32_t, Entry> m_entries;
        mutable uint32_t m_lruHead = kNoChunk;
        mutable uint32_t m_lruTail = kNoChunk;
        mutable BitstreamArenaStats m_counters;

        mutable std::vector<uint8_t> m_view;

        std::function<void(uint32_t)> m_onEvict;
    };

}
