#pragma once

#include "compute/streaming/packetSpace.h"
#include "compute/streaming/ramStagingCache.h"
#include "compute/streaming/vramPacketManager.h"
#include "compute/streaming/voxelPacket.h"

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace compute::streaming {
    struct WaterfallConfig {
        float vramRadius = 384.0f;

        float vramEvictMargin = 128.0f;

        float ramRadius = 1024.0f;

        float ramEvictMargin = 256.0f;

        uint32_t maxRamRequestsPerTick = 64;
        uint32_t maxUploadsPerTick     = 4;
        uint32_t maxDemotionsPerTick   = 4;
        uint32_t maxReleasesPerTick    = 16;

        bool enabled = true;

        bool normalise();
    };

    struct WaterfallStats {
        uint32_t packetsTracked = 0;
        uint32_t desiredRam     = 0;
        uint32_t desiredVram    = 0;

        uint32_t inRam       = 0;
        uint32_t inVram      = 0;
        uint32_t loading     = 0;
        uint32_t uploading   = 0;
        uint32_t downloading = 0;
        uint32_t writing     = 0;
        uint32_t failed      = 0;

        uint64_t ticks            = 0;
        uint64_t diskReadsIssued  = 0;
        uint64_t uploadsIssued    = 0;
        uint64_t downloadsIssued  = 0;
        uint64_t cleanDemotions   = 0;
        uint64_t ramReleases      = 0;
        uint64_t vramPressure     = 0;
        uint64_t desiredRebuilds  = 0;

        uint64_t illegalTransitions = 0;

        RamCacheStats   ram{};
        VramPacketStats vram{};

        uint32_t pendingIo() const {
            return ram.readsInFlight + ram.writesInFlight
                 + vram.uploadsInFlight + vram.downloadsInFlight;
        }
    };

    using PacketTransitionObserver =
        std::function<void(uint32_t packetIndex, PacketState from, PacketState to)>;

    class WaterfallStreamerSystem {
    public:
        static constexpr uint64_t kFailedReadRetryTicks = 180;

        bool initialize(const PacketSpace& space, RamStagingCache* ram, IVramPacketTier* vram,
                        const WaterfallConfig& config = {});
        void shutdown();

        bool isReady() const { return m_ram != nullptr && m_space.isValid(); }

        void setConfig(const WaterfallConfig& config);
        const WaterfallConfig& config() const { return m_config; }

        const PacketSpace& space() const { return m_space; }

        void setTransitionObserver(PacketTransitionObserver observer) {
            m_observer = std::move(observer);
        }

        void update(const Float3& cameraWorldPos);

        void markDirty(uint32_t packetIndex, uint64_t generation);

        void markVramDirty(uint32_t packetIndex, uint64_t generation);

        void invalidateDesiredSets() { m_desiredDirty = true; }

        uint32_t flush();

        void reset();

        PacketState stateOf(uint32_t packetIndex) const;
        const VoxelPacket* find(uint32_t packetIndex) const;

        std::vector<uint32_t> indicesInState(PacketState state) const;

        const WaterfallStats& stats() const { return m_stats; }

    private:
        VoxelPacket& track(uint32_t packetIndex);

        void setState(VoxelPacket& packet, PacketState next);

        void rebuildDesired(const Float3& camera);
        void refreshDistances(const Float3& camera);
        void observeStates();

        void pumpInbound();
        void pumpOutbound();

        void applyVramResult(VramTransferResult& result);
        void demote(VoxelPacket& packet);
        void unpinRam(VoxelPacket& packet);

        PacketSpace     m_space;
        RamStagingCache* m_ram  = nullptr;
        IVramPacketTier* m_vram = nullptr;

        WaterfallConfig m_config;
        WaterfallStats  m_stats;

        PacketTransitionObserver m_observer;

        std::unordered_map<uint32_t, VoxelPacket> m_packets;

        std::vector<uint32_t> m_desiredRam;
        std::vector<uint32_t> m_desiredVram;

        std::vector<IoCompletion>       m_ioCompletions;
        std::vector<VramTransferResult> m_vramResults;
        std::vector<uint32_t>           m_scratchIndices;
        std::vector<uint32_t>           m_radiusScratch;

        std::vector<uint32_t>           m_releaseCandidates;

        uint64_t m_tick = 0;

        PacketCoord m_lastCamPacket{ INT32_MIN, INT32_MIN, INT32_MIN };
        bool        m_desiredDirty = true;

        bool m_vramPressureThisTick = false;

        float m_vramPressureDistance = 0.0f;
    };

}
