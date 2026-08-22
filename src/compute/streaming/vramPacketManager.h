#pragma once

#include "compute/cudaManager.h"
#include "compute/memory/meshBlockAllocator.h"
#include "compute/streaming/packetSpace.h"
#include "compute/streaming/voxelPacket.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::streaming {
    static constexpr uint32_t kVramGranuleBytes = 64;

    struct VramPacketConfig {
        size_t poolBytes = 96ull * 1024 * 1024;

        uint32_t stagingSlots     = 8;
        size_t   stagingSlotBytes = 512ull * 1024;

        uint32_t maxUploadsInFlight   = 5;
        uint32_t maxDownloadsInFlight = 3;
    };

    struct VramPacketStats {
        uint32_t residentPackets   = 0;
        uint32_t uploadsInFlight   = 0;
        uint32_t downloadsInFlight = 0;
        uint32_t stagingSlotsFree  = 0;

        size_t bytesResident = 0;
        size_t bytesReserved = 0;
        size_t bytesPool     = 0;

        uint64_t uploadsCompleted   = 0;
        uint64_t downloadsCompleted = 0;
        uint64_t uploadBytes        = 0;
        uint64_t downloadBytes      = 0;
        uint64_t allocFailures      = 0;
        uint64_t stagingStalls      = 0;
        uint64_t evictions          = 0;

        float utilisation() const {
            return bytesPool ? static_cast<float>(bytesReserved) / static_cast<float>(bytesPool) : 0.0f;
        }
    };

    struct VramTransferResult {
        uint32_t    packetIndex = kInvalidPacketIndex;
        uint64_t    generation  = 0;
        PacketCoord coord{};
        uint64_t    occupancy = 0;

        bool upload = true;
        bool ok     = false;

        std::vector<uint8_t> payload;
    };

    enum class VramAdmit : uint8_t {
        Started = 0,
        AlreadyResident,
        AlreadyInFlight,
        NoStagingSlot,
        PoolFull,
        TooLarge,
        NotReady,
    };

    const char* toString(VramAdmit admit);

    class IVramPacketTier {
    public:
        virtual ~IVramPacketTier() = default;

        virtual bool isReady() const = 0;

        virtual VramAdmit beginUpload(uint32_t packetIndex, const PacketCoord& coord, uint64_t occupancy,
                                      const uint8_t* payload, size_t bytes, uint64_t generation) = 0;
        virtual bool beginDownload(uint32_t packetIndex) = 0;
        virtual bool evict(uint32_t packetIndex) = 0;

        virtual void update(std::vector<VramTransferResult>& out) = 0;
        virtual void drain(std::vector<VramTransferResult>& out) = 0;

        virtual VramStage       stageOf(uint32_t packetIndex) const = 0;
        virtual VramPacketStats stats() const = 0;
    };

    class VramPacketManager final : public IVramPacketTier {
    public:
        ~VramPacketManager();

        bool initialize(CudaManager* cuda, const VramPacketConfig& config = {});
        void destroy();

        bool isReady() const override { return m_dPool != 0; }

        const VramPacketConfig& config() const { return m_config; }

        VramAdmit beginUpload(uint32_t packetIndex, const PacketCoord& coord, uint64_t occupancy,
                              const uint8_t* payload, size_t bytes, uint64_t generation) override;

        bool beginDownload(uint32_t packetIndex) override;

        bool evict(uint32_t packetIndex) override;

        void update(std::vector<VramTransferResult>& out) override;

        void drain(std::vector<VramTransferResult>& out) override;

        VramStage stageOf(uint32_t packetIndex) const override;

        VramSlot slotOf(uint32_t packetIndex) const;

        CUdeviceptr addressOf(uint32_t packetIndex) const;

        bool isResident(uint32_t packetIndex) const;

        std::vector<uint32_t> residentIndices() const;

        VramPacketStats stats() const override;

        CUdeviceptr devicePool() const { return m_dPool; }
        CUstream    transferStream() const { return m_stream; }

    private:
        struct Resident {
            PacketCoord coord{};
            uint64_t    occupancy  = 0;
            uint64_t    generation = 0;
            VramStage   stage      = VramStage::Absent;
            VramSlot    slot{};
            memory::MeshBlockAlloc block{};
        };

        struct Transfer {
            uint32_t    packetIndex = kInvalidPacketIndex;
            uint64_t    generation  = 0;
            PacketCoord coord{};
            uint64_t    occupancy   = 0;
            bool        upload      = true;
            uint32_t    stagingSlot = 0;
            uint32_t    bytes       = 0;
            CUevent     event       = nullptr;
        };

        uint32_t acquireStagingSlot();
        void     releaseStagingSlot(uint32_t slot);
        uint8_t* stagingPtr(uint32_t slot) const;

        void completeTransfer(Transfer& transfer, std::vector<VramTransferResult>& out);
        void freeBlock(Resident& resident);

        CudaManager*     m_cuda = nullptr;
        VramPacketConfig m_config;

        CUdeviceptr m_dPool = 0;

        void*    m_hStaging = nullptr;
        std::vector<uint32_t> m_freeStagingSlots;

        CUstream m_stream = nullptr;

        memory::MeshBlockAllocator m_allocator;

        std::unordered_map<uint32_t, Resident> m_resident;
        std::vector<Transfer> m_inFlight;

        std::vector<CUevent> m_eventPool;

        uint32_t m_uploadsInFlight   = 0;
        uint32_t m_downloadsInFlight = 0;

        VramPacketStats m_counters;
    };

}
