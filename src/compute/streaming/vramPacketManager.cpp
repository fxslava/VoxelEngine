#include "compute/streaming/vramPacketManager.h"
#include "compute/svo/cudaTransferTrace.h"

#include "core/logger.h"

#include <algorithm>
#include <cstring>

namespace compute::streaming {
    const char* toString(VramAdmit admit) {
        switch (admit) {
            case VramAdmit::Started:         return "Started";
            case VramAdmit::AlreadyResident: return "AlreadyResident";
            case VramAdmit::AlreadyInFlight: return "AlreadyInFlight";
            case VramAdmit::NoStagingSlot:   return "NoStagingSlot";
            case VramAdmit::PoolFull:        return "PoolFull";
            case VramAdmit::TooLarge:        return "TooLarge";
            case VramAdmit::NotReady:        return "NotReady";
            default:                         return "?";
        }
    }

    namespace {
        constexpr uint32_t granulesFor(size_t bytes) {
            return static_cast<uint32_t>((bytes + kVramGranuleBytes - 1) / kVramGranuleBytes);
        }
    }

    VramPacketManager::~VramPacketManager() {
        destroy();
    }

    bool VramPacketManager::initialize(CudaManager* cuda, const VramPacketConfig& config) {
        destroy();

        if (!cuda || !cuda->isAvailable()) return false;

        m_cuda   = cuda;
        m_config = config;

        if (m_config.stagingSlots == 0 || m_config.stagingSlotBytes == 0 || m_config.poolBytes == 0) {
            LOG_ERROR("VramPacketManager: degenerate configuration");
            return false;
        }

        const uint32_t wanted = m_config.maxUploadsInFlight + m_config.maxDownloadsInFlight;
        if (wanted > m_config.stagingSlots) {
            LOG_WARN("VramPacketManager: {} concurrent transfers configured against {} staging slots; clamping",
                     wanted, m_config.stagingSlots);
            const uint32_t downloads = std::max(1u, m_config.stagingSlots / 3);
            m_config.maxDownloadsInFlight = std::min(m_config.maxDownloadsInFlight, downloads);
            m_config.maxUploadsInFlight   = m_config.stagingSlots - m_config.maxDownloadsInFlight;
        }

        if (CUresult r = cuMemAlloc(&m_dPool, m_config.poolBytes); r != CUDA_SUCCESS) {
            CUDA_CHECK(r);
            m_dPool = 0;
            return false;
        }

        const size_t stagingBytes = m_config.stagingSlotBytes * m_config.stagingSlots;
        if (CUresult r = cuMemAllocHost(&m_hStaging, stagingBytes); r != CUDA_SUCCESS) {
            CUDA_CHECK(r);
            cuMemFree(m_dPool);
            m_dPool = 0;
            m_hStaging = nullptr;
            return false;
        }

        if (CUresult r = cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING); r != CUDA_SUCCESS) {
            CUDA_CHECK(r);
            destroy();
            return false;
        }

        m_freeStagingSlots.clear();
        m_freeStagingSlots.reserve(m_config.stagingSlots);
        for (uint32_t i = m_config.stagingSlots; i-- > 0; )
            m_freeStagingSlots.push_back(i);

        m_allocator.initialize(granulesFor(m_config.poolBytes));

        m_counters = VramPacketStats{};
        return true;
    }

    void VramPacketManager::destroy() {
        if (m_stream) {
            traffic::streamSync(traffic::Staging, 1401, m_stream);
            for (Transfer& transfer : m_inFlight)
                if (transfer.event) m_eventPool.push_back(transfer.event);
            m_inFlight.clear();
        }

        for (CUevent event : m_eventPool)
            if (event) cuEventDestroy(event);
        m_eventPool.clear();

        if (m_stream)   { cuStreamDestroy(m_stream); m_stream = nullptr; }
        if (m_hStaging) { cuMemFreeHost(m_hStaging); m_hStaging = nullptr; }
        if (m_dPool)    { cuMemFree(m_dPool); m_dPool = 0; }

        m_resident.clear();
        m_freeStagingSlots.clear();
        m_allocator.reset();
        m_uploadsInFlight = 0;
        m_downloadsInFlight = 0;
        m_cuda = nullptr;
    }

    uint32_t VramPacketManager::acquireStagingSlot() {
        if (m_freeStagingSlots.empty()) return UINT32_MAX;
        const uint32_t slot = m_freeStagingSlots.back();
        m_freeStagingSlots.pop_back();
        return slot;
    }

    void VramPacketManager::releaseStagingSlot(uint32_t slot) {
        if (slot < m_config.stagingSlots) m_freeStagingSlots.push_back(slot);
    }

    uint8_t* VramPacketManager::stagingPtr(uint32_t slot) const {
        return static_cast<uint8_t*>(m_hStaging) + static_cast<size_t>(slot) * m_config.stagingSlotBytes;
    }

    VramAdmit VramPacketManager::beginUpload(uint32_t packetIndex, const PacketCoord& coord,
                                             uint64_t occupancy, const uint8_t* payload, size_t bytes,
                                             uint64_t generation) {
        if (!isReady()) return VramAdmit::NotReady;
        if (bytes > m_config.stagingSlotBytes) {
            LOG_ERROR("VramPacketManager: packet {} is {} bytes against a {} byte staging slot",
                      packetIndex, bytes, m_config.stagingSlotBytes);
            return VramAdmit::TooLarge;
        }

        auto it = m_resident.find(packetIndex);
        if (it != m_resident.end()) {
            switch (it->second.stage) {
                case VramStage::Resident:    return VramAdmit::AlreadyResident;
                case VramStage::Uploading:
                case VramStage::Downloading: return VramAdmit::AlreadyInFlight;
                default: break;
            }
        }

        if (m_uploadsInFlight >= m_config.maxUploadsInFlight) {
            m_counters.stagingStalls++;
            return VramAdmit::NoStagingSlot;
        }

        const memory::MeshBlockAlloc block = m_allocator.allocate(std::max(1u, granulesFor(bytes)));
        if (!block.valid()) {
            m_counters.allocFailures++;
            return VramAdmit::PoolFull;
        }

        const uint32_t stagingSlot = acquireStagingSlot();
        if (stagingSlot == UINT32_MAX) {
            m_allocator.free(block);
            m_counters.stagingStalls++;
            return VramAdmit::NoStagingSlot;
        }

        if (bytes) std::memcpy(stagingPtr(stagingSlot), payload, bytes);

        Resident& resident = m_resident[packetIndex];
        resident.coord      = coord;
        resident.occupancy  = occupancy;
        resident.generation = generation;
        resident.stage      = VramStage::Uploading;
        resident.block      = block;
        resident.slot       = VramSlot{
            static_cast<uint64_t>(block.firstVertex) * kVramGranuleBytes,
            static_cast<uint32_t>(bytes),
            block.capacity * kVramGranuleBytes
        };

        CUevent event = nullptr;
        if (!m_eventPool.empty()) {
            event = m_eventPool.back();
            m_eventPool.pop_back();
        } else if (cuEventCreate(&event, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
            releaseStagingSlot(stagingSlot);
            m_allocator.free(block);
            m_resident.erase(packetIndex);
            return VramAdmit::NotReady;
        }

        if (bytes) {
            CUDA_CHECK(traffic::h2d(traffic::Staging, 1402, m_dPool + resident.slot.offset,
                                         stagingPtr(stagingSlot), bytes, m_stream));
        }
        CUDA_CHECK(cuEventRecord(event, m_stream));

        Transfer transfer;
        transfer.packetIndex = packetIndex;
        transfer.generation  = generation;
        transfer.coord       = coord;
        transfer.occupancy   = occupancy;
        transfer.upload      = true;
        transfer.stagingSlot = stagingSlot;
        transfer.bytes       = static_cast<uint32_t>(bytes);
        transfer.event       = event;
        m_inFlight.push_back(transfer);

        m_uploadsInFlight++;
        return VramAdmit::Started;
    }

    bool VramPacketManager::beginDownload(uint32_t packetIndex) {
        if (!isReady()) return false;

        auto it = m_resident.find(packetIndex);
        if (it == m_resident.end() || it->second.stage != VramStage::Resident) return false;

        Resident& resident = it->second;
        if (resident.slot.bytes > m_config.stagingSlotBytes) return false;

        if (m_downloadsInFlight >= m_config.maxDownloadsInFlight) {
            m_counters.stagingStalls++;
            return false;
        }

        const uint32_t stagingSlot = acquireStagingSlot();
        if (stagingSlot == UINT32_MAX) {
            m_counters.stagingStalls++;
            return false;
        }

        CUevent event = nullptr;
        if (!m_eventPool.empty()) {
            event = m_eventPool.back();
            m_eventPool.pop_back();
        } else if (cuEventCreate(&event, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
            releaseStagingSlot(stagingSlot);
            return false;
        }

        if (resident.slot.bytes) {
            CUDA_CHECK(traffic::d2h(traffic::Staging, 1403, stagingPtr(stagingSlot),
                                         m_dPool + resident.slot.offset,
                                         resident.slot.bytes, m_stream));
        }
        CUDA_CHECK(cuEventRecord(event, m_stream));

        resident.stage = VramStage::Downloading;

        Transfer transfer;
        transfer.packetIndex = packetIndex;
        transfer.generation  = resident.generation;
        transfer.coord       = resident.coord;
        transfer.occupancy   = resident.occupancy;
        transfer.upload      = false;
        transfer.stagingSlot = stagingSlot;
        transfer.bytes       = resident.slot.bytes;
        transfer.event       = event;
        m_inFlight.push_back(transfer);

        m_downloadsInFlight++;
        return true;
    }

    bool VramPacketManager::evict(uint32_t packetIndex) {
        auto it = m_resident.find(packetIndex);
        if (it == m_resident.end() || it->second.stage != VramStage::Resident) return false;

        freeBlock(it->second);
        m_resident.erase(it);
        m_counters.evictions++;
        return true;
    }

    void VramPacketManager::freeBlock(Resident& resident) {
        m_allocator.free(resident.block);
        resident.block = memory::MeshBlockAlloc{};
        resident.slot  = VramSlot{};
        resident.stage = VramStage::Absent;
    }

    void VramPacketManager::update(std::vector<VramTransferResult>& out) {
        if (!isReady()) return;

        for (size_t i = 0; i < m_inFlight.size(); ) {
            Transfer& transfer = m_inFlight[i];

            const CUresult status = traffic::poll(traffic::Staging, 1404, transfer.event);
            if (status == CUDA_ERROR_NOT_READY) {
                ++i;
                continue;
            }

            completeTransfer(transfer, out);
            m_inFlight.erase(m_inFlight.begin() + static_cast<ptrdiff_t>(i));
        }
    }

    void VramPacketManager::drain(std::vector<VramTransferResult>& out) {
        if (!isReady()) return;

        traffic::streamSync(traffic::Staging, 1405, m_stream);
        for (Transfer& transfer : m_inFlight)
            completeTransfer(transfer, out);
        m_inFlight.clear();
    }

    void VramPacketManager::completeTransfer(Transfer& transfer, std::vector<VramTransferResult>& out) {
        const CUresult status = traffic::poll(traffic::Staging, 1406, transfer.event);
        const bool ok = (status == CUDA_SUCCESS);

        VramTransferResult result;
        result.packetIndex = transfer.packetIndex;
        result.generation  = transfer.generation;
        result.coord       = transfer.coord;
        result.occupancy   = transfer.occupancy;
        result.upload      = transfer.upload;
        result.ok          = ok;

        auto it = m_resident.find(transfer.packetIndex);

        if (transfer.upload) {
            if (m_uploadsInFlight > 0) m_uploadsInFlight--;
            m_counters.uploadsCompleted++;
            m_counters.uploadBytes += transfer.bytes;

            if (it != m_resident.end() && it->second.stage == VramStage::Uploading) {
                if (ok) {
                    it->second.stage = VramStage::Resident;
                } else {
                    freeBlock(it->second);
                    m_resident.erase(it);
                }
            }
        } else {
            if (m_downloadsInFlight > 0) m_downloadsInFlight--;
            m_counters.downloadsCompleted++;
            m_counters.downloadBytes += transfer.bytes;

            if (ok && transfer.bytes) {
                result.payload.assign(stagingPtr(transfer.stagingSlot),
                                      stagingPtr(transfer.stagingSlot) + transfer.bytes);
            }

            if (it != m_resident.end()) {
                freeBlock(it->second);
                m_resident.erase(it);
                m_counters.evictions++;
            }
        }

        releaseStagingSlot(transfer.stagingSlot);
        if (transfer.event) m_eventPool.push_back(transfer.event);
        transfer.event = nullptr;

        out.push_back(std::move(result));
    }

    VramStage VramPacketManager::stageOf(uint32_t packetIndex) const {
        auto it = m_resident.find(packetIndex);
        return it == m_resident.end() ? VramStage::Absent : it->second.stage;
    }

    VramSlot VramPacketManager::slotOf(uint32_t packetIndex) const {
        auto it = m_resident.find(packetIndex);
        if (it == m_resident.end() || it->second.stage != VramStage::Resident) return VramSlot{};
        return it->second.slot;
    }

    CUdeviceptr VramPacketManager::addressOf(uint32_t packetIndex) const {
        const VramSlot slot = slotOf(packetIndex);
        return slot.valid() ? m_dPool + slot.offset : 0;
    }

    bool VramPacketManager::isResident(uint32_t packetIndex) const {
        return stageOf(packetIndex) == VramStage::Resident;
    }

    std::vector<uint32_t> VramPacketManager::residentIndices() const {
        std::vector<uint32_t> out;
        out.reserve(m_resident.size());
        for (const auto& kv : m_resident)
            if (kv.second.stage == VramStage::Resident) out.push_back(kv.first);
        std::sort(out.begin(), out.end());
        return out;
    }

    VramPacketStats VramPacketManager::stats() const {
        VramPacketStats s = m_counters;
        s.uploadsInFlight   = m_uploadsInFlight;
        s.downloadsInFlight = m_downloadsInFlight;
        s.stagingSlotsFree  = static_cast<uint32_t>(m_freeStagingSlots.size());
        s.bytesPool         = m_config.poolBytes;

        for (const auto& kv : m_resident) {
            if (kv.second.stage != VramStage::Resident) continue;
            s.residentPackets++;
            s.bytesResident += kv.second.slot.bytes;
            s.bytesReserved += kv.second.slot.capacity;
        }
        return s;
    }

}
