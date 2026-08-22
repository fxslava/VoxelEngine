#include "compute/streaming/waterfallStreamer.h"

#include "core/logger.h"

#include <algorithm>

namespace compute::streaming {
    bool WaterfallConfig::normalise() {
        bool changed = false;

        if (vramEvictMargin < 1.0f) { vramEvictMargin = 1.0f; changed = true; }
        if (ramEvictMargin  < 1.0f) { ramEvictMargin  = 1.0f; changed = true; }

        if (ramRadius < vramRadius) { ramRadius = vramRadius; changed = true; }

        if (ramRadius + ramEvictMargin < vramRadius + vramEvictMargin) {
            ramEvictMargin = vramRadius + vramEvictMargin - ramRadius;
            changed = true;
        }

        if (maxRamRequestsPerTick == 0) { maxRamRequestsPerTick = 1; changed = true; }
        if (maxUploadsPerTick     == 0) { maxUploadsPerTick     = 1; changed = true; }
        if (maxDemotionsPerTick   == 0) { maxDemotionsPerTick   = 1; changed = true; }
        if (maxReleasesPerTick    == 0) { maxReleasesPerTick    = 1; changed = true; }

        return changed;
    }

    bool WaterfallStreamerSystem::initialize(const PacketSpace& space, RamStagingCache* ram,
                                             IVramPacketTier* vram, const WaterfallConfig& config) {
        if (!space.isValid() || !ram || !ram->isReady()) return false;

        m_space = space;
        m_ram   = ram;

        m_vram  = (vram && vram->isReady()) ? vram : nullptr;

        m_config = config;
        if (m_config.normalise())
            LOG_WARN("WaterfallStreamer: radii were inconsistent and have been clamped");

        m_stats = WaterfallStats{};
        m_packets.clear();
        m_desiredRam.clear();
        m_desiredVram.clear();
        m_tick = 0;
        m_lastCamPacket = PacketCoord{ INT32_MIN, INT32_MIN, INT32_MIN };
        m_desiredDirty = true;
        return true;
    }

    void WaterfallStreamerSystem::shutdown() {
        m_packets.clear();
        m_desiredRam.clear();
        m_desiredVram.clear();
        m_ram  = nullptr;
        m_vram = nullptr;
        m_observer = nullptr;
    }

    void WaterfallStreamerSystem::setConfig(const WaterfallConfig& config) {
        m_config = config;
        if (m_config.normalise())
            LOG_WARN("WaterfallStreamer: radii were inconsistent and have been clamped");

        m_desiredDirty = true;
    }

    VoxelPacket& WaterfallStreamerSystem::track(uint32_t packetIndex) {
        auto it = m_packets.find(packetIndex);
        if (it != m_packets.end()) return it->second;

        VoxelPacket& packet = m_packets[packetIndex];
        packet.index = packetIndex;
        packet.coord = m_space.packetFromIndex(packetIndex);
        packet.state = PacketState::Unloaded;
        return packet;
    }

    void WaterfallStreamerSystem::setState(VoxelPacket& packet, PacketState next) {
        if (packet.state == next) return;

        if (!isLegalTransition(packet.state, next)) {
            m_stats.illegalTransitions++;
            LOG_ERROR("WaterfallStreamer: packet {} went {} -> {}, which the state machine forbids",
                      packet.index, toString(packet.state), toString(next));
        }

        const PacketState previous = packet.state;
        packet.state = next;
        if (m_observer) m_observer(packet.index, previous, next);
    }

    void WaterfallStreamerSystem::update(const Float3& cameraWorldPos) {
        if (!isReady() || !m_config.enabled) return;

        ++m_tick;
        m_stats.ticks++;
        m_vramPressureThisTick = false;

        m_ioCompletions.clear();
        m_ram->update(m_tick, &m_ioCompletions);

        if (m_vram) {
            m_vramResults.clear();
            m_vram->update(m_vramResults);
            for (VramTransferResult& result : m_vramResults)
                applyVramResult(result);
        }

        observeStates();

        const PacketCoord camPacket = m_space.worldToPacket(cameraWorldPos);
        if (m_desiredDirty || camPacket != m_lastCamPacket) {
            rebuildDesired(cameraWorldPos);
            m_lastCamPacket = camPacket;
            m_desiredDirty  = false;
            m_stats.desiredRebuilds++;
        }

        refreshDistances(cameraWorldPos);

        pumpInbound();
        pumpOutbound();

        observeStates();
    }

    void WaterfallStreamerSystem::rebuildDesired(const Float3& camera) {
        m_radiusScratch.clear();
        m_space.collectPacketsInRadius(camera, m_config.ramRadius, m_radiusScratch);

        std::sort(m_radiusScratch.begin(), m_radiusScratch.end(),
                  [this, &camera](uint32_t a, uint32_t b) {
                      const float da = m_space.distanceToPacket(m_space.packetFromIndex(a), camera);
                      const float db = m_space.distanceToPacket(m_space.packetFromIndex(b), camera);
                      if (da != db) return da < db;
                      return a < b;
                  });

        for (auto& kv : m_packets) {
            kv.second.wantRam  = false;
            kv.second.wantVram = false;
        }

        m_desiredRam.clear();
        m_desiredVram.clear();

        for (uint32_t index : m_radiusScratch) {
            VoxelPacket& packet = track(index);
            packet.wantRam = true;
            m_desiredRam.push_back(index);

            if (m_vram && m_space.distanceToPacket(packet.coord, camera) <= m_config.vramRadius) {
                packet.wantVram = true;
                m_desiredVram.push_back(index);
            }
        }

        m_stats.desiredRam  = static_cast<uint32_t>(m_desiredRam.size());
        m_stats.desiredVram = static_cast<uint32_t>(m_desiredVram.size());
    }

    void WaterfallStreamerSystem::refreshDistances(const Float3& camera) {
        for (auto& kv : m_packets) {
            VoxelPacket& packet = kv.second;
            packet.lastDistance = m_space.distanceToPacket(packet.coord, camera);
            if (packet.wantRam) {
                packet.lastTouchTick = m_tick;

                m_ram->touch(packet.index, m_tick, packet.lastDistance);
            }
        }
    }

    void WaterfallStreamerSystem::observeStates() {
        m_stats.inRam = m_stats.inVram = m_stats.loading = 0;
        m_stats.uploading = m_stats.downloading = m_stats.writing = m_stats.failed = 0;

        for (auto& kv : m_packets) {
            VoxelPacket& packet = kv.second;

            const RamStage  ramStage  = m_ram->stageOf(packet.index);
            const VramStage vramStage = m_vram ? m_vram->stageOf(packet.index) : VramStage::Absent;

            setState(packet, composeState(ramStage, vramStage));

            packet.payloadBytes = m_ram->payloadBytes(packet.index);
            packet.occupancy    = m_ram->occupancyOf(packet.index);

            switch (packet.state) {
                case PacketState::InRam:           m_stats.inRam++;       break;
                case PacketState::InVram:          m_stats.inVram++;      break;
                case PacketState::LoadingFromDisk: m_stats.loading++;     break;
                case PacketState::UploadingToVram: m_stats.uploading++;   break;
                case PacketState::EvictingToRam:   m_stats.downloading++; break;
                case PacketState::WritingToDisk:   m_stats.writing++;     break;
                case PacketState::Failed:          m_stats.failed++;      break;
                default: break;
            }
        }

        m_stats.packetsTracked = static_cast<uint32_t>(m_packets.size());
        m_stats.ram  = m_ram->stats();
        m_stats.vram = m_vram ? m_vram->stats() : VramPacketStats{};
    }

    void WaterfallStreamerSystem::pumpInbound() {
        uint32_t requests = 0;

        for (uint32_t index : m_desiredRam) {
            if (requests >= m_config.maxRamRequestsPerTick) break;

            auto it = m_packets.find(index);
            if (it == m_packets.end()) continue;
            VoxelPacket& packet = it->second;

            const RamRequestResult result =
                m_ram->request(index, packet.coord, m_tick, packet.lastDistance);

            if (result == RamRequestResult::Queued) {
                requests++;
                m_stats.diskReadsIssued++;
            } else if (result == RamRequestResult::Failed) {
                if (packet.retryAfterTick == 0) {
                    packet.retryAfterTick = m_tick + kFailedReadRetryTicks;
                } else if (m_tick >= packet.retryAfterTick) {
                    packet.retryAfterTick = 0;
                    m_ram->release(index);
                }
            } else if (result == RamRequestResult::Refused) {
                break;
            }
        }

        if (!m_vram) return;

        uint32_t uploads = 0;
        for (uint32_t index : m_desiredVram) {
            if (uploads >= m_config.maxUploadsPerTick) break;

            auto it = m_packets.find(index);
            if (it == m_packets.end()) continue;
            VoxelPacket& packet = it->second;

            if (m_vram->stageOf(index) != VramStage::Absent) continue;

            const std::vector<uint8_t>* payload = m_ram->peek(index);
            if (!payload) continue;

            const VramAdmit admit = m_vram->beginUpload(index, packet.coord,
                                                        m_ram->occupancyOf(index),
                                                        payload->data(), payload->size(),
                                                        packet.generation);
            switch (admit) {
                case VramAdmit::Started:
                    if (!packet.pins) {
                        m_ram->pin(index);
                        packet.pins = 1;
                    }
                    uploads++;
                    m_stats.uploadsIssued++;
                    break;

                case VramAdmit::PoolFull:
                    m_vramPressureThisTick  = true;
                    m_vramPressureDistance  = packet.lastDistance;
                    m_stats.vramPressure++;
                    return;

                case VramAdmit::NoStagingSlot:
                    return;

                default:
                    break;
            }
        }
    }

    void WaterfallStreamerSystem::pumpOutbound() {
        const float vramEvict = m_config.vramRadius + m_config.vramEvictMargin;
        const float ramEvict  = m_config.ramRadius  + m_config.ramEvictMargin;

        m_releaseCandidates.clear();
        for (const auto& kv : m_packets) {
            if (kv.second.lastDistance <= ramEvict) continue;
            if (m_vram && m_vram->stageOf(kv.first) != VramStage::Absent) continue;
            m_releaseCandidates.push_back(kv.first);
        }

        if (m_vram) {
            m_scratchIndices.clear();
            for (const auto& kv : m_packets)
                if (m_vram->stageOf(kv.first) == VramStage::Resident &&
                    kv.second.lastDistance > vramEvict)
                    m_scratchIndices.push_back(kv.first);

            std::sort(m_scratchIndices.begin(), m_scratchIndices.end(),
                      [this](uint32_t a, uint32_t b) {
                          const VoxelPacket& pa = m_packets.at(a);
                          const VoxelPacket& pb = m_packets.at(b);
                          if (pa.lastDistance != pb.lastDistance) return pa.lastDistance > pb.lastDistance;
                          return a < b;
                      });

            uint32_t demotions = 0;
            for (uint32_t index : m_scratchIndices) {
                if (demotions >= m_config.maxDemotionsPerTick) break;
                demote(m_packets.at(index));
                demotions++;
            }

            if (m_vramPressureThisTick && demotions < m_config.maxDemotionsPerTick) {
                uint32_t farthest = kInvalidPacketIndex;
                float    worst    = m_vramPressureDistance;
                for (const auto& kv : m_packets) {
                    if (m_vram->stageOf(kv.first) != VramStage::Resident) continue;
                    if (kv.second.lastDistance > worst) {
                        worst = kv.second.lastDistance;
                        farthest = kv.first;
                    }
                }
                if (farthest != kInvalidPacketIndex) demote(m_packets.at(farthest));
            }
        }

        m_scratchIndices = m_releaseCandidates;
        std::sort(m_scratchIndices.begin(), m_scratchIndices.end(),
                  [this](uint32_t a, uint32_t b) {
                      const VoxelPacket& pa = m_packets.at(a);
                      const VoxelPacket& pb = m_packets.at(b);
                      if (pa.lastDistance != pb.lastDistance) return pa.lastDistance > pb.lastDistance;
                      return a < b;
                  });

        uint32_t releases = 0;
        for (uint32_t index : m_scratchIndices) {
            if (releases >= m_config.maxReleasesPerTick) break;

            auto it = m_packets.find(index);
            if (it == m_packets.end()) continue;

            if (m_ram->release(index)) {
                setState(it->second, PacketState::Unloaded);
                m_packets.erase(it);
                m_stats.ramReleases++;
            }
            releases++;
        }
    }

    void WaterfallStreamerSystem::demote(VoxelPacket& packet) {
        if (!m_vram) return;

        if (packet.vramDirty) {
            if (m_vram->beginDownload(packet.index))
                m_stats.downloadsIssued++;
            return;
        }

        if (m_vram->evict(packet.index)) {
            unpinRam(packet);
            m_stats.cleanDemotions++;
        }
    }

    void WaterfallStreamerSystem::unpinRam(VoxelPacket& packet) {
        if (!packet.pins) return;
        m_ram->unpin(packet.index);
        packet.pins = 0;
    }

    void WaterfallStreamerSystem::applyVramResult(VramTransferResult& result) {
        auto it = m_packets.find(result.packetIndex);
        if (it == m_packets.end()) return;
        VoxelPacket& packet = it->second;

        if (result.upload) {
            if (!result.ok) {
                unpinRam(packet);
            }
            return;
        }

        if (result.ok) {
            m_ram->insert(result.packetIndex, result.coord, result.occupancy,
                          std::move(result.payload), packet.generation,
                          m_tick, packet.lastDistance,  true);
            packet.vramDirty = false;
        } else {
            LOG_WARN("WaterfallStreamer: read-back of packet {} failed; the device copy is lost",
                     result.packetIndex);
        }

        unpinRam(packet);
    }

    void WaterfallStreamerSystem::markDirty(uint32_t packetIndex, uint64_t generation) {
        if (!isReady()) return;
        VoxelPacket& packet = track(packetIndex);
        packet.generation = std::max(packet.generation, generation);
        m_ram->markDirty(packetIndex, packet.generation);
    }

    void WaterfallStreamerSystem::markVramDirty(uint32_t packetIndex, uint64_t generation) {
        if (!isReady()) return;
        VoxelPacket& packet = track(packetIndex);
        packet.generation = std::max(packet.generation, generation);
        packet.vramDirty  = true;
    }

    uint32_t WaterfallStreamerSystem::flush() {
        if (!isReady()) return 0;

        if (m_vram) {
            std::vector<uint32_t> pending;
            for (const auto& kv : m_packets)
                if (kv.second.vramDirty && m_vram->stageOf(kv.first) == VramStage::Resident)
                    pending.push_back(kv.first);

            for (uint32_t index : pending) m_vram->beginDownload(index);

            std::vector<VramTransferResult> results;
            m_vram->drain(results);
            for (VramTransferResult& result : results) applyVramResult(result);
        }

        return m_ram->flushAllDirty();
    }

    void WaterfallStreamerSystem::reset() {
        if (m_vram) {
            std::vector<VramTransferResult> results;
            m_vram->drain(results);
            for (const auto& kv : m_packets) m_vram->evict(kv.first);
        }

        if (m_ram) m_ram->clear();

        m_packets.clear();
        m_desiredRam.clear();
        m_desiredVram.clear();
        m_lastCamPacket = PacketCoord{ INT32_MIN, INT32_MIN, INT32_MIN };
        m_desiredDirty  = true;

        m_stats.packetsTracked = 0;
        m_stats.desiredRam = m_stats.desiredVram = 0;
        m_stats.inRam = m_stats.inVram = m_stats.loading = 0;
        m_stats.uploading = m_stats.downloading = m_stats.writing = m_stats.failed = 0;
        m_stats.ram  = m_ram ? m_ram->stats() : RamCacheStats{};
        m_stats.vram = m_vram ? m_vram->stats() : VramPacketStats{};
    }

    PacketState WaterfallStreamerSystem::stateOf(uint32_t packetIndex) const {
        auto it = m_packets.find(packetIndex);
        return it == m_packets.end() ? PacketState::Unloaded : it->second.state;
    }

    const VoxelPacket* WaterfallStreamerSystem::find(uint32_t packetIndex) const {
        auto it = m_packets.find(packetIndex);
        return it == m_packets.end() ? nullptr : &it->second;
    }

    std::vector<uint32_t> WaterfallStreamerSystem::indicesInState(PacketState state) const {
        std::vector<uint32_t> out;
        for (const auto& kv : m_packets)
            if (kv.second.state == state) out.push_back(kv.first);
        std::sort(out.begin(), out.end());
        return out;
    }

}
