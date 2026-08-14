#include "compute/streaming/waterfallStreamer.h"

#include "core/logger.h"

#include <algorithm>

namespace compute::streaming {

    bool WaterfallConfig::normalise() {
        bool changed = false;

        if (vramEvictMargin < 1.0f) { vramEvictMargin = 1.0f; changed = true; }
        if (ramEvictMargin  < 1.0f) { ramEvictMargin  = 1.0f; changed = true; }

        // A packet wanted in VRAM must be allowed into RAM first, or the
        // inbound pass would ask for an upload of something the RAM pass is
        // simultaneously releasing -- which presents as a packet that flickers
        // between Unloaded and LoadingFromDisk and never arrives.
        if (ramRadius < vramRadius) { ramRadius = vramRadius; changed = true; }

        // The RAM eviction boundary must also sit outside the VRAM one, for the
        // same reason applied to the demotion path.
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

    // ── Lifecycle ────────────────────────────────────────────────────────────

    bool WaterfallStreamerSystem::initialize(const PacketSpace& space, RamStagingCache* ram,
                                             IVramPacketTier* vram, const WaterfallConfig& config) {
        if (!space.isValid() || !ram || !ram->isReady()) return false;

        m_space = space;
        m_ram   = ram;
        // A null VRAM tier is supported: a host with no CUDA still streams
        // Disk <-> RAM, and every packet simply tops out at InRam.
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
        // The radii decide the desired sets, so a change to them invalidates
        // the cached ones however still the camera is.
        m_desiredDirty = true;
    }

    // ── The record table ─────────────────────────────────────────────────────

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

    // ── The tick ─────────────────────────────────────────────────────────────

    void WaterfallStreamerSystem::update(const Float3& cameraWorldPos) {
        if (!isReady() || !m_config.enabled) return;

        ++m_tick;
        m_stats.ticks++;
        m_vramPressureThisTick = false;

        // 1. HARVEST FIRST, always. Both budget passes below want to see the
        //    memory a landing transfer just freed, rather than evicting
        //    something else to make room that already exists.
        m_ioCompletions.clear();
        m_ram->update(m_tick, &m_ioCompletions);

        if (m_vram) {
            m_vramResults.clear();
            m_vram->update(m_vramResults);
            for (VramTransferResult& result : m_vramResults)
                applyVramResult(result);
        }

        // 1b. OBSERVE BEFORE ISSUING, and this is not a nicety.
        //
        //     A read that completed a moment ago has put the packet in RAM, and
        //     the pass below is about to start uploading it. If the only
        //     observation happened at the end of the tick, the packet would go
        //     LoadingFromDisk -> UploadingToVram in one step and InRam would
        //     never be published at all -- a transition the machine forbids,
        //     reported against a system that was behaving perfectly. The same
        //     applies coming down, where a landed read-back is followed
        //     immediately by a write-back.
        //
        //     So every tick observes twice: once for what the tiers finished,
        //     once for what this tick started.
        observeStates();

        // 2. The desired sets are a function of which PACKET the camera is in,
        //    not of where it is inside that packet, so they are rebuilt only
        //    when it crosses a boundary. Flying down the middle of a packet
        //    costs three integer comparisons.
        const PacketCoord camPacket = m_space.worldToPacket(cameraWorldPos);
        if (m_desiredDirty || camPacket != m_lastCamPacket) {
            rebuildDesired(cameraWorldPos);
            m_lastCamPacket = camPacket;
            m_desiredDirty  = false;
            m_stats.desiredRebuilds++;
        }

        // 3. Distances DO change every frame, and the eviction ranking is built
        //    on them, so they are refreshed unconditionally. Bounded by the
        //    tracked set, which the outer radius bounds in turn.
        refreshDistances(cameraWorldPos);

        // 4. Move things.
        pumpInbound();
        pumpOutbound();

        // 5. Observe. Every state in the table is derived from what the tiers
        //    say, never asserted by this class -- so a tier that did something
        //    the machine forbids is caught here rather than papered over.
        observeStates();
    }

    void WaterfallStreamerSystem::rebuildDesired(const Float3& camera) {
        m_radiusScratch.clear();
        m_space.collectPacketsInRadius(camera, m_config.ramRadius, m_radiusScratch);

        // Nearest first. The budgets below are small, so which packets get this
        // tick's read slots and upload slots is decided entirely by this sort:
        // an unsorted desired set fills in the world in index order, which
        // looks like the terrain arriving from one corner.
        std::sort(m_radiusScratch.begin(), m_radiusScratch.end(),
                  [this, &camera](uint32_t a, uint32_t b) {
                      const float da = m_space.distanceToPacket(m_space.packetFromIndex(a), camera);
                      const float db = m_space.distanceToPacket(m_space.packetFromIndex(b), camera);
                      if (da != db) return da < db;
                      return a < b;   // total order, so the pass is deterministic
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
                // Re-rank in the RAM tier without asking it to load anything --
                // that is request()'s job and it is budgeted separately.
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

    // ── Inbound ──────────────────────────────────────────────────────────────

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
                // The RAM tier will not retry a failed read on its own, by
                // design -- spinning on a damaged file every frame is worse
                // than the damage. Releasing it clears the failure and the
                // packet starts again from Unloaded, so the retry has to be
                // rationed HERE or the two halves make a busy loop between
                // them: release, re-request, fail, release.
                if (packet.retryAfterTick == 0) {
                    packet.retryAfterTick = m_tick + kFailedReadRetryTicks;
                } else if (m_tick >= packet.retryAfterTick) {
                    packet.retryAfterTick = 0;
                    m_ram->release(index);
                }
            } else if (result == RamRequestResult::Refused) {
                // Out of read slots for this tick. Everything behind this
                // packet is further away, so there is nothing better to spend
                // the remaining budget on.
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
            if (!payload) continue;   // not in RAM yet; the pass above is working on it

            const VramAdmit admit = m_vram->beginUpload(index, packet.coord,
                                                        m_ram->occupancyOf(index),
                                                        payload->data(), payload->size(),
                                                        packet.generation);
            switch (admit) {
                case VramAdmit::Started:
                    // THE PIN. The host copy is the upload's source right now
                    // and the fallback for a clean demotion later, so the RAM
                    // budget must not be able to take it while the device copy
                    // exists. Released in unpinRam().
                    if (!packet.pins) {
                        m_ram->pin(index);
                        packet.pins = 1;
                    }
                    uploads++;
                    m_stats.uploadsIssued++;
                    break;

                case VramAdmit::PoolFull:
                    // Nothing further out will fit either -- the desired list is
                    // nearest-first, so this is the nearest packet that did not
                    // fit. Its distance is what the governor compares against.
                    m_vramPressureThisTick  = true;
                    m_vramPressureDistance  = packet.lastDistance;
                    m_stats.vramPressure++;
                    return;

                case VramAdmit::NoStagingSlot:
                    return;   // back-pressure; resolves itself next tick

                default:
                    break;
            }
        }
    }

    // ── Outbound ─────────────────────────────────────────────────────────────

    void WaterfallStreamerSystem::pumpOutbound() {
        const float vramEvict = m_config.vramRadius + m_config.vramEvictMargin;
        const float ramEvict  = m_config.ramRadius  + m_config.ramEvictMargin;

        // THE RAM-RELEASE CANDIDATES ARE COLLECTED FIRST, before any demotion
        // runs, and that ordering is load-bearing. A packet demoted out of VRAM
        // by pass (a) has its device stage cleared immediately, so a candidate
        // list built afterwards would include it and pass (c) would release it
        // in the same tick -- taking the packet InVram -> Unloaded with the
        // InRam step in between never happening. Collecting up front means a
        // packet becomes releasable only on the tick AFTER it left VRAM, which
        // is both the correct cascade and one tick of free hysteresis.
        m_releaseCandidates.clear();
        for (const auto& kv : m_packets) {
            if (kv.second.lastDistance <= ramEvict) continue;
            if (m_vram && m_vram->stageOf(kv.first) != VramStage::Absent) continue;
            m_releaseCandidates.push_back(kv.first);
        }

        // (a) VRAM demotions, farthest first.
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

            // (b) THE GOVERNOR. An upload was refused for want of pool space,
            //     and everything resident is inside the radius -- so the radius
            //     alone cannot free anything and the farthest resident packet
            //     goes anyway. Without this the ring wedges: the nearest
            //     packets never load because the ones behind the camera never
            //     leave.
            //
            //     IT ONLY EVICTS SOMETHING FARTHER THAN WHAT WAS REFUSED, and
            //     that condition is the difference between a governor and a
            //     thrash. The refused packet is the nearest one that would not
            //     fit; if every resident packet is nearer than it, then the ring
            //     already holds the best set it can and evicting anything would
            //     be swapping a near packet out for a far one -- which is
            //     exactly what the next tick would undo, forever.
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

        // (c) RAM releases, farthest first, from the list collected at the top
        //     of this function.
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

            // release() takes the packet out of RAM, writing it back first when
            // it is dirty. False means "not yet" -- a write is in flight, or a
            // consumer holds a pin -- and the record survives so the next tick
            // asks again.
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
            // The device copy is the only current one. It has to come back
            // before the block can go.
            if (m_vram->beginDownload(packet.index))
                m_stats.downloadsIssued++;
            return;
        }

        // Clean: the host copy is identical, so this is a block free and a
        // state that falls back to what the RAM tier already says. No PCIe
        // traffic at all -- see the note in isLegalTransition()'s InVram case.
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
                // The device copy is of unknown content and the manager has
                // already thrown the block away. The host copy is untouched, so
                // the only thing to undo is the pin.
                unpinRam(packet);
            }
            return;
        }

        // A download. The bytes that came back are newer than the host copy by
        // construction -- that is the only reason a download was issued -- so
        // they replace it and the packet becomes dirty against disk.
        if (result.ok) {
            m_ram->insert(result.packetIndex, result.coord, result.occupancy,
                          std::move(result.payload), packet.generation,
                          m_tick, packet.lastDistance, /*dirty*/ true);
            packet.vramDirty = false;
        } else {
            LOG_WARN("WaterfallStreamer: read-back of packet {} failed; the device copy is lost",
                     result.packetIndex);
        }

        // Either way the block is gone -- the manager frees it on completion,
        // success or not -- so the pin that guarded it goes too.
        unpinRam(packet);
    }

    // ── Edits ────────────────────────────────────────────────────────────────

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

    // ── Bulk ─────────────────────────────────────────────────────────────────

    uint32_t WaterfallStreamerSystem::flush() {
        if (!isReady()) return 0;

        // Pull every device-authoritative packet back to the host first. A save
        // that skipped this would write the stale host copy over the newer
        // device one, which is the same data loss the dirty flag exists to
        // prevent, one tier up.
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

        // The LIVE half of the statistics describes a set that no longer
        // exists. Leaving it would report fifty resident packets in a world
        // that has none, until the next tick happens to overwrite it -- and a
        // wipe is exactly when somebody is looking at that readout. The
        // CUMULATIVE half is deliberately kept: it is the session's history,
        // not the world's.
        m_stats.packetsTracked = 0;
        m_stats.desiredRam = m_stats.desiredVram = 0;
        m_stats.inRam = m_stats.inVram = m_stats.loading = 0;
        m_stats.uploading = m_stats.downloading = m_stats.writing = m_stats.failed = 0;
        m_stats.ram  = m_ram ? m_ram->stats() : RamCacheStats{};
        m_stats.vram = m_vram ? m_vram->stats() : VramPacketStats{};
    }

    // ── Queries ──────────────────────────────────────────────────────────────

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

} // namespace compute::streaming
