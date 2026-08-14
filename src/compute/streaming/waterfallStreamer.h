/**
 * @file waterfallStreamer.h
 * @brief The coordinator. Turns where the camera is into which tier every
 *        packet is in.
 *
 * Three tiers exist below this file and none of them knows about the others.
 * RamStagingCache understands host memory and disk; VramPacketManager
 * understands device memory; neither has an opinion about the camera. This is
 * the only place the three meet, and its whole job is one loop:
 *
 *     harvest what finished -> decide what should be where -> issue the moves
 *
 * ── THE BANDS ────────────────────────────────────────────────────────────────
 *
 *          camera
 *            |<-- vramRadius -->|              |<---- ramRadius ---->|
 *     -------+------------------+--------------+---------------------+-------
 *            :   in VRAM        :  in RAM only :   prefetched RAM    : gone
 *                               |<-vramEvict-->|                     |<-ramEvict
 *
 * Four radii, not two, and the two extra ones are the whole reason the system
 * does not thrash. A packet is PROMOTED at vramRadius and DEMOTED only past
 * vramRadius + vramEvictMargin; the same for RAM. Without that hysteresis a
 * camera hovering on a boundary uploads and evicts the same packet on alternate
 * frames forever -- which is both the most expensive thing a streamer can do
 * and the hardest to see, because the packet is always resident when you look.
 * VoxelStreamer documents the same trap for chunks; this inherits it.
 *
 * ── THE VRAM BAND IS A SUBSET OF THE RAM BAND, AND THAT IS LOAD-BEARING ──────
 *
 * A packet in VRAM always has its host copy too, and the coordinator PINS that
 * host copy for as long as the device copy exists. Two things follow, and both
 * are the reason it is done this way:
 *
 *   1. Demoting a clean packet out of VRAM is free. There is nothing to read
 *      back, because the bytes are already in RAM -- so the state simply falls
 *      from InVram to InRam and a block is returned. Only a packet whose DEVICE
 *      copy is newer (vramDirty, set by whatever encodes straight into VRAM)
 *      has to pay for a download.
 *   2. The RAM tier's budget pass can never pull the ground out from under a
 *      resident device packet, because pinned entries are skipped.
 *
 * ── EVERYTHING IS BUDGETED PER TICK ──────────────────────────────────────────
 *
 * A teleport across the world puts thousands of packets into the desired set at
 * once. Every pass below is capped, so that becomes several seconds of
 * streaming rather than one frame of stall -- and the caps are per DIRECTION,
 * so a burst of inbound work cannot starve the evictions that are making room
 * for it.
 *
 * ── WHAT IT NEVER DOES ───────────────────────────────────────────────────────
 *
 * No file I/O, no cuStreamSynchronize, no allocation on the steady path. The
 * tick is a fixed amount of bookkeeping over the tracked set, and the tracked
 * set is bounded by the outer radius rather than by the world.
 */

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
        /// Packets within this many metres of the camera are uploaded to VRAM.
        float vramRadius = 384.0f;

        /// ...and demoted out of it past vramRadius + this. Strictly positive;
        /// see the hysteresis note in the file header.
        float vramEvictMargin = 128.0f;

        /// Packets within this many metres are pre-fetched into RAM. Must be
        /// >= vramRadius, or a packet would be wanted in VRAM without ever
        /// being allowed into RAM to get there. initialize() enforces it.
        float ramRadius = 1024.0f;

        /// ...and released past ramRadius + this.
        float ramEvictMargin = 256.0f;

        /// Ceilings per tick, per direction. The budget is what turns a
        /// teleport into a few seconds of streaming rather than one stall.
        uint32_t maxRamRequestsPerTick = 64;
        uint32_t maxUploadsPerTick     = 4;
        uint32_t maxDemotionsPerTick   = 4;
        uint32_t maxReleasesPerTick    = 16;

        bool enabled = true;

        /// Clamps ramRadius up to vramRadius if the two were authored
        /// inconsistently, and reports whether it had to.
        bool normalise();
    };

    struct WaterfallStats {
        uint32_t packetsTracked = 0;
        uint32_t desiredRam     = 0;
        uint32_t desiredVram    = 0;

        /// Live counts by composed state. These are what a metrics panel shows.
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
        uint64_t cleanDemotions   = 0;   ///< VRAM block freed, no transfer needed.
        uint64_t ramReleases      = 0;
        uint64_t vramPressure     = 0;   ///< Uploads refused for want of pool. Drives the governor.
        uint64_t desiredRebuilds  = 0;   ///< Camera crossed a packet boundary.

        /**
         * @brief Transitions the state machine says are impossible.
         *
         * MUST STAY ZERO. A non-zero value means a tier published a residency
         * the composed machine cannot reach from where the packet was -- in
         * practice, that a payload was freed under a transfer. It is counted
         * rather than asserted so a shipping build degrades instead of dying,
         * but the cascade suite treats any value but zero as a failure.
         */
        uint64_t illegalTransitions = 0;

        /// Snapshots of the tiers, so a caller needs one call for a readout.
        RamCacheStats   ram{};
        VramPacketStats vram{};

        /// Total pending I/O across both directions of both tiers.
        uint32_t pendingIo() const {
            return ram.readsInFlight + ram.writesInFlight
                 + vram.uploadsInFlight + vram.downloadsInFlight;
        }
    };

    /**
     * @brief Called for every state change, with the packet and both states.
     *
     * For the debug log and for the cascade suite, which asserts the exact
     * sequence a packet passes through as the camera drives past it. Null by
     * default and never called on the steady path when it is.
     */
    using PacketTransitionObserver =
        std::function<void(uint32_t packetIndex, PacketState from, PacketState to)>;

    class WaterfallStreamerSystem {
    public:
        /// Ticks a packet whose read FAILED waits before being retried. Three
        /// seconds at 60 Hz. A damaged file inside the streaming radius would
        /// otherwise be re-read every second or third tick for as long as the
        /// camera stands near it, and those retries crowd out the reads that
        /// would have succeeded.
        static constexpr uint64_t kFailedReadRetryTicks = 180;

        /**
         * @param vram May be NULL, which is a supported configuration and not a
         *        degraded one: a host with no CUDA still streams Disk <-> RAM,
         *        and every packet simply tops out at InRam.
         */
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

        /**
         * @brief One tick. Call once per frame with the camera's world position,
         *        outside the recorded frame.
         *
         * Never blocks on the disk and never on the device. Cheap enough to call
         * unconditionally: when the camera has not left its packet and nothing
         * is in flight, it is a pass over the tracked set and nothing else.
         */
        void update(const Float3& cameraWorldPos);

        // ── Edits ────────────────────────────────────────────────────────────

        /// The HOST copy of this packet is newer than disk. What an edit that
        /// rewrote a packet's bitstream in RAM reports.
        void markDirty(uint32_t packetIndex, uint64_t generation);

        /// The DEVICE copy is newer than the host one. What an encode that
        /// wrote straight into the VRAM ring reports; it is the bit that makes
        /// this packet's demotion cost a read-back instead of being free.
        void markVramDirty(uint32_t packetIndex, uint64_t generation);

        // ── Bulk ─────────────────────────────────────────────────────────────

        /// Forces the desired sets to be rebuilt on the next tick, whether or
        /// not the camera moved. For a grid change or a teleport.
        void invalidateDesiredSets() { m_desiredDirty = true; }

        /**
         * @brief Reads back every VRAM-dirty packet and writes every dirty one
         *        to disk. BLOCKS.
         *
         * For an explicit save and for teardown. The frame path must never call
         * it -- it drains the transfer queue and waits on the I/O pool, which is
         * the two things the rest of this class exists to avoid.
         *
         * @return Packets written to disk.
         */
        uint32_t flush();

        /// Drops every tracked packet and both caches without writing anything.
        /// For a world wipe, where the coordinates no longer mean anything.
        void reset();

        // ── Queries ──────────────────────────────────────────────────────────

        PacketState stateOf(uint32_t packetIndex) const;
        const VoxelPacket* find(uint32_t packetIndex) const;

        /// Tracked packet indices in a given state, ascending. For the suite
        /// and for the debug overlay.
        std::vector<uint32_t> indicesInState(PacketState state) const;

        const WaterfallStats& stats() const { return m_stats; }

    private:
        VoxelPacket& track(uint32_t packetIndex);

        /// The single place a packet's state changes. Validates against
        /// isLegalTransition(), counts violations and fires the observer.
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

        /// Desired sets, nearest first, rebuilt only when the camera changes
        /// packet. m_desiredVram is a prefix-like subset of m_desiredRam, not a
        /// separate query -- one radius walk, filtered.
        std::vector<uint32_t> m_desiredRam;
        std::vector<uint32_t> m_desiredVram;

        /// Scratch, reused so the steady path does not allocate.
        std::vector<IoCompletion>       m_ioCompletions;
        std::vector<VramTransferResult> m_vramResults;
        std::vector<uint32_t>           m_scratchIndices;
        std::vector<uint32_t>           m_radiusScratch;

        /// RAM-release candidates, collected at the TOP of pumpOutbound() so a
        /// packet demoted from VRAM in the same tick cannot also be released in
        /// it. See the comment there -- the ordering is the cascade.
        std::vector<uint32_t>           m_releaseCandidates;

        uint64_t m_tick = 0;

        PacketCoord m_lastCamPacket{ INT32_MIN, INT32_MIN, INT32_MIN };
        bool        m_desiredDirty = true;

        /// Set when an upload was refused for want of pool space this tick.
        /// Tells the outbound pass to demote the farthest resident packet even
        /// though it is inside the radius -- the residency governor.
        bool m_vramPressureThisTick = false;

        /// Distance of the packet whose upload was refused. The governor only
        /// evicts something FARTHER than this; anything else is a swap the next
        /// tick would undo.
        float m_vramPressureDistance = 0.0f;
    };

} // namespace compute::streaming
