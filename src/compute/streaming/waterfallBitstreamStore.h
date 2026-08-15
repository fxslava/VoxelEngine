/**
 * @file waterfallBitstreamStore.h
 * @brief The pager's bitstream store, backed by the RAM staging tier.
 *
 * ============================================================================
 * WHAT THIS REPLACES, AND WHY IT IS AN ADAPTER RATHER THAN A REDESIGN
 * ============================================================================
 *
 * `HostBitstreamStore` is one `std::vector<uint8_t>` per chunk in a hash map --
 * design.md §3.1's "non-starter at world scale", kept only so the round trip
 * could be proved before there was anything real to prove it against. With it
 * behind `IBitstreamStore`, turning the pager on trades VRAM for UNBOUNDED host
 * RAM, which is not a reclaim.
 *
 * For three shifts this swap was believed to be blocked by a unit mismatch:
 * DensityPager encodes ONE chunk (VoxelEncoder is not reentrant -- design.md
 * R4) and the waterfall stores PACKETS of 64. packetContainer.h is the
 * resolution: a container's per-chunk blocks are independent, so two containers
 * merge by concatenating blocks and recomputing offsets, on the host, with no
 * decode and no device. This file is that splice wired to the tier.
 *
 *     put(macroIdx)  ->  retag the one-chunk container to its packet SLOT
 *                    ->  peek the packet's current payload
 *                    ->  mergeContainers()          (incoming wins)
 *                    ->  insert() it back, occupancy updated
 *
 *     get(macroIdx)  ->  peek the packet  ->  extractChunk() into a one-chunk
 *                        container, which is what VoxelDecoder takes
 *
 * The pager keeps its granularity as an implementation detail; the tiers keep
 * theirs. Neither side changed.
 *
 * ============================================================================
 * ⚠️ THE PIN DISCIPLINE, WHICH IS THE ONLY SUBTLE PART
 * ============================================================================
 *
 * `IBitstreamStore::get()` is synchronous and has exactly two answers: bytes,
 * or null. Null means "this chunk was never encoded", and the pager acts on it
 * by clearing the page or handing it to the regenerator. There is no third
 * answer meaning "it is on disk, ask me next tick".
 *
 * So a packet holding one of this store's chunks MUST NOT be evictable. If it
 * were, a camera move could push it to disk and the very next decode of a
 * sculpted chunk would come back as "never authored" -- silently replacing the
 * user's density with procedural terrain. Per §0.1 the bitstream IS the save
 * format, so that is not an artefact, it is destroyed work.
 *
 * Every packet this store writes into is therefore PINNED for as long as it
 * holds a chunk. That is bounded by what the user has actually sculpted rather
 * than by the world, which is the property HostBitstreamStore did not have:
 *
 *   - procedural density is DISCARDED on eviction, never encoded (§0.4.2), so
 *     nothing reaches this store unless it is irreproducible from the scene;
 *   - 64 chunks share one container and one allocation, instead of one
 *     allocation per chunk;
 *   - the bytes are counted against a budget and are visible in the Streaming
 *     Metrics window, instead of being invisible heap;
 *   - flush() writes them through to disk, so they survive the session.
 *
 * LIFTING THE PIN IS NOT A CHANGE TO THIS FILE. It needs `get()` to be able to
 * say "pending", which means a new `ResidencyStatus` and a retry in
 * `DensityPager::makeResident()` -- the edit path's `Forced` mode would have to
 * learn to wait on disk. That is a change to the pager's state machine and it
 * is deliberately not smuggled in here.
 *
 * ============================================================================
 * DEVICE-FREE, ON PURPOSE
 * ============================================================================
 *
 * Nothing here touches CUDA. A splice that pairs the right bytes with the wrong
 * slot produces a world of real geometry in the wrong cells -- the failure
 * packetDecodePlan.h calls the silent one -- and the test for it must not need
 * a GPU to run. Same discipline as packetSpace, densityArena and
 * packetContainer.
 */

#pragma once

#include "compute/streaming/packetSpace.h"
#include "compute/streaming/ramStagingCache.h"
#include "compute/svo/bitstreamStore.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::streaming {

    struct WaterfallStoreStats {
        /// Packets this store holds at least one chunk in. Each is pinned.
        uint32_t packetsHeld = 0;

        /// Chunks across those packets. The number a save file would contain.
        uint32_t chunksHeld = 0;

        uint64_t splices = 0;          ///< put() calls that landed.
        uint64_t spliceFailures = 0;   ///< ...and ones the container refused.
        uint64_t extractFailures = 0;  ///< get() found the packet but not the chunk.

        /**
         * @brief get() calls for a chunk this store owns whose packet was not
         *        resident.
         *
         * MUST STAY ZERO while the pin discipline holds. A non-zero value means
         * a packet went out from under the store and a chunk of user density
         * has just been reported as never authored -- see the header. Counted
         * rather than asserted so a shipping build degrades, and surfaced so the
         * degradation is not silent.
         */
        uint64_t lostPackets = 0;

        size_t bytes = 0;              ///< Payload bytes across the held packets.
    };

    class WaterfallBitstreamStore final : public svo::IBitstreamStore {
    public:
        /**
         * @param ram   must be initialised. The store pins into it and never
         *              drains its I/O pool -- that stays the coordinator's.
         * @param space must describe the SAME chunk grid the pager's macro
         *              indices are in, or every index resolves to the wrong
         *              packet. Copied, so a later world change needs a fresh
         *              initialize().
         */
        bool initialize(RamStagingCache* ram, const PacketSpace& space);

        /// Gives every packet back (see clear()) and forgets the tier. Does not
        /// wait for the write-backs a release may have started -- that is the
        /// cache's own teardown, and making this block would put a disk round
        /// trip inside a world change.
        void shutdown();

        bool isReady() const { return m_ram != nullptr && m_space.isValid(); }

        // ── IBitstreamStore ──────────────────────────────────────────────────

        void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) override;

        /**
         * @brief The chunk's bytes as a container of its own.
         *
         * ⚠️ THE POINTER IS VALID UNTIL THE NEXT CALL TO get(). It is a view
         * into one scratch buffer, because the chunk does not exist as a
         * standalone container anywhere -- it is a block inside its packet, and
         * extracting it means building one. DensityPager::decodeInto() uploads
         * the bytes and is done with them before anything else runs, which is
         * the only usage this has to serve; a second live view would need a
         * second buffer and there is nothing that wants one.
         */
        const std::vector<uint8_t>* get(uint32_t macroIdx) const override;

        bool has(uint32_t macroIdx) const override;
        size_t totalBytes() const override;

        /// Unpins and releases every packet the store holds. A release is a
        /// REQUEST: a dirty packet is written back before it goes, because these
        /// payloads are the save format. "Stop holding", not "throw away" --
        /// see the definition.
        void clear() override;

        // ── Beyond the interface ─────────────────────────────────────────────

        /**
         * @brief Writes every held packet through to disk.
         *
         * The save. Blocks, which is what RamStagingCache::flushAllDirty() is
         * for and why neither is on a tick path.
         *
         * @return Packets written.
         */
        uint32_t flush();

        /// The tick the cache is told about on the next insert. The store does
        /// not have a frame loop of its own; the editor hands it the same tick
        /// the waterfall runs on so the two agree about age.
        void setTick(uint64_t tick) { m_tick = tick; }

        WaterfallStoreStats stats() const;

        /// Packet indices held, ascending. For tests and the metrics panel.
        std::vector<uint32_t> heldPackets() const;

    private:
        /// What this store owns inside one packet.
        struct Held {
            PacketCoord coord{};

            /// Slots whose bytes came from THIS store. Not the container's own
            /// occupancy: a packet read off disk may carry chunks the bake
            /// produced, and releasing those is not the store's to do.
            uint64_t slots = 0;

            /// Bumped on every splice. RamStagingCache uses the generation to
            /// decide what a completed write-back actually made clean, so a
            /// constant one would mark a packet clean against a payload that
            /// had been rewritten since the write was issued.
            uint64_t generation = 0;
        };

        /// Resolves a macro index into the packet holding it. False when the
        /// chunk is outside the world the space was built for.
        bool locate(uint32_t macroIdx, uint32_t& outPacketIndex,
                    PacketCoord& outCoord, uint32_t& outSlot) const;

        RamStagingCache* m_ram = nullptr;
        PacketSpace      m_space;

        std::unordered_map<uint32_t, Held> m_held;

        uint64_t m_tick = 0;

        /// Scratch, reused so a splice on the encode path does not allocate two
        /// vectors per chunk. `m_extracted` is what get() returns a pointer to.
        mutable std::vector<uint8_t> m_extracted;
        std::vector<uint8_t>         m_retagged;
        std::vector<uint8_t>         m_merged;

        mutable WaterfallStoreStats m_counters;
    };

} // namespace compute::streaming
