/**
 * @file voxelPacket.h
 * @brief The thing that moves between the tiers, and the states it moves through.
 *
 * A VoxelPacket is one 4x4x4 block of macro-chunks (packetSpace.h) together
 * with its COMPRESSED payload and wherever that payload currently lives. It is
 * the only unit the streaming system allocates, transfers, evicts or writes;
 * nothing below the coordinator ever addresses a single chunk.
 *
 * ── THE STATE MACHINE IS THE DESIGN ──────────────────────────────────────────
 *
 * Three tiers and two directions give eight states, and the value of writing
 * them out is that the in-flight ones are states rather than booleans hanging
 * off the resident ones. A packet that is being read off disk is not "unloaded
 * with a pending flag"; it is LoadingFromDisk, and the coordinator cannot
 * schedule a second read for it because Unloaded is the only state a read may
 * start from.
 *
 *      Unloaded ──request──► LoadingFromDisk ──io done──► InRam
 *         ▲                        │                       │  ▲
 *         │                        └──── failed ───────────┼──┘
 *         │                                                │
 *         │                        ┌──── upload ───────────┘
 *         │                        ▼
 *         │                 UploadingToVram ──xfer done──► InVram
 *         │                        ▲                          │
 *         │                        │                          │ evict
 *         │                     (cancel)                      ▼
 *         │                        └───────────────── EvictingToRam
 *         │                                                   │
 *         ├──── clean drop ◄── InRam ◄──── download done ──────┘
 *         │                     │
 *         └── write done ◄── WritingToDisk ◄── dirty drop ─────┘
 *
 * isLegalTransition() encodes exactly that graph and nothing else. It is not
 * decoration: the cascade test in Phase 4 asserts every transition a packet
 * makes as the camera passes it, and an illegal one is how a packet ends up
 * uploaded from a RAM buffer that a write-back already freed.
 *
 * ── DIRTY, AND WHY IT SURVIVES EVICTION ──────────────────────────────────────
 *
 * A packet is dirty when its payload differs from what is on disk. That is the
 * only bit deciding whether eviction costs a write, and it is the reason the
 * outbound path has two exits: a clean packet is simply dropped, a dirty one
 * goes through WritingToDisk first. Getting it wrong in the safe direction
 * costs I/O; getting it wrong in the other direction silently discards user
 * edits, which is why setDirty() is one-way until a write completes.
 */

#pragma once

#include "compute/streaming/packetSpace.h"

#include <cstdint>
#include <vector>

namespace compute::streaming {

    /// Where a packet is, including the two "in transit" states. See the ASCII
    /// diagram above -- the enum and that diagram are one artefact.
    enum class PacketState : uint8_t {
        Unloaded = 0,     ///< Tier 3 only. Nothing in RAM, nothing in VRAM.
        LoadingFromDisk,  ///< A worker thread owns a read for it.
        InRam,            ///< Tier 2 resident. Payload is in the staging cache.
        UploadingToVram,  ///< A GPU transfer is in flight; RAM copy is pinned.
        InVram,           ///< Tier 1 resident. Payload is in the GPU pool.
        EvictingToRam,    ///< A device-to-host transfer is in flight.
        WritingToDisk,    ///< A worker thread owns a write-back for it.
        Failed,           ///< I/O or transfer error. Retryable back to Unloaded.

        Count
    };

    const char* toString(PacketState state);

    /**
     * @brief True if @p to may follow @p from.
     *
     * The whole legal graph, in one table. Self-transitions are legal: a tick
     * that re-affirms a state must not be a violation, or every no-op update
     * would trip the assertion.
     */
    bool isLegalTransition(PacketState from, PacketState to);

    /// True for the states in which a worker thread or the GPU owns part of the
    /// packet. Nothing may free a payload, retarget a VRAM slot or destroy the
    /// packet while this is true.
    bool isInFlight(PacketState state);

    /// True when a usable compressed payload exists in host memory.
    bool hasRamResidency(PacketState state);

    /// True when a usable compressed payload exists in device memory.
    bool hasVramResidency(PacketState state);

    // ── Per-tier residency, and how the two compose ──────────────────────────
    //
    // PacketState is what the world sees, and there is exactly one of it per
    // packet. But no single component owns it: the RAM tier knows about host
    // memory and disk, the VRAM tier knows about device memory, and neither can
    // see the other. So each tracks its OWN residency in its own vocabulary and
    // the coordinator composes the two into the state above.
    //
    // The alternative -- one shared PacketState written by both tiers -- was
    // tried on paper and is worse in a specific way: every transition would
    // need to know what the other tier was doing in order not to clobber it,
    // which is the same coupling the tier split exists to avoid.

    /// What the RAM staging cache knows about a packet.
    enum class RamStage : uint8_t {
        Absent = 0,  ///< No host payload, nothing queued.
        Reading,     ///< A disk read is in flight.
        Resident,    ///< The payload is in the staging cache.
        Writing,     ///< A write-back is in flight; the payload is its source.
        Failed,      ///< The last read or write failed.
    };

    /// What the VRAM manager knows about a packet.
    enum class VramStage : uint8_t {
        Absent = 0,
        Uploading,    ///< Host-to-device transfer in flight.
        Resident,     ///< The payload is in the GPU pool.
        Downloading,  ///< Device-to-host transfer in flight.
        Failed,
    };

    const char* toString(RamStage stage);
    const char* toString(VramStage stage);

    /**
     * @brief The single PacketState the two tiers add up to.
     *
     * THE HIGHER TIER WINS. A packet that is in VRAM is InVram whatever the RAM
     * cache still holds for it, because the coordinator's decisions are about
     * the finest tier the packet has reached. The RAM copy of an InVram packet
     * is a cache of a cache and is free to be dropped.
     */
    PacketState composeState(RamStage ram, VramStage vram);

    // ── The on-disk container ────────────────────────────────────────────────

    /**
     * @brief What precedes a packet's payload on disk.
     *
     * Deliberately NOT the codec's own VoxelBitstreamHeader. That header
     * describes a batch of chunks and says nothing about which cells of the
     * world grid they are, because inside the encoder that is the caller's
     * problem. On disk it is not: a packet blob has to be self-identifying, or a
     * file read against a stale index deserialises another packet's chunks into
     * this packet's cells and the result looks like corrupt terrain rather than
     * a bad read. The codec container follows this one, byte for byte
     * unmodified.
     */
#pragma pack(push, 1)
    struct PacketBlobHeader {
        uint32_t magic;         ///< kPacketBlobMagic.
        uint32_t version;       ///< kPacketBlobVersion.
        // occupancy sits at offset 8 rather than after the coordinate, so it is
        // naturally aligned despite the packing pragma. The trailing pad brings
        // the header to 48 bytes, which keeps the codec container that follows
        // 8-byte aligned inside any blob that is itself aligned.
        uint64_t occupancy;     ///< Bit per chunk slot that has a payload.
        int32_t  px, py, pz;    ///< The packet's grid coordinate.
        uint32_t chunkCount;    ///< popcount(occupancy), stored so a reader can size before scanning.
        uint32_t payloadBytes;  ///< Bytes of codec container that follow.
        uint32_t payloadHash;   ///< FNV-1a over those bytes.
        uint32_t reserved[2];   ///< Zero.
    };
#pragma pack(pop)

    static_assert(sizeof(PacketBlobHeader) == 48, "packet blob header must stay 48 bytes");

    /// 'V','P','K','T'.
    constexpr uint32_t kPacketBlobMagic   = 0x544B5056u;
    constexpr uint32_t kPacketBlobVersion = 1;

    /// FNV-1a, 32-bit. Not a security hash -- it exists so a truncated or
    /// torn read is reported as such instead of being decoded into geometry.
    uint32_t packetHash(const void* data, size_t bytes);

    /**
     * @brief Wraps @p payload in a header and appends the whole blob to @p out.
     * @return Bytes appended.
     */
    size_t encodePacketBlob(const PacketCoord& coord, uint64_t occupancy,
                            const uint8_t* payload, size_t payloadBytes,
                            std::vector<uint8_t>& out);

    /// What decodePacketBlob() rejected a blob for. Distinguished rather than
    /// collapsed into a bool because the three mean different things
    /// operationally: a bad magic is the wrong file, a bad version is an old
    /// one, and a bad hash is a damaged one.
    enum class BlobStatus : uint8_t {
        Ok = 0,
        TooShort,
        BadMagic,
        BadVersion,
        SizeMismatch,
        HashMismatch,
    };

    const char* toString(BlobStatus status);

    /**
     * @brief Validates a blob and hands back a view of its payload.
     *
     * @param outPayload  Set to the payload's offset within @p blob.
     * @param outHeader   Set to the parsed header on success; untouched otherwise.
     * @return Ok, or the reason the blob was refused. NOTHING is written to the
     *         outputs unless the return is Ok -- a partially-parsed blob must
     *         not leave a plausible coordinate behind for a caller that skipped
     *         the check.
     */
    BlobStatus decodePacketBlob(const uint8_t* blob, size_t blobBytes,
                                PacketBlobHeader& outHeader, size_t& outPayloadOffset);

    // ── The packet ───────────────────────────────────────────────────────────

    /// A packet's slot in the VRAM pool. Byte offsets, because the payload is
    /// an opaque bitstream rather than an array of anything.
    struct VramSlot {
        uint64_t offset   = 0;
        uint32_t bytes    = 0;   ///< Payload bytes actually written.
        uint32_t capacity = 0;   ///< Bytes the slot reserves. >= bytes.

        bool valid() const { return capacity != 0; }
    };

    /**
     * @brief One packet's residency record.
     *
     * Owned by the coordinator, one per packet the world has ever touched.
     * Packets that have never left Unloaded are not materialised at all -- a
     * 32x5x32 packet grid is 5,120 records and that is small, but a larger
     * authored world is not, and the record only exists once something has
     * asked for the packet.
     *
     * IT HOLDS NO BYTES, deliberately. The payload lives in exactly one place
     * per tier -- RamStagingCache for host memory, VramPacketManager for device
     * memory -- and a copy of it here would be a third owner with no rule
     * saying which of the three is right. What this record holds is where the
     * bytes ARE, and how badly the packet is wanted.
     */
    struct VoxelPacket {
        PacketCoord coord{};
        uint32_t    index = kInvalidPacketIndex;

        PacketState state = PacketState::Unloaded;

        /// Bit per chunk slot that has geometry. A packet whose occupancy is
        /// zero is legitimately empty -- all air -- and is stored as a
        /// zero-length payload rather than not stored, so the streamer can tell
        /// "known empty" from "not yet read".
        uint64_t occupancy = 0;

        /// Where the payload lives in the GPU pool, when it is there.
        VramSlot vram{};

        /// Bumped by every edit that touches one of the packet's chunks. A
        /// transfer that completes carrying an older generation is discarded
        /// rather than published -- the same rule the bake pipeline runs on.
        uint64_t generation = 0;

        /// Generation the on-disk copy was written from. dirty() is the
        /// comparison, so a write-back that lands makes the packet clean
        /// without a second flag to keep in step.
        uint64_t diskGeneration = 0;

        /// Streaming tick this packet was last inside the prefetch radius.
        /// The LRU key.
        uint64_t lastTouchTick = 0;

        /// Metres from the camera at the last tick that saw it. The
        /// distance half of the eviction rank.
        float lastDistance = 0.0f;

        /// Non-zero while something outside the streamer needs the payload
        /// where it is -- a bake reading it, an encode writing it. Pinned
        /// packets are never evicted and never fail an eviction pass; they are
        /// skipped, which is what stops an editing session from fighting the
        /// residency policy.
        uint32_t pins = 0;

        /// Payload bytes the packet last reported, for the metrics readout.
        size_t payloadBytes = 0;

        /**
         * @brief The DEVICE copy is newer than the host one.
         *
         * Set by whatever encodes a fresh bitstream straight into VRAM. It is
         * the single bit deciding whether demoting this packet costs a PCIe
         * read-back or is free -- see isLegalTransition()'s InVram case. False
         * for every packet that only ever travelled inbound, which is most of
         * them, which is why the clean demotion is the one worth optimising.
         */
        bool vramDirty = false;

        /// Whether the streamer currently wants this packet in each tier. Held
        /// on the record rather than recomputed, so the outbound pass does not
        /// have to redo the radius test the inbound pass already did.
        bool wantRam  = false;
        bool wantVram = false;

        /// Set after a failed read. The packet is not retried until the tick
        /// counter passes it. Without a backoff, a damaged file inside the
        /// streaming radius is re-read every second or third tick for as long
        /// as the camera stands near it, and the retries crowd out the reads
        /// that would succeed.
        uint64_t retryAfterTick = 0;

        bool dirty() const { return generation != diskGeneration; }
        bool pinned() const { return pins != 0; }

        uint32_t chunkCount() const;
    };

    /// popcount, without <bit> (this codebase is C++17).
    uint32_t popcount64(uint64_t v);

} // namespace compute::streaming
