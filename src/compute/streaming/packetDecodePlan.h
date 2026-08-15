/**
 * @file packetDecodePlan.h
 * @brief Turns a packet's opaque payload into "decode these chunks into these pages".
 *
 * THE ONE JOINT BETWEEN THE STREAMING TIERS AND THE CODEC
 *
 * The waterfall moves payloads and refuses to look inside them; the decoder
 * takes a batch container and an array of destination pages and refuses to know
 * where either came from. This is the twenty lines in between, and it is a
 * separate file because it is the only place where a mistake is *silent*:
 * everything either side of it fails loudly, but a decode plan that pairs the
 * right chunks with the wrong pages produces a world of real geometry in the
 * wrong cells, which reads as corrupt terrain rather than as a bad index.
 *
 * ── WHY NO CONTAINER IS SYNTHESISED ──────────────────────────────────────────
 *
 * virtualVoxelPaging/design.md 3.3.5 called for a host packer that gathered k
 * per-chunk payload slices into a freshly built header + TOC. That was written
 * against the per-chunk storage model of 3.1, which the packet model superseded
 * (see that document's 5). A packet's payload IS a codec batch container,
 * unmodified -- PacketBlobHeader's comment says so and encodePacketBlob() is
 * what makes it true -- so there is nothing to synthesise. What is left is the
 * part that was never the packer's: deciding which page each of the container's
 * chunks belongs in.
 *
 * ── THE ORDERING ARGUMENT, WHICH IS THE WHOLE CORRECTNESS PROOF ──────────────
 *
 * Three orders have to agree and they do, for reasons that are each written
 * down somewhere else:
 *
 *   1. The container stores chunk i at TOC entry i, i in [0, chunkCount).
 *   2. A packet stores only its NON-EMPTY chunks, and which ones those are is
 *      the occupancy word -- one bit per slot (voxelPacket.h).
 *   3. Slot order is macro order: y outer, z middle, x inner
 *      (PacketSpace::chunkSlotInPacket), which is the order the encoder was
 *      handed the chunks in.
 *
 * Therefore container index i is the i-th SET BIT of occupancy, counting from
 * bit 0. That single sentence is what this file implements, and
 * PacketDecodePlan tests are what keep it true if any of the three moves.
 *
 * Note the trap in it: container index is a rank among set bits, NOT a slot
 * number. They coincide exactly when occupancy is a prefix mask, which is the
 * common case (a full packet is ~0ull) and therefore the case that hides the
 * bug. The tests deliberately use sparse occupancy.
 */

#pragma once

#include "compute/streaming/packetSpace.h"

#include <cstdint>
#include <vector>

namespace compute::streaming {

    /// Marks a slot the caller has no page for. Distinct from page 0, which is
    /// a perfectly good page.
    static constexpr uint32_t kNoPage = 0xFFFFFFFFu;

    /**
     * @brief Why a payload could not be turned into a plan.
     *
     * Distinguished rather than collapsed into a bool for the same reason
     * BlobStatus is: they mean different things operationally. A bad tag is the
     * wrong kind of data, a count mismatch is an index that disagrees with the
     * payload, and an unresolved page is the caller's own bookkeeping being
     * incomplete -- only the last is recoverable by trying again later.
     */
    enum class DecodePlanStatus : uint8_t {
        Ok = 0,
        PayloadTooShort,     ///< Smaller than a header, or than header + its own TOC.
        BadStreamTag,        ///< Not a WaveCA CA-format container at a version we read.
        ChunkCountMismatch,  ///< The container's count disagrees with popcount(occupancy).
        TocOutOfRange,       ///< A TOC entry's data lies outside the payload.
        UnresolvedPage,      ///< No page was supplied for a chunk the packet carries.

        /// The container's OWN occupancy word disagrees with the caller's. Since
        /// version 2 the container says which slots it holds, so this is a
        /// direct contradiction between the index and the data rather than an
        /// inference from a count -- and it is the check that catches a packet
        /// index that has drifted from the blobs it points at.
        OccupancyMismatch,
    };

    const char* toString(DecodePlanStatus status);

    /**
     * @brief Validates @p payload as a batch container and orders the caller's
     *        pages to match it.
     *
     * Does not touch the device and does not copy the payload. The result is
     * fed straight to VoxelDecoder::decodeBatchAsync as its page-index array.
     *
     * @param occupancy    the packet's occupancy word: bit `slot` set when that
     *                     slot has a payload in the container. Cross-checked
     *                     against the container's own copy of the same word --
     *                     see OccupancyMismatch. The parameter is kept rather
     *                     than dropped in favour of the header because the two
     *                     come from different places (the packet index and the
     *                     blob), and the whole value of the header's copy is
     *                     that it can be compared with the index.
     * @param payload      the codec batch container -- what decodePacketBlob()
     *                     hands back, with the blob header already stripped.
     * @param payloadBytes its length. Every TOC offset is checked against this,
     *                     so a truncated payload is rejected here rather than
     *                     read past on the device.
     * @param pageForSlot  64 entries, indexed by SLOT (not by container index).
     *                     kNoPage for slots the caller has no page for; a slot
     *                     that is kNoPage but set in @p occupancy is an error,
     *                     because it would leave a chunk of the batch with
     *                     nowhere to land.
     * @param outPageIndices receives chunkCount entries in CONTAINER order,
     *                     cleared first. Ready to upload as the decoder's
     *                     `d_pageIndices`.
     */
    DecodePlanStatus buildPacketDecodePlan(uint64_t occupancy,
                                           const uint8_t* payload,
                                           size_t payloadBytes,
                                           const uint32_t pageForSlot[kChunksPerPacket],
                                           std::vector<uint32_t>& outPageIndices);

    /**
     * @brief The slot each container entry came from, in container order.
     *
     * The inverse view of the same bijection, for callers that have to attribute
     * a decoded chunk back to a world cell -- diagnostics, and the encode side
     * when a packet is rebuilt. Cheap enough to recompute rather than cache.
     */
    void packetSlotsInContainerOrder(uint64_t occupancy, std::vector<uint32_t>& outSlots);

} // namespace compute::streaming
