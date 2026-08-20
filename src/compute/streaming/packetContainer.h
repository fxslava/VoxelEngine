/**
 * @file packetContainer.h
 * @brief Merging and splitting codec containers on the host, by slot.
 *
 * THE UNIT MISMATCH, RESOLVED IN BYTES RATHER THAN IN A REDESIGN
 *
 * DensityPager encodes ONE chunk at a time, because VoxelEncoder is not
 * reentrant (design.md R4). The waterfall stores and moves PACKETS -- 4x4x4 = 64
 * chunks in one container -- and its whole value is packet-granular I/O. Those
 * two facts have blocked the pager's store from being the waterfall for three
 * shifts, and the previously stated options were both bad: one packet per chunk
 * wastes 63/64 of every packet and defeats the tier, or the arena grows to hold
 * a whole packet and the debounce becomes per-packet, which is a redesign of the
 * edit path.
 *
 * There is a third option and this file is it. A container is a header, a table
 * of contents and a run of independent per-chunk data blocks. Nothing in a
 * block refers to any other block, or to its own position: seeds are chunk-local
 * voxel indices, masks and densities are per-payload, and the only absolute
 * number in the whole structure is `dataOffset`, which lives in the TOC. So two
 * containers can be merged by concatenating their blocks and recomputing the
 * offsets, with NO decode, NO re-encode and no device involvement at all.
 *
 * That makes the pager's granularity an implementation detail of the pager. It
 * keeps encoding one chunk at a time; each result is spliced into the packet's
 * container in host memory; the waterfall stores and moves whole packets. Both
 * sides get the unit they were designed for.
 *
 * ── WHAT MAKES IT POSSIBLE, AND WHAT WOULD BREAK IT ──────────────────────────
 *
 * The occupancy word in VoxelBitstreamHeader (added alongside this file). Before
 * it, a container's chunks were positional with nothing saying which cell of the
 * world each one belonged to, so "replace slot 17's chunk" was not a question
 * the format could answer. Now container index i is the i-th set bit of the
 * occupancy, and a splice is a merge of two sparse sets keyed by slot.
 *
 * Two properties of the format are load-bearing here and both are asserted:
 *
 *   1. A BLOCK'S LENGTH IS DERIVABLE FROM ITS TOC ENTRY. It is
 *      2*seedCount + 2*payloadCount + 4*volumeCount, laid out as seeds, masks,
 *      densities, volumes. If a section is ever added without a count in the
 *      TOC, splicing silently truncates every chunk it moves -- so the layout is
 *      spelled once, here, in blockBytes().
 *   2. EVERY BLOCK LENGTH IS EVEN, and so is header + TOC. Payloads are read as
 *      uint16 words on the device, so an odd offset anywhere would misalign
 *      every chunk after it.
 *
 * ── WHY IT IS DEVICE-FREE, AND WHY THAT IS DELIBERATE ────────────────────────
 *
 * Same discipline as packetSpace and densityArena: the part that is provable
 * rather than observable is separated from the part that needs a GPU. A splice
 * that pairs the right bytes with the wrong slot produces a world of real
 * geometry in the wrong cells -- the exact failure packetDecodePlan.h calls the
 * silent one -- and a test for it must not need a device to run.
 */

#pragma once

#include "compute/cuda/voxelCodec.h"
#include "compute/streaming/packetSpace.h"

#include <cstdint>
#include <vector>

namespace compute::streaming {

    /// Why a container could not be parsed, merged or split.
    ///
    /// Distinguished rather than collapsed into a bool because they mean
    /// different things about where the fault is: a bad tag is the wrong kind of
    /// bytes, a truncation is damage, and a slot conflict is the caller's own
    /// bookkeeping.
    enum class ContainerStatus : uint8_t {
        Ok = 0,
        TooShort,        ///< Smaller than a header, or than header + its own TOC.
        BadStreamTag,    ///< Not a WaveCA CA-format container at a version we read.
        CountMismatch,   ///< chunkCount disagrees with popcount(occupancy).
        BlockOutOfRange, ///< A TOC entry's block lies outside the payload.
        SlotOutOfRange,  ///< A slot past the 64 the occupancy word can address.
        NotPresent,      ///< The container does not hold the requested slot.

        /// Two containers in one operation declare different payload formats.
        /// Refused rather than resolved: one container carries one format for
        /// all its blocks, and a merged one could only be read correctly for
        /// half its slots. See containerFormat().
        FormatMismatch,
    };

    const char* toString(ContainerStatus status);

    /// One chunk's bytes, lifted out of a container and tagged with the slot it
    /// belongs to. A view, not a copy -- valid only while the container it came
    /// from is alive and unmodified.
    struct ContainerChunkView {
        uint32_t slot = 0;

        /// The chunk's data block. Everything the decoder reads for this chunk
        /// except the counts, which are below.
        const uint8_t* data = nullptr;
        size_t bytes = 0;

        uint16_t seedCount    = 0;
        uint16_t payloadCount = 0;
        uint32_t volumeCount  = 0;
        uint32_t volumeOffset = 0;   ///< From the start of `data`.
    };

    /**
     * @brief Reads a container's chunks, in ascending slot order.
     *
     * Every block is bounds-checked against @p bytes here, which is the only
     * place it can be: on the device a dataOffset is a pointer add with nothing
     * to compare against.
     *
     * @param out cleared first; one entry per chunk, in container order (which
     *        is ascending slot order -- see packetDecodePlan.h).
     */
    ContainerStatus readContainer(const uint8_t* container, size_t bytes,
                                  std::vector<ContainerChunkView>& out);

    /// The occupancy word a container declares, or 0 if it cannot be read.
    /// Cheap; does not walk the TOC.
    uint64_t containerOccupancy(const uint8_t* container, size_t bytes);

    /**
     * @brief Which payload format @p container declares, or 0 if it is not a
     *        container this build reads.
     *
     * `VOXEL_FORMAT_CA` for anything the encoder kernels produced and
     * `VOXEL_FORMAT_RAW` for the codec bypass. Every operation in this file is
     * format-blind -- the header, the TOC and the block length are identical --
     * so this exists for the one party that is not: a DECODE, which has to pick
     * between launching the decoder kernel and copying the bytes straight in.
     */
    uint32_t containerFormat(const uint8_t* container, size_t bytes);

    /**
     * @brief Builds a container holding exactly @p chunks, in slot order.
     *
     * The one emitter. Both the merge and the extract below go through it, so
     * there is a single place that knows how a container is laid out and a
     * single place to get the offsets wrong.
     *
     * @param chunks need not be sorted; duplicated slots are an error rather
     *        than a last-writer-wins, because a duplicate means two different
     *        payloads claim the same cell of the world and neither is more
     *        likely to be right.
     */
    ContainerStatus buildContainer(const std::vector<ContainerChunkView>& chunks,
                                   std::vector<uint8_t>& out,
                                   uint32_t format = compute::VOXEL_FORMAT_CA);

    /**
     * @brief Merges @p incoming into @p base, incoming winning on a shared slot.
     *
     * The operation the pager's store is built from: @p base is the packet's
     * current container and @p incoming is what one chunk's encode just
     * produced. Neither has to be full and neither has to be sorted; @p incoming
     * may hold any number of chunks, which is what lets a future batched encode
     * use the same call.
     *
     * NO DECODE AND NO RE-ENCODE. The bytes of every chunk that is not being
     * replaced are copied through unchanged, so a chunk's compressed form is
     * bit-identical however many times its packet is rewritten around it.
     *
     * @param base may be empty, which means "a packet with nothing in it yet" --
     *        the first edit in a region takes that path and it is not an error.
     */
    ContainerStatus mergeContainers(const uint8_t* base, size_t baseBytes,
                                    const uint8_t* incoming, size_t incomingBytes,
                                    std::vector<uint8_t>& out);

    /**
     * @brief Rewrites a ONE-CHUNK container to declare @p slot.
     *
     * THE JOINT BETWEEN THE PAGER AND THE TIERS, and the reason it is a named
     * operation rather than a line inside the store. VoxelEncoder is handed one
     * chunk and an occupancy of zero, which means "dense" -- so every container
     * the pager produces says slot 0, whatever cell of the world the chunk
     * actually came from. Merging that into a packet without retagging would put
     * every edit in the world into slot 0 of its packet: real geometry, in the
     * wrong cell, decoding without complaint.
     *
     * The alternative is to hand the slot down to encodeVolumetric(), which
     * would make DensityPager depend on packet space to encode one chunk. The
     * translation belongs to whoever is doing the storing.
     *
     * @return CountMismatch when the container holds anything other than
     *         exactly one chunk -- the caller is then not holding what it thinks
     *         it is, and picking a chunk to retag would be a guess.
     */
    ContainerStatus retagSingleChunk(const uint8_t* container, size_t bytes, uint32_t slot,
                                     std::vector<uint8_t>& out);

    /// Drops @p slot from @p container. NotPresent when it was not there, which
    /// callers may treat as success -- removing something absent leaves the
    /// container in the state they asked for.
    ContainerStatus removeChunk(const uint8_t* container, size_t bytes, uint32_t slot,
                                std::vector<uint8_t>& out);

    /**
     * @brief Lifts one slot out into a container of its own.
     *
     * The inverse of the merge, and what a decode of a single chunk out of a
     * packet needs: VoxelDecoder takes a container, so pulling one chunk back
     * means handing it a container with one chunk in it.
     *
     * The result's occupancy declares the ORIGINAL slot rather than slot 0. It
     * would be smaller and simpler to renumber, and it would also throw away
     * the one fact that says where these bytes belong -- which is the whole
     * reason the occupancy word exists.
     */
    ContainerStatus extractChunk(const uint8_t* container, size_t bytes, uint32_t slot,
                                 std::vector<uint8_t>& out);

    /// Bytes a chunk's data block occupies, from its counts. The format's layout
    /// in one expression; see the header note on why it lives in exactly one
    /// place.
    inline size_t containerBlockBytes(uint16_t seedCount, uint16_t payloadCount,
                                      uint32_t volumeCount) {
        return static_cast<size_t>(seedCount) * 2u
             + static_cast<size_t>(payloadCount) * 2u
             + static_cast<size_t>(volumeCount) * 4u;
    }

} // namespace compute::streaming
