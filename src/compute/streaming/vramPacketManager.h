/**
 * @file vramPacketManager.h
 * @brief Tier 1. Compressed packets resident in GPU memory, and the queue that
 *        gets them there and back.
 *
 * ── WHY COMPRESSED PACKETS LIVE IN VRAM AT ALL ───────────────────────────────
 *
 * docs/virtualVoxelPaging/design.md §3.1 puts the bitstream authority in host
 * RAM and calls a VRAM hot ring "a worthwhile later optimisation, not a
 * starting requirement". This is that ring, and the reason it earns its place
 * is the decode: mega_cellular_decoder_kernel_256 reads its input from device
 * memory, so a packet that is only in RAM costs a PCIe hop on the critical path
 * of every chunk materialisation. Holding the packets the camera is standing in
 * on the device means the decode is a launch and nothing else.
 *
 * What is NOT here is any decoding. This tier moves opaque bytes; what they
 * mean is the codec's business. That is what lets the whole thing be tested
 * with a byte pattern instead of a terrain.
 *
 * ── THE ALLOCATOR IS THE MESH POOL'S, WITH A DIFFERENT ELEMENT ───────────────
 *
 * MeshBlockAllocator counts ELEMENTS, not vertices -- its header says so, and
 * the paging design document says the same about reusing it for the cached
 * Cubes representation. Here an element is a 64-byte granule, so its 45-class
 * 1.25x table spans 4 KiB to 8 MiB of packet payload, which brackets the real
 * range comfortably (a 64-chunk packet is ~178 KiB at the measured 11.76x
 * ratio). Reusing it buys the segregated free lists, the measured 1.09x
 * internal fragmentation and seven existing unit tests; writing a second
 * allocator would buy a second set of the same bugs.
 *
 * The floor costs something and it is worth stating: a packet smaller than
 * 4 KiB still occupies 4 KiB. Empty packets are never uploaded at all, so the
 * waste is bounded by the number of nearly-empty packets in the ring.
 *
 * ── SYNCHRONISATION: EVENTS, NEVER A STREAM SYNC ─────────────────────────────
 *
 * Every transfer goes on a dedicated non-blocking stream and records a CUevent.
 * update() polls those events with cuEventQuery and does nothing else. There is
 * no cuStreamSynchronize anywhere in this file, and there must not be: this is
 * the same discipline VoxelStreamer documents and VoxelBakePipeline inherits,
 * and it is the whole reason the editor thread does not stall.
 *
 * The source of an upload and the destination of a download are PINNED staging
 * slots, not the caller's memory. Two consequences worth being explicit about:
 *
 *   1. beginUpload() copies the payload into pinned memory before returning, so
 *      the caller's buffer is free the moment the call ends. That memcpy is the
 *      one synchronous cost in the path and it is ~18 us for a 178 KiB packet.
 *   2. A transfer holds its staging slot until its event fires. Slots are the
 *      real limit on concurrency, which is why maxUploadsInFlight and
 *      maxDownloadsInFlight together must not exceed the slot count -- the
 *      constructor enforces it rather than trusting the configuration.
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/memory/meshBlockAllocator.h"
#include "compute/streaming/packetSpace.h"
#include "compute/streaming/voxelPacket.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::streaming {

    /// Bytes per allocator element. 64 both because it is a natural alignment
    /// for a device copy and because it puts the 45-class table's range where
    /// packet payloads actually are -- see the header.
    static constexpr uint32_t kVramGranuleBytes = 64;

    struct VramPacketConfig {
        /**
         * @brief Device bytes the compressed ring may occupy.
         *
         * The default is 96 MiB. At the measured 11.76x codec ratio a 64-chunk
         * packet is ~178 KiB, so this is roughly 550 packets -- 35,000
         * macro-chunks, which is comfortably more than the near band and a
         * rounding error against the 1.14 GiB of resident density the paging
         * design frees. It is deliberately an order of magnitude smaller than
         * the RAM tier: this is a hot ring, not the authority.
         */
        size_t poolBytes = 96ull * 1024 * 1024;

        /// Pinned staging slots. Each is stagingSlotBytes, so the pinned
        /// footprint is the product -- pinned memory is not swappable and a
        /// generous ring here is charged against the whole machine.
        uint32_t stagingSlots     = 8;
        size_t   stagingSlotBytes = 512ull * 1024;

        /// Transfers of each direction that may be outstanding. Their sum must
        /// not exceed stagingSlots; initialize() clamps and warns rather than
        /// deadlocking on a slot that will never come free.
        uint32_t maxUploadsInFlight   = 5;
        uint32_t maxDownloadsInFlight = 3;
    };

    struct VramPacketStats {
        uint32_t residentPackets   = 0;
        uint32_t uploadsInFlight   = 0;
        uint32_t downloadsInFlight = 0;
        uint32_t stagingSlotsFree  = 0;

        size_t bytesResident = 0;   ///< Payload bytes actually held.
        size_t bytesReserved = 0;   ///< Including size-class rounding.
        size_t bytesPool     = 0;

        uint64_t uploadsCompleted   = 0;
        uint64_t downloadsCompleted = 0;
        uint64_t uploadBytes        = 0;
        uint64_t downloadBytes      = 0;
        uint64_t allocFailures      = 0;  ///< Pool full. The governor owes an eviction.
        uint64_t stagingStalls      = 0;  ///< No staging slot free. Back-pressure, not an error.
        uint64_t evictions          = 0;

        float utilisation() const {
            return bytesPool ? static_cast<float>(bytesReserved) / static_cast<float>(bytesPool) : 0.0f;
        }
    };

    /// A finished transfer, as the coordinator sees it.
    struct VramTransferResult {
        uint32_t    packetIndex = kInvalidPacketIndex;
        uint64_t    generation  = 0;
        PacketCoord coord{};
        uint64_t    occupancy = 0;

        bool upload = true;
        bool ok     = false;

        /// Download only: the bytes that came back off the device.
        std::vector<uint8_t> payload;
    };

    /// What beginUpload() decided. Distinguished so the coordinator can tell
    /// "try again next tick" from "this will never work".
    enum class VramAdmit : uint8_t {
        Started = 0,
        AlreadyResident,
        AlreadyInFlight,
        NoStagingSlot,   ///< Back-pressure. Retry next tick.
        PoolFull,        ///< Evict something first.
        TooLarge,        ///< Bigger than a staging slot. Never going to fit.
        NotReady,
    };

    const char* toString(VramAdmit admit);

    /**
     * @brief What the coordinator needs from Tier 1, and nothing more.
     *
     * The interface exists for one reason and it is a good one: the waterfall
     * coordinator's job is a cascade of state transitions, which is pure logic,
     * and pinning that logic to a CUDA device would mean the only test of the
     * cascade needs a GPU. With this seam the cascade suite runs a mock tier
     * with a deterministic, controllable transfer latency -- so a completion
     * that lands one tick early or late is reproducible instead of being a
     * property of whichever card the runner has.
     *
     * The virtual dispatch costs one indirect call per packet per tick, against
     * a PCIe transfer. It is not a hot path in any sense that matters.
     */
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

        // ── Inbound ──────────────────────────────────────────────────────────

        /**
         * @brief Starts a host-to-device transfer of @p payload.
         *
         * Copies @p payload into a pinned staging slot before returning, so the
         * caller's buffer is free immediately -- the RAM tier does not have to
         * hold a pin for the duration of the transfer, only for this call.
         *
         * @return Started, or the reason it did not start. Only PoolFull asks
         *         the caller to do something; NoStagingSlot is back-pressure and
         *         resolves itself on a later tick.
         */
        VramAdmit beginUpload(uint32_t packetIndex, const PacketCoord& coord, uint64_t occupancy,
                              const uint8_t* payload, size_t bytes, uint64_t generation) override;

        // ── Outbound ─────────────────────────────────────────────────────────

        /**
         * @brief Starts a device-to-host transfer, after which the packet's
         *        block is freed.
         *
         * The dirty half of eviction. A packet whose device copy is identical to
         * the host one does not need this -- use evict() and save the PCIe
         * traffic entirely.
         *
         * @return false if the packet is not resident, or no staging slot is
         *         free (retry next tick).
         */
        bool beginDownload(uint32_t packetIndex) override;

        /**
         * @brief Drops a resident packet without reading it back.
         *
         * For a packet whose payload is already correct in RAM or on disk.
         * SAFE ONLY WHEN NOTHING IS READING THE BLOCK: the freed range is
         * immediately available to the next upload, and a decode launched two
         * ticks ago still holds its address. The coordinator's rule is that a
         * packet is only evicted once nothing has referenced it this frame; a
         * kernel that reads packet memory must take a pin.
         *
         * @return false if the packet is not resident or has a transfer in flight.
         */
        bool evict(uint32_t packetIndex) override;

        // ── The tick ─────────────────────────────────────────────────────────

        /**
         * @brief Polls every in-flight transfer and reports the finished ones.
         *
         * cuEventQuery only. Never blocks, never synchronises a stream, and does
         * not care how long a transfer has been outstanding.
         *
         * @param out Appended with one result per completed transfer. Download
         *        results carry the payload; upload results carry only the
         *        identity, so the coordinator can publish the state change.
         */
        void update(std::vector<VramTransferResult>& out) override;

        /**
         * @brief Blocks until every transfer has landed, then reports them.
         *
         * TEARDOWN AND TESTS ONLY. This is the one method here that
         * synchronises, and it exists so destroy() cannot free a staging slot
         * the device is still writing into.
         */
        void drain(std::vector<VramTransferResult>& out) override;

        // ── Queries ──────────────────────────────────────────────────────────

        VramStage stageOf(uint32_t packetIndex) const override;

        /// Where a resident packet's payload is on the device, or an invalid
        /// slot. What a decode launch takes as its input pointer.
        VramSlot slotOf(uint32_t packetIndex) const;

        /// Device address of a resident packet's payload, or 0.
        CUdeviceptr addressOf(uint32_t packetIndex) const;

        bool isResident(uint32_t packetIndex) const;

        /// Resident packet indices, ascending.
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

        /// The compressed ring. A plain device allocation, not a shared DX12
        /// buffer: nothing in the rasteriser reads a bitstream, so importing one
        /// would buy an interop dependency and no capability.
        CUdeviceptr m_dPool = 0;

        /// Pinned staging. One allocation carved into stagingSlots slots, so
        /// there is one cuMemAllocHost rather than one per slot.
        void*    m_hStaging = nullptr;
        std::vector<uint32_t> m_freeStagingSlots;

        CUstream m_stream = nullptr;

        memory::MeshBlockAllocator m_allocator;

        std::unordered_map<uint32_t, Resident> m_resident;
        std::vector<Transfer> m_inFlight;

        /// Events are recycled rather than created per transfer: cuEventCreate
        /// is a driver allocation and a streaming session performs thousands of
        /// transfers a minute.
        std::vector<CUevent> m_eventPool;

        uint32_t m_uploadsInFlight   = 0;
        uint32_t m_downloadsInFlight = 0;

        VramPacketStats m_counters;
    };

} // namespace compute::streaming
