#include "support/test_utils.h"
#include "support/sector_collector.h"

#include "compute/cuda/voxelCodec.h"
#include "compute/streaming/packetContainer.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/gpuBitstreamCache.h"
#include "compute/svo/offlineVoxelizer.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/sectorSpace.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizeTask.h"

#include <chrono>
#include <cstdint>
#include <map>
#include <thread>
#include <vector>

using namespace compute::svo;
using namespace DirectX;

namespace {
    // Deliberate, and not zero: a decoder that writes air and a decoder that writes nothing
    // are the two outcomes this suite has to tell apart.
    constexpr uint8_t kPoison = 0xAB;

    uint32_t popcount64(uint64_t v) {
        uint32_t n = 0;
        while (v) { v &= (v - 1ull); ++n; }
        return n;
    }
}

// ===========================================================================
// THE RING, device-free enough to reason about: it only ever needs a context.
// ===========================================================================
class GpuBitstreamCacheTest : public test_utils::VoxelCodecTestBase {
protected:
    GpuBitstreamCache cache;
    CUstream stream = nullptr;

    // Small on purpose. The ring's whole policy is what happens when it wraps, and a
    // realistically sized one would never wrap inside a test.
    static constexpr size_t kRing = 1ull << 20;   // 1 MiB

    void bringUp() {
        GpuBitstreamCacheConfig config;
        config.bytes = kRing;
        ASSERT_TRUE(cache.initialize(cuda, config));
        stream = cuda->getMainStream();
    }

    void TearDown() override {
        cache.destroy();
        VoxelCodecTestBase::TearDown();
    }

    // Pinned, because upload() documents that its source must be page-locked.
    struct Pinned {
        uint8_t* p = nullptr;
        explicit Pinned(size_t bytes) { cuMemAllocHost(reinterpret_cast<void**>(&p), bytes); }
        ~Pinned() { if (p) cuMemFreeHost(p); }
    };
};

TEST_F(GpuBitstreamCacheTest, ASectorUploadedOnceIsFoundAgainWithoutASecondUpload) {
    bringUp();

    Pinned src(4096);
    ASSERT_NE(src.p, nullptr);
    for (size_t i = 0; i < 4096; ++i) src.p[i] = uint8_t(i);

    const CUdeviceptr first = cache.upload(0x1001, src.p, 4096, 7, stream);
    ASSERT_NE(first, 0u) << "the ring refused a container far smaller than itself";

    size_t bytes = 0;
    uint32_t chunks = 0;
    const CUdeviceptr found = cache.find(0x1001, bytes, chunks);

    EXPECT_EQ(found, first) << "a resident container must be handed back at the same address; "
                               "a different one would decode from bytes nobody wrote";
    EXPECT_EQ(bytes, 4096u);
    EXPECT_EQ(chunks, 7u) << "the chunk count is the decoder's launch width and cannot be "
                             "recovered from VRAM without a sync, so the ring has to keep it";

    EXPECT_EQ(cache.snapshot().uploads, 1u);
}

TEST_F(GpuBitstreamCacheTest, AKeyTheRingHasNeverSeenIsNotFound) {
    bringUp();

    size_t bytes = 0;
    uint32_t chunks = 0;
    EXPECT_EQ(cache.find(0xDEAD, bytes, chunks), 0u);
    EXPECT_EQ(bytes, 0u);
}

TEST_F(GpuBitstreamCacheTest, WrappingRetiresExactlyTheEntriesTheCursorPassedAndNoOthers) {
    bringUp();

    // Eight entries of an eighth of the ring each: the ninth must evict exactly the first.
    const size_t each = kRing / 8;
    Pinned src(each);
    ASSERT_NE(src.p, nullptr);

    for (uint32_t i = 0; i < 8; ++i) {
        ASSERT_NE(cache.upload(0x100 + i, src.p, each, 1, stream), 0u) << "upload " << i;
    }

    size_t bytes = 0; uint32_t chunks = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        EXPECT_NE(cache.find(0x100 + i, bytes, chunks), 0u)
            << "entry " << i << " was dropped while the ring still had room for it";
    }
    EXPECT_EQ(cache.snapshot().liveEntries, 8u);

    ASSERT_NE(cache.upload(0x200, src.p, each, 1, stream), 0u);

    EXPECT_EQ(cache.find(0x100, bytes, chunks), 0u)
        << "the oldest entry's bytes were overwritten and it must not still be findable";
    for (uint32_t i = 1; i < 8; ++i) {
        EXPECT_NE(cache.find(0x100 + i, bytes, chunks), 0u)
            << "entry " << i << " was retired though the cursor had not reached it -- the ring "
               "is evicting by count rather than by position";
    }
    EXPECT_NE(cache.find(0x200, bytes, chunks), 0u);

    EXPECT_EQ(cache.snapshot().evictions, 1u);
    EXPECT_EQ(cache.snapshot().liveEntries, 8u);
}

TEST_F(GpuBitstreamCacheTest, AContainerLargerThanTheWholeRingIsRefusedRatherThanTruncated) {
    bringUp();

    Pinned src(kRing * 2);
    ASSERT_NE(src.p, nullptr);

    EXPECT_EQ(cache.upload(0x300, src.p, kRing * 2, 64, stream), 0u);
    EXPECT_EQ(cache.snapshot().refusals, 1u);

    size_t bytes = 0; uint32_t chunks = 0;
    EXPECT_EQ(cache.find(0x300, bytes, chunks), 0u)
        << "a refused upload must leave no record; finding one would hand the decoder an "
           "address the ring never wrote";
}

TEST_F(GpuBitstreamCacheTest, ReUploadingAKeyReplacesItRatherThanShadowingTheOldBytes) {
    bringUp();

    Pinned src(4096);
    ASSERT_NE(src.p, nullptr);

    const CUdeviceptr first = cache.upload(0x400, src.p, 4096, 3, stream);
    const CUdeviceptr again = cache.upload(0x400, src.p, 2048, 5, stream);

    ASSERT_NE(first, 0u);
    ASSERT_NE(again, 0u);
    EXPECT_NE(first, again) << "a re-upload takes a fresh region; reusing the old one would "
                               "overwrite bytes a queued decode may still be reading";

    size_t bytes = 0; uint32_t chunks = 0;
    EXPECT_EQ(cache.find(0x400, bytes, chunks), again);
    EXPECT_EQ(bytes, 2048u) << "find() must describe the NEWEST upload of a key";
    EXPECT_EQ(chunks, 5u);
    EXPECT_EQ(cache.snapshot().liveEntries, 1u);
}

TEST_F(GpuBitstreamCacheTest, InvalidateHidesAKeyWithoutDisturbingItsNeighbours) {
    bringUp();

    Pinned src(4096);
    ASSERT_NE(src.p, nullptr);

    cache.upload(0x501, src.p, 4096, 1, stream);
    cache.upload(0x502, src.p, 4096, 1, stream);
    cache.invalidate(0x501);

    size_t bytes = 0; uint32_t chunks = 0;
    EXPECT_EQ(cache.find(0x501, bytes, chunks), 0u);
    EXPECT_NE(cache.find(0x502, bytes, chunks), 0u);
}

// ===========================================================================
// THE SKIP MASK, against real encoder output.
//
// This is the half the engine's own fixtures do not reach: on every scene measured so far
// a sector fault takes ALL of its siblings, so `taken == occupancy` and the mask is
// all-ones. The path that trims is therefore only exercised here.
// ===========================================================================
class SectorDecodeMaskTest : public test_utils::VoxelCodecTestBase {
protected:
    static constexpr uint32_t kGrid = 8;

    SvoManager       svo;
    OfflineVoxelizer voxelizer;
    SectorDecoder    decoder;

    CUdeviceptr dPool  = 0;
    CUstream    stream = nullptr;

    test_utils::SectorCollector collected;

    static SvoWorldConfig world() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { float(kGrid) * 32.0f, float(kGrid) * 32.0f, float(kGrid) * 32.0f };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
        return cfg;
    }

    void bringUp() {
        ASSERT_TRUE(svo.initialize(cuda, 64, world()));
        ASSERT_TRUE(voxelizer.initialize(cuda, &svo));
        ASSERT_TRUE(decoder.initialize(cuda));

        stream = cuda->getMainStream();
        ASSERT_EQ(cuMemAlloc(&dPool, size_t(kPagesPerSector) * SVO_PAGE_VOXELS), CUDA_SUCCESS);
    }

    void TearDown() override {
        if (dPool) { cuMemFree(dPool); dPool = 0; }
        decoder.destroy();
        voxelizer.destroy();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    float band() const { return kDensityBandVoxels * world().getVoxelSizeX(); }

    // A sphere is enough: it fills a sector with chunks that differ from one another, which
    // is what makes "the right chunk landed in the right page" a real assertion.
    bool bake(uint64_t layerUuid, const CsgTree& tree) {
        VoxelizeTask task;

        VoxelizeTaskDesc desc;
        desc.layerUuid  = layerUuid;
        desc.bounds     = tree.influenceBounds(layerUuid);
        desc.maxLod     = SVO_MAX_LODS;
        desc.bandMetres = band();
        desc.storage    = VoxelStorageMode::Compressed;
        desc.sink       = collected.sink();

        if (!task.start(cuda, &voxelizer, tree, desc)) return false;

        OfflineVoxelizeResult result;
        while (!task.poll(result)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return true;
    }

    const test_utils::CollectedSector* fullestSector() const {
        const test_utils::CollectedSector* best = nullptr;
        uint32_t bestCount = 0;

        for (const test_utils::CollectedSector& sector : collected.sectors()) {
            const uint32_t chunks = popcount64(sector.occupancy);
            if (chunks > bestCount) { bestCount = chunks; best = &sector; }
        }
        return bestCount >= 4 ? best : nullptr;
    }

    std::vector<uint8_t> page(uint32_t index) {
        std::vector<uint8_t> out(SVO_PAGE_VOXELS);
        cuMemcpyDtoH(out.data(), dPool + size_t(index) * SVO_PAGE_VOXELS, SVO_PAGE_VOXELS);
        return out;
    }

    void poisonPool() {
        ASSERT_EQ(cuMemsetD8(dPool, kPoison, size_t(kPagesPerSector) * SVO_PAGE_VOXELS),
                  CUDA_SUCCESS);
    }
};

TEST_F(SectorDecodeMaskTest, AMaskedDecodeWritesTheKeptChunksAndLeavesEveryOtherPagePoisoned) {
    bringUp();

    CsgTree tree;
    {
        entt::registry registry;
        const entt::entity entity = registry.create();
        registry.emplace<core::UUIDComponent>(entity, core::UUIDComponent{ 0x3001 });
        registry.emplace<core::NameComponent>(entity, core::NameComponent{ "sphere" });
        registry.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});
        registry.emplace<core::transform>(entity, core::transform{});
        registry.get<core::transform>(entity).position = { 128.0f, 128.0f, 128.0f };

        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Sphere });

        core::VoxelSphereComponent sphere;
        sphere.radius = 90.0f;
        registry.emplace<core::VoxelSphereComponent>(entity, sphere);

        CsgTreeContext context;
        context.bandMetres = band();
        tree.rebuild(registry, context);

        ASSERT_TRUE(bake(registry.get<core::UUIDComponent>(entity).value, tree));
    }

    const test_utils::CollectedSector* sector = fullestSector();
    ASSERT_NE(sector, nullptr) << "the bake produced no sector with 4+ chunks, so there is "
                                  "nothing here a mask could meaningfully skip";

    const uint32_t chunks = popcount64(sector->occupancy);

    // ---- ground truth: decode every chunk into page i ----------------------
    poisonPool();

    std::vector<uint32_t> all(chunks);
    for (uint32_t i = 0; i < chunks; ++i) all[i] = i;

    ASSERT_TRUE(decoder.decode(sector->container.data(), sector->container.size(),
                               dPool, all.data(), chunks, stream));
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    std::vector<std::vector<uint8_t>> whole(chunks);
    for (uint32_t i = 0; i < chunks; ++i) whole[i] = page(i);

    // ---- now keep only the odd TOC entries --------------------------------
    uint64_t mask = 0;
    std::vector<uint32_t> keptToc;
    for (uint32_t t = 0; t < chunks; ++t) {
        if ((t % 2u) == 1u) { mask |= (1ull << t); keptToc.push_back(t); }
    }
    ASSERT_FALSE(keptToc.empty());

    poisonPool();

    // Destinations are deliberately NOT the TOC index: page_indices is dense over the bits
    // the mask kept, so chunk keptToc[i] must land in page i. Anything indexing by TOC
    // position instead would scatter them.
    std::vector<uint32_t> destinations(keptToc.size());
    for (uint32_t i = 0; i < destinations.size(); ++i) destinations[i] = i;

    SectorDecodeRequest request;
    request.hostContainer   = sector->container.data();
    request.bytes           = sector->container.size();
    request.chunkMask       = mask;
    request.poolBase        = dPool;
    request.pageIndices     = destinations.data();
    request.count           = uint32_t(destinations.size());
    request.containerChunks = chunks;

    ASSERT_TRUE(decoder.decode(request, stream));
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    for (uint32_t i = 0; i < keptToc.size(); ++i) {
        EXPECT_EQ(page(i), whole[keptToc[i]])
            << "kept chunk " << keptToc[i] << " did not land in page " << i
            << " -- the kernel is ranking the mask wrongly, or reading page_indices by TOC "
               "position rather than by rank";
    }

    // ---- and nothing else was touched -------------------------------------
    const std::vector<uint8_t> untouched(SVO_PAGE_VOXELS, kPoison);
    for (uint32_t i = uint32_t(keptToc.size()); i < kPagesPerSector; ++i) {
        EXPECT_EQ(page(i), untouched)
            << "page " << i << " was written by a decode that named no destination for it. "
               "A skipped chunk must cost no VRAM traffic at all -- that is the whole point "
               "of masking on the GPU instead of trimming the container on the CPU";
    }

    EXPECT_EQ(decoder.chunksSkipped(), uint64_t(chunks - keptToc.size()))
        << "the decoder must count what it told the GPU to skip; this is the number the "
           "container trim used to do on the CPU";
}

// WHAT THE TWO PAGERS DO NOW INSTEAD OF extractPage().
//
// DensityPager and CoarsePager both used to lift ONE chunk out of a container on the CPU --
// a full parse-and-rebuild of ~700 KiB per fault -- and hand the one-chunk result to the
// decoder. They now hand over the WHOLE container with a single-bit mask, which is the
// only form of the operation that survives the bytes arriving by DMA straight into VRAM:
// there is then no host copy left to rewrite, and no host pointer to rewrite it with.
//
// The two routes have to agree byte for byte. If the TOC index the mask is built from ever
// drifted from the slot extractChunk() indexes by, the chunk would land in the wrong page
// rather than merely being missing -- terrain in the wrong place, and nothing logged.
TEST_F(SectorDecodeMaskTest, OneChunkLiftedByAMaskIsTheSameBytesTheCpuUsedToRebuild) {
    bringUp();

    CsgTree tree;
    {
        entt::registry registry;
        const entt::entity entity = registry.create();
        registry.emplace<core::UUIDComponent>(entity, core::UUIDComponent{ 0x3004 });
        registry.emplace<core::NameComponent>(entity, core::NameComponent{ "sphere" });
        registry.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});
        registry.emplace<core::transform>(entity, core::transform{});
        registry.get<core::transform>(entity).position = { 128.0f, 128.0f, 128.0f };

        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Sphere });

        core::VoxelSphereComponent sphere;
        sphere.radius = 90.0f;
        registry.emplace<core::VoxelSphereComponent>(entity, sphere);

        CsgTreeContext context;
        context.bandMetres = band();
        tree.rebuild(registry, context);

        ASSERT_TRUE(bake(registry.get<core::UUIDComponent>(entity).value, tree));
    }

    const test_utils::CollectedSector* sector = fullestSector();
    ASSERT_NE(sector, nullptr);

    const uint32_t chunks = popcount64(sector->occupancy);
    ASSERT_GE(chunks, 4u) << "a one-chunk container cannot tell a TOC index from a slot";

    uint32_t compared = 0;

    for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
        if ((sector->occupancy & (1ull << slot)) == 0) continue;

        // ---- the old route: rebuild a one-chunk container on the CPU ------
        std::vector<uint8_t> lifted;
        ASSERT_EQ(compute::streaming::extractChunk(sector->container.data(),
                                                   sector->container.size(), slot, lifted),
                  compute::streaming::ContainerStatus::Ok)
            << "slot " << slot;

        uint32_t destination = 0;

        poisonPool();
        ASSERT_TRUE(decoder.decode(lifted.data(), lifted.size(), dPool, &destination, 1,
                                   stream));
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        const std::vector<uint8_t> viaCpu = page(0);

        // ---- the new route: the whole container, one bit of mask ----------
        // TOC INDEX, NOT SECTOR SLOT: the container packs its chunks densely in slot order,
        // so the chunk for slot s sits at popcount(occupancy below s). This is the line
        // CoarsePager::sliceOf() and VoxelLayerCache both compute.
        const uint64_t below = (slot == 0) ? 0ull
                                           : (sector->occupancy & ((1ull << slot) - 1ull));

        SectorDecodeRequest request;
        request.hostContainer   = sector->container.data();
        request.bytes           = sector->container.size();
        request.chunkMask       = 1ull << popcount64(below);
        request.poolBase        = dPool;
        request.pageIndices     = &destination;
        request.count           = 1;
        request.containerChunks = chunks;

        poisonPool();
        ASSERT_TRUE(decoder.decode(request, stream)) << "slot " << slot;
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        EXPECT_EQ(page(0), viaCpu)
            << "slot " << slot << " (TOC index " << popcount64(below) << " of " << chunks
            << ") decoded differently through the mask than through the container the CPU "
               "used to rebuild for it";
        ++compared;
    }

    EXPECT_EQ(compared, chunks) << "the loop skipped chunks the container actually holds";
}

// THE DIRECTSTORAGE SHAPE, stood up by hand: bytes that are already in VRAM and that no
// host pointer describes. Today nothing in the engine reaches decode() this way -- the
// GpuBitstreamCache puts the container there and the decoder reads it from the cache -- but
// this is the seam a DMA straight off NVMe lands on, and an untested seam is not a seam.
TEST_F(SectorDecodeMaskTest, AContainerAlreadyInVramDecodesWithoutAnyHostPointerAtAll) {
    bringUp();

    CsgTree tree;
    {
        entt::registry registry;
        const entt::entity entity = registry.create();
        registry.emplace<core::UUIDComponent>(entity, core::UUIDComponent{ 0x3002 });
        registry.emplace<core::NameComponent>(entity, core::NameComponent{ "sphere" });
        registry.emplace<core::VoxelNodeComponent>(entity, core::VoxelNodeComponent{});
        registry.emplace<core::transform>(entity, core::transform{});
        registry.get<core::transform>(entity).position = { 128.0f, 128.0f, 128.0f };

        registry.emplace<core::VoxelPrimitiveComponent>(
            entity, core::VoxelPrimitiveComponent{ core::VoxelPrimitiveKind::Sphere });

        core::VoxelSphereComponent sphere;
        sphere.radius = 90.0f;
        registry.emplace<core::VoxelSphereComponent>(entity, sphere);

        CsgTreeContext context;
        context.bandMetres = band();
        tree.rebuild(registry, context);

        ASSERT_TRUE(bake(registry.get<core::UUIDComponent>(entity).value, tree));
    }

    const test_utils::CollectedSector* sector = fullestSector();
    ASSERT_NE(sector, nullptr);

    const uint32_t chunks = popcount64(sector->occupancy);

    std::vector<uint32_t> all(chunks);
    for (uint32_t i = 0; i < chunks; ++i) all[i] = i;

    // ---- ground truth, through the host path -----------------------------
    poisonPool();
    ASSERT_TRUE(decoder.decode(sector->container.data(), sector->container.size(),
                               dPool, all.data(), chunks, stream));
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    std::vector<std::vector<uint8_t>> expected(chunks);
    for (uint32_t i = 0; i < chunks; ++i) expected[i] = page(i);

    // ---- and now from VRAM, with hostContainer left null ------------------
    CUdeviceptr dContainer = 0;
    ASSERT_EQ(cuMemAlloc(&dContainer, sector->container.size()), CUDA_SUCCESS);
    ASSERT_EQ(cuMemcpyHtoD(dContainer, sector->container.data(), sector->container.size()),
              CUDA_SUCCESS);

    poisonPool();

    SectorDecodeRequest request;
    request.deviceContainer = dContainer;
    request.bytes           = sector->container.size();
    request.poolBase        = dPool;
    request.pageIndices     = all.data();
    request.count           = chunks;
    // Required on this path and on no other: the launch width cannot be read out of a
    // header the host cannot see without a sync, which is what the path exists to avoid.
    request.containerChunks = chunks;

    const bool ok = decoder.decode(request, stream);
    EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    ASSERT_TRUE(ok);

    for (uint32_t i = 0; i < chunks; ++i) {
        EXPECT_EQ(page(i), expected[i])
            << "chunk " << i << " decoded differently from VRAM than it did from host memory";
    }

    cuMemFree(dContainer);
}

TEST_F(SectorDecodeMaskTest, AVramContainerThatDoesNotSayHowManyChunksItHoldsIsRefused) {
    bringUp();

    CUdeviceptr dContainer = 0;
    ASSERT_EQ(cuMemAlloc(&dContainer, 4096), CUDA_SUCCESS);

    uint32_t destination = 0;

    SectorDecodeRequest request;
    request.deviceContainer = dContainer;
    request.bytes           = 4096;
    request.poolBase        = dPool;
    request.pageIndices     = &destination;
    request.count           = 1;
    request.containerChunks = 0;      // the header is unreadable from here

    EXPECT_FALSE(decoder.decode(request, stream))
        << "guessing the launch width would either drop chunks or run blocks off the end of "
           "the TOC; refusing is the only safe answer";

    cuMemFree(dContainer);
}

TEST_F(SectorDecodeMaskTest, AMaskKeepingMoreChunksThanThereAreDestinationsIsRefused) {
    bringUp();

    // A container is not needed to prove this: the check runs before any of the bytes are
    // looked at, which is exactly why it can be trusted to run at all.
    std::vector<uint8_t> container(sizeof(compute::VoxelBitstreamHeader) + 64 * 20, 0);
    auto* header = reinterpret_cast<compute::VoxelBitstreamHeader*>(container.data());
    header->chunkCount     = 4;
    header->totalSizeBytes = uint32_t(container.size());
    header->reserved[0]    = compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_CA);
    compute::setPacketOccupancy(*header, 0xFull);

    uint32_t destinations[2] = { 0, 1 };

    SectorDecodeRequest request;
    request.hostContainer   = container.data();
    request.bytes           = container.size();
    request.chunkMask       = 0xFull;          // four chunks...
    request.poolBase        = dPool;
    request.pageIndices     = destinations;
    request.count           = 2;               // ...into two pages
    request.containerChunks = 4;

    EXPECT_FALSE(decoder.decode(request, stream))
        << "the kernel indexes page_indices by the rank of a kept bit, so keeping more "
           "chunks than the caller named destinations for would read past the end of that "
           "array and scatter pages at whatever it found";
}
