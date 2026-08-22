#include <gtest/gtest.h>

#include "support/test_utils.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/mcContracts.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/svoManager.h"

#include <algorithm>
#include <vector>

using test_utils::VoxelCodecTestBase;
using namespace compute::svo;

namespace {
    constexpr uint32_t kGrid = 8;
    constexpr float    kSpan = 256.0f;

    constexpr int32_t kCx = 3, kCy = 2, kCz = 5;

    SvoWorldConfig world() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { kSpan, kSpan, kSpan };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
        return cfg;
    }

    struct McVertexHost {
        float px, py, pz;
        float cr, cg, cb, ca;
        float u, v;
        float nx, ny, nz;
        float tx, ty, tz;
    };
    static_assert(sizeof(McVertexHost) == 60, "must match McVertex in mc.cu");

}

class MesherPlugTest : public VoxelCodecTestBase {
protected:
    SvoManager  svo;
    MeshBuilder mesher;
    CUstream    stream = nullptr;

    CUdeviceptr dRequest = 0, dArgs = 0, dCells = 0, dVertices = 0;
    CUdeviceptr dEstimateCells = 0, dEstimateVerts = 0;

    static constexpr uint32_t kMaxCells    = 32768;
    static constexpr uint32_t kMaxVertices = 32768 * 15;

    void bringUp(std::initializer_list<uint32_t> coarseCascades) {
        ASSERT_TRUE(svo.initialize(cuda, 64, world()));
        for (const uint32_t lod : coarseCascades) {
            ASSERT_TRUE(svo.initializeCoarseCascade(lod, 16)) << "cascade " << lod;
        }
        ASSERT_TRUE(mesher.initialize(cuda, kMaxCells));

        stream = cuda->getMainStream();

        ASSERT_EQ(cuMemAlloc(&dRequest, sizeof(McChunkRequest)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dArgs, 4 * sizeof(uint32_t)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dCells, (size_t)kMaxCells * 8), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dVertices, (size_t)kMaxVertices * sizeof(McVertexHost)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dEstimateCells, sizeof(uint32_t)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dEstimateVerts, sizeof(uint32_t)), CUDA_SUCCESS);
    }

    void TearDown() override {
        for (CUdeviceptr* p : { &dRequest, &dArgs, &dCells, &dVertices,
                                &dEstimateCells, &dEstimateVerts }) {
            if (*p) { cuMemFree(*p); *p = 0; }
        }
        mesher.destroy();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    static std::vector<uint8_t> halfSpacePage(uint32_t isoY) {
        std::vector<uint8_t> d(SVO_PAGE_VOXELS, 0);
        for (uint32_t y = 0; y < SVO_PAGE_DIM; ++y) {
            const uint8_t value = (y < isoY) ? uint8_t(255) : uint8_t(0);
            for (uint32_t z = 0; z < SVO_PAGE_DIM; ++z) {
                for (uint32_t x = 0; x < SVO_PAGE_DIM; ++x) {
                    d[y * SVO_PAGE_DIM * SVO_PAGE_DIM + z * SVO_PAGE_DIM + x] = value;
                }
            }
        }
        return d;
    }

    void makeParentResident(uint32_t lod) {
        const GroupRef group = coarseGroupOf(kCx, kCy, kCz, lod, kGrid, kGrid, kGrid);
        ASSERT_TRUE(group.valid);

        const uint32_t page = svo.reserveCoarsePageIndex(lod, stream);
        ASSERT_NE(page, UINT32_MAX);

        const uint32_t shift  = lod;
        const uint32_t firstY = (uint32_t(kCy) * SVO_PAGE_DIM) >> shift;
        const uint32_t rows   = SVO_PAGE_DIM >> shift;
        const uint32_t isoY   = (firstY % SVO_PAGE_DIM) + rows / 2;

        const std::vector<uint8_t> density = halfSpacePage(isoY);
        ASSERT_EQ(cuMemcpyHtoDAsync(svo.getCoarsePool(lod) + (size_t)page * SVO_PAGE_VOXELS,
                                    density.data(), density.size(), stream), CUDA_SUCCESS);

        ASSERT_TRUE(svo.setCoarsePageIndex(lod, group.index, page));
        svo.flushCoarseTableToGPU(lod, stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    void makeChunkPending() {
        svo.markPageCompressed(kCx, kCy, kCz);
        svo.flushTableToGPU(stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    uint32_t extract(const SvoManager::LodSampling& sampling) {
        const McChunkRequest request{ (uint16_t)kCx, (uint16_t)kCy, (uint16_t)kCz, 0u };
        EXPECT_EQ(cuMemcpyHtoDAsync(dRequest, &request, sizeof(request), stream), CUDA_SUCCESS);
        EXPECT_EQ(cuMemsetD32Async(dArgs, 0, 4, stream), CUDA_SUCCESS);

        cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
            1, 1, 1,  16, 16, 1,  stream,
            sampling.pageTable, sampling.pool,
            sampling.gridX, sampling.gridY, sampling.gridZ, static_cast<int>(sampling.dim),
            dRequest, 0u, 1u,
            dArgs, dCells, kMaxCells,
            sampling.parents, sampling.parentCount);

        uint32_t cells = 0;
        EXPECT_EQ(cuMemcpyDtoHAsync(&cells, dArgs + sizeof(uint32_t), sizeof(uint32_t), stream),
                  CUDA_SUCCESS);
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        return std::min(cells, kMaxCells);
    }

    uint32_t estimateVertices(const SvoManager::LodSampling& sampling) {
        const McChunkRequest request{ (uint16_t)kCx, (uint16_t)kCy, (uint16_t)kCz, 0u };
        EXPECT_EQ(cuMemcpyHtoDAsync(dRequest, &request, sizeof(request), stream), CUDA_SUCCESS);
        EXPECT_EQ(cuMemsetD32Async(dEstimateCells, 0, 1, stream), CUDA_SUCCESS);
        EXPECT_EQ(cuMemsetD32Async(dEstimateVerts, 0, 1, stream), CUDA_SUCCESS);

        cuda->launchKernel("shaders/mc.ptx|mc_estimate_chunk_cost_kernel",
            1, 1, 1,  16, 16, 1,  stream,
            dRequest, 0u, 1u,
            sampling.pageTable, sampling.pool,
            sampling.gridX, sampling.gridY, sampling.gridZ, static_cast<int>(sampling.dim),
            dEstimateCells, dEstimateVerts,
            sampling.parents, sampling.parentCount);

        uint32_t verts = 0;
        EXPECT_EQ(cuMemcpyDtoHAsync(&verts, dEstimateVerts, sizeof(uint32_t), stream), CUDA_SUCCESS);
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
        return verts;
    }

    std::vector<McVertexHost> generate(const SvoManager::LodSampling& sampling,
                                       uint32_t cells, uint32_t vertexBudget) {
        mesher.generateMeshAsync(dCells, cells, dVertices, vertexBudget, sampling, stream);
        EXPECT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        std::vector<McVertexHost> out(vertexBudget);
        EXPECT_EQ(cuMemcpyDtoH(out.data(), dVertices,
                               (size_t)vertexBudget * sizeof(McVertexHost)), CUDA_SUCCESS);
        return out;
    }
};

TEST_F(MesherPlugTest, WithoutAParentAMissingChunkMeshesToNothing) {
    bringUp({ 1, 2 });
    makeChunkPending();
    svo.refreshParentChains(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    SvoManager::LodSampling sampling = svo.samplingFor(0);
    sampling.parents = 0;
    sampling.parentCount = 0;

    EXPECT_EQ(extract(sampling), 0u);
    EXPECT_EQ(estimateVertices(sampling), 0u);
}

TEST_F(MesherPlugTest, AResidentParentPlugsTheChunkAndTheGeometryStaysInsideIt) {
    bringUp({ 1, 2 });
    makeParentResident(1);
    makeChunkPending();
    svo.refreshParentChains(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    const SvoManager::LodSampling sampling = svo.samplingFor(0);
    ASSERT_NE(sampling.parents, 0u);
    ASSERT_GT(sampling.parentCount, 0u);

    const uint32_t cells = extract(sampling);
    ASSERT_GT(cells, 0u) << "the plug produced no cells at all";

    const uint32_t estimated = estimateVertices(sampling);
    ASSERT_GT(estimated, 0u);

    const std::vector<McVertexHost> verts = generate(sampling, cells, estimated);

    const float lo[3] = { float(kCx * 32), float(kCy * 32), float(kCz * 32) };
    const float hi[3] = { lo[0] + 32.0f,   lo[1] + 32.0f,   lo[2] + 32.0f };

    uint32_t outside = 0;
    for (uint32_t i = 0; i < estimated; ++i) {
        const McVertexHost& v = verts[i];
        if (v.px < lo[0] || v.px > hi[0] ||
            v.py < lo[1] || v.py > hi[1] ||
            v.pz < lo[2] || v.pz > hi[2]) {
            ++outside;
        }
    }
    EXPECT_EQ(outside, 0u) << estimated << " vertices, " << outside << " outside the chunk";

    EXPECT_GT(estimated, 100u);
}

TEST_F(MesherPlugTest, TheEstimateAndTheGenerationAgreeAboutThePlug) {
    bringUp({ 1, 2 });
    makeParentResident(1);
    makeChunkPending();
    svo.refreshParentChains(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    const SvoManager::LodSampling sampling = svo.samplingFor(0);

    const uint32_t cells     = extract(sampling);
    const uint32_t estimated = estimateVertices(sampling);
    ASSERT_GT(cells, 0u);
    ASSERT_GT(estimated, 0u);

    const std::vector<McVertexHost> verts = generate(sampling, cells, estimated + 1);
    EXPECT_EQ(verts[estimated].px, 0.0f);
    EXPECT_EQ(verts[estimated].py, 0.0f);
    EXPECT_EQ(verts[estimated].pz, 0.0f);

    const McVertexHost& last = verts[estimated - 1];
    EXPECT_TRUE(last.px != 0.0f || last.py != 0.0f || last.pz != 0.0f);
}

TEST_F(MesherPlugTest, AnAncestorTooCoarseToMeanAnythingIsRefused) {
    bringUp({ 3 });
    makeParentResident(3);
    makeChunkPending();
    svo.refreshParentChains(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    const SvoManager::LodSampling sampling = svo.samplingFor(0);
    ASSERT_EQ(sampling.parentCount, 1u) << "only cascade 3 should be in the chain";

    EXPECT_EQ(extract(sampling), 0u)
        << "a parent 8x coarser than the chunk is a different object, not a coarser view of it";
    EXPECT_EQ(estimateVertices(sampling), 0u);
}

TEST_F(MesherPlugTest, TheChainSkipsDormantCascadesAndOrdersTheRestFinestFirst) {
    bringUp({ 1, 3 });
    svo.refreshParentChains(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    const SvoManager::LodSampling base = svo.samplingFor(0);
    EXPECT_EQ(base.parentCount, 2u) << "cascade 2 is dormant and must not be named";

    const SvoManager::LodSampling atOne = svo.samplingFor(1);
    EXPECT_EQ(atOne.parentCount, 1u) << "only cascade 3 is above cascade 1 and live";

    const SvoManager::LodSampling atThree = svo.samplingFor(3);
    EXPECT_EQ(atThree.parentCount, 0u) << "nothing live above the deepest cascade";
}

TEST_F(MesherPlugTest, AResidentChunkIsUnaffectedByTheChain) {
    bringUp({ 1, 2 });

    const uint32_t page = svo.reservePageIndex(stream);
    ASSERT_NE(page, UINT32_MAX);

    const std::vector<uint8_t> density = halfSpacePage(16);
    ASSERT_EQ(cuMemcpyHtoDAsync(svo.getVoxelPool(0) + (size_t)page * SVO_PAGE_VOXELS,
                                density.data(), density.size(), stream), CUDA_SUCCESS);
    ASSERT_TRUE(svo.setPageIndexForChunk(kCx, kCy, kCz, page, false));
    svo.flushTableToGPU(stream);

    makeParentResident(1);
    svo.refreshParentChains(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    SvoManager::LodSampling withChain = svo.samplingFor(0);
    SvoManager::LodSampling without   = withChain;
    without.parents = 0;
    without.parentCount = 0;

    const uint32_t cellsWith    = extract(withChain);
    const uint32_t vertsWith    = estimateVertices(withChain);
    const uint32_t cellsWithout = extract(without);
    const uint32_t vertsWithout = estimateVertices(without);

    EXPECT_GT(cellsWithout, 0u);
    EXPECT_EQ(cellsWith, cellsWithout);
    EXPECT_EQ(vertsWith, vertsWithout);
}
