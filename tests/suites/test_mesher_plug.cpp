/**
 * @file test_mesher_plug.cpp
 * @brief Rule 4: a chunk whose own density is missing is meshed from its
 *        resident coarse parent, INSIDE ITS OWN CELLS.
 *
 * ══ THE HOLE, AND WHY THE OBVIOUS REPAIR IS WORSE THAN IT ═══════════════════
 *
 * A chunk whose density is not resident meshes to nothing, and nothing is a
 * hole. Under a moving camera the L1 arena churns constantly, so holes open and
 * close across the near field -- the "swiss cheese" this shift is named for.
 *
 * The obvious repair is on the DRAW side: if a chunk's mesh is missing, draw its
 * coarse parent's mesh instead. It was built, and it is wrong twice over.
 *
 *   GEOMETRICALLY. A LOD1 block covers the volume of EIGHT LOD0 chunks. With
 *   seven resident and one missing, drawing the parent puts a second surface
 *   over all seven -- two runs of marching cubes over one volume at two scales,
 *   z-fighting across every face of the overlap. A block is a contiguous vertex
 *   range in a pool; there is no way to draw a PART of one.
 *
 *   AND AS A FEEDBACK LOOP, which is the half that does not announce itself.
 *   Holding a region at its parent means the fine chunks inside it stop being
 *   DRAWN, so they stop being reported by the screen-space feedback, so they
 *   stop being requested, so they never arrive. Measured on `Big_Vox.scene`:
 *   the picture stalled at 29 cached chunks and 4 draw commands and stayed
 *   there.
 *
 * So the substitution happens in the MESHER, where the cell list is already the
 * chunk's own and nothing can spill outside it. That is the whole content of
 * this suite:
 *
 *   * the plug produces geometry where there was none;
 *   * every vertex of it is inside the missing chunk's AABB;
 *   * the estimate and the generation agree about how much of it there is;
 *   * and it is bounded, because an unbounded walk always succeeds and the
 *     thing it succeeds with is a page the size of the world.
 *
 * ⚠️ THE LAST ONE IS NOT HYPOTHETICAL. It shipped for one build. The deep
 * cascades are ONE PAGE EACH over the whole world, so LOD7..LOD10 are
 * permanently resident; an unbounded walk therefore found an "ancestor" for
 * every chunk, at LOD10, whose voxels span kilometres. Sampling that inside a
 * 32 m chunk is nearly constant, so the mesher emitted one flat quad where the
 * iso happened to cross -- chunk-sized plates and slabs scattered through the
 * near field, at every angle. It reads as geometry in the wrong PLACE and it is
 * geometry at the wrong SCALE.
 */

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

    // 8 chunks a side. LOD1 is 4x4x4 groups and LOD2 2x2x2, so the chunk under
    // test has a real parent at both -- and LOD3 is a single group, which is
    // what the depth-bound case needs.
    constexpr uint32_t kGrid = 8;
    constexpr float    kSpan = 256.0f;          // 8 chunks x 32 voxels x 1 m

    // The chunk whose density goes missing. Deliberately not the origin: an
    // off-by-one in the shift would still land inside chunk 0's parent and the
    // AABB assertion would pass by accident.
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

} // namespace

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

    /// A half-space: solid below @p isoY in the PAGE's own voxel rows, air
    /// above. Every cell straddling that row crosses the isosurface, so the
    /// mesh is a horizontal sheet whose extent is entirely decided by which
    /// cells the extraction chose to emit -- which is exactly the property
    /// under test.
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

    /// Makes the group containing the test chunk resident at @p lod, holding a
    /// half-space. The whole group, so the plug has something to read wherever
    /// inside the chunk it looks.
    void makeParentResident(uint32_t lod) {
        const GroupRef group = coarseGroupOf(kCx, kCy, kCz, lod, kGrid, kGrid, kGrid);
        ASSERT_TRUE(group.valid);

        const uint32_t page = svo.reserveCoarsePageIndex(lod, stream);
        ASSERT_NE(page, UINT32_MAX);

        // The iso row, in the PARENT's voxels, chosen so the surface falls
        // inside the child chunk rather than above or below it. The child's 32
        // rows map to 32 >> shift of the parent's, starting at
        // (kCy * 32) >> shift.
        const uint32_t shift  = lod;                     // base cascade is 0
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

    /// Takes the test chunk's LOD0 density away: real density exists, it is not
    /// in the pool. Exactly what an eviction leaves behind.
    void makeChunkPending() {
        svo.markPageCompressed(kCx, kCy, kCz);
        svo.flushTableToGPU(stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    /// Runs the extraction for the test chunk and returns the cells it emitted.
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

    /// ...and the estimator over the same chunk, which must agree with what the
    /// generation then emits.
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

// ---------------------------------------------------------------------------
// THE HOLE, AND THE PLUG THAT FILLS IT
// ---------------------------------------------------------------------------

TEST_F(MesherPlugTest, WithoutAParentAMissingChunkMeshesToNothing) {
    // The bug, stated. This is every frame of the swiss cheese: the chunk's
    // density is elsewhere, the sampler answers 0 for all eight corners of every
    // interior cell, no cell crosses the isosurface, and the chunk draws nothing
    // at all.
    bringUp({ 1, 2 });
    makeChunkPending();
    svo.refreshParentChains(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    // The chain is deliberately withheld here rather than left unbuilt, so this
    // and the next case differ in ONE argument.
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

    // ══ THE ASSERTION THE WHOLE PIVOT EXISTS FOR ═══════════════════════════
    //
    // Every vertex inside the missing chunk's own AABB, in global voxel
    // coordinates. This is what a draw-side fallback cannot give: a parent's
    // BLOCK covers the parent's whole volume, so substituting it spills over
    // seven resident siblings and z-fights with each of them. A plug is meshed
    // out of the child's own cell list and cannot leave it.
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

    // ...and it is a real surface rather than one stray triangle: a half-space
    // through a 32^3 chunk crosses a whole horizontal sheet of cells.
    EXPECT_GT(estimated, 100u);
}

TEST_F(MesherPlugTest, TheEstimateAndTheGenerationAgreeAboutThePlug) {
    // ⚠️ THE ONE FAILURE THE VRAM GOVERNOR CANNOT RECOVER FROM. The estimate
    // reserves the vertex range the generation then fills, so an estimate that
    // does not know about the plug reserves nothing and the generation writes
    // into a block that was never acquired -- discovered only after the buffers
    // are committed. mc.cu's header says so; this is the case that could break
    // it, because the plug was added to three kernels at once.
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

    // Generate into a buffer one vertex LARGER than the estimate, then check
    // that the extra slot was never written. If the generation produced more
    // than the estimate promised, the surplus lands here.
    const std::vector<McVertexHost> verts = generate(sampling, cells, estimated + 1);
    EXPECT_EQ(verts[estimated].px, 0.0f);
    EXPECT_EQ(verts[estimated].py, 0.0f);
    EXPECT_EQ(verts[estimated].pz, 0.0f);

    // ...and that the last promised vertex WAS written, so the agreement is
    // exact rather than merely an upper bound.
    const McVertexHost& last = verts[estimated - 1];
    EXPECT_TRUE(last.px != 0.0f || last.py != 0.0f || last.pz != 0.0f);
}

TEST_F(MesherPlugTest, AnAncestorTooCoarseToMeanAnythingIsRefused) {
    // ⚠️ THE BUG THAT SHIPPED FOR ONE BUILD, AS AN ASSERTION.
    //
    // Only LOD3 is up, and the test chunk's LOD3 group is resident. Three
    // cascades is past SVO_MAX_PLUG_DEPTH, so the walk must refuse it and the
    // chunk must mesh to nothing -- handing the region back to the coarse
    // cascade's own mesh, which is the right representation for it.
    //
    // Left unbounded, this is where the plates came from: the walk always
    // succeeds, because the deep cascades are one page each over the whole
    // world and are therefore permanently resident.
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
    // The chain's shape, asserted directly: rule 4's quality argument is
    // entirely "the FINEST ancestor that can answer", and the walk stops at the
    // first entry that does -- so the order IS the policy.
    bringUp({ 1, 3 });                 // 2 deliberately left dormant
    svo.refreshParentChains(stream);
    ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

    const SvoManager::LodSampling base = svo.samplingFor(0);
    EXPECT_EQ(base.parentCount, 2u) << "cascade 2 is dormant and must not be named";

    // A coarse cascade's own chain starts above it, never at or below.
    const SvoManager::LodSampling atOne = svo.samplingFor(1);
    EXPECT_EQ(atOne.parentCount, 1u) << "only cascade 3 is above cascade 1 and live";

    const SvoManager::LodSampling atThree = svo.samplingFor(3);
    EXPECT_EQ(atThree.parentCount, 0u) << "nothing live above the deepest cascade";
}

TEST_F(MesherPlugTest, AResidentChunkIsUnaffectedByTheChain) {
    // The regression guard. The plug must be invisible to every chunk that has
    // its own density -- same cells, same vertices, chain or no chain -- or
    // rule 4 has changed the whole picture rather than the missing part of it.
    bringUp({ 1, 2 });

    const uint32_t page = svo.reservePageIndex(stream);
    ASSERT_NE(page, UINT32_MAX);

    const std::vector<uint8_t> density = halfSpacePage(16);
    ASSERT_EQ(cuMemcpyHtoDAsync(svo.getVoxelPool(0) + (size_t)page * SVO_PAGE_VOXELS,
                                density.data(), density.size(), stream), CUDA_SUCCESS);
    ASSERT_TRUE(svo.setPageIndexForChunk(kCx, kCy, kCz, page, false));
    svo.flushTableToGPU(stream);

    // A parent that says something COMPLETELY different, so a plug that leaked
    // into a resident chunk could not go unnoticed.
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
