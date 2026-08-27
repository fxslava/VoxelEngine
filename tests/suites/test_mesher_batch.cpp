#include <gtest/gtest.h>

#include "support/test_utils.h"

#include "compute/svo/mcContracts.h"
#include "compute/svo/meshBuilder.h"
#include "compute/svo/svoManager.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

using test_utils::VoxelCodecTestBase;
using namespace compute::svo;

namespace {
    constexpr uint32_t kGrid = 8;
    constexpr float    kSpan = 256.0f;

    constexpr uint32_t kMaxCellsPerChunk = 32768;
    constexpr uint32_t kArenaCells       = 256 * 1024;

    struct McVertexHost {
        float px, py, pz;
        float cr, cg, cb, ca;
        float u, v;
        float nx, ny, nz;
        float tx, ty, tz;
    };
    static_assert(sizeof(McVertexHost) == 60, "must match McVertex in mc.cu");

    SvoWorldConfig world() {
        SvoWorldConfig cfg{};
        cfg.worldMin = { 0.0f, 0.0f, 0.0f };
        cfg.worldMax = { kSpan, kSpan, kSpan };
        cfg.gridX = kGrid; cfg.gridY = kGrid; cfg.gridZ = kGrid;
        return cfg;
    }

    struct Chunk {
        uint32_t cx = 0, cy = 0, cz = 0;

        uint32_t cells    = 0;   // what the per-chunk extract found
        uint32_t vertices = 0;   // what the per-chunk generate wrote

        std::vector<McVertexHost> reference;
    };
}

// The batched mesh pass has to be indistinguishable from the per-chunk one it replaced.
// The per-chunk kernels are still compiled and still exercised by MesherPlugTest, so they
// are usable here as an oracle: mesh each chunk alone, mesh all of them in one batch, and
// require the bytes to match.
class MesherBatchTest : public VoxelCodecTestBase {
protected:
    SvoManager  svo;
    MeshBuilder mesher;
    CUstream    stream = nullptr;

    // The per-chunk oracle's scratch.
    CUdeviceptr dRequest = 0, dArgs = 0, dCells = 0, dVertices = 0;

    // The batched pass's scratch.
    CUdeviceptr dArena = 0, dBatchChunks = 0, dCellBase = 0, dCellCounts = 0, dSampling = 0;
    CUdeviceptr dBatchVertices = 0;

    static constexpr uint32_t kMaxVertices = kMaxCellsPerChunk * 15;

    // Called from the test bodies rather than SetUp, so a machine with no CUDA device
    // skips in the base fixture instead of asserting its way through an uninitialised one.
    void bringUp() {
        ASSERT_TRUE(svo.initialize(cuda, 64, world()));
        ASSERT_TRUE(mesher.initialize(cuda, kMaxCellsPerChunk, kArenaCells));

        stream = cuda->getMainStream();

        ASSERT_EQ(cuMemAlloc(&dRequest,  sizeof(McChunkRequest)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dArgs,     4 * sizeof(uint32_t)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dCells,    (size_t)kMaxCellsPerChunk * 8), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dVertices, (size_t)kMaxVertices * sizeof(McVertexHost)), CUDA_SUCCESS);

        ASSERT_EQ(cuMemAlloc(&dArena,       (size_t)kArenaCells * 8), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dBatchChunks, 64 * sizeof(McBatchChunk)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dCellBase,    65 * sizeof(uint32_t)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dCellCounts,  64 * sizeof(uint32_t)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dSampling,    SVO_MAX_LODS * sizeof(McLodSampling)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&dBatchVertices,
                             (size_t)kMaxVertices * sizeof(McVertexHost)), CUDA_SUCCESS);
    }

    void TearDown() override {
        for (CUdeviceptr* p : { &dRequest, &dArgs, &dCells, &dVertices, &dArena,
                                &dBatchChunks, &dCellBase, &dCellCounts, &dSampling,
                                &dBatchVertices }) {
            if (*p) { cuMemFree(*p); *p = 0; }
        }
        mesher.destroy();
        svo.destroy();
        VoxelCodecTestBase::TearDown();
    }

    // A page whose iso surface sits at `isoY`, so different chunks yield different cell
    // counts and a mismatched offset cannot pass by coincidence.
    static std::vector<uint8_t> wavePage(uint32_t isoY) {
        std::vector<uint8_t> d(SVO_PAGE_VOXELS, 0);
        for (uint32_t y = 0; y < SVO_PAGE_DIM; ++y) {
            for (uint32_t z = 0; z < SVO_PAGE_DIM; ++z) {
                for (uint32_t x = 0; x < SVO_PAGE_DIM; ++x) {
                    const uint32_t ripple = ((x / 4) + (z / 4)) % 3;
                    const bool solid = (y + ripple) < isoY;
                    d[y * SVO_PAGE_DIM * SVO_PAGE_DIM + z * SVO_PAGE_DIM + x] =
                        solid ? uint8_t(255) : uint8_t(0);
                }
            }
        }
        return d;
    }

    void makeResident(uint32_t cx, uint32_t cy, uint32_t cz, uint32_t isoY) {
        const uint32_t page = svo.reservePageIndex(stream);
        ASSERT_NE(page, UINT32_MAX);

        const std::vector<uint8_t> density = wavePage(isoY);
        ASSERT_EQ(cuMemcpyHtoDAsync(svo.getVoxelPool(0) + (size_t)page * SVO_PAGE_VOXELS,
                                    density.data(), density.size(), stream), CUDA_SUCCESS);
        ASSERT_TRUE(svo.setPageIndexForChunk(cx, cy, cz, page, false));
    }

    McLodSampling samplingRow(const SvoManager::LodSampling& s) const {
        McLodSampling row{};
        row.pageTable   = s.pageTable;
        row.pool        = s.pool;
        row.parents     = s.parents;
        row.gridX       = s.gridX;
        row.gridY       = s.gridY;
        row.gridZ       = s.gridZ;
        row.dim         = s.dim;
        row.parentCount = s.parentCount;
        return row;
    }

    void uploadSampling(const SvoManager::LodSampling& s) {
        McLodSampling table[SVO_MAX_LODS] = {};
        table[0] = samplingRow(s);
        ASSERT_EQ(cuMemcpyHtoDAsync(dSampling, table, sizeof(table), stream), CUDA_SUCCESS);
    }

    // The oracle. One chunk, the per-chunk kernels, exactly as the mesh loop used to run.
    void meshAlone(const SvoManager::LodSampling& s, Chunk& chunk) {
        const McChunkRequest request{ (uint16_t)chunk.cx, (uint16_t)chunk.cy,
                                      (uint16_t)chunk.cz, 0u };
        ASSERT_EQ(cuMemcpyHtoDAsync(dRequest, &request, sizeof(request), stream), CUDA_SUCCESS);
        ASSERT_EQ(cuMemsetD32Async(dArgs, 0, 4, stream), CUDA_SUCCESS);
        ASSERT_EQ(cuMemsetD8Async(dVertices,
                                  0, (size_t)kMaxVertices * sizeof(McVertexHost), stream),
                  CUDA_SUCCESS);

        cuda->launchKernel("shaders/render.ptx|extract_mc_cells_lod_kernel",
            1, 1, 1,  16, 16, 1,  stream,
            s.pageTable, s.pool,
            s.gridX, s.gridY, s.gridZ, static_cast<int>(s.dim),
            dRequest, 0u, 1u,
            dArgs, dCells, kMaxCellsPerChunk,
            s.parents, s.parentCount);

        uint32_t cells = 0;
        ASSERT_EQ(cuMemcpyDtoHAsync(&cells, dArgs + sizeof(uint32_t), sizeof(uint32_t), stream),
                  CUDA_SUCCESS);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        chunk.cells = std::min(cells, kMaxCellsPerChunk);
        if (chunk.cells == 0) return;

        const McGeometryEstimate estimate =
            mesher.estimateGeometry(dCells, chunk.cells, &svo, 0, stream);
        chunk.vertices = estimate.requiredVertices;
        if (chunk.vertices == 0) return;

        mesher.generateMeshAsync(dCells, chunk.cells, dVertices, chunk.vertices, s, stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        chunk.reference.assign(chunk.vertices, McVertexHost{});
        ASSERT_EQ(cuMemcpyDtoH(chunk.reference.data(), dVertices,
                               (size_t)chunk.vertices * sizeof(McVertexHost)), CUDA_SUCCESS);
    }

    // The pass under test. `refused` names chunks the store would have declined a block:
    // they get no slice at all, which is what must leave everyone else's offsets alone.
    void meshBatched(const SvoManager::LodSampling& s,
                     const std::vector<Chunk>& chunks,
                     const std::vector<uint32_t>& vertexBase,
                     const std::vector<bool>& refused) {
        uploadSampling(s);

        std::vector<McBatchChunk> table;
        std::vector<uint32_t> base;
        uint32_t placed = 0;

        for (size_t i = 0; i < chunks.size(); ++i) {
            if (refused[i] || chunks[i].cells == 0 || chunks[i].vertices == 0) continue;

            McBatchChunk entry{};
            entry.writeVertices = dBatchVertices + (size_t)vertexBase[i] * sizeof(McVertexHost);
            entry.writeCapacity = chunks[i].vertices;
            entry.cellBase      = placed;
            entry.cellCapacity  = chunks[i].cells;
            entry.cx  = (uint16_t)chunks[i].cx;
            entry.cy  = (uint16_t)chunks[i].cy;
            entry.cz  = (uint16_t)chunks[i].cz;
            entry.lod = 0;

            table.push_back(entry);
            base.push_back(placed);
            placed += chunks[i].cells;
        }
        ASSERT_FALSE(table.empty());
        base.push_back(placed);

        const uint32_t chunkCount = (uint32_t)table.size();

        ASSERT_EQ(cuMemsetD8Async(dBatchVertices,
                                  0, (size_t)kMaxVertices * sizeof(McVertexHost), stream),
                  CUDA_SUCCESS);
        ASSERT_EQ(cuMemcpyHtoDAsync(dBatchChunks, table.data(),
                                    chunkCount * sizeof(McBatchChunk), stream), CUDA_SUCCESS);
        ASSERT_EQ(cuMemcpyHtoDAsync(dCellBase, base.data(),
                                    base.size() * sizeof(uint32_t), stream), CUDA_SUCCESS);
        ASSERT_EQ(cuMemsetD32Async(dCellCounts, 0, chunkCount, stream), CUDA_SUCCESS);

        cuda->launchKernel("shaders/render.ptx|extract_mc_cells_batched_kernel",
            chunkCount, 1, 1,  16, 16, 1,  stream,
            dBatchChunks, chunkCount, dSampling, dArena, dCellCounts);

        mesher.generateBatchAsync(dArena, placed, dCellBase, dCellCounts,
                                  dBatchChunks, chunkCount, dSampling, stream);

        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);
    }

    std::vector<Chunk> bringUpWorld() {
        bringUp();

        std::vector<Chunk> chunks;
        const uint32_t isoY[] = { 20, 12, 27, 16, 8, 24 };

        uint32_t i = 0;
        for (uint32_t cz = 1; cz <= 3; ++cz) {
            for (uint32_t cx = 1; cx <= 2; ++cx) {
                makeResident(cx, 1, cz, isoY[i % 6]);
                Chunk c;
                c.cx = cx; c.cy = 1; c.cz = cz;
                chunks.push_back(c);
                ++i;
            }
        }

        svo.flipPageTables(stream);
        svo.refreshParentChains(stream);
        cuStreamSynchronize(stream);
        return chunks;
    }

    // A triangle, as the generator emits it: three consecutive vertices from one cell.
    // Cells reach the list through an atomicAdd, so their ORDER is not reproducible even
    // between two runs of the per-chunk path -- but the triangles themselves are, and a
    // mesh is the set of them. Sorting is what makes the two comparable.
    using Triangle = std::array<McVertexHost, 3>;

    static std::vector<Triangle> canonical(const McVertexHost* verts, uint32_t count) {
        std::vector<Triangle> tris(count / 3);
        for (size_t t = 0; t < tris.size(); ++t) {
            tris[t][0] = verts[t * 3 + 0];
            tris[t][1] = verts[t * 3 + 1];
            tris[t][2] = verts[t * 3 + 2];
        }
        std::sort(tris.begin(), tris.end(), [](const Triangle& a, const Triangle& b) {
            return std::memcmp(&a, &b, sizeof(Triangle)) < 0;
        });
        return tris;
    }

    static void expectSameVertices(const Chunk& chunk,
                                   const std::vector<McVertexHost>& batched,
                                   uint32_t base) {
        ASSERT_EQ(chunk.vertices % 3u, 0u) << "the generator emits whole triangles";

        const std::vector<Triangle> want = canonical(chunk.reference.data(), chunk.vertices);
        const std::vector<Triangle> got  = canonical(&batched[base], chunk.vertices);

        ASSERT_EQ(want.size(), got.size());

        uint32_t differing = 0;
        for (size_t t = 0; t < want.size(); ++t) {
            if (std::memcmp(&want[t], &got[t], sizeof(Triangle)) != 0) ++differing;
        }
        EXPECT_EQ(differing, 0u)
            << "chunk " << chunk.cx << "," << chunk.cy << "," << chunk.cz
            << ": " << differing << " of " << want.size()
            << " triangles differ from the per-chunk mesher";
    }
};

TEST_F(MesherBatchTest, TheExtractFindsTheSameCellsForEveryChunkInOneLaunch) {
    std::vector<Chunk> chunks = bringUpWorld();
    const SvoManager::LodSampling s = svo.samplingFor(0);

    for (Chunk& c : chunks) meshAlone(s, c);
    for (const Chunk& c : chunks) ASSERT_GT(c.cells, 0u) << "the fixture meshed to nothing";

    std::vector<uint32_t> vertexBase(chunks.size(), 0u);
    const std::vector<bool> refused(chunks.size(), false);
    uint32_t running = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        vertexBase[i] = running;
        running += chunks[i].vertices;
    }
    ASSERT_LE(running, kMaxVertices);

    meshBatched(s, chunks, vertexBase, refused);

    std::vector<uint32_t> counts(chunks.size(), 0u);
    ASSERT_EQ(cuMemcpyDtoH(counts.data(), dCellCounts,
                           counts.size() * sizeof(uint32_t)), CUDA_SUCCESS);

    for (size_t i = 0; i < chunks.size(); ++i) {
        EXPECT_EQ(counts[i], chunks[i].cells)
            << "chunk " << i << " extracted a different number of cells in the batch";
    }
}

TEST_F(MesherBatchTest, ABatchedChunkMeshesToTheSameTrianglesAsAChunkOnItsOwn) {
    std::vector<Chunk> chunks = bringUpWorld();
    const SvoManager::LodSampling s = svo.samplingFor(0);

    for (Chunk& c : chunks) meshAlone(s, c);

    std::vector<uint32_t> vertexBase(chunks.size(), 0u);
    const std::vector<bool> refused(chunks.size(), false);
    uint32_t running = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        ASSERT_GT(chunks[i].vertices, 0u);
        vertexBase[i] = running;
        running += chunks[i].vertices;
    }
    ASSERT_LE(running, kMaxVertices);

    meshBatched(s, chunks, vertexBase, refused);

    std::vector<McVertexHost> batched(running);
    ASSERT_EQ(cuMemcpyDtoH(batched.data(), dBatchVertices,
                           (size_t)running * sizeof(McVertexHost)), CUDA_SUCCESS);

    for (size_t i = 0; i < chunks.size(); ++i) {
        expectSameVertices(chunks[i], batched, vertexBase[i]);
    }
}

// The safety valve. appendMesh can refuse a chunk a block; a refused chunk must not shift
// what any other chunk in the same batch writes, and must not have anything written for it.
TEST_F(MesherBatchTest, ARefusedChunkCostsItsNeighboursNothing) {
    std::vector<Chunk> chunks = bringUpWorld();
    const SvoManager::LodSampling s = svo.samplingFor(0);

    for (Chunk& c : chunks) meshAlone(s, c);

    std::vector<bool> refused(chunks.size(), false);
    refused[2] = true;
    refused[3] = true;

    std::vector<uint32_t> vertexBase(chunks.size(), 0u);
    uint32_t running = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        ASSERT_GT(chunks[i].vertices, 0u);
        vertexBase[i] = running;
        running += chunks[i].vertices;
    }
    ASSERT_LE(running, kMaxVertices);

    meshBatched(s, chunks, vertexBase, refused);

    std::vector<McVertexHost> batched(running);
    ASSERT_EQ(cuMemcpyDtoH(batched.data(), dBatchVertices,
                           (size_t)running * sizeof(McVertexHost)), CUDA_SUCCESS);

    for (size_t i = 0; i < chunks.size(); ++i) {
        if (refused[i]) {
            uint32_t written = 0;
            for (uint32_t v = 0; v < chunks[i].vertices; ++v) {
                const McVertexHost& got = batched[vertexBase[i] + v];
                if (got.px != 0.0f || got.py != 0.0f || got.pz != 0.0f) ++written;
            }
            EXPECT_EQ(written, 0u)
                << "chunk " << i << " was refused a block and still had geometry written for it";
            continue;
        }

        expectSameVertices(chunks[i], batched, vertexBase[i]);
    }
}

// A chunk whose slice is deliberately too small must lose its own overflow and nothing else.
TEST_F(MesherBatchTest, AChunkThatOverrunsItsBlockCannotReachTheNextChunks) {
    std::vector<Chunk> chunks = bringUpWorld();
    const SvoManager::LodSampling s = svo.samplingFor(0);

    for (Chunk& c : chunks) meshAlone(s, c);

    std::vector<uint32_t> vertexBase(chunks.size(), 0u);
    const std::vector<bool> refused(chunks.size(), false);
    uint32_t running = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        ASSERT_GT(chunks[i].vertices, 0u);
        vertexBase[i] = running;
        running += chunks[i].vertices;
    }
    ASSERT_LE(running, kMaxVertices);

    // Halve the middle chunk's block, rounded to whole triangles. Its own tail must be
    // dropped at the capacity check and must not appear in anyone else's block.
    std::vector<Chunk> starved = chunks;
    starved[2].vertices = (chunks[2].vertices / 2) / 3 * 3;
    ASSERT_GT(starved[2].vertices, 0u);

    meshBatched(s, starved, vertexBase, refused);

    std::vector<McVertexHost> batched(running);
    ASSERT_EQ(cuMemcpyDtoH(batched.data(), dBatchVertices,
                           (size_t)running * sizeof(McVertexHost)), CUDA_SUCCESS);

    for (size_t i = 0; i < chunks.size(); ++i) {
        if (i == 2) {
            // Truncated, not corrupted. Which triangles survive is up to the atomic, so the
            // claim is that every one of them is the reference's and nothing reached past
            // the capacity the block was given.
            const std::vector<Triangle> want =
                canonical(chunks[2].reference.data(), chunks[2].vertices);
            const std::vector<Triangle> got =
                canonical(&batched[vertexBase[2]], starved[2].vertices);

            uint32_t foreign = 0;
            for (const Triangle& t : got) {
                if (!std::binary_search(want.begin(), want.end(), t,
                                        [](const Triangle& a, const Triangle& b) {
                                            return std::memcmp(&a, &b, sizeof(Triangle)) < 0;
                                        })) {
                    ++foreign;
                }
            }
            EXPECT_EQ(foreign, 0u)
                << foreign << " of the starved chunk's triangles are not its own";

            for (uint32_t v = starved[2].vertices; v < chunks[2].vertices; ++v) {
                const McVertexHost& past = batched[vertexBase[2] + v];
                EXPECT_TRUE(past.px == 0.0f && past.py == 0.0f && past.pz == 0.0f)
                    << "vertex " << v << " was written past the block's capacity";
            }
            continue;
        }
        expectSameVertices(chunks[i], batched, vertexBase[i]);
    }
}

// Why the comparisons above are over SETS of triangles. Cells reach the list through an
// atomicAdd, so two runs of the very same per-chunk path already disagree about the order
// vertices land in -- an order-sensitive oracle would fail against itself.
TEST_F(MesherBatchTest, ThePerChunkMesherDoesNotFixTheOrderVerticesLandIn) {
    std::vector<Chunk> chunks = bringUpWorld();
    const SvoManager::LodSampling s = svo.samplingFor(0);

    Chunk first = chunks[0];
    Chunk again = chunks[0];
    meshAlone(s, first);
    meshAlone(s, again);

    ASSERT_GT(first.vertices, 0u);
    ASSERT_EQ(first.vertices, again.vertices);

    const std::vector<Triangle> a = canonical(first.reference.data(), first.vertices);
    const std::vector<Triangle> b = canonical(again.reference.data(), again.vertices);

    ASSERT_EQ(a.size(), b.size());
    for (size_t t = 0; t < a.size(); ++t) {
        ASSERT_EQ(std::memcmp(&a[t], &b[t], sizeof(Triangle)), 0)
            << "triangle " << t << " changed between two runs of the same mesher";
    }
}
