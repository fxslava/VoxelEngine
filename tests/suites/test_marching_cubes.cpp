#include <gtest/gtest.h>

#include "compute/svo/meshBuilder.h"
#include "support/mc_test_scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <vector>

using mc_test_scene::McVertex;
using mc_test_scene::ShellInstance;

namespace {
namespace McConfig {
    constexpr float BBOX_MIN = 0.0f;
    constexpr float BBOX_MAX = static_cast<float>(mc_test_scene::CHUNK_DIM) - 1.0f;

    constexpr float WELD_EPS = 1e-5f;

    constexpr float PLANE_EPS = 1e-4f;

    constexpr size_t MAX_REPORTED_EDGES = 12;
}

struct Vec3 {
    float x, y, z;
};

class VertexWelder {
public:
    explicit VertexWelder(float eps) : m_eps(eps), m_invCell(1.0f / eps) {}

    uint32_t insert(const Vec3& p) {
        const int64_t cx = cellIndex(p.x);
        const int64_t cy = cellIndex(p.y);
        const int64_t cz = cellIndex(p.z);
        const float epsSq = m_eps * m_eps;

        for (int64_t dz = -1; dz <= 1; ++dz) {
            for (int64_t dy = -1; dy <= 1; ++dy) {
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    auto it = m_buckets.find(hashCell(cx + dx, cy + dy, cz + dz));
                    if (it == m_buckets.end()) continue;
                    for (uint32_t candidate : it->second) {
                        if (distanceSq(m_positions[candidate], p) <= epsSq) return candidate;
                    }
                }
            }
        }

        const uint32_t id = static_cast<uint32_t>(m_positions.size());
        m_positions.push_back(p);
        m_buckets[hashCell(cx, cy, cz)].push_back(id);
        return id;
    }

    const std::vector<Vec3>& positions() const { return m_positions; }

private:
    int64_t cellIndex(float v) const {
        return static_cast<int64_t>(std::floor(v * m_invCell));
    }

    static uint64_t hashCell(int64_t x, int64_t y, int64_t z) {
        uint64_t h = 1469598103934665603ull;
        for (int64_t c : { x, y, z }) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ull;
        }
        return h;
    }

    static float distanceSq(const Vec3& a, const Vec3& b) {
        const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        return dx * dx + dy * dy + dz * dz;
    }

    float m_eps;
    float m_invCell;
    std::vector<Vec3> m_positions;
    std::unordered_map<uint64_t, std::vector<uint32_t>> m_buckets;
};

bool isBoundaryEdge(const Vec3& a, const Vec3& b) {
    auto onPlane = [](float p, float q, float plane) {
        return std::fabs(p - plane) < McConfig::PLANE_EPS &&
               std::fabs(q - plane) < McConfig::PLANE_EPS;
    };
    return onPlane(a.x, b.x, McConfig::BBOX_MIN) || onPlane(a.x, b.x, McConfig::BBOX_MAX)
        || onPlane(a.y, b.y, McConfig::BBOX_MIN) || onPlane(a.y, b.y, McConfig::BBOX_MAX)
        || onPlane(a.z, b.z, McConfig::BBOX_MIN) || onPlane(a.z, b.z, McConfig::BBOX_MAX);
}

inline uint64_t edgeKey(uint32_t a, uint32_t b) {
    const uint32_t lo = std::min(a, b);
    const uint32_t hi = std::max(a, b);
    return (static_cast<uint64_t>(lo) << 32) | hi;
}

}

class MarchingCubesTopologyTest : public ::testing::Test {
protected:
    CudaManager* cuda = nullptr;
    compute::svo::SvoManager svo;
    compute::svo::MeshBuilder mesher;

    CUdeviceptr d_instances = 0;
    CUdeviceptr d_vertices  = 0;
    CUdeviceptr d_indices   = 0;

    std::vector<uint8_t>  h_densities;
    std::vector<McVertex> h_vertices;
    std::vector<uint32_t> h_indices;
    uint32_t activeCellCount = 0;
    uint32_t ambiguousFaces  = 0;

    void SetUp() override {
        cuda = new CudaManager();

        if (!cuda->initialize()) {
            delete cuda;
            cuda = nullptr;
            GTEST_SKIP() << "SKIPPED: no usable CUDA device "
                            "(CudaManager::initialize() failed). GPU kernel "
                            "validation cannot run headless.";
        }

        buildDensityField();
        ASSERT_NO_FATAL_FAILURE(uploadToSvo());
        ASSERT_NO_FATAL_FAILURE(runMesher());
    }

    void TearDown() override {
        if (d_instances) cuMemFree(d_instances);
        if (d_vertices)  cuMemFree(d_vertices);
        if (d_indices)   cuMemFree(d_indices);
        d_instances = d_vertices = d_indices = 0;

        if (cuda) {
            mesher.destroy();
            svo.destroy();
            cuda->destroy();
            delete cuda;
            cuda = nullptr;
        }
    }

    void buildDensityField() {
        h_densities = mc_test_scene::buildHeightmapDensities();

        for (size_t i = 0; i < h_densities.size(); ++i) {
            ASSERT_NE(static_cast<int>(h_densities[i]), mc_test_scene::ISOVALUE)
                << "Density sample " << i << " sits exactly on the isovalue";
        }

        countAmbiguousFaces();
    }

    void countAmbiguousFaces() {
        const int dim = static_cast<int>(mc_test_scene::CHUNK_DIM);
        ambiguousFaces = 0;
        for (int y = 0; y < dim; ++y) {
            for (int z = 0; z + 1 < dim; ++z) {
                for (int x = 0; x + 1 < dim; ++x) {
                    const bool a = solid(x,     y, z);
                    const bool b = solid(x + 1, y, z);
                    const bool c = solid(x + 1, y, z + 1);
                    const bool d = solid(x,     y, z + 1);
                    if ((a && c && !b && !d) || (b && d && !a && !c)) ++ambiguousFaces;
                }
            }
        }
    }

    bool solid(int x, int y, int z) const {
        return mc_test_scene::solidAt(h_densities, x, y, z);
    }

    void uploadToSvo() {
        mc_test_scene::uploadSinglePage(cuda, svo, h_densities);
    }

    void runMesher() {
        std::vector<ShellInstance> instances = mc_test_scene::collectActiveCells(h_densities);
        activeCellCount = static_cast<uint32_t>(instances.size());
        ASSERT_GT(activeCellCount, 0u) << "The synthetic field produced no intersecting cells";

        const uint32_t maxOutVertices = activeCellCount * mc_test_scene::MAX_VERTS_PER_CELL;

        ASSERT_EQ(cuMemAlloc(&d_instances, instances.size() * sizeof(ShellInstance)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&d_vertices, static_cast<size_t>(maxOutVertices) * sizeof(McVertex)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&d_indices, static_cast<size_t>(maxOutVertices) * sizeof(uint32_t)), CUDA_SUCCESS);

        cuMemsetD8(d_vertices, 0xCD, static_cast<size_t>(maxOutVertices) * sizeof(McVertex));
        cuMemsetD8(d_indices,  0xCD, static_cast<size_t>(maxOutVertices) * sizeof(uint32_t));

        ASSERT_EQ(cuMemcpyHtoD(d_instances, instances.data(), instances.size() * sizeof(ShellInstance)), CUDA_SUCCESS);

        ASSERT_TRUE(mesher.initialize(cuda, activeCellCount));

        CUstream stream = cuda->getAsyncStream();
        const compute::svo::RawMeshResult result = mesher.generateMesh(
            d_instances, activeCellCount,
            d_vertices, d_indices, maxOutVertices,
            &svo,  0, stream);
        ASSERT_EQ(cuStreamSynchronize(stream), CUDA_SUCCESS);

        ASSERT_GT(result.vertexCount, 0u) << "MeshBuilder produced no geometry";
        ASSERT_LE(result.vertexCount, maxOutVertices) << "Vertex budget overflowed -- the mesh was truncated";
        ASSERT_EQ(result.vertexCount % 3u, 0u) << "Vertex count is not a whole number of triangles";

        h_vertices.resize(result.vertexCount);
        h_indices.resize(result.indexCount);
        ASSERT_EQ(cuMemcpyDtoH(h_vertices.data(), d_vertices, h_vertices.size() * sizeof(McVertex)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemcpyDtoH(h_indices.data(), d_indices, h_indices.size() * sizeof(uint32_t)), CUDA_SUCCESS);
    }
};

TEST_F(MarchingCubesTopologyTest, EdgesAreSharedByExactlyTwoTriangles) {
    ASSERT_EQ(h_indices.size() % 3u, 0u);

    VertexWelder welder(McConfig::WELD_EPS);
    std::vector<uint32_t> remap(h_vertices.size());
    for (size_t i = 0; i < h_vertices.size(); ++i) {
        remap[i] = welder.insert({ h_vertices[i].px, h_vertices[i].py, h_vertices[i].pz });
    }
    const std::vector<Vec3>& unique = welder.positions();

    struct EdgeUse {
        uint32_t count = 0;
        uint32_t firstTriangle = 0;
    };
    std::unordered_map<uint64_t, EdgeUse> edges;
    edges.reserve(h_indices.size());

    size_t degenerateTriangles = 0;
    const size_t triangleCount = h_indices.size() / 3;

    for (size_t t = 0; t < triangleCount; ++t) {
        for (int i = 0; i < 3; ++i) {
            ASSERT_LT(h_indices[t * 3 + i], h_vertices.size()) << "Index buffer references a vertex out of range";
        }
        const uint32_t v[3] = {
            remap[h_indices[t * 3 + 0]],
            remap[h_indices[t * 3 + 1]],
            remap[h_indices[t * 3 + 2]]
        };

        if (v[0] == v[1] || v[1] == v[2] || v[0] == v[2]) {
            ++degenerateTriangles;
            continue;
        }

        for (int e = 0; e < 3; ++e) {
            EdgeUse& use = edges[edgeKey(v[e], v[(e + 1) % 3])];
            if (use.count == 0) use.firstTriangle = static_cast<uint32_t>(t);
            ++use.count;
        }
    }

    size_t internalEdges = 0, boundaryEdges = 0;
    size_t openEdges = 0, nonManifoldEdges = 0;
    std::vector<std::pair<uint64_t, EdgeUse>> offenders;

    for (const auto& [key, use] : edges) {
        const Vec3& a = unique[static_cast<uint32_t>(key >> 32)];
        const Vec3& b = unique[static_cast<uint32_t>(key & 0xFFFFFFFFull)];

        if (isBoundaryEdge(a, b)) {
            ++boundaryEdges;
            EXPECT_EQ(use.count, 1u)
                << "Boundary edge (" << a.x << "," << a.y << "," << a.z << ")-("
                << b.x << "," << b.y << "," << b.z << ") is used " << use.count << " times";
            continue;
        }

        ++internalEdges;
        if (use.count == 2u) continue;

        if (use.count < 2u) ++openEdges; else ++nonManifoldEdges;
        if (offenders.size() < McConfig::MAX_REPORTED_EDGES) offenders.emplace_back(key, use);
    }

    std::cout << "[ STATS    ] active cells: " << activeCellCount
              << " | ambiguous faces: " << ambiguousFaces
              << " | triangles: " << triangleCount
              << " | raw verts: " << h_vertices.size()
              << " | welded verts: " << unique.size() << "\n";
    std::cout << "[ STATS    ] edges -- internal: " << internalEdges
              << " | boundary: " << boundaryEdges << "\n";

    for (const auto& [key, use] : offenders) {
        const Vec3& a = unique[static_cast<uint32_t>(key >> 32)];
        const Vec3& b = unique[static_cast<uint32_t>(key & 0xFFFFFFFFull)];
        std::cout << "[ TEAR     ] edge (" << a.x << ", " << a.y << ", " << a.z << ") -> ("
                  << b.x << ", " << b.y << ", " << b.z << ") used by " << use.count
                  << " triangle(s), first is triangle #" << use.firstTriangle << "\n";
    }

    EXPECT_EQ(degenerateTriangles, 0u) << "Zero-area triangles break the edge bookkeeping";
    EXPECT_EQ(openEdges, 0u) << "Mesh has cracks: " << openEdges
                             << " internal edge(s) are used by fewer than two triangles";
    EXPECT_EQ(nonManifoldEdges, 0u) << "Mesh is non-manifold: " << nonManifoldEdges
                                    << " internal edge(s) are used by more than two triangles";
    EXPECT_GT(internalEdges, 0u) << "No internal edges at all -- the fixture meshed nothing useful";
    EXPECT_GT(ambiguousFaces, 0u) << "The density field has no ambiguous faces left, so this test no "
                                     "longer covers the case where two neighbouring cells must agree "
                                     "on how to split a saddle face (see terrainHeight)";
}

TEST_F(MarchingCubesTopologyTest, MeshDensityAndBoundsAreSane) {
    const size_t triangleCount = h_indices.size() / 3;
    EXPECT_GT(triangleCount, 0u);

    EXPECT_GE(triangleCount, activeCellCount);
    EXPECT_LE(triangleCount, static_cast<size_t>(activeCellCount) * 5u);

    size_t outOfBounds = 0;
    size_t offGridEdge = 0;
    for (const McVertex& v : h_vertices) {
        const bool inside =
            v.px >= McConfig::BBOX_MIN - McConfig::PLANE_EPS && v.px <= McConfig::BBOX_MAX + McConfig::PLANE_EPS &&
            v.py >= McConfig::BBOX_MIN - McConfig::PLANE_EPS && v.py <= McConfig::BBOX_MAX + McConfig::PLANE_EPS &&
            v.pz >= McConfig::BBOX_MIN - McConfig::PLANE_EPS && v.pz <= McConfig::BBOX_MAX + McConfig::PLANE_EPS;
        if (!inside) {
            if (outOfBounds == 0) {
                std::cout << "[ OOB      ] first vertex outside the chunk: ("
                          << v.px << ", " << v.py << ", " << v.pz << ")\n";
            }
            ++outOfBounds;
            continue;
        }

        auto integral = [](float c) { return std::fabs(c - std::round(c)) < McConfig::PLANE_EPS; };
        const int integralAxes = (integral(v.px) ? 1 : 0) + (integral(v.py) ? 1 : 0) + (integral(v.pz) ? 1 : 0);
        if (integralAxes < 2) ++offGridEdge;
    }

    EXPECT_EQ(outOfBounds, 0u) << outOfBounds << " vertices fall outside the chunk bounding box";
    EXPECT_EQ(offGridEdge, 0u) << offGridEdge << " vertices do not lie on a voxel grid edge";
}
