#pragma once
#include <DirectXMath.h>
#include <nlohmann/json_fwd.hpp>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace geometry {
    inline constexpr uint32_t defaultSolidTriangleLimit = 100'000;

    // Position topology is never split at OBJ normal, texture or group seams.
    // Index streams are either absent or parallel to indices, with UINT32_MAX
    // denoting a missing attribute at an individual corner.
    struct MeshGroup {
        uint32_t firstTriangle = 0;
        std::string object, group;
    };

    struct Mesh {
        std::vector<DirectX::XMFLOAT3> positions, normals, texcoords;
        std::vector<DirectX::XMFLOAT3> colors; // optional linear RGB per position
        std::vector<uint32_t> indices, normalIndices, texcoordIndices;
        std::vector<MeshGroup> groups;
        std::string id, source;
        bool solid = false;
        DirectX::XMFLOAT3 minimum{}, maximum{};
        float sourceScale = 1;
        bool sourceZUp = false;
    };

    struct MeshOptions {
        bool solid = false;
        bool weld = false;    // Only exactly coincident positions.
        bool orient = false;  // Consistent winding, inward on odd nesting levels.
        bool zUp = false;     // OBJ Z up to engine Y up, preserving handedness.
        float scale = 1;
        uint32_t triangleLimit = defaultSolidTriangleLimit;
    };

    struct MeshReport {
        std::string error;
        uint64_t vertices = 0, triangles = 0, components = 0;
        uint64_t boundaryEdges = 0, nonManifoldEdges = 0, nonManifoldVertices = 0;
        uint64_t duplicateTriangles = 0, degenerateTriangles = 0, inconsistentEdges = 0;
        uint64_t cavities = 0, weldedVertices = 0, flippedTriangles = 0;
        uint64_t memoryBytes = 0;
        double volume = 0;
        DirectX::XMFLOAT3 minimum{}, maximum{};
    };

    // Transactional. Failure leaves the previous mesh intact. Scale and Z-up
    // conversion are applied only on import, never when revalidating an asset.
    bool prepareMesh(Mesh&, const MeshOptions&, MeshReport&);
    bool importObj(const std::filesystem::path&, const MeshOptions&, Mesh&, MeshReport&);
    bool exportObj(const std::filesystem::path&, const Mesh&, std::string& error);

    nlohmann::json encodeReport(const MeshReport&);
    nlohmann::json encodeMesh(const Mesh&);
    bool decodeMesh(const nlohmann::json&, Mesh&, MeshReport&, uint32_t triangleLimit = defaultSolidTriangleLimit);
    bool saveMesh(const std::filesystem::path&, const Mesh&, std::string& error);
    bool loadMesh(const std::filesystem::path&, Mesh&, MeshReport&, uint32_t triangleLimit = defaultSolidTriangleLimit);
}
