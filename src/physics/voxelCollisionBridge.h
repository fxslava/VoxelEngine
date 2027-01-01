#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "physics/physicsTypes.h"

namespace physics {
    class PhysicsEngine;
    struct CookedChunk;

    struct CapsuleMove {
        Double3 position;
        bool blocked = false;
        bool overlap = false;
    };

    struct ChunkKey {
        int32_t  x   = 0;
        int32_t  y   = 0;
        int32_t  z   = 0;
        uint32_t lod = 0;
    };

    inline bool operator==(const ChunkKey& a, const ChunkKey& b) {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.lod == b.lod;
    }
    inline bool operator!=(const ChunkKey& a, const ChunkKey& b) { return !(a == b); }

    struct ChunkMeshView {
        const void* positions      = nullptr;
        size_t      vertexCount    = 0;
        size_t      positionStride = 3 * sizeof(float);

        const uint32_t* indices    = nullptr;
        size_t          indexCount = 0;

        Double3 origin;
    };

    struct VoxelCollisionBridgeDesc {
        float friction    = 0.6f;
        float restitution = 0.0f;

        uint32_t maxPooledBodies = 256;

        uint32_t maxTrianglesPerChunk = 200000;
    };

    struct VoxelCollisionBridgeStats {
        uint32_t residentChunks    = 0;
        uint32_t pooledBodies      = 0;
        uint64_t trianglesResident = 0;

        uint64_t bodiesCreated  = 0;
        uint64_t bodiesRecycled = 0;
        uint64_t meshBuildFailures = 0;
    };

    class VoxelCollisionBridge {
    public:
        VoxelCollisionBridge();
        ~VoxelCollisionBridge();

        VoxelCollisionBridge(const VoxelCollisionBridge&) = delete;
        VoxelCollisionBridge& operator=(const VoxelCollisionBridge&) = delete;

        bool initialize(PhysicsEngine& physics, const VoxelCollisionBridgeDesc& desc = VoxelCollisionBridgeDesc{});

        void shutdown();

        bool isInitialized() const;

        bool setChunkMesh(const ChunkKey& key, const ChunkMeshView& mesh);

        // Cook on workers with Jolt initialized. Drain jobs and release results
        // before shutting down the physics runtime. Only the step owner installs.
        static std::shared_ptr<const CookedChunk> cook(const ChunkMeshView& mesh, bool* noArea = nullptr);
        static size_t cookedBytes(const std::shared_ptr<const CookedChunk>& chunk);
        bool install(const ChunkKey& key, const std::shared_ptr<const CookedChunk>& chunk);

        // Sweep against this bridge's installed terrain between publications.
        // halfSegment excludes the hemispheres. Zero selects a sphere.
        CapsuleMove moveCapsule(Double3 centre, Double3 displacement, float radius, float halfSegment) const;

        void releaseChunk(const ChunkKey& key);
        void wakeBounds(Double3 low, Double3 high);
        // Bounded wireframe source from installed BVHs, only on request.
        void debugTriangles(const ChunkKey&, Double3 centre, float radius,
                            std::vector<Float3>& vertices, size_t maxVertices) const;

        bool hasChunk(const ChunkKey& key) const;
        // Diagnostic for a completed fixed step, before changing residency.
        bool hadTerrainContact(BodyHandle body) const;

        void beginResidencySweep();
        void keepChunk(const ChunkKey& key);
        void endResidencySweep();

        VoxelCollisionBridgeStats getStats() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

}
