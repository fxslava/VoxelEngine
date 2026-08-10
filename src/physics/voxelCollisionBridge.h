#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

#include "physics/physicsTypes.h"

// ============================================================================
// CUDA -> Jolt collision bridge for voxel chunks.
//
// Deliberately Jolt-free *and* CUDA-free. engine_physics sits on engine_core
// only, so the bridge cannot reach into engine_compute to pull a mesh off the
// GPU; the caller performs the device-to-host copy and hands the result over as
// a plain span. That keeps the layering intact and keeps the readback policy --
// which chunk, how often, on which stream -- where it belongs, next to the
// mesher that knows when a chunk actually changed.
// ============================================================================

namespace physics {

    class PhysicsEngine;

    /// Identifies one chunk's collision mesh. The LOD is part of the identity so
    /// that two levels of the same region can be resident during a transition
    /// without colliding in the map.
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

    // ------------------------------------------------------------------
    // A read-only view of triangle data produced by the CUDA mesher.
    //
    // Positions are read through an explicit byte stride so an interleaved
    // vertex can be consumed in place: renderer::vertex is 60 bytes with the
    // position first, so a Marching Cubes readback needs no repacking pass
    // before it reaches Jolt.
    //
    // The bridge copies everything it needs during the call and never retains
    // these pointers, so the staging buffer can be reused immediately.
    // ------------------------------------------------------------------
    struct ChunkMeshView {
        /// First vertex position. Must point at three consecutive floats.
        const void* positions      = nullptr;
        size_t      vertexCount    = 0;
        size_t      positionStride = 3 * sizeof(float);

        /// Triangle list. indexCount must be a multiple of three, and every
        /// index must be < vertexCount; both are validated.
        const uint32_t* indices    = nullptr;
        size_t          indexCount = 0;

        /// World position the vertex positions are relative to.
        ///
        /// This split is what makes the bridge work at planetary range: the
        /// triangles stay chunk-local single precision, and the large offset
        /// lives here as a double that becomes the body's RVec3 position. A
        /// chunk 6371 km from the origin still gets millimetre-exact geometry,
        /// which would be impossible with absolute float vertices.
        Double3 origin;
    };

    struct VoxelCollisionBridgeDesc {
        float friction    = 0.6f;
        float restitution = 0.0f;

        /// Bodies kept alive after their chunk is released, ready to be re-shaped
        /// instead of reallocated. Beyond this, released bodies are destroyed.
        uint32_t maxPooledBodies = 256;

        /// Chunks whose triangle count exceeds this are rejected rather than
        /// silently costing a multi-millisecond MeshShape build on the frame
        /// they arrive.
        uint32_t maxTrianglesPerChunk = 200000;
    };

    struct VoxelCollisionBridgeStats {
        uint32_t residentChunks    = 0;
        uint32_t pooledBodies      = 0;
        uint64_t trianglesResident = 0;

        /// Cumulative. bodiesRecycled / (bodiesCreated + bodiesRecycled) is the
        /// pool hit rate -- if it stays near zero the pool is too small for the
        /// streaming radius.
        uint64_t bodiesCreated  = 0;
        uint64_t bodiesRecycled = 0;
        uint64_t meshBuildFailures = 0;
    };

    // ========================================================================
    // Owns the static collision bodies that mirror the voxel terrain.
    //
    // Not thread safe with respect to PhysicsEngine::step(): adding or removing
    // bodies while the simulation is running is not allowed by Jolt. Call these
    // between steps, like every other body mutation.
    // ========================================================================
    class VoxelCollisionBridge {
    public:
        VoxelCollisionBridge();
        ~VoxelCollisionBridge();

        VoxelCollisionBridge(const VoxelCollisionBridge&) = delete;
        VoxelCollisionBridge& operator=(const VoxelCollisionBridge&) = delete;

        /// `physics` must outlive the bridge and must already be initialised.
        bool initialize(PhysicsEngine& physics, const VoxelCollisionBridgeDesc& desc = VoxelCollisionBridgeDesc{});

        /// Releases every resident and pooled body. Called by the destructor.
        void shutdown();

        bool isInitialized() const;

        /// Creates the chunk's collision body, or replaces the geometry of the
        /// one already there. Replacing reuses the existing body and only swaps
        /// the shape, so a chunk that is edited every frame does not churn the
        /// broad phase.
        ///
        /// Returns false and logs if the view is malformed or the mesh is
        /// degenerate; the previous body, if any, is left untouched.
        bool setChunkMesh(const ChunkKey& key, const ChunkMeshView& mesh);

        /// Retires the chunk. Its body goes back to the pool for reuse rather
        /// than being destroyed, up to maxPooledBodies.
        void releaseChunk(const ChunkKey& key);

        bool hasChunk(const ChunkKey& key) const;

        // --- residency sweep ------------------------------------------------
        //
        // The streaming pattern: beginResidencySweep() marks every resident
        // chunk as a candidate for eviction, keepChunk() clears the mark for the
        // chunks still in range, and endResidencySweep() releases whatever is
        // left marked. This means the caller only has to enumerate what it
        // wants, never diff against what it had last frame.
        void beginResidencySweep();
        void keepChunk(const ChunkKey& key);
        void endResidencySweep();

        VoxelCollisionBridgeStats getStats() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

}
