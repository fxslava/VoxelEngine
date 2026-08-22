#include "physics/voxelCollisionBridge.h"

#include "physics/physicsInternal.h"

#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>

#include "core/logger.h"

#include <cstring>
#include <unordered_map>
#include <vector>

namespace physics {
    using namespace internal;

    namespace {
        struct ChunkKeyHash {
            size_t operator()(const ChunkKey& key) const noexcept {
                uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(key.x)) * 0x9E3779B97F4A7C15ull;
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.y)) * 0xC2B2AE3D27D4EB4Full;
                h = (h << 31) | (h >> 33);
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.z)) * 0x165667B19E3779F9ull;
                h ^= static_cast<uint64_t>(key.lod) * 0x27D4EB2F165667C5ull;
                h ^= h >> 29;
                h *= 0xBF58476D1CE4E5B9ull;
                h ^= h >> 32;
                return static_cast<size_t>(h);
            }
        };

        struct ChunkEntry {
            JPH::BodyID bodyId;
            uint32_t    triangleCount = 0;
            bool        keepMark      = false;
        };

    }

    struct VoxelCollisionBridge::Impl {
        PhysicsEngine*           physics = nullptr;
        VoxelCollisionBridgeDesc desc;

        std::unordered_map<ChunkKey, ChunkEntry, ChunkKeyHash> chunks;

        std::vector<JPH::BodyID> pool;

        VoxelCollisionBridgeStats stats;

        bool sweepActive = false;

        JPH::BodyInterface& bodyInterface() const {
            return physics->impl->system.GetBodyInterface();
        }
    };

    namespace {
        JPH::ShapeRefC buildMeshShape(const ChunkMeshView& mesh,
                                      uint32_t maxTriangles,
                                      uint32_t& outTriangleCount) {
            outTriangleCount = 0;

            if (mesh.positions == nullptr || mesh.indices == nullptr) {
                LOG_ERROR("voxelCollision: mesh view has a null buffer");
                return {};
            }
            if (mesh.vertexCount == 0 || mesh.indexCount == 0) {
                return {};
            }
            if (mesh.indexCount % 3 != 0) {
                LOG_ERROR("voxelCollision: indexCount {} is not a multiple of 3", mesh.indexCount);
                return {};
            }
            if (mesh.positionStride < 3 * sizeof(float)) {
                LOG_ERROR("voxelCollision: positionStride {} is smaller than one position", mesh.positionStride);
                return {};
            }

            const size_t triangleCount = mesh.indexCount / 3;
            if (triangleCount > maxTriangles) {
                LOG_ERROR("voxelCollision: chunk has {} triangles, over the {} budget", triangleCount, maxTriangles);
                return {};
            }

            JPH::VertexList vertices;
            vertices.resize(mesh.vertexCount);

            const auto* base = static_cast<const uint8_t*>(mesh.positions);
            for (size_t i = 0; i < mesh.vertexCount; ++i) {
                float position[3];
                std::memcpy(position, base + i * mesh.positionStride, sizeof(position));
                vertices[i] = JPH::Float3(position[0], position[1], position[2]);
            }

            JPH::IndexedTriangleList triangles;
            triangles.reserve(triangleCount);

            const auto vertexLimit = static_cast<uint32_t>(mesh.vertexCount);
            for (size_t t = 0; t < triangleCount; ++t) {
                const uint32_t i0 = mesh.indices[t * 3 + 0];
                const uint32_t i1 = mesh.indices[t * 3 + 1];
                const uint32_t i2 = mesh.indices[t * 3 + 2];

                if (i0 >= vertexLimit || i1 >= vertexLimit || i2 >= vertexLimit) {
                    LOG_ERROR("voxelCollision: triangle {} indexes vertex {}/{}/{} of {}",
                              t, i0, i1, i2, vertexLimit);
                    return {};
                }
                triangles.emplace_back(i0, i1, i2);
            }

            JPH::MeshShapeSettings settings(std::move(vertices), std::move(triangles));
            settings.SetEmbedded();

            settings.Sanitize();

            const JPH::ShapeSettings::ShapeResult result = settings.Create();
            if (result.HasError()) {
                LOG_ERROR("voxelCollision: MeshShape build failed: {}", result.GetError().c_str());
                return {};
            }

            outTriangleCount = static_cast<uint32_t>(triangleCount);
            return result.Get();
        }

    }

    VoxelCollisionBridge::VoxelCollisionBridge() = default;

    VoxelCollisionBridge::~VoxelCollisionBridge() {
        shutdown();
    }

    bool VoxelCollisionBridge::initialize(PhysicsEngine& physics, const VoxelCollisionBridgeDesc& desc) {
        if (impl) {
            return true;
        }
        if (!physics.isInitialized()) {
            LOG_ERROR("voxelCollision: PhysicsEngine must be initialised first");
            return false;
        }

        impl = std::make_unique<Impl>();
        impl->physics = &physics;
        impl->desc = desc;
        return true;
    }

    void VoxelCollisionBridge::shutdown() {
        if (!impl) {
            return;
        }

        if (impl->physics != nullptr && impl->physics->isInitialized()) {
            JPH::BodyInterface& bodyInterface = impl->bodyInterface();

            for (const auto& entry : impl->chunks) {
                bodyInterface.RemoveBody(entry.second.bodyId);
                bodyInterface.DestroyBody(entry.second.bodyId);
            }
            for (const JPH::BodyID& id : impl->pool) {
                bodyInterface.DestroyBody(id);
            }
        }

        impl.reset();
    }

    bool VoxelCollisionBridge::isInitialized() const {
        return impl != nullptr;
    }

    bool VoxelCollisionBridge::setChunkMesh(const ChunkKey& key, const ChunkMeshView& mesh) {
        if (!impl) {
            return false;
        }

        uint32_t triangleCount = 0;
        const JPH::ShapeRefC shape = buildMeshShape(mesh, impl->desc.maxTrianglesPerChunk, triangleCount);
        if (shape == nullptr) {
            ++impl->stats.meshBuildFailures;
            return false;
        }

        impl->physics->removeDefaultGroundPlane();

        JPH::BodyInterface& bodyInterface = impl->bodyInterface();
        const JPH::RVec3 origin = toJolt(mesh.origin);

        const auto existing = impl->chunks.find(key);
        if (existing != impl->chunks.end()) {
            ChunkEntry& entry = existing->second;

            bodyInterface.SetShape(entry.bodyId, shape, false, JPH::EActivation::DontActivate);
            bodyInterface.SetPositionAndRotation(entry.bodyId, origin, JPH::Quat::sIdentity(),
                                                 JPH::EActivation::DontActivate);

            impl->stats.trianglesResident -= entry.triangleCount;
            impl->stats.trianglesResident += triangleCount;
            entry.triangleCount = triangleCount;
            entry.keepMark = true;
            return true;
        }

        ChunkEntry entry;
        entry.triangleCount = triangleCount;
        entry.keepMark = true;

        if (!impl->pool.empty()) {
            entry.bodyId = impl->pool.back();
            impl->pool.pop_back();

            bodyInterface.SetShape(entry.bodyId, shape, false, JPH::EActivation::DontActivate);
            bodyInterface.SetPositionAndRotation(entry.bodyId, origin, JPH::Quat::sIdentity(),
                                                 JPH::EActivation::DontActivate);
            bodyInterface.AddBody(entry.bodyId, JPH::EActivation::DontActivate);

            ++impl->stats.bodiesRecycled;
        } else {
            JPH::BodyCreationSettings settings(shape,
                                               origin,
                                               JPH::Quat::sIdentity(),
                                               JPH::EMotionType::Static,
                                               ObjectLayers::kNonMoving);
            settings.mFriction = impl->desc.friction;
            settings.mRestitution = impl->desc.restitution;

            entry.bodyId = bodyInterface.CreateAndAddBody(settings, JPH::EActivation::DontActivate);
            if (entry.bodyId.IsInvalid()) {
                LOG_ERROR("voxelCollision: body budget exhausted, chunk ({}, {}, {}) lod {} has no collision",
                          key.x, key.y, key.z, key.lod);
                ++impl->stats.meshBuildFailures;
                return false;
            }
            ++impl->stats.bodiesCreated;
        }

        impl->stats.trianglesResident += triangleCount;
        impl->chunks.emplace(key, entry);
        return true;
    }

    void VoxelCollisionBridge::releaseChunk(const ChunkKey& key) {
        if (!impl) {
            return;
        }

        const auto it = impl->chunks.find(key);
        if (it == impl->chunks.end()) {
            return;
        }

        JPH::BodyInterface& bodyInterface = impl->bodyInterface();
        const JPH::BodyID id = it->second.bodyId;

        bodyInterface.RemoveBody(id);

        if (impl->pool.size() < impl->desc.maxPooledBodies) {
            bodyInterface.SetShape(id, new JPH::SphereShape(0.01f), false, JPH::EActivation::DontActivate);
            impl->pool.push_back(id);
        } else {
            bodyInterface.DestroyBody(id);
        }

        impl->stats.trianglesResident -= it->second.triangleCount;
        impl->chunks.erase(it);
    }

    bool VoxelCollisionBridge::hasChunk(const ChunkKey& key) const {
        return impl != nullptr && impl->chunks.find(key) != impl->chunks.end();
    }

    void VoxelCollisionBridge::beginResidencySweep() {
        if (!impl) {
            return;
        }
        for (auto& entry : impl->chunks) {
            entry.second.keepMark = false;
        }
        impl->sweepActive = true;
    }

    void VoxelCollisionBridge::keepChunk(const ChunkKey& key) {
        if (!impl) {
            return;
        }
        const auto it = impl->chunks.find(key);
        if (it != impl->chunks.end()) {
            it->second.keepMark = true;
        }
    }

    void VoxelCollisionBridge::endResidencySweep() {
        if (!impl || !impl->sweepActive) {
            return;
        }
        impl->sweepActive = false;

        std::vector<ChunkKey> evict;
        for (const auto& entry : impl->chunks) {
            if (!entry.second.keepMark) {
                evict.push_back(entry.first);
            }
        }
        for (const ChunkKey& key : evict) {
            releaseChunk(key);
        }
    }

    VoxelCollisionBridgeStats VoxelCollisionBridge::getStats() const {
        if (!impl) {
            return {};
        }

        VoxelCollisionBridgeStats stats = impl->stats;
        stats.residentChunks = static_cast<uint32_t>(impl->chunks.size());
        stats.pooledBodies = static_cast<uint32_t>(impl->pool.size());
        return stats;
    }

}
