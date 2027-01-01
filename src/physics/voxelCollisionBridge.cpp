#include "physics/voxelCollisionBridge.h"

#include "physics/physicsInternal.h"

#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>

#include "core/logger.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace physics {
    using namespace internal;

    struct CookedChunk {
        JPH::ShapeRefC shape;
        Double3 origin;
        size_t bytes;
        uint32_t triangles;
    };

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
        bool finitePosition(Double3 p) {
            return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
        }

        struct TerrainFilter final : JPH::BodyFilter {
            explicit TerrainFilter(const void* owner) : tag(reinterpret_cast<uintptr_t>(owner)) {}
            bool ShouldCollideLocked(const JPH::Body& body) const override {
                return body.GetUserData() == tag;
            }
            uintptr_t tag;
        };

        // A tangent or separating hit at t=0 must not hide a later impact.
        struct ApproachHit final : JPH::ClosestHitCollisionCollector<JPH::CastShapeCollector> {
            explicit ApproachHit(JPH::Vec3Arg motion) : direction(motion) {}
            void AddHit(const JPH::ShapeCastResult& result) override {
                if (result.mFraction == 0 && result.mPenetrationAxis.Dot(direction) <= 0) return;
                ClosestHitCollisionCollector::AddHit(result);
            }
            JPH::Vec3 direction;
        };

        CapsuleMove sweepTerrain(const JPH::NarrowPhaseQuery& query, const TerrainFilter& filter,
                                 const JPH::Shape& shape, JPH::RVec3 position, JPH::Vec3 displacement) {
            using namespace JPH;
            const SpecifiedBroadPhaseLayerFilter layer(BroadPhaseLayers::kNonMoving);
            const auto scale = Vec3::sReplicate(1.0f);
            constexpr float skin = 0.002f;
            CapsuleMove result{toDouble3(position)};

            // A newly installed surface may cut into a stationary camera.
            // Resolve one deepest constraint at a time, with a fixed query cap.
            CollideShapeSettings contacts;
            contacts.mBackFaceMode = EBackFaceMode::CollideWithBackFaces;
            for (int attempt = 0; ; ++attempt) {
                ClosestHitCollisionCollector<CollideShapeCollector> overlap;
                query.CollideShape(&shape, scale, RMat44::sTranslation(position), contacts,
                                   position, overlap, layer, {}, filter);
                if (!overlap.HadHit() || overlap.mHit.mPenetrationDepth <= 0.0001f) break;
                result.overlap = true;
                const Vec3 axis = overlap.mHit.mPenetrationAxis;
                if (attempt == 6 || axis.IsNearZero()) return {result.position, true, true};
                position -= axis.Normalized() * (overlap.mHit.mPenetrationDepth + skin);
            }

            ShapeCastSettings settings;
            settings.mBackFaceModeTriangles = EBackFaceMode::CollideWithBackFaces;
            settings.mUseShrunkenShapeAndConvexRadius = true;
            // Even when the substep count saturates, sweep the full distance.
            const int steps = int(std::clamp(std::ceil(displacement.Length()), 1.0f, 8.0f));
            const Vec3 delta = displacement / float(steps);
            for (int step = 0; step < steps; ++step) {
                Vec3 remaining = delta;
                for (int slide = 0; slide < 4 && remaining.LengthSq() > 1e-12f; ++slide) {
                    settings.mActiveEdgeMovementDirection = remaining;
                    ApproachHit hit(remaining);
                    query.CastShape(RShapeCast(&shape, scale, RMat44::sTranslation(position), remaining),
                                    settings, position, hit, layer, {}, filter);
                    if (!hit.HadHit()) {
                        position += remaining;
                        break;
                    }
                    result.blocked = true;
                    const Vec3 axis = hit.mHit.mPenetrationAxis;
                    if (axis.IsNearZero()) return {toDouble3(position), true, result.overlap};
                    const Vec3 normal = -axis.Normalized();
                    const float approach = -normal.Dot(remaining);
                    if (approach <= 0) break;
                    const float fraction = std::max(0.0f, hit.mHit.mFraction - skin / approach);
                    position += remaining * fraction;
                    remaining = (remaining + normal * approach) * (1.0f - fraction);
                }
            }
            result.position = toDouble3(position);
            return result;
        }

        std::shared_ptr<const CookedChunk> cookMesh(const ChunkMeshView& mesh,
                                                    uint32_t maxTriangles, bool* noArea = nullptr) {
            if (noArea) *noArea = false;

            if (mesh.positions == nullptr || mesh.indices == nullptr) {
                LOG_ERROR("voxelCollision: mesh view has a null buffer");
                return {};
            }
            if (mesh.vertexCount == 0 || mesh.vertexCount > UINT32_MAX || mesh.indexCount == 0 ||
                mesh.positionStride > SIZE_MAX / mesh.vertexCount || !finitePosition(mesh.origin)) {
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
                if (!std::isfinite(position[0]) || !std::isfinite(position[1]) || !std::isfinite(position[2]))
                    return {};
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

            // The indexed constructor already sanitizes. An iso-level touch
            // can collapse every emitted triangle to a point or edge.
            if (settings.mIndexedTriangles.empty()) {
                if (noArea) *noArea = true;
                return {};
            }

            const JPH::ShapeSettings::ShapeResult result = settings.Create();
            if (result.HasError()) {
                LOG_ERROR("voxelCollision: MeshShape build failed: {}", result.GetError().c_str());
                return {};
            }

            // Jolt walks the BVH for GetStats. Keep that traversal on the worker.
            const auto stats = result.Get()->GetStats();
            if (!stats.mNumTriangles) return {};
            return std::make_shared<CookedChunk>(CookedChunk{
                result.Get(), mesh.origin, sizeof(CookedChunk) + stats.mSizeBytes, stats.mNumTriangles});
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

    CapsuleMove VoxelCollisionBridge::moveCapsule(Double3 centre, Double3 displacement,
                                                   float radius, float halfSegment) const {
        if (!impl || !impl->physics->isInitialized() || !finitePosition(centre) ||
            !finitePosition(displacement) || !(radius > 0) || !(halfSegment >= 0) ||
            !std::isfinite(radius + halfSegment)) return {centre, true};

        const auto& query = impl->physics->impl->system.GetNarrowPhaseQuery();
        const TerrainFilter filter(impl.get());
        const JPH::Vec3 delta(toJolt(displacement));
        if (!std::isfinite(delta.LengthSq())) return {centre, true};
        if (halfSegment == 0) {
            JPH::SphereShape sphere(radius);
            sphere.SetEmbedded();
            return sweepTerrain(query, filter, sphere, toJolt(centre), delta);
        }
        JPH::CapsuleShape capsule(halfSegment, radius);
        capsule.SetEmbedded();
        return sweepTerrain(query, filter, capsule, toJolt(centre), delta);
    }

    bool VoxelCollisionBridge::setChunkMesh(const ChunkKey& key, const ChunkMeshView& mesh) {
        return impl && install(key, cookMesh(mesh, impl->desc.maxTrianglesPerChunk));
    }

    std::shared_ptr<const CookedChunk> VoxelCollisionBridge::cook(const ChunkMeshView& mesh, bool* noArea) {
        return cookMesh(mesh, VoxelCollisionBridgeDesc{}.maxTrianglesPerChunk, noArea);
    }

    size_t VoxelCollisionBridge::cookedBytes(const std::shared_ptr<const CookedChunk>& chunk) {
        return chunk ? chunk->bytes : 0;
    }

    bool VoxelCollisionBridge::install(const ChunkKey& key, const std::shared_ptr<const CookedChunk>& chunk) {
        if (!impl) return false;
        if (!chunk || chunk->triangles > impl->desc.maxTrianglesPerChunk) {
            ++impl->stats.meshBuildFailures;
            return false;
        }

        const auto& shape = chunk->shape;
        const uint32_t triangleCount = chunk->triangles;
        impl->physics->removeDefaultGroundPlane();

        JPH::BodyInterface& bodyInterface = impl->bodyInterface();
        const JPH::RVec3 origin = toJolt(chunk->origin);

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
            settings.mUserData = reinterpret_cast<uintptr_t>(impl.get());

            entry.bodyId = bodyInterface.CreateAndAddBody(settings, JPH::EActivation::DontActivate);
            if (entry.bodyId.IsInvalid()) {
                LOG_ERROR("voxelCollision: body budget exhausted, chunk ({}, {}, {}) lod {} has no collision",
                          key.x, key.y, key.z, key.lod);
                ++impl->stats.meshBuildFailures;
                return false;
            }
            ++impl->stats.bodiesCreated;
        }

        // Single-body adds can grow a new Jolt root even after distant pages
        // were removed. Camera-only worlds never step, so periodically reclaim
        // old nodes here, between queries. Recycled bodies also enter the tree.
        constexpr uint32_t rebuildInterval = 64;
        if (++impl->physics->impl->terrainInsertionsSinceRebuild >= rebuildInterval)
            impl->physics->optimizeBroadPhase();

        impl->stats.trianglesResident += triangleCount;
        impl->chunks.emplace(key, entry);
        return true;
    }

    void VoxelCollisionBridge::wakeBounds(Double3 low, Double3 high) {
        if (!impl) return;
        const JPH::AABox bounds(JPH::Vec3(toJolt(low)), JPH::Vec3(toJolt(high)));
        impl->bodyInterface().ActivateBodiesInAABox(bounds,
            JPH::SpecifiedBroadPhaseLayerFilter(BroadPhaseLayers::kMoving), {});
    }

    void VoxelCollisionBridge::debugTriangles(const ChunkKey& key, Double3 centre, float radius,
                                              std::vector<Float3>& vertices, size_t maxVertices) const {
        if (!impl || vertices.size()+3>maxVertices) return;
        const auto it=impl->chunks.find(key);
        if (it==impl->chunks.end()) return;
        const auto& bodies=impl->bodyInterface();
        const auto id=it->second.bodyId;
        const auto shape=bodies.GetShape(id);
        const auto p=JPH::Vec3(toJolt(centre)), r=JPH::Vec3::sReplicate(radius);
        JPH::Shape::GetTrianglesContext context;
        shape->GetTrianglesStart(context,JPH::AABox(p-r,p+r),JPH::Vec3(bodies.GetPosition(id)),
                                 JPH::Quat::sIdentity(),JPH::Vec3::sReplicate(1.f));
        JPH::Float3 batch[3*64];
        while (vertices.size()+3<=maxVertices) {
            const int count=shape->GetTrianglesNext(context,64,batch);
            if (!count) break;
            for (int i=0;i<3*count && vertices.size()+3<=maxVertices;i+=3)
                for (int j=i;j<i+3;++j) vertices.emplace_back(batch[j].x,batch[j].y,batch[j].z);
        }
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

    bool VoxelCollisionBridge::hadTerrainContact(BodyHandle body) const {
        if (!impl || !body.isValid()) return false;
        const auto& system = impl->physics->impl->system;
        for (const auto& entry : impl->chunks)
            if (system.WereBodiesInContact(JPH::BodyID(body.value), entry.second.bodyId)) return true;
        return false;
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
