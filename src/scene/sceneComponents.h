#pragma once
#include <DirectXMath.h>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace geometry { struct Mesh; }

namespace core {
    struct UUIDComponent {
        uint64_t value = 0;
    };

    struct NameComponent {
        std::string name;
    };

    struct MeshAssetComponent {
        std::string meshUri;
        std::string albedoUri;

        DirectX::XMFLOAT4 baseColor{ 0.82f, 0.82f, 0.84f, 1.0f };
        float roughness = 0.75f;
        float metallic  = 0.0f;
    };

    enum class TextureChannel : uint32_t {
        R = 0,
        G = 1,
        B = 2,
        A = 3,

        Count
    };

    inline constexpr const char* kTextureChannelNames[] = { "R", "G", "B", "A" };
    static_assert(std::size(kTextureChannelNames) == static_cast<size_t>(TextureChannel::Count),
                  "kTextureChannelNames is out of step with TextureChannel");

    inline constexpr TextureChannel toTextureChannel(uint32_t index) {
        return (index < static_cast<uint32_t>(TextureChannel::Count))
             ? static_cast<TextureChannel>(index)
             : TextureChannel::R;
    }

    struct MaterialAsset {
        std::string albedoUri;
        std::string normalUri;
        std::string roughnessUri;

        DirectX::XMFLOAT4 baseColor{ 0.82f, 0.82f, 0.84f, 1.0f };
        DirectX::XMFLOAT3 emissive { 0.0f, 0.0f, 0.0f };

        float roughness = 0.75f;
        float metallic  = 0.0f;

        TextureChannel roughnessChannel = TextureChannel::R;
        TextureChannel metallicChannel  = TextureChannel::R;
        std::string emissiveUri;
    };

    struct MaterialAssetComponent {
        std::string materialUri;
        MaterialAsset inlineMaterial;
    };

    enum class ColliderShape : uint8_t {
        Box     = 0,
        Sphere  = 1,
        Capsule = 2
    };

    struct RigidBodyComponent {
        ColliderShape shape = ColliderShape::Box;
        bool isStatic = false;
        bool autoFitCollider = true;

        DirectX::XMFLOAT3 halfExtents{ 0.5f, 0.5f, 0.5f };
        float radius     = 0.5f;
        float halfHeight = 0.5f;

        float mass = 0.0f;

        float friction    = 0.4f;
        float restitution = 0.15f;
        float gravityFactor = 1.0f;
    };

    enum class VoxelBlendMode : uint32_t {
        Union = 0,
        Subtract = 1,
        Intersect = 2,
        SmoothUnion = 3,
        SmoothSubtract = 4,

        Count
    };

    inline constexpr const char* kVoxelBlendModeNames[] = {
        "Union", "Subtract", "Intersect", "Smooth Union", "Smooth Subtract"
    };
    static_assert(std::size(kVoxelBlendModeNames) == static_cast<size_t>(VoxelBlendMode::Count),
                  "kVoxelBlendModeNames is out of step with VoxelBlendMode");

    inline constexpr bool voxelBlendModeIsSmooth(VoxelBlendMode mode) {
        return mode == VoxelBlendMode::SmoothUnion
            || mode == VoxelBlendMode::SmoothSubtract;
    }

    inline constexpr VoxelBlendMode toVoxelBlendMode(uint32_t index) {
        return (index < static_cast<uint32_t>(VoxelBlendMode::Count))
             ? static_cast<VoxelBlendMode>(index)
             : VoxelBlendMode::Union;
    }

    struct VoxelRockComponent {
        float radius = 4.0f;

        float ridgeAmplitude = 0.35f;

        float noiseFrequency = 0.35f;

        float warpStrength = 0.4f;

        uint32_t octaves = 4;

        uint32_t seed = 1337;

        float blendRadius = 0.0f;

        VoxelBlendMode blendMode = VoxelBlendMode::Union;

        int32_t layerOrder = 0;
    };

    inline constexpr float kRockRadiusMin = 0.25f;
    inline constexpr float kRockRadiusMax = 100.0f;

    inline constexpr float kRockRidgeMin = 0.0f;
    inline constexpr float kRockRidgeMax = 1.0f;

    inline constexpr float kRockFrequencyMin = 0.01f;
    inline constexpr float kRockFrequencyMax = 3.0f;

    inline constexpr float kRockWarpMin = 0.0f;
    inline constexpr float kRockWarpMax = 10.0f;

    inline constexpr int kRockOctavesMin = 1;
    inline constexpr int kRockOctavesMax = 8;

    inline constexpr float kRockBlendMin = 0.0f;
    inline constexpr float kRockBlendMax = 8.0f;

    struct VoxelSphereComponent {
        float radius = 10.0f;

        DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };

        float blendRadius = 0.0f;

        VoxelBlendMode blendMode = VoxelBlendMode::Union;

        int32_t layerOrder = 0;
    };

    inline constexpr float kSphereRadiusMin = 0.05f;
    inline constexpr float kSphereRadiusMax = 100.0f;

    inline constexpr float kSphereOffsetLimit = 100.0f;

    inline constexpr float kSphereBlendMin = 0.0f;
    inline constexpr float kSphereBlendMax = 8.0f;

    struct VoxelCaveComponent {
        float radius = 12.0f;

        DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };

        float blendRadius = 2.0f;

        VoxelBlendMode blendMode = VoxelBlendMode::SmoothSubtract;

        int32_t layerOrder = 0;
    };

    inline constexpr float kCaveRadiusMin = 0.5f;
    inline constexpr float kCaveRadiusMax = 100.0f;

    inline constexpr float kCaveOffsetLimit = 100.0f;

    inline constexpr float kCaveBlendMin = 0.0f;
    inline constexpr float kCaveBlendMax = 8.0f;

    struct VoxelNodeComponent {
        bool enabled = true;

        bool expandedInOutliner = true;
        bool locked = false;
        bool group = false;
        bool profileOnly = false;
        uint64_t parentGroup = 0; // only transform groups and root expressions may opt in
    };

    struct ProceduralLayerComponent {
        VoxelBlendMode blendMode = VoxelBlendMode::Union;

        float blendRadius = 0.0f;

        uint64_t content = 0;

        int32_t layerOrder = 0;
    };

    struct VoxelOperatorComponent {
        VoxelBlendMode op = VoxelBlendMode::Union;

        uint64_t operandA = 0;
        uint64_t operandB = 0;

        float blendRadius = 0.0f;
    };

    enum class VoxelPrimitiveKind : uint32_t {
        Sphere   = 0,
        Rock     = 1,
        Box      = 2,
        Cylinder = 3,
        Capsule  = 4,
        Cone = 5,
        TruncatedCone = 6,
        Torus = 7,
        Spline = 8,
        Mesh = 9,
        Count
    };

    inline constexpr const char* kVoxelPrimitiveKindNames[] = {
        "Sphere", "Rock", "Box", "Cylinder", "Capsule", "Cone", "Truncated Cone", "Torus", "Spline", "Mesh Solid"
    };
    static_assert(std::size(kVoxelPrimitiveKindNames) == static_cast<size_t>(VoxelPrimitiveKind::Count),
                  "kVoxelPrimitiveKindNames is out of step with VoxelPrimitiveKind");

    inline constexpr VoxelPrimitiveKind toVoxelPrimitiveKind(uint32_t index) {
        return (index < static_cast<uint32_t>(VoxelPrimitiveKind::Count))
             ? static_cast<VoxelPrimitiveKind>(index)
             : VoxelPrimitiveKind::Sphere;
    }

    struct VoxelPrimitiveComponent {
        VoxelPrimitiveKind kind = VoxelPrimitiveKind::Sphere;
    };

    enum class SplineProfile : uint32_t {
        Circle, Ellipse, Rectangle, RoundedRectangle, Trapezoid, Arch, Ribbon, Custom, Count
    };
    inline constexpr const char* kSplineProfileNames[] = {
        "Circle", "Ellipse", "Rectangle", "Rounded rectangle", "Trapezoid", "Arch", "Ribbon", "Custom"
    };
    struct SplinePoint {
        DirectX::XMFLOAT3 position{};
        DirectX::XMFLOAT3 tangent{}; // Hermite derivative, zero selects automatic
        float width = 8, height = 6, radius = 4, roll = 0; // metres and degrees
    };
    struct VoxelSplineComponent {
        std::vector<SplinePoint> points{ {{0,0,-12}}, {{0,0,12}} };
        bool smooth = true, closed = false;
        SplineProfile profile = SplineProfile::Circle;
        float cornerRadius = 1, topRatio = 0.6f, thickness = 0.5f;
        DirectX::XMFLOAT2 scale{1,1}, offset{};
        float rotation = 0; // degrees
        uint64_t profileUuid = 0;
        DirectX::XMFLOAT3 sliceOrigin{}, sliceRotation{}; // local XYZ, Euler degrees
    };

    // Only immutable assets accepted by the Mesh Solid validator may be bound.
    // The usual VoxelNode transform and ProceduralLayer own placement and CSG.
    struct VoxelMeshComponent {
        std::shared_ptr<const geometry::Mesh> mesh;
    };

    struct VoxelBoxComponent {
        DirectX::XMFLOAT3 extents{ 8.0f, 8.0f, 8.0f };

        float cornerRadius = 0.0f;

        DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };
    };

    struct VoxelCylinderComponent {
        float radius = 4.0f;

        float height = 16.0f;

        float cornerRadius = 0.0f;

        DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };
    };

    // Radii at the two local Y end planes. Either end can be a point.
    struct VoxelConeComponent {
        float lowerRadius = 4.0f;
        float upperRadius = 0.0f;
        float height = 12.0f;
        DirectX::XMFLOAT3 centreOffset{};
    };

    struct VoxelTorusComponent {
        float majorRadius = 6.0f;
        float minorRadius = 1.5f;
        DirectX::XMFLOAT3 centreOffset{};
    };

    struct VoxelCapsuleComponent {
        float radius = 2.0f;

        float height = 12.0f;

        DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };
    };

    inline constexpr float kBoxExtentMin = 0.1f;
    inline constexpr float kBoxExtentMax = 200.0f;
    inline constexpr float kBoxCornerMin = 0.0f;
    inline constexpr float kBoxCornerMax = 50.0f;

    inline constexpr float kCylinderRadiusMin = 0.05f;
    inline constexpr float kCylinderRadiusMax = 100.0f;
    inline constexpr float kCylinderHeightMin = 0.1f;
    inline constexpr float kCylinderHeightMax = 400.0f;

    inline constexpr float kCapsuleRadiusMin = 0.05f;
    inline constexpr float kCapsuleRadiusMax = 100.0f;

    inline constexpr float kCapsuleHeightMin = 0.0f;
    inline constexpr float kCapsuleHeightMax = 400.0f;

    inline constexpr float kPrimitiveOffsetLimit = 100.0f;

    enum class VoxelLayerSource : uint32_t {
        Canvas   = 0,
        Frozen   = 1,
        Imported = 2,
        Count
    };

    inline constexpr const char* kVoxelLayerSourceNames[] = { "Canvas", "Frozen", "Imported" };
    static_assert(std::size(kVoxelLayerSourceNames) == static_cast<size_t>(VoxelLayerSource::Count),
                  "kVoxelLayerSourceNames is out of step with VoxelLayerSource");

    inline constexpr VoxelLayerSource toVoxelLayerSource(uint32_t index) {
        return (index < static_cast<uint32_t>(VoxelLayerSource::Count))
             ? static_cast<VoxelLayerSource>(index)
             : VoxelLayerSource::Canvas;
    }

    struct VoxelLayerComponent {
        VoxelLayerSource source = VoxelLayerSource::Frozen;

        float bandMetres = 0.0f;

        uint32_t lodMask = 0x7;

        uint64_t contentGeneration = 0;
    };

    inline constexpr int kMaxCsgDepth = 32;

    struct SculptLayerData {
        int32_t minX = 0, minZ = 0;
        int32_t maxX = 0, maxZ = 0;

        uint32_t resolution = 0;

        std::vector<float> deltas;

        bool replayed = false;

        bool isEmpty() const {
            return deltas.empty() || maxX <= minX || maxZ <= minZ;
        }

        uint32_t width()  const { return isEmpty() ? 0u : static_cast<uint32_t>(maxX - minX); }
        uint32_t height() const { return isEmpty() ? 0u : static_cast<uint32_t>(maxZ - minZ); }
    };

    enum class TerrainBlendOp : uint32_t {
        Add = 0,
        Sub = 1,
        Max = 2,
        Min = 3,

        Count
    };

    inline constexpr const char* kTerrainBlendOpNames[] = { "Add", "Subtract", "Max", "Min" };
    static_assert(std::size(kTerrainBlendOpNames) == static_cast<size_t>(TerrainBlendOp::Count),
                  "kTerrainBlendOpNames is out of step with TerrainBlendOp");

    inline constexpr TerrainBlendOp toTerrainBlendOp(uint32_t index) {
        return (index < static_cast<uint32_t>(TerrainBlendOp::Count))
             ? static_cast<TerrainBlendOp>(index)
             : TerrainBlendOp::Add;
    }

    struct VoxelHeightmapComponent {
        std::string heightmapUri;

        uint32_t heightmapWidth  = 4097;
        uint32_t heightmapHeight = 4097;

        float amplitude = 300.0f;

        float baseHeight = -50.0f;

        DirectX::XMFLOAT3 footprintMin{ -1000.0f,  -50.0f, -1000.0f };
        DirectX::XMFLOAT3 footprintMax{  1000.0f,  250.0f,  1000.0f };

        float blendRadius = 0.0f;

        int32_t layerOrder = 0;

        uint32_t blendOp = static_cast<uint32_t>(TerrainBlendOp::Add);

        uint32_t materialId = 0;
    };

    inline constexpr float kHeightmapAmplitudeMin = 0.0f;
    inline constexpr float kHeightmapAmplitudeMax = 4000.0f;

    inline constexpr float kHeightmapBlendMin = 0.0f;
    inline constexpr float kHeightmapBlendMax = 8.0f;

    enum class VoxelRenderMode : uint32_t {
        RetiredCubes = 0,
        SmoothMesh = 1,

        Count
    };

    inline constexpr const char* kVoxelRenderModeNames[] = { "(retired)", "Smooth Mesh" };
    static_assert(std::size(kVoxelRenderModeNames) == static_cast<size_t>(VoxelRenderMode::Count),
                  "kVoxelRenderModeNames is out of step with VoxelRenderMode");

    inline constexpr VoxelRenderMode toVoxelRenderMode(uint32_t index) {
        (void)index;
        return VoxelRenderMode::SmoothMesh;
    }

    struct GlobalVoxelSettings {
        DirectX::XMFLOAT3 worldMin{ -1000.0f,  -50.0f, -1000.0f };
        DirectX::XMFLOAT3 worldMax{  1000.0f,  250.0f,  1000.0f };

        uint32_t gridX = 128;
        uint32_t gridY = 20;
        uint32_t gridZ = 128;

        std::string heightmapUri;
        uint32_t heightmapWidth  = 4097;
        uint32_t heightmapHeight = 4097;

        float terrainHeightMetres = 300.0f;

        VoxelRenderMode renderMode = VoxelRenderMode::SmoothMesh;

        float streamingRadius = 512.0f;

        float streamingEvictMargin = 128.0f;

        bool streamingEnabled = true;

        uint32_t meshCacheBudgetMB = 1024;

        float lod0MaxDistance = 256.0f;

        float lod1MaxDistance = 512.0f;
    };

    inline constexpr uint32_t kMeshCacheBudgetMinMB = 256;
    inline constexpr uint32_t kMeshCacheBudgetMaxMB = 8192;

    inline constexpr float kLodRingDistanceMin = 16.0f;
    inline constexpr float kLodRingDistanceMax = 8192.0f;

    inline constexpr uint32_t kVoxelGridMin = 1;
    inline constexpr uint32_t kVoxelGridMax = 512;

    inline constexpr float kVoxelWorldSpanMin = 1.0f;

    inline constexpr float kStreamingRadiusMin = 32.0f;
    inline constexpr float kStreamingRadiusMax = 4096.0f;

    inline constexpr float kStreamingEvictMarginMin = 16.0f;
    inline constexpr float kStreamingEvictMarginMax = 2048.0f;
}
