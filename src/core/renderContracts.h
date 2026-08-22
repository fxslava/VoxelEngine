#pragma once
#include <DirectXMath.h>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace renderer {
    enum class ViewportRenderMode : uint32_t {
        Lit = 0,
        Wireframe,
        Albedo,
        Normals,
        Roughness,
        Metallic,
        Depth,
        PageId,
        PageLod,
        SpikeHoles,
        Silhouette,

        Count
    };

    inline constexpr const char* kViewportRenderModeNames[] = {
        "Lit",
        "Wireframe",
        "Albedo",
        "Normals",
        "Roughness",
        "Metallic",
        "Depth",
        "Page IDs",
        "Page LODs",
        "Spike Holes",
        "Silhouette"
    };
    static_assert(std::size(kViewportRenderModeNames) == static_cast<size_t>(ViewportRenderMode::Count),
                  "kViewportRenderModeNames is out of step with ViewportRenderMode");

    inline constexpr bool isGBufferDebugMode(ViewportRenderMode mode) {
        return mode >= ViewportRenderMode::Albedo && mode < ViewportRenderMode::Count;
    }

    inline constexpr bool isWireframeMode(ViewportRenderMode mode) {
        return mode == ViewportRenderMode::Wireframe;
    }

    inline constexpr bool isPageFeedbackMode(ViewportRenderMode mode) {
        return mode == ViewportRenderMode::PageId
            || mode == ViewportRenderMode::PageLod
            || mode == ViewportRenderMode::Silhouette;
    }

    inline constexpr bool isScoutFeedbackMode(ViewportRenderMode mode) {
        return mode == ViewportRenderMode::SpikeHoles
            || mode == ViewportRenderMode::Silhouette;
    }

    inline constexpr uint32_t kSpikeOutcomeCount = 6;

    struct SpikeOutcomeInfo {
        const char* name;
        float r, g, b;
    };

    inline constexpr SpikeOutcomeInfo kSpikeOutcome[kSpikeOutcomeCount] = {
        { "Sky",         0.00f, 0.00f, 0.00f },
        { "Resident",    0.16f, 0.42f, 0.20f },
        { "Solid",       0.30f, 0.30f, 0.34f },
        { "SPIKE",       1.00f, 0.00f, 0.00f },
        { "Heightmap",   0.20f, 0.35f, 0.62f },
        { "Out of steps",0.75f, 0.55f, 0.10f },
    };

    enum class VoxelMeshDebugMode : uint32_t {
        Off = 0,
        Class,
        Cascade,

        Count
    };

    inline constexpr const char* kVoxelMeshDebugModeNames[] = {
        "Off",
        "Cache class",
        "Cascade"
    };
    static_assert(std::size(kVoxelMeshDebugModeNames) == static_cast<size_t>(VoxelMeshDebugMode::Count),
                  "kVoxelMeshDebugModeNames is out of step with VoxelMeshDebugMode");

    struct alignas(16) PushConstants {
        uint32_t vbIdx;
        uint32_t chunkId;
        uint32_t materialId;
        uint32_t extraData;
    };

    inline constexpr uint32_t packVoxelMeshDebug(VoxelMeshDebugMode mode,
                                                 uint32_t cascade, uint32_t drawClass) {
        return (static_cast<uint32_t>(mode) & 0xFu)
             | ((cascade   & 0xFu) << 4)
             | ((drawClass & 0x3u) << 8);
    }

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4324)
#endif

    struct alignas(256) SceneData {
        DirectX::XMMATRIX model;
        DirectX::XMMATRIX view;
        DirectX::XMMATRIX proj;
        DirectX::XMMATRIX mvp;
        DirectX::XMMATRIX prevMvp;
        DirectX::XMFLOAT2 jitter;
        DirectX::XMFLOAT2 _pad;
    };

    struct alignas(256) LightingData {
        DirectX::XMFLOAT4 cameraPos;
        DirectX::XMFLOAT4 lightDir;
        DirectX::XMFLOAT4 lightColor;
        uint32_t albedoTexIdx;
        uint32_t normalTexIdx;
        uint32_t emissiveAoTexIdx;
        uint32_t worldPosTexIdx;
        uint32_t velocityTexIdx;
        uint32_t viewMode;

        uint32_t pointLightsBufferIdx;
        uint32_t pointLightCount;
    };

    struct alignas(256) MaterialData {
        DirectX::XMFLOAT4 albedoColor;
        DirectX::XMFLOAT3 emissiveColor;
        float roughness;
        float metallic;
        float occlusion;
        uint32_t albedoTexIdx;
        uint32_t normalTexIdx;
        uint32_t metalRoughTexIdx;
        uint32_t aoTexIdx;
        uint32_t emissiveTexIdx;
        uint32_t heightTexIdx;
        float heightScale;

        uint32_t roughnessChannel;
        uint32_t metallicChannel;
    };

    static_assert(offsetof(MaterialData, roughnessChannel) == 68,
                  "MaterialData::roughnessChannel has drifted from cbuffer MaterialData in common.hlsli");
    static_assert(offsetof(MaterialData, metallicChannel) == 72,
                  "MaterialData::metallicChannel has drifted from cbuffer MaterialData in common.hlsli");

    struct alignas(256) VoxelWorldData {
        uint32_t gridDimensionsX;
        uint32_t gridDimensionsY;
        uint32_t gridDimensionsZ;
        uint32_t voxelPageSize;

        DirectX::XMFLOAT3 worldMin;
        float voxelSize;

        DirectX::XMFLOAT3 cameraPos{ 0.0f, 0.0f, 0.0f };

        uint32_t coarseCascadeMask = 0u;

        float lodMaxWorld[12] = {};
    };

    static_assert(offsetof(VoxelWorldData, cameraPos) == 32,
                  "VoxelWorldData::cameraPos has drifted from cbuffer VoxelWorldData in common.hlsli");
    static_assert(offsetof(VoxelWorldData, coarseCascadeMask) == 44,
                  "coarseCascadeMask must share cameraPos's row -- see cbuffer VoxelWorldData");
    static_assert(offsetof(VoxelWorldData, lodMaxWorld) == 48,
                  "the band table must start on a 16-byte row, where HLSL aligns a float4 array");
    static_assert(sizeof(VoxelWorldData::lodMaxWorld) / sizeof(float) % 4 == 0,
                  "the band table is float4 ROWS -- a length that is not a multiple of four "
                  "reads past the last row in the shader");

    struct alignas(256) DebugViewData {
        uint32_t albedoTexIdx;
        uint32_t normalTexIdx;
        uint32_t emissiveAoTexIdx;
        uint32_t depthTexIdx;

        uint32_t mode;
        float    projZ;
        float    projW;
        float    nearZ;

        float    farZ;

        uint32_t pageIdBufferIdx;
        uint32_t pageIdTiles;

        uint32_t spikeBufferIdx;
        uint32_t spikeTiles;

        uint32_t maxLod;
    };

    static_assert(offsetof(DebugViewData, farZ) == 32,
                  "DebugViewData::farZ has drifted from cbuffer DebugViewData in debug_view.hlsl");
    static_assert(offsetof(DebugViewData, pageIdBufferIdx) == 36,
                  "DebugViewData::pageIdBufferIdx has drifted from cbuffer DebugViewData in debug_view.hlsl");
    static_assert(offsetof(DebugViewData, spikeBufferIdx) == 44,
                  "DebugViewData::spikeBufferIdx must occupy the slot debug_view.hlsl calls "
                  "spikeBufferIdx -- it was the old debugPad and closes the fourth 16-byte row");
    static_assert(offsetof(DebugViewData, spikeTiles) == 48,
                  "DebugViewData::spikeTiles opens the fifth 16-byte row in debug_view.hlsl");
    static_assert(offsetof(DebugViewData, maxLod) == 52,
                  "DebugViewData::maxLod took the slot debug_view.hlsl called spikePad0");

    struct alignas(256) GridData {
        DirectX::XMMATRIX invViewProj;
        DirectX::XMMATRIX viewProj;
        DirectX::XMFLOAT4 cameraPos;

        DirectX::XMFLOAT4 minorColor;
        DirectX::XMFLOAT4 majorColor;
        DirectX::XMFLOAT4 axisXColor;
        DirectX::XMFLOAT4 axisZColor;

        float cellSize;
        float majorEvery;
        float lineThickness;
        float axisThickness;

        float fadeStart;
        float fadeEnd;
        float gridHeight;
        float opacity;
    };

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

    struct GridSettings {
        bool enabled = true;

        DirectX::XMFLOAT4 minorColor{ 0.36f, 0.38f, 0.42f, 0.55f };
        DirectX::XMFLOAT4 majorColor{ 0.55f, 0.58f, 0.63f, 0.85f };
        DirectX::XMFLOAT4 axisXColor{ 0.78f, 0.28f, 0.32f, 1.00f };
        DirectX::XMFLOAT4 axisZColor{ 0.28f, 0.48f, 0.82f, 1.00f };

        float cellSize      = 1.0f;
        float majorEvery    = 10.0f;
        float lineThickness = 1.0f;
        float axisThickness = 1.6f;

        float fadeStart = 60.0f;
        float fadeEnd   = 400.0f;
        float height    = 0.0f;
        float opacity   = 1.0f;
    };

    inline void extractPerspectivePlanes(const DirectX::XMMATRIX& projection,
                                         float& nearZ, float& farZ) {
        const float p33 = DirectX::XMVectorGetZ(projection.r[2]);
        const float p43 = DirectX::XMVectorGetZ(projection.r[3]);

        nearZ = (p33 != 0.0f) ? (-p43 / p33) : 0.0f;
        farZ  = (p33 != 1.0f) ? (nearZ * p33 / (p33 - 1.0f)) : 0.0f;
    }

    inline GridData makeGridData(const GridSettings& settings,
                                 const DirectX::XMMATRIX& view,
                                 const DirectX::XMMATRIX& projection) {
        const DirectX::XMMATRIX viewProjection = DirectX::XMMatrixMultiply(view, projection);

        GridData data = {};
        data.viewProj    = DirectX::XMMatrixTranspose(viewProjection);
        data.invViewProj = DirectX::XMMatrixTranspose(
            DirectX::XMMatrixInverse(nullptr, viewProjection));

        DirectX::XMStoreFloat4(&data.cameraPos,
            DirectX::XMMatrixInverse(nullptr, view).r[3]);

        data.minorColor = settings.minorColor;
        data.majorColor = settings.majorColor;
        data.axisXColor = settings.axisXColor;
        data.axisZColor = settings.axisZColor;

        data.cellSize      = settings.cellSize;
        data.majorEvery    = settings.majorEvery;
        data.lineThickness = settings.lineThickness;
        data.axisThickness = settings.axisThickness;

        data.fadeStart  = settings.fadeStart;
        data.fadeEnd    = settings.fadeEnd;
        data.gridHeight = settings.height;
        data.opacity    = settings.opacity;

        return data;
    }

    struct alignas(16) DrawIndirectArgs {
        uint32_t VertexCountPerInstance;
        uint32_t InstanceCount;
        uint32_t StartVertexLocation;
        uint32_t StartInstanceLocation;
    };

    struct alignas(4) DrawIndexedIndirectArgs {
        uint32_t IndexCountPerInstance;
        uint32_t InstanceCount;
        uint32_t StartIndexLocation;
        int32_t  BaseVertexLocation;
        uint32_t StartInstanceLocation;
    };

    struct alignas(4) TileInstance {
        uint32_t packedXZ;
    };

    struct alignas(8) ShellInstance {
        uint16_t x;
        uint16_t y;
        uint16_t z;
        uint16_t color565;
    };

    static_assert(sizeof(ShellInstance) == 8,
        "ShellInstance layout mismatch - must match src/kernels/render.cu");
    static_assert(alignof(ShellInstance) == 8,
        "ShellInstance alignment mismatch - must match src/kernels/render.cu");
}
