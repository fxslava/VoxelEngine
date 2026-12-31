#pragma once
#include <DirectXMath.h>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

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
        "Page LODs"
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
            || mode == ViewportRenderMode::PageLod;
    }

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
        uint32_t w6Pool,w6Table,w6Enabled,w6View;
        DirectX::XMFLOAT4 w6Grid;
        DirectX::XMFLOAT4X4 lightVP[4];
        DirectX::XMFLOAT4 splitEnds, shadowPitch, sky, fixture;
        uint32_t shadowMap, cascadeCount, shadowSize, pcf;
        float depthBias, normalBias;
        uint32_t lightingView, lightingFrame;
        DirectX::XMFLOAT4 volume;
        uint32_t cells, pages, atlas, jobs;
        float spacing, history, indirectScale;
        uint32_t useProbes;
        DirectX::XMFLOAT4 cine[24];
        uint32_t captureGrid;
        uint32_t geoHeight,geoQuality,geoIsolated;
        DirectX::XMFLOAT4 geoLight,geoBump,geoLayerBump,geoAO,geoFootprint;
        DirectX::XMFLOAT4 environment[8];
        DirectX::XMUINT4 vegViews;
        DirectX::XMFLOAT4 vegDistance,vegControls,vegBoost;
        DirectX::XMUINT4 vegTexture;
        DirectX::XMFLOAT4 vegGrainParams,vegMorph,vegStatsParams;
        DirectX::XMFLOAT4 vistaContact,vistaSurface;
        DirectX::XMUINT4 astroView,astroMeta;
        DirectX::XMFLOAT4 astroAxis,astroGain,astroOptics;
        DirectX::XMUINT4 graphViews;
    };

    static_assert(offsetof(LightingData, cine)==512, "Cinematic shader constants drifted");
    static_assert(offsetof(LightingData, vegViews)==1120, "Vegetation material constants drifted");
    static_assert(offsetof(LightingData, vegTexture)==1184, "Vegetation survey constants drifted");
    static_assert(offsetof(LightingData, environment)==992, "Environment shader constants drifted");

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
        DirectX::XMFLOAT4 sectionClip{}; // signed world plane, disabled when zero
        DirectX::XMFLOAT4 isolationLo{}, isolationHi{}; // lo.w = 0 off, +1 inside, -1 outside
    };

    static_assert(offsetof(VoxelWorldData, sectionClip) == 96, "section plane must follow all LOD rows");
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
        uint32_t maxLod;
    };

    static_assert(offsetof(DebugViewData, farZ) == 32,
                  "DebugViewData::farZ has drifted from cbuffer DebugViewData in debug_view.hlsl");
    static_assert(offsetof(DebugViewData, pageIdBufferIdx) == 36,
                  "DebugViewData::pageIdBufferIdx has drifted from cbuffer DebugViewData in debug_view.hlsl");
    static_assert(offsetof(DebugViewData, maxLod) == 44,
                  "DebugViewData::maxLod closes the fourth 16-byte row in debug_view.hlsl, "
                  "where the two spike fields used to sit");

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

    // The 3D SVO cursor as the GPU draws it. One world AABB, stroked as twelve
    // screen-space-thick edges -- the wireframe is real geometry now, so it can be
    // depth-tested against the scene instead of being painted over it.
    struct alignas(256) CursorBoxData {
        DirectX::XMMATRIX viewProj;

        DirectX::XMFLOAT4 boxMin;
        DirectX::XMFLOAT4 boxMax;
        DirectX::XMFLOAT4 color;

        // x = half stroke width in pixels, y/z = viewport size, w = unused.
        DirectX::XMFLOAT4 params;
    };

    // ---- BATCHED DEBUG BOXES -------------------------------------------------------
    //
    // CursorBoxPass draws ONE box from a constant buffer, which is right for a cursor and
    // useless for a clipmap: eleven nested windows plus every populated cell inside them is
    // a few hundred boxes that all have to be on screen at once to be comparable. This is
    // the same twelve-edge stroking, instanced, with the geometry in an array.
    //
    // The cap is a cbuffer, not a taste: 1024 boxes at 48 bytes is 48 KiB against D3D12's
    // 64 KiB constant buffer limit. A view that needs more should become a structured
    // buffer, not a bigger array.
    inline constexpr uint32_t kMaxDebugBoxes = 1024;

    inline constexpr uint32_t kDebugBoxFloat4s = 3;   // min, max, colour

    struct alignas(256) DebugBoxData {
        DirectX::XMMATRIX viewProj;

        // x = half stroke width in pixels, y/z = viewport size, w = unused.
        DirectX::XMFLOAT4 params;

        // x = wireframe boxes, starting at 0.
        // y = solid boxes, starting AT x -- one array, two draws, so a cell can be stroked
        //     and filled without being uploaded twice.
        DirectX::XMFLOAT4 counts;

        DirectX::XMFLOAT4 boxes[kMaxDebugBoxes * kDebugBoxFloat4s];
    };

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

    // One box as the editor names it. World space already -- projecting a toroidal cell
    // into world is the caller's job and the one piece of arithmetic in this whole view
    // that can be wrong in a way that still looks plausible, so it is done once, in
    // editor code, next to the world config it needs.
    struct DebugBox {
        DirectX::XMFLOAT3 min{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 max{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT4 color{ 1.0f, 1.0f, 1.0f, 1.0f };
    };

    // What the editor asks for; DebugBoxData is what the shader reads. Kept apart for the
    // same reason the grid and the cursor keep the two apart.
    struct DebugBoxSettings {
        bool enabled = false;

        // Stroked outlines -- the window bounds. Drawn thick, always on top of the fills.
        std::vector<DebugBox> wireframe;

        // Semi-transparent fills -- the populated cells. Alpha comes from each box's own
        // colour, so a colour mode can fade by size or by age without a second uniform.
        std::vector<DebugBox> solid;

        float thickness = 2.0f;

        // Depth-tested, the scene occludes what is behind it and the boxes read as sitting
        // IN the world. Off, the whole clipmap is painted over everything -- which is what
        // you want when the question is "where is the window", not "what is in front".
        bool depthTest = true;

        bool empty() const { return wireframe.empty() && solid.empty(); }
    };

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

    // What the editor asks for; CursorBoxData is what the shader reads. Separate for the
    // same reason the grid keeps the two apart: this one is UI state, live-edited, and
    // holds no matrices.
    struct CursorBoxSettings {
        bool enabled = false;

        // ZERO-SIZED WHEN DISABLED, deliberately. A stale box is worse than no box.
        DirectX::XMFLOAT3 boxMin{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 boxMax{ 0.0f, 0.0f, 0.0f };

        DirectX::XMFLOAT4 color{ 1.0f, 1.0f, 1.0f, 1.0f };

        float thickness = 2.0f;

        // The Necker-cube switch. Depth-tested, the scene hides the far edges and the box
        // reads as a box sitting IN the world; without it the wireframe is painted over
        // everything and the eye cannot tell near from far.
        bool depthTest = true;
    };

    // ONE TEXEL OF GBuffer_WorldPos, on request.
    //
    // The rasterizer already wrote the exact world point behind every pixel; asking for it
    // back is a copy, not a search. That is what makes cursor placement O(1) -- no DDA, no
    // AABB tests, no dependence on which cascades happen to be resident -- and it is exact
    // to the surface rather than to a chunk boundary.
    //
    // The answer arrives LATER. A texture-to-buffer copy has to be fenced before the CPU
    // may map it, so a probe fired this frame lands once its ring slot comes back around.
    // Callers match the answer to the question with `id`, which is why this carries one:
    // two clicks in quick succession are otherwise indistinguishable, and the stale one
    // would win.
    struct WorldPosProbeRequest {
        bool active = false;

        uint32_t pixelX = 0;
        uint32_t pixelY = 0;

        // Zero is "no probe has ever been asked for", so a result stamped 0 is never
        // matched against a real request.
        uint64_t id = 0;
    };

    struct WorldPosProbeResult {
        bool valid = false;

        uint64_t id = 0;

        uint32_t pixelX = 0, pixelY = 0;

        DirectX::XMFLOAT3 world{ 0.0f, 0.0f, 0.0f };

        // The alpha the G-buffer carried: false means the rasterizer saw SKY at this pixel
        // and `world` is the clear value, not a position. See core::kWorldPosNoGeometry.
        bool isGeometry = false;
    };

    inline CursorBoxData makeCursorBoxData(const CursorBoxSettings& settings,
                                           const DirectX::XMMATRIX& view,
                                           const DirectX::XMMATRIX& projection,
                                           uint32_t width, uint32_t height) {
        CursorBoxData data = {};
        data.viewProj = DirectX::XMMatrixTranspose(DirectX::XMMatrixMultiply(view, projection));

        data.boxMin = DirectX::XMFLOAT4(settings.boxMin.x, settings.boxMin.y, settings.boxMin.z, 0.0f);
        data.boxMax = DirectX::XMFLOAT4(settings.boxMax.x, settings.boxMax.y, settings.boxMax.z, 0.0f);
        data.color  = settings.color;

        data.params = DirectX::XMFLOAT4(settings.thickness * 0.5f,
                                        static_cast<float>(width),
                                        static_cast<float>(height),
                                        0.0f);
        return data;
    }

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
