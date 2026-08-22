#pragma once
#include <DirectXMath.h>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace renderer {

    // ==========================================================================
    // VIEWPORT RENDER MODE
    //
    // What the viewport is being asked to show -- the editor's equivalent of
    // Unreal's View Modes. One enum drives three quite different mechanisms, so
    // it is worth being explicit about which is which:
    //
    //   Lit        the pipeline as it ships. Nothing is overridden.
    //   Wireframe  a rasteriser state, not a shader. The G-buffer passes bind a
    //              second PSO whose FillMode is WIREFRAME and everything
    //              downstream -- lighting, grid, TAA, tonemap -- runs untouched,
    //              so the edges come out lit rather than as flat lines.
    //   the rest   a *replacement* for the lighting resolve. DebugViewPass
    //              writes SceneColor from one G-buffer channel and LightingPass
    //              is switched off, because both write the same target and the
    //              second one to run would simply overwrite the first.
    //
    // Held as uint32_t because the value is also a constant-buffer field:
    // DebugViewData::mode below is this enum, and debug_view.hlsl switches on
    // the same numbering. Do not renumber one without the other.
    // ==========================================================================
    enum class ViewportRenderMode : uint32_t {
        Lit = 0,
        Wireframe,
        Albedo,
        Normals,
        Roughness,
        Metallic,
        Depth,

        /// The screen-space PageID feedback buffer, drawn as flat colour per
        /// 8x8 tile: hue from the chunk index, brightness from the cascade the
        /// frame asked for. It is the ONLY way to see what the paging system is
        /// actually being told -- everything else about the feedback loop is a
        /// counter, and a counter cannot show that half the screen is reporting
        /// the wrong cascade or that a whole region reports nothing at all.
        PageId,

        /// The SAME buffer, coloured by the CASCADE alone: one flat, saturated
        /// colour per LOD, no chunk hash mixed in.
        ///
        /// ══ WHY TWO MODES OVER ONE BUFFER ═══════════════════════════════════
        ///
        /// They answer different questions and each is nearly useless at the
        /// other's. PageId hashes the chunk index into the hue, so it shows
        /// where the chunk BOUNDARIES fall and whether the screen-to-chunk
        /// mapping is aligned -- and it deliberately makes neighbouring chunks
        /// unrelated colours, which is exactly what stops you seeing a cascade
        /// band. This mode throws the identity away and keeps only the cascade,
        /// so a LOD boundary is a hard edge between two named colours and
        /// "the far field is being requested at LOD1" is a thing you can read
        /// off the screen from across the room.
        ///
        /// That is the question the paging loop has never had a direct answer
        /// to. Every other signal is a counter, and a counter cannot distinguish
        /// "the feedback is asking for the right cascades" from "the feedback is
        /// asking for the wrong ones consistently".
        PageLod,

        /// What the SVO SCOUT found, one colour per outcome per ray tile.
        ///
        /// The other two views read the RASTER feedback buffer, which can only
        /// report chunks that are already being drawn -- so neither can show a
        /// hole, by construction. This reads the scout's own per-ray record:
        /// where the march met geometry it could not read, and asked for it.
        ///
        /// A SPIKE is painted from the cascade thermogradient at the LOD it was
        /// found at, so this view and PageLod are one colour language; the other
        /// outcomes stay muted, and a ray that reached the far plane having met
        /// nothing is strict black.
        ///
        /// The ray grid is the scout's, not the viewport's, so the picture is a
        /// fixed 240x135-ish lattice regardless of window size. That is the pass
        /// being shown honestly rather than a resolution artefact.
        SpikeHoles,

        /// The two feedback buffers ANDed: bright magenta where the scout's ray
        /// met solid geometry and the raster feedback reported no page for the
        /// same direction.
        ///
        /// A hole in the world is either "nobody asked" or "somebody asked and
        /// it never arrived", and no counter separates them -- both show as a
        /// resident pool that is not full. This paints the first case directly:
        /// geometry is standing there, and the feedback loop produced nothing
        /// for it.
        Silhouette,

        Count
    };

    // Labels for the viewport's mode selector, indexed by the enum. Kept beside
    // the enum so a mode added there without a name here fails the static_assert
    // rather than showing an empty row in the combo.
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

    // True for the modes DebugViewPass serves -- the ones that read a G-buffer
    // channel and bypass the lighting resolve entirely.
    //
    // Wireframe is deliberately NOT one of them: it changes how the G-buffer is
    // rasterised and then lets the ordinary deferred path resolve it.
    inline constexpr bool isGBufferDebugMode(ViewportRenderMode mode) {
        return mode >= ViewportRenderMode::Albedo && mode < ViewportRenderMode::Count;
    }

    inline constexpr bool isWireframeMode(ViewportRenderMode mode) {
        return mode == ViewportRenderMode::Wireframe;
    }

    /// True for the modes that read the PageID feedback buffer. Asked in three
    /// places -- the pass's resource declaration, its execute body and its
    /// enable predicate -- and they must agree, because declaring the buffer
    /// without reading it wastes a barrier and reading it without declaring it
    /// is an unbound descriptor.
    inline constexpr bool isPageFeedbackMode(ViewportRenderMode mode) {
        return mode == ViewportRenderMode::PageId
            || mode == ViewportRenderMode::PageLod
            || mode == ViewportRenderMode::Silhouette;
    }

    /// True for the mode that reads the SCOUT's per-ray buffer. A separate
    /// question from isPageFeedbackMode(): different producer, different buffer,
    /// different tile grid, and the two can be unavailable independently.
    inline constexpr bool isScoutFeedbackMode(ViewportRenderMode mode) {
        return mode == ViewportRenderMode::SpikeHoles
            || mode == ViewportRenderMode::Silhouette;
    }

    // ══════════════════ THE SPIKE VIEW'S PALETTE ══════════════════
    //
    // Mirrored by kSpikeColour in debug_view.hlsl, which cannot include this
    // header. SpikeVisualiserTest parses the deployed shader and fails if the
    // two drift -- the same guard PageId's palette carries, for the same reason:
    // a legend that disagrees with the picture lets somebody read a confident
    // wrong conclusion off the screen.
    //
    // Indexed by the outcome in the top four bits of a scout tile record; see
    // SCOUT_TILE_* in src/kernels/svo_scout.cu.
    inline constexpr uint32_t kSpikeOutcomeCount = 6;

    struct SpikeOutcomeInfo {
        const char* name;
        float r, g, b;
    };

    inline constexpr SpikeOutcomeInfo kSpikeOutcome[kSpikeOutcomeCount] = {
        { "Sky",         0.00f, 0.00f, 0.00f },  // no ray, or a ray that met no geometry
        { "Resident",    0.16f, 0.42f, 0.20f },  // stopped on readable geometry
        { "Solid",       0.30f, 0.30f, 0.34f },  // a uniformly solid page
        { "SPIKE",       1.00f, 0.00f, 0.00f },  // pending geometry, requested; shaded by cascade
        { "Heightmap",   0.20f, 0.35f, 0.62f },  // out of steps inside heightmap columns
        { "Out of steps",0.75f, 0.55f, 0.10f },  // ran out of steps inside geometry
    };

    // ══════════════════ THE VOXEL CACHE DEBUG VIEW ══════════════════
    //
    // Rule 5 of the virtual-geometry pipeline. Not a ViewportRenderMode: those
    // replace the whole picture with one G-buffer channel, and this one has to
    // be readable AGAINST the lit scene -- the question it answers is "which
    // parts of what I am looking at are not the detail I asked for", which is
    // meaningless without the scene around it.
    //
    // ⚠️ IT TINTS, IT DOES NOT REPLACE, and that is why it lives in the
    // voxel shader rather than in DebugViewPass. Every voxel draw is already
    // grouped by class (MeshResolution::MeshLodBlend), so the mode is one push
    // constant per group and costs two extra ExecuteIndirects per cascade.
    enum class VoxelMeshDebugMode : uint32_t {
        /// The shipping path. The solid group is ONE ExecuteIndirect and the
        /// shader's branch is never taken.
        Off = 0,

        /// Green where the cascade drawn is the cascade the bands asked for,
        /// blue where the region is still live CSG, and a yellow-to-red ramp on
        /// a rule-4 fallback -- redder the coarser the substitute.
        Class,

        /// Hue by the cascade actually drawn, ignoring class. For reading the
        /// LOD transitions themselves rather than the failures.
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

    // ==========================================
    // Register: b0 (Root Constants / Push Constants)
    // Size: strictly 16 bytes (4 x uint32_t)
    // ==========================================
    struct alignas(16) PushConstants {
        uint32_t vbIdx;       // Vertex buffer index (or inVertIdx for compute)
        uint32_t chunkId;     // Submesh/chunk index (or inIdxIdx for compute)
        uint32_t materialId;  // Material ID (or outUavIdx for compute)
        uint32_t extraData;   // Free slot for padding or custom logic
    };

    // ══════════════════ extraData, FOR THE CACHED-MESH DRAWS ══════════════════
    //
    // b0 is four uints and the other three are spoken for on this path (see
    // voxel_shell.hlsl's header). extraData was the one free slot and this is
    // what it now carries:
    //
    //     bits 0..3    VoxelMeshDebugMode. Zero means the shader returns
    //                  immediately, which is the shipping path.
    //     bits 4..7    the cascade actually being drawn, 0..10.
    //     bits 8..9    MeshResolution::DrawLabel -- procedural, layer, fallback.
    //
    // ⚠️ PACKED HERE AND UNPACKED IN HLSL, WITH NO SHARED DECLARATION. The
    // same situation svo_page_state.cuh is in and handled the same way: matching
    // literals on both sides, so a shift can only change by two deliberate
    // edits. A mismatch is not a crash -- it is a debug view that quietly
    // reports the wrong cascade, which is worse than one that does not draw.
    inline constexpr uint32_t packVoxelMeshDebug(VoxelMeshDebugMode mode,
                                                 uint32_t cascade, uint32_t drawClass) {
        return (static_cast<uint32_t>(mode) & 0xFu)
             | ((cascade   & 0xFu) << 4)
             | ((drawClass & 0x3u) << 8);
    }

    // ==========================================
    // HLSL constant buffers (b1..b4).
    //
    // These carry alignas(256) because DX12 requires CBV allocations to be
    // 256-byte aligned. The compiler therefore pads them, which is exactly the
    // intent -- so C4324 ("structure was padded due to alignment specifier") is
    // pure noise here and is suppressed for this block only. Do NOT widen this
    // region: outside it, C4324 usually signals an accidental layout bug.
    // ==========================================
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4324)
#endif

    // ==========================================
    // Register: b1 (Constant Buffer View)
    // Size: multiple of 256 bytes (DX12 requirement for CBVs)
    // ==========================================
    struct alignas(256) SceneData {
        DirectX::XMMATRIX model;
        DirectX::XMMATRIX view;
        DirectX::XMMATRIX proj;
        DirectX::XMMATRIX mvp;
        DirectX::XMMATRIX prevMvp; // The object's matrix in the previous frame
        DirectX::XMFLOAT2 jitter;  // Camera offset (in UV coordinates: -1..1)
        DirectX::XMFLOAT2 _pad;    // Alignment to 16 bytes
    };

    // ==========================================
    // Register: b1 (uses the same CBV slot as SceneData)
    // ==========================================
    struct alignas(256) LightingData {
        DirectX::XMFLOAT4 cameraPos;
        DirectX::XMFLOAT4 lightDir;   // xyz = direction, w = intensity
        DirectX::XMFLOAT4 lightColor; // rgb = color
        uint32_t albedoTexIdx;
        uint32_t normalTexIdx;
        uint32_t emissiveAoTexIdx;
        uint32_t worldPosTexIdx;
        uint32_t velocityTexIdx; 
        uint32_t viewMode; // Our g_viewMode
        // --- [NEW] FOR POINT LIGHTS ---
        uint32_t pointLightsBufferIdx; // StructuredBuffer index in the bindless heap
        uint32_t pointLightCount;      // How many lights in the frame
    };

	// ==========================================
    // Register: b2 (Material Data)
    //
    // Layout must stay byte-for-byte identical to cbuffer MaterialData in
    // src/shaders/common.hlsli. Every field here is a scalar or a float4 on a
    // 16-byte boundary, which is what keeps HLSL's packing rules from splitting
    // one across a row -- append scalars at the end and both stay in step.
    // ==========================================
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

        // Which channel of metalRoughTexIdx feeds each scalar -- a
        // core::TextureChannel, as an index the shader turns into a mask.
        //
        // Zero (= R) is a meaningful default and not merely a filler: the
        // reflected MaterialComponent path zero-fills this buffer and only writes
        // the properties a scene sets, so an unset routing has to shade the same
        // way through both paths.
        uint32_t roughnessChannel;
        uint32_t metallicChannel;
    };

    // The whole struct is memcpy'd into the b2 CBV by MaterialLibrary::bake(), so
    // C++'s idea of where a field sits has to be HLSL's. These two numbers are
    // read straight off the packing DXC reports for cbuffer MaterialData:
    //
    //     dxc -T ps_6_2 -E PSMain -I src/shaders src/shaders/pbr.hlsl -Fc -
    //
    // which lists roughnessChannel at 68 and metallicChannel at 72 for a total of
    // 76 bytes. A field inserted above them rather than appended moves one side
    // and not the other, and the symptom is a material that samples a texture
    // index as a channel index -- so it fails here instead.
    static_assert(offsetof(MaterialData, roughnessChannel) == 68,
                  "MaterialData::roughnessChannel has drifted from cbuffer MaterialData in common.hlsli");
    static_assert(offsetof(MaterialData, metallicChannel) == 72,
                  "MaterialData::metallicChannel has drifted from cbuffer MaterialData in common.hlsli");

    // ==========================================
    // [NEW] Register: b4 (Voxel World Config)
    // ==========================================
    struct alignas(256) VoxelWorldData {
        uint32_t gridDimensionsX;
        uint32_t gridDimensionsY;
        uint32_t gridDimensionsZ;
        uint32_t voxelPageSize;

        DirectX::XMFLOAT3 worldMin;
        float voxelSize;

        // Only PageIdFeedbackPass fills these; see the note in common.hlsli.
        // Zero-initialised everywhere else, which the shader reads as "no bands
        // published", not as an error.
        DirectX::XMFLOAT3 cameraPos{ 0.0f, 0.0f, 0.0f };

        // ══ WHICH CASCADES ARE ADDRESSED BY GROUP RATHER THAN BY CHUNK ══════
        //
        // Bit l set means cascade l's page table is indexed by GROUP -- 2x2x2
        // chunks at LOD1, 4x4x4 at LOD2 -- so a feedback entry naming that
        // cascade must carry a group index, not a macro index. Zero is the
        // pre-migration layout and is what every pass but PageIdFeedbackPass
        // leaves here.
        //
        // Shares cameraPos's 16-byte row, which is what keeps the band table
        // below starting on a row boundary. A uint in a float row is legal:
        // HLSL packs by 4-byte slot and the shader declares its half as a uint.
        uint32_t coarseCascadeMask = 0u;

        // ══ THE BAND TABLE, AND WHY IT IS float4 ROWS RATHER THAN float[11] ══
        //
        // Outer edge of each cascade, in WORLD units, cascade 0 first. With
        // eleven cascades the three named scalars this replaced would have had
        // to become eleven, and the packing is what makes the array form
        // cheaper than that rather than more expensive: HLSL gives every
        // element of a `float arr[11]` cbuffer array its own 16-byte row --
        // 176 bytes for 44 bytes of data -- whereas three float4s are 48 bytes
        // and index as `rows[l >> 2][l & 3]`.
        //
        // Twelve slots for eleven cascades. The twelfth is padding and is never
        // read; sizing the array to ceil(SVO_MAX_LODS / 4) is what keeps a
        // twelfth cascade from silently reading off the end.
        //
        // ⚠️ A ZERO ENTRY MEANS "NEVER PUBLISHED", NOT "A BAND OF ZERO WIDTH".
        // The shader treats a zero cascade-0 edge as "everything is LOD0",
        // which over-reports detail -- the direction that costs a bake and
        // never hides one. Every consumer of this leans the same way.
        float lodMaxWorld[12] = {};
    };

    // The whole struct is memcpy'd into the b4 CBV, so C++'s idea of where a
    // field sits has to be HLSL's. HLSL packs a float3 followed by a float into
    // one 16-byte row, which is what puts cameraPos at 32 and coarseCascadeMask
    // at 44 -- a field inserted above them rather than appended moves one side
    // and not the other, and the symptom is a feedback pass that reads a band
    // edge as a camera coordinate.
    //
    // The band table has to start on a 16-byte boundary because HLSL aligns a
    // float4 array to one. That is the whole reason coarseCascadeMask sits in
    // cameraPos's row rather than after it.
    static_assert(offsetof(VoxelWorldData, cameraPos) == 32,
                  "VoxelWorldData::cameraPos has drifted from cbuffer VoxelWorldData in common.hlsli");
    static_assert(offsetof(VoxelWorldData, coarseCascadeMask) == 44,
                  "coarseCascadeMask must share cameraPos's row -- see cbuffer VoxelWorldData");
    static_assert(offsetof(VoxelWorldData, lodMaxWorld) == 48,
                  "the band table must start on a 16-byte row, where HLSL aligns a float4 array");
    static_assert(sizeof(VoxelWorldData::lodMaxWorld) / sizeof(float) % 4 == 0,
                  "the band table is float4 ROWS -- a length that is not a multiple of four "
                  "reads past the last row in the shader");

    // ==========================================
    // Register: b3 (shares the LightingData slot)
    //
    // Bound by DebugViewPass, which runs *instead of* the lighting resolve --
    // so the two can never be bound by the same draw and reusing the slot costs
    // no new root-signature entry. Same trick GridData plays with b1 below.
    //
    // Layout must stay byte-for-byte identical to cbuffer DebugViewData in
    // src/shaders/debug_view.hlsl. The three rows below are 16 bytes each,
    // which is what keeps HLSL's packing rules from splitting a field across
    // one of them.
    // ==========================================
    struct alignas(256) DebugViewData {
        uint32_t albedoTexIdx;      // rgb = albedo,   a = metallic
        uint32_t normalTexIdx;      // rgb = normal,   a = roughness
        uint32_t emissiveAoTexIdx;  // rgb = emissive, a = ambient occlusion
        uint32_t depthTexIdx;       // R32_FLOAT view over the hardware depth buffer

        uint32_t mode;              // a ViewportRenderMode
        float    projZ;             // projection _33, for the depth linearisation
        float    projW;             // projection _43
        float    nearZ;

        float    farZ;

        // ── The PageId view mode; zero and unread for every other mode ───────
        //
        // pageIdBufferIdx is a UAV index rather than an SRV one, and reading a
        // UAV from a pixel shader is deliberate: the buffer is produced by the
        // feedback dispatch two passes earlier and leaving it in
        // UNORDERED_ACCESS costs no transition, whereas an SRV view of it would
        // need a state change on a resource the graph is about to hand back to
        // the same UAV next frame.
        //
        // pageIdTiles is x in the low 16 bits and y in the high, exactly as the
        // feedback shader's own extraData packs it -- one spelling of the tile
        // grid rather than two that could disagree about a rounding.
        uint32_t pageIdBufferIdx;
        uint32_t pageIdTiles;

        // ── The Spike view; zero and unread for every other mode ─────────────
        //
        // A UAV index, exactly as pageIdBufferIdx is. Not a preference: the
        // shader reads it through RWUintBuffers[] because that is the one
        // bindless space holding stride-4 uint buffers, and every SRV space is
        // already taken by a structured type of a different stride -- which a
        // uint view of would be a stride mismatch, i.e. undefined.
        //
        // spikeTiles packs x low / y high exactly as pageIdTiles does. Zero
        // means the scout never dispatched with a buffer attached, which the
        // shader draws as unavailable rather than indexing nothing.
        uint32_t spikeBufferIdx;
        uint32_t spikeTiles;

        /// Cascades the live chain runs, so the shader's ramps normalise to the
        /// real depth instead of to a compiled-in three.
        uint32_t maxLod;
    };

    // The b3 block is memcpy'd whole, so these offsets are HLSL's packing rules
    // rather than a preference: farZ ends the third 16-byte row and the two
    // PageId fields open the fourth. A field inserted rather than appended moves
    // one side and not the other.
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

    // ==========================================
    // EDITOR GRID
    //
    // Bound at b1 (the SceneDataCBV slot) by the grid pass. The grid shader does
    // not include common.hlsli, so reusing that slot costs no new root-signature
    // entry and cannot clash with SceneData -- only one of the two is ever bound
    // by a given draw.
    //
    // Layout must stay byte-for-byte identical to cbuffer GridData in
    // src/shaders/grid.hlsl. Matrices are uploaded transposed, matching the
    // mul(vector, matrix) convention every other shader in the tree uses.
    // ==========================================
    struct alignas(256) GridData {
        DirectX::XMMATRIX invViewProj;   // clip -> world, for the per-pixel ray
        DirectX::XMMATRIX viewProj;      // world -> clip, for the SV_Depth write
        DirectX::XMFLOAT4 cameraPos;     // xyz = eye position

        DirectX::XMFLOAT4 minorColor;    // rgb + per-layer opacity
        DirectX::XMFLOAT4 majorColor;
        DirectX::XMFLOAT4 axisXColor;    // the world X axis line (z == 0)
        DirectX::XMFLOAT4 axisZColor;    // the world Z axis line (x == 0)

        float cellSize;                  // world units between minor lines
        float majorEvery;                // a major line every N cells
        float lineThickness;             // minor line width, in pixels
        float axisThickness;             // axis line width, in pixels

        float fadeStart;                 // distance where the fade begins
        float fadeEnd;                   // distance where the grid is gone
        float gridHeight;                // the plane's world Y
        float opacity;                   // master multiplier
    };

#if defined(_MSC_VER)
#pragma warning(pop) // 4324 -- end of the aligned constant-buffer block
#endif

    // ==========================================
    // Editor grid, as the UI edits it.
    //
    // Deliberately separate from GridData: this is the authored state (plain
    // colours and distances), while GridData is the per-frame GPU packing with
    // the camera matrices folded in. The UI never has to know about either the
    // matrices or the 256-byte CBV alignment.
    // ==========================================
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

    // ==========================================================================
    // Recovers the near and far planes from a left-handed perspective matrix.
    //
    // XMMatrixPerspectiveFovLH writes
    //
    //     _33 =  f / (f - n)          _43 = -n * f / (f - n)
    //
    // and those two invert cleanly:
    //
    //     _43 / _33 = -n              =>  n = -_43 / _33
    //     _33 (f - n) = f             =>  f =  n * _33 / (_33 - 1)
    //
    // which is why the debug view pass needs no camera object of its own -- the
    // projection matrix it is already handed carries both planes. The guards
    // cover an orthographic or otherwise degenerate matrix, where the algebra
    // above divides by zero; the pass falls back to raw NDC depth there.
    // ==========================================================================
    inline void extractPerspectivePlanes(const DirectX::XMMATRIX& projection,
                                         float& nearZ, float& farZ) {
        const float p33 = DirectX::XMVectorGetZ(projection.r[2]);
        const float p43 = DirectX::XMVectorGetZ(projection.r[3]);

        nearZ = (p33 != 0.0f) ? (-p43 / p33) : 0.0f;
        farZ  = (p33 != 1.0f) ? (nearZ * p33 / (p33 - 1.0f)) : 0.0f;
    }

    // Packs authored settings plus this frame's camera into the GPU layout.
    //
    // Shared by both grid call sites -- the deferred GridPass and the editor
    // viewport -- so the two can never drift on matrix conventions. Matrices go
    // up transposed to match mul(vector, matrix) in the shader; the camera
    // position falls out of the inverse view matrix's translation row.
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

    // --- !!! These are the new CUDA contracts that globalRootSignature must account for

    // 16 bytes: for classic DrawInstanced (voxels)
    struct alignas(16) DrawIndirectArgs {
        uint32_t VertexCountPerInstance; 
        uint32_t InstanceCount;          
        uint32_t StartVertexLocation;    
        uint32_t StartInstanceLocation;  
    };

    // 20 bytes: for DrawIndexedInstanced (landscape patch tiles)
    struct alignas(4) DrawIndexedIndirectArgs {
        uint32_t IndexCountPerInstance;
        uint32_t InstanceCount;
        uint32_t StartIndexLocation;
        int32_t  BaseVertexLocation;
        uint32_t StartInstanceLocation;
    };

    // 4 bytes per heightmap patch instance
    struct alignas(4) TileInstance {
        uint32_t packedXZ; // [16-bit X] [16-bit Z]
    };

    // 8 bytes per shell voxel instance.
    // Must stay byte-for-byte identical to ShellInstance in src/kernels/render.cu,
    // which writes this buffer from CUDA. The kernel names the last field
    // packedNormal; it occupies the same 2 bytes at offset 6.
    struct alignas(8) ShellInstance {
        uint16_t x;
        uint16_t y;
        uint16_t z;
        uint16_t color565; // RGB565 voxel color (white for now: 0xFFFF)
    };
    // 20 bytes: one per-chunk Cubes draw, for the cached representation.
    //
    // Matches a command signature of { addConstant(b0, offset 1, 1 value),
    // addDrawInstanced() }. The leading uint32 lands in PushConstants::chunkId,
    // which the shell vertex shader adds to SV_InstanceID to reach that chunk's
    // block inside the shared pool -- StartInstanceLocation cannot do it,
    // because it does not reach SV_InstanceID and the instances are read from a
    // StructuredBuffer rather than fetched by the input assembler.
    static_assert(sizeof(ShellInstance) == 8,
        "ShellInstance layout mismatch - must match src/kernels/render.cu");
    static_assert(alignof(ShellInstance) == 8,
        "ShellInstance alignment mismatch - must match src/kernels/render.cu");
}