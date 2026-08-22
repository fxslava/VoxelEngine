// ============================================================================
// G-BUFFER DEBUG VIEW
//
// One full-screen triangle that writes SceneColor in place of the lighting
// resolve. It serves the viewport's Albedo, Normals, Roughness, Metallic and
// Depth modes, the two PageID views, the Spike view and the Silhouette view --
// the last three read compute buffers rather than a G-buffer channel. Lit and
// Wireframe never reach this shader; the C++ side does not add the pass.
//
// Deliberately does NOT include common.hlsli: DebugViewData occupies register
// b3, the slot that header gives to LightingData. Only one of the two is ever
// bound by a draw -- this pass runs precisely when the lighting pass does not.
//
// The cbuffer layout must stay byte-for-byte identical to
// renderer::DebugViewData in src/core/renderContracts.h, and the mode values
// must match renderer::ViewportRenderMode.
// ============================================================================

cbuffer PushConstants : register(b0)
{
    uint dbgPad0;
    uint dbgPad1;
    uint dbgPad2;
    uint dbgPad3;
};

cbuffer DebugViewData : register(b3)
{
    uint  albedoTexIdx;      // rgb = albedo,   a = metallic
    uint  normalTexIdx;      // rgb = normal,   a = roughness
    uint  emissiveAoTexIdx;  // rgb = emissive, a = ambient occlusion
    uint  depthTexIdx;       // R32_FLOAT view over the hardware depth buffer

    uint  mode;              // renderer::ViewportRenderMode
    float projZ;             // projection _33
    float projW;             // projection _43
    float nearZ;

    float farZ;
    uint  pageIdBufferIdx;   // UAV index of the per-tile feedback buffer
    uint  pageIdTiles;       // tilesX in the low 16 bits, tilesY in the high
    uint  spikeBufferIdx;    // UAV index of the scout's per-ray buffer

    uint  spikeTiles;        // the SCOUT's ray grid, packed as pageIdTiles is
    uint  maxLod;            // cascades the live chain runs
    uint  spikePad1;
    uint  spikePad2;
};

Texture2D<float4> Textures[] : register(t0, space0);
SamplerState texSampler : register(s1);

// The per-tile feedback buffers, read as UAVs from a pixel shader: both are
// left in UNORDERED_ACCESS by the passes that produce them, and space3 is the
// one bindless space holding stride-4 uint buffers. Reading them through an SRV
// space would be a stride mismatch, which is undefined rather than untidy.
RWStructuredBuffer<uint> RWUintBuffers[] : register(u0, space3);

// Must match renderer::ViewportRenderMode. Lit (0) and Wireframe (1) are absent
// on purpose -- neither is served by this pass.
#define MODE_ALBEDO     2
#define MODE_NORMALS    3
#define MODE_ROUGHNESS  4
#define MODE_METALLIC   5
#define MODE_DEPTH      6
#define MODE_PAGEID     7
#define MODE_PAGELOD    8
#define MODE_SPIKE      9
#define MODE_SILHOUETTE 10

// Mirrors core::kPageIdChunkBits. See src/core/pageIdFeedback.h.
#define PAGEID_CHUNK_BITS 28u
#define PAGEID_CHUNK_MASK ((1u << PAGEID_CHUNK_BITS) - 1u)

// ⚠️ MIRRORS core::kPageIdMaxCascades, AND THE VALUE IT REPLACED WAS 3. The
// nibble has always been four bits and, while the chain was three deep, every
// value above 2 was a sentinel -- so `lod >= 3` was a correct test of "no page"
// spelled as a cascade count. At eleven cascades it silently reclassified the
// entire deep field as sky, in the one view that is direct evidence about what
// the pager is being asked for.
//
// The bound belongs to the PACKING, not to the chain: the one invalid value is
// the nibble the 0xFFFFFFFF sentinel occupies.
#define PAGEID_MAX_CASCADES 15u

// Rows in the cascade ramp below. Mirrors core::kPageIdPaletteCascades.
#define PAGEID_PALETTE_CASCADES 11u

struct VSOutput
{
    float4 position : SV_POSITION;
    float2 uv       : TEXCOORD;
};

// The same full-screen triangle lighting.hlsl and postprocess.hlsl generate:
// three vertices from SV_VertexID, no vertex buffer, no input layout.
VSOutput VSMain(uint vertexID : SV_VertexID)
{
    VSOutput output;
    output.uv = float2((vertexID << 1) & 2, vertexID & 2);
    output.position = float4(output.uv * 2.0f - 1.0f, 0.0f, 1.0f);
    output.position.y = -output.position.y;
    return output;
}

// ============================================================================
// DEPTH LINEARISATION
//
// The hardware buffer holds d = _33 + _43 / z_view, which crowds almost the
// whole [0,1] range into the first few metres -- shown raw it is a white screen
// with a smudge near the camera. Inverting it recovers z_view = _43/(d - _33),
// normalised against the planes the frame was actually rendered with.
//
// Two guards. A pixel nothing was drawn to holds the clear value 1.0, where the
// denominator approaches zero: that is the far plane and saturates to white,
// which is the correct reading. A degenerate projection (projZ == 0, i.e.
// orthographic) falls back to the raw value rather than dividing by zero.
// ============================================================================
float LinearizeDepth(float hardwareDepth)
{
    if (projZ == 0.0f || farZ <= nearZ)
    {
        return hardwareDepth;
    }

    float denominator = hardwareDepth - projZ;

    if (abs(denominator) < 1e-9f)
    {
        return 1.0f;   // the sky: nothing wrote here
    }

    float viewZ = projW / denominator;
    return saturate((viewZ - nearZ) / (farZ - nearZ));
}

// ============================================================================
// THE CASCADE THERMOGRADIENT
//
// ⚠️ kCascadeColour MIRRORS core::kPageIdCascadeColour IN
// src/core/pageIdFeedback.h, WHICH IS THE DEFINITION. That header explains how
// the ramp is built; this is the copy HLSL needs because it cannot include it.
// PageIdVisualiserTest parses this file and fails if the two drift.
//
// Hue sweeps red (LOD0, hot) to blue (the deepest cascade, cold) so that
// "hotter is finer" reads without the key, and value alternates between
// neighbours so adjacent cascades differ on two axes rather than one -- a pure
// hue ramp puts LOD7 and LOD8 within a few percent of each other, which is
// exactly where a misplaced cascade boundary would hide.
//
// Black is reserved for "no page" and nothing here approaches it.
// ============================================================================
static const float3 kCascadeColour[11] =
{
    float3(1.00f, 0.00f, 0.00f),   // LOD0   red
    float3(0.68f, 0.27f, 0.00f),   // LOD1   ember
    float3(1.00f, 0.80f, 0.00f),   // LOD2   amber
    float3(0.54f, 0.68f, 0.00f),   // LOD3   olive
    float3(0.40f, 1.00f, 0.00f),   // LOD4   chartreuse
    float3(0.00f, 0.68f, 0.00f),   // LOD5   green
    float3(0.00f, 1.00f, 0.40f),   // LOD6   spring
    float3(0.00f, 0.68f, 0.54f),   // LOD7   teal
    float3(0.00f, 0.80f, 1.00f),   // LOD8   sky
    float3(0.00f, 0.27f, 0.68f),   // LOD9   deep
    float3(0.00f, 0.00f, 1.00f)    // LOD10  blue
};

/// The live chain depth, floored so the remap below never divides by zero on a
/// frame the cascade count has not been published for yet.
uint LiveCascades()
{
    return (maxLod < 2u) ? PAGEID_PALETTE_CASCADES : min(maxLod, PAGEID_PALETTE_CASCADES);
}

/// The ramp at @p lod, stretched over the live chain rather than over the
/// table's length. Mirrors core::pageIdCascadeColour().
float3 CascadeColour(uint lod)
{
    const uint span  = LiveCascades() - 1u;
    const uint last  = PAGEID_PALETTE_CASCADES - 1u;
    const uint index = (lod >= span) ? last : min((lod * last) / span, last);
    return kCascadeColour[index];
}

// ⚠️ kSpikeColour MIRRORS renderer::kSpikeOutcome IN src/core/renderContracts.h,
// which HLSL cannot include; SpikeVisualiserTest parses this file and fails if
// they drift. A drifted copy lets somebody read "the far field is all
// heightmap" off a band that is really an out-of-steps march.
//
// Indexed by the outcome in bits 28..31 of a scout tile record -- SCOUT_TILE_*
// in src/kernels/svo_scout.cu. Outcome 0 is STRICT BLACK: a ray that reached
// the far plane without meeting geometry is sky, and sky is the one reading
// that must never be mistaken for a finding.
static const float3 kSpikeColour[6] =
{
    float3(0.00f, 0.00f, 0.00f),   // Sky -- no ray, or a ray that met no geometry
    float3(0.16f, 0.42f, 0.20f),   // Resident -- stopped on readable geometry
    float3(0.30f, 0.30f, 0.34f),   // Solid -- a uniformly solid page
    float3(1.00f, 0.00f, 0.00f),   // SPIKE -- pending geometry, requested; shaded by cascade
    float3(0.20f, 0.35f, 0.62f),   // Heightmap -- out of steps inside heightmap columns
    float3(0.75f, 0.55f, 0.10f),   // Out of steps -- the march gave up inside geometry
};

/// Outcomes that mean the ray ENDED on geometry. The Silhouette view's left
/// operand, and the test that keeps sky out of every LOD readout.
bool SpikeHitGeometry(uint packed)
{
    const uint outcome = packed >> 28;
    return outcome == 1u || outcome == 2u || outcome == 3u;
}

// The outcome's colour, brightened by how many holes the ray reported. One
// spike and four spikes are both findings, and a flat colour would make a ray
// that asked for a whole column look like one that asked for a single page.
//
// ⚠️ A SPIKE IS PAINTED BY THE CASCADE IT WAS FOUND AT, on the same
// thermogradient the Page LODs view uses, so the two are one colour language
// and the legend over the viewport keys both. LOD0 lands exactly on the
// palette's SPIKE entry, which is what keeps the shader and
// renderer::kSpikeOutcome saying the same thing. The other outcomes stay in
// their muted colours: saturated means "a finding", muted means "context".
float3 SpikeColour(uint packed)
{
    const uint outcome = packed >> 28;
    const uint holes   = (packed >> 8) & 0xFFFFFu;
    const uint lod     = packed & 0xFFu;

    const float3 base = (outcome == 3u) ? CascadeColour(lod)
                                        : kSpikeColour[min(outcome, 5u)];
    if (holes <= 1u) return base;

    // Saturating well before the per-ray budget, so the scale stays readable if
    // maxHolesPerRay is raised.
    const float boost = saturate((float) (holes - 1u) / 3.0f);
    return lerp(base, float3(1.0f, 1.0f, 0.85f), boost * 0.6f);
}

// ============================================================================
// THE PAGEID VIEW
//
// One flat colour per 8x8 screen tile, which is the feedback buffer's own
// granularity -- at pixel resolution it would be an interpolated smear of two
// unrelated chunk indices, which is worse than useless because it looks
// plausible.
//
// HUE FROM THE CHUNK, VALUE FROM THE CASCADE. Neighbouring chunks must not read
// as neighbouring colours or a chunk boundary in the wrong place is invisible,
// hence a hash rather than a ramp. Black is "no page": sky, or geometry outside
// the voxel grid, and nothing else in the palette is allowed near it.
// ============================================================================
float3 PageIdColour(uint packed)
{
    const uint lod   = packed >> PAGEID_CHUNK_BITS;
    const uint chunk = packed & PAGEID_CHUNK_MASK;

    if (lod >= PAGEID_MAX_CASCADES) return float3(0.0f, 0.0f, 0.0f);   // no page

    // Wang hash, the same one the dedup pass uses: the low bits of a macro
    // index are its X coordinate, so anything less would give a row of chunks a
    // smooth gradient and hide the boundary errors this view exists to show.
    uint h = (chunk ^ 61u) ^ (chunk >> 16);
    h += h << 3;
    h ^= h >> 4;
    h *= 0x27D4EB2Du;
    h ^= h >> 15;

    const float3 hue = float3((h & 255u) / 255.0f,
                              ((h >> 8) & 255u) / 255.0f,
                              ((h >> 16) & 255u) / 255.0f);

    // Brightness falls with the cascade and floors at 0.35, so the coarsest
    // cascade is still clearly not the black that means "nothing". The ramp is
    // over the LIVE chain: at the old fixed 0.33 a step, every cascade from 2
    // outward sat on the floor and the deep field was indistinguishable from
    // itself. Read MODE_PAGELOD when the cascade is the actual question.
    const float span  = (float) (LiveCascades() - 1u);
    const float value = max(0.35f, 1.0f - (0.65f / span) * (float) lod);
    return normalize(hue + 0.15f) * value;
}

// One saturated colour per cascade and nothing else in the pixel. This is the
// mode that answers "is the feedback asking for the LODs I think it is", which
// is a question about a BAND -- a contiguous region of screen -- and therefore
// one the chunk-hashed view above actively obstructs.
float3 PageLodColour(uint packed)
{
    const uint lod = packed >> PAGEID_CHUNK_BITS;

    // No page: sky, or geometry standing outside the voxel grid.
    if (lod >= PAGEID_MAX_CASCADES) return float3(0.0f, 0.0f, 0.0f);

    return CascadeColour(lod);
}

/// The tile of @p tiles (x low, y high) that @p uv falls in, or false when the
/// producing pass did not run.
bool TileAt(float2 uv, uint tiles, out uint index)
{
    const uint tilesX = tiles & 0xFFFFu;
    const uint tilesY = tiles >> 16;

    index = 0u;
    if (tilesX == 0u || tilesY == 0u) return false;

    const uint2 tile = (uint2) (uv * float2(tilesX, tilesY));
    index = min(tile.y, tilesY - 1u) * tilesX + min(tile.x, tilesX - 1u);
    return true;
}

float4 PSMain(VSOutput input) : SV_Target
{
    switch (mode)
    {
    case MODE_ALBEDO:
    {
        // Straight through: this is the surface colour as authored, so it is
        // the one channel that must not be reinterpreted on the way out.
        float3 albedo = Textures[albedoTexIdx].SampleLevel(texSampler, input.uv, 0).rgb;
        return float4(albedo, 1.0f);
    }

    case MODE_NORMALS:
    {
        // Decoded and re-encoded rather than shown raw: renormalising in
        // between removes the drift the 8-bit round trip introduces, and makes
        // the mapping the spec asks for -- (n * 0.5) + 0.5 -- explicit.
        float3 encoded = Textures[normalTexIdx].SampleLevel(texSampler, input.uv, 0).rgb;
        float3 normal  = encoded * 2.0f - 1.0f;

        // An untouched pixel decodes to (-1,-1,-1), which normalize() would
        // turn into a saturated colour rather than the empty background it is.
        if (dot(normal, normal) < 0.01f)
        {
            return float4(0.0f, 0.0f, 0.0f, 1.0f);
        }

        return float4(normalize(normal) * 0.5f + 0.5f, 1.0f);
    }

    case MODE_ROUGHNESS:
    {
        // Roughness rides in the alpha of the normal target.
        float r = Textures[normalTexIdx].SampleLevel(texSampler, input.uv, 0).a;
        return float4(r, r, r, 1.0f);
    }

    case MODE_METALLIC:
    {
        // Metallic rides in the alpha of the albedo target.
        float m = Textures[albedoTexIdx].SampleLevel(texSampler, input.uv, 0).a;
        return float4(m, m, m, 1.0f);
    }

    case MODE_DEPTH:
    {
        float d = Textures[depthTexIdx].SampleLevel(texSampler, input.uv, 0).r;
        float linearDepth = LinearizeDepth(d);
        return float4(linearDepth, linearDepth, linearDepth, 1.0f);
    }

    case MODE_PAGEID:
    case MODE_PAGELOD:
    {
        uint at = 0u;

        // No grid means the feedback pass did not run this frame -- no pager
        // attached, or the voxel world is not up. Dark blue rather than the
        // magenta below, because "there is nothing to show" and "a mode was
        // plumbed through without a branch" are different problems.
        if (!TileAt(input.uv, pageIdTiles, at)) return float4(0.0f, 0.0f, 0.15f, 1.0f);

        const uint packed = RWUintBuffers[pageIdBufferIdx][at];

        // Both arms read the same tile of the same buffer; only the decode
        // differs. Sharing the fetch is what keeps the two views comparable --
        // toggling between them must not be able to show different data.
        const float3 rgb = (mode == MODE_PAGELOD) ? PageLodColour(packed)
                                                  : PageIdColour(packed);
        return float4(rgb, 1.0f);
    }

    case MODE_SPIKE:
    {
        uint at = 0u;

        // No grid means the scout never dispatched with a buffer attached -- no
        // paging, no renderTargetManager when it came up, or the import was
        // refused. Same dark blue the PageID views use for the same situation.
        if (!TileAt(input.uv, spikeTiles, at)) return float4(0.0f, 0.0f, 0.15f, 1.0f);

        return float4(SpikeColour(RWUintBuffers[spikeBufferIdx][at]), 1.0f);
    }

    case MODE_SILHOUETTE:
    {
        // ⚠️ TWO BUFFERS ON TWO DIFFERENT GRIDS, SAMPLED INDEPENDENTLY. The
        // scout's lattice is its own (~240x135 regardless of window size) and
        // the raster feedback's is 8x8 pixels; resolving both from the same UV
        // is the only thing that makes them comparable per direction.
        uint spikeAt = 0u, pageAt = 0u;
        if (!TileAt(input.uv, spikeTiles,  spikeAt)) return float4(0.0f, 0.0f, 0.15f, 1.0f);
        if (!TileAt(input.uv, pageIdTiles, pageAt))  return float4(0.0f, 0.0f, 0.15f, 1.0f);

        if (!SpikeHitGeometry(RWUintBuffers[spikeBufferIdx][spikeAt]))
        {
            return float4(0.0f, 0.0f, 0.0f, 1.0f);   // sky
        }

        const uint packed = RWUintBuffers[pageIdBufferIdx][pageAt];
        if ((packed >> PAGEID_CHUNK_BITS) >= PAGEID_MAX_CASCADES)
        {
            // Geometry is standing here and the raster feedback asked for
            // nothing. This is a hole the pool being full cannot explain.
            return float4(1.0f, 0.0f, 1.0f, 1.0f);
        }

        // Geometry with feedback behind it. Drawn, but barely: it is context
        // for the magenta rather than the finding.
        return float4(0.10f, 0.11f, 0.13f, 1.0f);
    }

    default:
        // Unreachable: the pass is only added to the graph for the modes above.
        // Magenta rather than black, so a mode plumbed through without a branch
        // here is obvious instead of looking like an empty scene.
        return float4(1.0f, 0.0f, 1.0f, 1.0f);
    }
}
