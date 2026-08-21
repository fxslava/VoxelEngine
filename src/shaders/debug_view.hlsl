// ============================================================================
// G-BUFFER DEBUG VIEW
//
// One full-screen triangle that reads a single G-buffer channel and writes it
// to SceneColor, in place of the lighting resolve. The viewport's Albedo,
// Normals, Roughness, Metallic and Depth view modes all come out of here, as do
// the two PageID views, which read a compute buffer rather than a G-buffer
// channel; Lit and Wireframe never reach this shader at all, because the C++
// side does not add the pass for them.
//
// Deliberately does NOT include common.hlsli, for the same reason grid.hlsl
// does not: DebugViewData occupies register b3, the slot that header gives to
// LightingData. Only one of the two is ever bound by a given draw -- this pass
// runs precisely when the lighting pass does not -- so reusing the slot costs no
// root signature entry and cannot clash. The bindless texture array and the
// sampler are redeclared below against the same registers the root signature
// already publishes.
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
    uint  spikePad0;
    uint  spikePad1;
    uint  spikePad2;
};

Texture2D<float4> Textures[] : register(t0, space0);
SamplerState texSampler : register(s1);

// The per-tile PageID buffer, read as a UAV from a pixel shader. See the note on
// DebugViewData::pageIdBufferIdx for why it is a UAV rather than an SRV. Same
// register and space common.hlsli publishes; this file does not include that
// header (b3 clashes), so the declaration is repeated against the root
// signature the same way Textures[] above is.
RWStructuredBuffer<uint> RWUintBuffers[] : register(u0, space3);

// Must match renderer::ViewportRenderMode. Lit (0) and Wireframe (1) are absent
// on purpose -- neither is served by this pass.
#define MODE_ALBEDO    2
#define MODE_NORMALS   3
#define MODE_ROUGHNESS 4
#define MODE_METALLIC  5
#define MODE_DEPTH     6
#define MODE_PAGEID    7
#define MODE_PAGELOD   8
#define MODE_SPIKE     9

// Mirrors core::kPageIdChunkBits. See src/core/pageIdFeedback.h.
#define PAGEID_CHUNK_BITS 28u
#define PAGEID_CHUNK_MASK ((1u << PAGEID_CHUNK_BITS) - 1u)

// ⚠️ MIRRORS core::kPageIdMaxCascades, AND THE VALUE IT REPLACED WAS 3.
//
// The cascade nibble has always been four bits wide and, while the chain was
// three deep, every value above 2 was a sentinel -- so `lod >= 3` was a correct
// test of "no page" that happened to be spelled as a cascade count. The chain is
// now eleven deep (SVO_MAX_LODS), and that spelling silently reclassified every
// request from LOD3 outward as sky.
//
// The consequence was specific and bad: this view is the ONLY direct evidence
// about what the paging feedback is asking for, and it was reporting the entire
// deep field as "nothing was requested here" -- the exact failure somebody
// looking at it would be trying to diagnose. pageIdFeedback.h records the same
// mistake being made and fixed in pageIdIsValid(); this is the second copy of
// the bound, in the file that could not include the first.
//
// The bound belongs to the PACKING, not to the cascade chain: the packing's one
// invalid value is the nibble the 0xFFFFFFFF sentinel occupies.
#define PAGEID_MAX_CASCADES 15u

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
// The hardware depth buffer holds the post-projection value
//
//     d = _33 + _43 / z_view
//
// which for a left-handed perspective projection crowds almost the entire
// [0,1] range into the first few metres: sampled and shown raw it is a white
// screen with a faint smudge near the camera, which is why this cannot simply
// be displayed as-is.
//
// Inverting that relation recovers the view-space distance
//
//     z_view = _43 / (d - _33)
//
// and normalising it against the near and far planes gives an evenly
// distributed grey ramp. Both matrix terms are uploaded by the C++ side
// straight out of ctx.projMatrix, so the linearisation always matches the
// camera the frame was actually rendered with rather than a hardcoded pair of
// planes.
//
// Two guards matter. A pixel nothing was drawn to holds the depth clear value
// of 1.0, where (d - _33) approaches zero and z_view blows up -- that is the
// far plane, so it saturates to white, which is the correct reading. And a
// degenerate projection (projZ == 0, an orthographic matrix) falls back to the
// raw value rather than dividing by zero.
// ============================================================================
float LinearizeDepth(float hardwareDepth)
{
    if (projZ == 0.0f || farZ <= nearZ)
    {
        return hardwareDepth;
    }

    float denominator = hardwareDepth - projZ;

    // The sky: nothing wrote here, so the sample is the clear value and the
    // pixel belongs at the far plane.
    if (abs(denominator) < 1e-9f)
    {
        return 1.0f;
    }

    float viewZ = projW / denominator;
    return saturate((viewZ - nearZ) / (farZ - nearZ));
}

// ============================================================================
// THE PAGEID VIEW
//
// One flat colour per 8x8 screen tile, which is the feedback buffer's own
// granularity -- shown at pixel resolution it would be an interpolated smear of
// two unrelated chunk indices, which is worse than useless because it looks
// plausible.
//
// HUE FROM THE CHUNK, VALUE FROM THE CASCADE. Neighbouring chunks must not read
// as neighbouring colours, or a chunk boundary in the wrong place is invisible;
// hence a hash rather than a ramp. The cascade is brightness rather than a
// second hue because the two questions are asked at different times -- "are the
// chunk boundaries where I expect" is answered by the pattern, "is the far
// field being asked for at LOD2" by how dark it is.
//
// Black is "no page": sky, or geometry standing outside the voxel grid. It is
// the one value that must be unmistakable, which is why nothing else in the
// palette is allowed near it -- see the 0.35 floor below.
// ============================================================================
float3 PageIdColour(uint packed)
{
    const uint lod   = packed >> PAGEID_CHUNK_BITS;
    const uint chunk = packed & PAGEID_CHUNK_MASK;

    if (lod >= PAGEID_MAX_CASCADES) return float3(0.0f, 0.0f, 0.0f);   // no page

    // Wang hash, the same one the dedup pass uses, for the same reason: the low
    // bits of a macro index are its X coordinate, so anything less would give a
    // row of chunks a smooth gradient and hide exactly the boundary errors this
    // view exists to show.
    uint h = (chunk ^ 61u) ^ (chunk >> 16);
    h += h << 3;
    h ^= h >> 4;
    h *= 0x27D4EB2Du;
    h ^= h >> 15;

    const float3 hue = float3((h & 255u) / 255.0f,
                              ((h >> 8) & 255u) / 255.0f,
                              ((h >> 16) & 255u) / 255.0f);

    // Brightness falls with the cascade and floors at 0.35, so the coarsest
    // cascade is still clearly not the black that means "nothing".
    //
    // ⚠️ THE RAMP IS OVER ELEVEN CASCADES NOW, NOT THREE. At the old 0.33 a
    // step, everything from LOD2 outward sat on the 0.35 floor -- eight
    // cascades rendered at one brightness, i.e. the deep field was
    // indistinguishable from itself. Spreading the same range over the real
    // chain keeps consecutive cascades apart. It is still a coarse signal; read
    // MODE_PAGELOD when the cascade is the actual question.
    const float value = max(0.35f, 1.0f - (0.65f / 10.0f) * (float) lod);
    return normalize(hue + 0.15f) * value;
}

// ============================================================================
// THE CASCADE VIEW
//
// ⚠️ kCascadeColour BELOW MIRRORS core::kPageIdCascadeColour IN
// src/core/pageIdFeedback.h, WHICH IS THE DEFINITION. That header explains why
// the colours are what they are; this is the copy HLSL needs because it cannot
// include it. PageIdVisualiserTest parses this file and fails if the two drift,
// which is the same arrangement the packing constants above are held to.
//
// One saturated, named colour per cascade, and nothing else in the pixel. This
// is the mode that answers "is the screen-space feedback asking for the LODs I
// think it is", which is a question about a BAND -- a contiguous region of
// screen -- and therefore a question the chunk-hashed view above actively
// obstructs, because it is designed to make neighbouring chunks look unrelated.
//
// THE PALETTE IS CHOSEN FOR DISCRIMINATION, NOT FOR PRETTINESS. The first three
// are the primaries, in cascade order, because those are the three the near
// field spends its time in and they must be unmistakable at a glance and in a
// screenshot someone else is looking at. After that the entries are picked to
// stay far apart in hue AND to alternate light and dark, so that adjacent
// cascades differ on two axes rather than one -- a ramp would put LOD7 and LOD8
// next to each other in both hue and value, which is precisely where a
// misaligned band would hide.
//
// Black stays reserved for "no page" and nothing in the palette approaches it.
// ============================================================================
static const float3 kCascadeColour[11] =
{
    float3(1.00f, 0.10f, 0.10f),   // LOD0  red
    float3(0.10f, 1.00f, 0.10f),   // LOD1  green
    float3(0.20f, 0.35f, 1.00f),   // LOD2  blue
    float3(1.00f, 1.00f, 0.10f),   // LOD3  yellow
    float3(1.00f, 0.10f, 1.00f),   // LOD4  magenta
    float3(0.10f, 1.00f, 1.00f),   // LOD5  cyan
    float3(1.00f, 0.55f, 0.05f),   // LOD6  orange
    float3(0.55f, 0.20f, 0.90f),   // LOD7  violet
    float3(0.60f, 1.00f, 0.30f),   // LOD8  lime
    float3(1.00f, 0.60f, 0.70f),   // LOD9  pink
    float3(1.00f, 1.00f, 1.00f)    // LOD10 white
};

// ⚠️ kSpikeColour MIRRORS renderer::kSpikeOutcome IN src/core/renderContracts.h.
// HLSL cannot include that header, so there are necessarily two copies of the
// palette; SpikeVisualiserTest parses this file and fails if they drift. A
// drifted copy lets somebody read "the far field is all heightmap" off a band
// that is really an out-of-steps march.
//
// Indexed by the outcome in bits 28..31 of a scout tile record -- SCOUT_TILE_*
// in src/kernels/svo_scout.cu.
static const float3 kSpikeColour[6] =
{
    float3(0.05f, 0.06f, 0.10f),   // No ray -- outside the dispatch, or the sky
    float3(0.16f, 0.42f, 0.20f),   // Resident -- stopped on readable geometry
    float3(0.30f, 0.30f, 0.34f),   // Solid -- a uniformly solid page
    float3(1.00f, 0.15f, 0.10f),   // SPIKE -- pending geometry, and it was requested
    float3(0.20f, 0.35f, 0.62f),   // Heightmap -- a FALLBACK column, nothing volumetric to ask for
    float3(0.75f, 0.55f, 0.10f),   // Out of steps -- the march gave up undecided
};

// The outcome's colour, brightened by how many holes the ray reported. One
// spike and four spikes are both findings, and a flat colour would make a ray
// that asked for a whole column look like one that asked for a single page.
float3 SpikeColour(uint packed)
{
    const uint outcome = packed >> 28;
    const uint holes   = (packed >> 8) & 0xFFFFFu;

    const float3 base = kSpikeColour[min(outcome, 5u)];
    if (holes <= 1u) return base;

    // Saturating well before the per-ray budget, so the scale stays readable if
    // maxHolesPerRay is raised.
    const float boost = saturate((float) (holes - 1u) / 3.0f);
    return lerp(base, float3(1.0f, 1.0f, 0.85f), boost * 0.6f);
}

float3 PageLodColour(uint packed)
{
    const uint lod = packed >> PAGEID_CHUNK_BITS;

    // No page: sky, or geometry standing outside the voxel grid.
    if (lod >= PAGEID_MAX_CASCADES) return float3(0.0f, 0.0f, 0.0f);

    // A cascade the packing can carry but the palette does not name. Cannot
    // happen while SVO_MAX_LODS is 11 -- and if the chain is deepened without
    // this table growing, a flat grey that is obviously not one of the eleven
    // is a far better answer than reading off the end of the array.
    if (lod >= 11u) return float3(0.45f, 0.45f, 0.45f);

    return kCascadeColour[lod];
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
        // The G-buffer already stores the world normal encoded into [0,1], so
        // it is decoded and re-encoded rather than shown raw. That round trip
        // is not redundant: renormalising in between removes the drift the
        // 8-bit round trip introduces, and it makes the mapping the spec asks
        // for -- (n * 0.5) + 0.5 -- explicit at the point it happens.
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
        const uint tilesX = pageIdTiles & 0xFFFFu;
        const uint tilesY = pageIdTiles >> 16;

        // Zero means the feedback pass did not run this frame -- no pager
        // attached, or the voxel world is not up. Dark blue rather than the
        // magenta below, because "there is nothing to show" and "a mode was
        // plumbed through without a branch" are different problems and should
        // not look the same.
        if (tilesX == 0u || tilesY == 0u) return float4(0.0f, 0.0f, 0.15f, 1.0f);

        const uint2 tile = (uint2) (input.uv * float2(tilesX, tilesY));
        const uint  at   = min(tile.y, tilesY - 1u) * tilesX + min(tile.x, tilesX - 1u);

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
        const uint tilesX = spikeTiles & 0xFFFFu;
        const uint tilesY = spikeTiles >> 16;

        // Zero means the scout never dispatched with a buffer attached -- no
        // paging, no renderTargetManager when it came up, or the import was
        // refused. Same dark blue the PageID views use for the same situation.
        if (tilesX == 0u || tilesY == 0u) return float4(0.0f, 0.0f, 0.15f, 1.0f);

        const uint2 tile = (uint2) (input.uv * float2(tilesX, tilesY));
        const uint  at   = min(tile.y, tilesY - 1u) * tilesX + min(tile.x, tilesX - 1u);

        // Through RWUintBuffers[] for the same reason the PageID views do: it is
        // the one bindless space holding stride-4 uint buffers, and every SRV
        // space is already spoken for by a structured type of a different
        // stride. Reading one of those as uint would be a stride mismatch, which
        // is undefined rather than merely untidy.
        return float4(SpikeColour(RWUintBuffers[spikeBufferIdx][at]), 1.0f);
    }

    default:
        // Unreachable: the pass is only added to the graph for the modes above.
        // Magenta rather than black, so a mode plumbed through without a branch
        // here is obvious instead of looking like an empty scene.
        return float4(1.0f, 0.0f, 1.0f, 1.0f);
    }
}
