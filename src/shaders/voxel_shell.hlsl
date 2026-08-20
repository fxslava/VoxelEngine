#include "common.hlsli"

struct VSOutput {
    float4 position  : SV_POSITION;
    float3 worldPos  : WORLD_POS;
    float3 normal    : NORMAL;
    float3 color     : COLOR;
    float4 currPos   : CURR_POS;
    float4 prevPos   : PREV_POS;
};

// ==========================================
// MESH VERTEX SHADER (classic VB/IB path)
// ==========================================

// Input Assembler layout (matches Vertex in common.hlsli)
struct VSInputMesh {
    float3 position : POSITION;
    float4 color    : COLOR;
    float2 uv       : TEXCOORD;
    float3 normal   : NORMAL;
    float3 tangent  : TANGENT;
};

VSOutput VSMainMesh(VSInputMesh input) {
    VSOutput output;
    
    // Transform position
    output.worldPos = mul(float4(input.position, 1.0f), model).xyz;
    output.position = mul(float4(input.position, 1.0f), mvp);
    
    // Transform normal
    output.normal = normalize(mul(input.normal, (float3x3)model));
    
    // Pass through colour
    output.color = input.color.rgb;
    
    // Inputs for the velocity computation
    output.currPos = output.position;
    output.prevPos = mul(float4(input.position, 1.0f), prevMvp);
    
    return output;
}

// ==========================================
// PROCEDURAL VOXEL GEOMETRY (Unit Cube 0..1)
// ==========================================
static const float3 positions[8] = {
    float3(0, 0, 0), float3(1, 0, 0), float3(1, 1, 0), float3(0, 1, 0),
    float3(0, 0, 1), float3(1, 0, 1), float3(1, 1, 1), float3(0, 1, 1)
};

static const uint indices[36] = {
    0, 2, 1,  0, 3, 2, // Front  (Z-)
    1, 6, 5,  1, 2, 6, // Right  (X+)
    5, 7, 4,  5, 6, 7, // Back   (Z+)
    4, 3, 0,  4, 7, 3, // Left   (X-)
    3, 6, 2,  3, 7, 6, // Top    (Y+)
    4, 1, 5,  4, 0, 1  // Bottom (Y-)
};

static const float3 normals[6] = {
    float3(0, 0, -1), float3(1, 0, 0), float3(0, 0, 1), 
    float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0)
};

struct ShellInstance {
    uint packed1; // x and y
    uint packed2; // z and color565
};

// Bind our new array (it automatically overlays the others thanks to offset=0 in Root Signature)
StructuredBuffer<ShellInstance> VoxelInstances[] : register(t0, space6);

// ==========================================
// UTILITIES
// ==========================================
float3 UnpackRGB565(uint color565) {
    float r = ((color565 >> 11) & 0x1F) / 31.0f;
    float g = ((color565 >> 5)  & 0x3F) / 63.0f;
    float b = (color565         & 0x1F) / 31.0f;
    return float3(r, g, b);
}

// ==========================================
// VERTEX SHADER
// ==========================================
VSOutput VSMain(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID) {
    VSOutput output;

    // 1. Calculate global voxel ID
    uint voxelID = instanceID + chunkId;
    
    // 2. Read the structure directly! No more byte offsets or Load2.
    ShellInstance inst = VoxelInstances[vbIdx][voxelID];

    // 3. Unpack 16-bit data
    uint x = inst.packed1 & 0xFFFF;
    uint y = inst.packed1 >> 16;
    uint z = inst.packed2 & 0xFFFF;
    uint color565 = inst.packed2 >> 16;

    float3 voxelGridPos = float3(x, y, z);
    float3 voxelColor = UnpackRGB565(color565);

    // 4. Get local vertex and cube normal
    uint vIdx = indices[vertexID % 36];
    float3 localPos = voxelGridPos + positions[vIdx];
    float3 localNormal = normals[(vertexID % 36) / 6];

    // 5. Transformations (Model matrix places the voxel grid in the correct scale/location)
    output.worldPos = mul(float4(localPos, 1.0f), model).xyz;
    output.position = mul(float4(localPos, 1.0f), mvp);
    
    output.normal = normalize(mul(localNormal, (float3x3)model));
    output.color = voxelColor;

    output.currPos = output.position;
    output.prevPos = mul(float4(localPos, 1.0f), prevMvp);

    return output;
}

// ==========================================
// PIXEL SHADER
// ==========================================
struct GBufferOutput {
    float4 AlbedoMetallic  : SV_Target0;
    float4 NormalRoughness : SV_Target1; 
    float4 EmissiveAO      : SV_Target2;
    float4 WorldPos        : SV_Target3;
    float2 Velocity        : SV_Target4;
};

// ============================================================================
// THE CACHE DEBUG VIEW -- RULE 5
//
// Colours a drawn chunk by WHY it is being drawn at the cascade it is being
// drawn at. Everything it needs arrives in ONE push constant, because the draw
// lists are already partitioned by exactly these classes on the CPU
// (VoxelMeshCache::MeshLodBlend) -- so there is no per-chunk constant, no second
// pass and no extra buffer, and with the mode off the branch below is not taken.
//
// The packing is core::packVoxelMeshDebug() in src/core/renderContracts.h, and
// the two have no shared declaration -- same situation as svo_page_state.cuh and
// handled the same way, with matching literals. A mismatch here does not crash;
// it reports the wrong cascade, which is worse than not drawing.
//
//   bits 0..3   mode:  0 off, 1 class, 2 cascade
//   bits 4..7   the cascade actually drawn, 0..10
//   bits 8..9   class: 0 procedural, 1 layer, 2 fallback
// ============================================================================
static const uint kVoxelDebugModeOff     = 0u;
static const uint kVoxelDebugModeClass   = 1u;
static const uint kVoxelDebugModeCascade = 2u;

static const uint kVoxelDebugClassProcedural = 0u;
static const uint kVoxelDebugClassLayer      = 1u;
static const uint kVoxelDebugClassFallback   = 2u;

/// A hue ramp with no texture behind it: 0 red, 1/3 green, 2/3 blue.
float3 DebugHue(float h)
{
    const float3 k = float3(3.0f, 2.0f, 1.0f) / 3.0f;
    return saturate(abs(frac(h + k) * 6.0f - 3.0f) - 1.0f);
}

/// The colour a drawn chunk is tinted with, or -1 in x when the mode is off.
float3 VoxelDebugColour(uint packed)
{
    const uint mode = packed & 0xFu;
    if (mode == kVoxelDebugModeOff) return float3(-1.0f, 0.0f, 0.0f);

    const uint cascade   = (packed >> 4) & 0xFu;
    const uint drawClass = (packed >> 8) & 0x3u;

    // SVO_MAX_LODS - 1. Written as a literal because the shader has no access to
    // the constant, and used only to normalise a hue -- a value past it clamps
    // rather than wrapping, so a deeper chain reads as "as coarse as it gets"
    // instead of wrapping back round to green.
    const float deepest = 10.0f;
    const float t = saturate((float) cascade / deepest);

    if (mode == kVoxelDebugModeCascade)
    {
        // Green through cyan to magenta as the cascade deepens. Not the class
        // ramp: this mode is for reading the LOD transitions themselves, so it
        // must not be confusable with the failure colours.
        return DebugHue(lerp(1.0f / 3.0f, 5.0f / 6.0f, t));
    }

    if (drawClass == kVoxelDebugClassFallback)
    {
        // ⚠️ YELLOW TO RED BY HOW COARSE THE SUBSTITUTE IS, and the ramp is the
        // whole point of the mode. A field of pale yellow is the fallback doing
        // its job one cascade down; deep red is the walk having climbed most of
        // the tree, which means the near field is being served by geometry
        // measured in kilometres and the bake is not keeping up at all.
        return DebugHue(lerp(1.0f / 6.0f, 0.0f, t));
    }

    if (drawClass == kVoxelDebugClassLayer) return float3(0.15f, 0.45f, 0.95f);  // baked layer
    return float3(0.20f, 0.85f, 0.30f);                                          // live CSG, exact
}

GBufferOutput ShadeVoxelSurface(VSOutput input) {
    GBufferOutput output;

    // Voxels are matte (roughness = 0.8) and non-metallic
    output.AlbedoMetallic = float4(0.5f, 0.5f, 0.5f, 0.0f);// = float4(input.color, 0.0f);

    // ⚠️ THE ALBEDO AND NOTHING ELSE. The normal, the world position and the
    // velocity stay exactly what they were, so the deferred resolve, TAA and
    // every screen-space effect keep working on a real surface -- the view is
    // readable against the lit scene, which is the property that makes it usable
    // while flying rather than only in a still.
    const float3 debugTint = VoxelDebugColour(extraData);
    if (debugTint.x >= 0.0f) output.AlbedoMetallic = float4(debugTint, 0.0f);
    output.NormalRoughness = float4(input.normal * 0.5f + 0.5f, 0.8f);

    // No emissive, Ambient Occlusion = 1.0 (AO can be baked into color in the future)
    output.EmissiveAO = float4(0.0f, 0.0f, 0.0f, 1.0f);

    output.WorldPos = float4(input.worldPos, 1.0f);

    // IMPORTANT: CalculateVelocity from common.hlsli already inverts Y!
    output.Velocity = CalculateVelocity(input.currPos, input.prevPos);

    return output;
}

GBufferOutput PSMain(VSOutput input) {
    return ShadeVoxelSurface(input);
}

// ============================================================================
// PSMainMesh -- THE CACHED MARCHING CUBES SURFACE, WITH A DITHERED LOD FADE
//
// Same shading as PSMain and one extra job: cross-fading a chunk's two cached
// cascades over the band boundary between them, so a chunk changing LOD does
// not snap from one silhouette to another in a single frame.
//
// ── WHY A DITHER AND NOT AN ALPHA BLEND ─────────────────────────────────────
//
// These draws fill a G-BUFFER. Blending albedo, normal, world position and
// velocity between two surfaces produces a fourth surface that is none of them:
// a half-and-half world position resolves to a point in mid-air, and the
// deferred pass lights it there. Screen-door transparency keeps every written
// pixel a real sample of a real surface, which is the only property the
// G-buffer actually needs, and TAA turns the pattern into a fade for free.
//
// ── THE COMPLEMENT IS THE WHOLE TRICK ───────────────────────────────────────
//
// The chunk is drawn twice, once per cascade, and the two draws are issued with
// blendSide = FADE_OUT and FADE_IN. They compare the SAME Bayer threshold
// against the SAME fade factor and keep opposite halves of it, so between them
// every pixel is written exactly once. There is no coverage to reason about and
// no parameter the two sides could disagree about -- either would be a hole.
//
// b0, via PushConstants, for the cached-mesh draws ONLY:
//   vbIdx      -- blend side: 0 solid (never clips), 1 fading out, 2 fading in
//   chunkId    -- asuint(boundary), the world distance the two cascades meet at
//   materialId -- asuint(blendHalfWidth) in world units; 0 also means solid
//   extraData  -- the cache debug view: mode, cascade and class. See
//                 VoxelDebugColour() above and core::packVoxelMeshDebug().
// ============================================================================

/// Ordered 4x4 Bayer, normalised to [0, 1). The classic matrix rather than a
/// hash: a hash gives static-looking noise that TAA smears into mush, whereas an
/// ordered pattern is stable in SCREEN space, so a still camera produces a still
/// pattern and a moving one gives TAA a signal it can actually average.
float BayerDither4x4(uint2 pixel)
{
    static const float kBayer[16] = {
         0.0f,  8.0f,  2.0f, 10.0f,
        12.0f,  4.0f, 14.0f,  6.0f,
         3.0f, 11.0f,  1.0f,  9.0f,
        15.0f,  7.0f, 13.0f,  5.0f
    };
    const uint2 p = pixel & 3u;

    // +0.5 so no cell ever reads exactly 0: at fade == 0 the FADE_IN side must
    // discard EVERY pixel, and a threshold of exactly zero would keep one in
    // sixteen of them -- a sparse layer of coarse geometry punched through the
    // fine surface, which reads as sparkle rather than as a fade.
    return (kBayer[p.y * 4u + p.x] + 0.5f) / 16.0f;
}

// ============================================================================
// PSMainMeshSolid -- THE SAME SURFACE, WITH NO CLIP IN IT AT ALL
//
// The overwhelming majority of the cached mesh is drawn SOLID: nothing is
// fading, the two trailing groups are empty, and PSMainMesh's branch is taken
// zero times. It still costs something, and it costs it everywhere:
//
//   * A pixel shader that CAN discard forces late depth-stencil for the whole
//     PSO. Every solid voxel pixel in the frame was paying for a clip that the
//     group it belongs to never performs.
//
//   * And it left a live hazard. b0 is whatever the previous stage pushed, and
//     the tile stage before this one writes an SRV index into vbIdx. That
//     happened to be harmless because the tile stage leaves materialId at zero
//     and a zero half-width disables the clip -- a correctness argument that
//     depends on a field somebody else did not set, which the note on the
//     smooth-pool branch of IndirectVoxelPass already flagged as not a property
//     to leave standing in a shader that discards.
//
// Splitting the entry point removes both at once, and it is a stronger
// statement than a branch: the solid group is drawn by a pipeline that has no
// discard instruction in it, so no push constant can make it clip.
// ============================================================================
GBufferOutput PSMainMeshSolid(VSOutput input)
{
    return ShadeVoxelSurface(input);
}

GBufferOutput PSMainMesh(VSOutput input)
{
    const uint  blendSide = vbIdx;
    const float boundary  = asfloat(chunkId);
    const float halfWidth = asfloat(materialId);

    if (blendSide != 0u && halfWidth > 0.0f)
    {
        // VIEW DEPTH, not radial distance to the eye, and not per chunk.
        //
        // currPos is the clip-space position, so its w is the view-space z --
        // already interpolated, needing no camera position (which lives in b3,
        // a constant buffer this pass does not bind) and no per-chunk root
        // constant (which is exactly what makes the cached mesh path one
        // ExecuteIndirect instead of a CPU loop).
        //
        // It differs from the radial distance the CPU grouped chunks by: off to
        // the sides of the screen it reads shorter, so the fade there begins a
        // little later. That cannot open a hole, which is the only thing worth
        // protecting here -- BOTH draws of a pair evaluate this same expression
        // on the same pixel, so whatever value it takes they still keep
        // complementary halves of it. The disagreement can only move a pair
        // wholly to one side of the fade, never split it badly.
        const float d = input.currPos.w;

        // 0 at the near edge of the transition, 1 at the far edge. This is the
        // fraction of pixels the COARSE cascade should own.
        const float fade = saturate((d - (boundary - halfWidth)) / (2.0f * halfWidth));

        const float threshold = BayerDither4x4((uint2) input.position.xy);

        // FADE_OUT (1) keeps the pixels the coarse side gives up; FADE_IN (2)
        // keeps the rest. Written as one comparison and its negation so the two
        // cannot drift apart.
        const bool keep = (blendSide == 1u) ? (threshold >= fade) : (threshold < fade);
        if (!keep) discard;
    }

    return ShadeVoxelSurface(input);
}