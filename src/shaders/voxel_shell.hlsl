#include "common.hlsli"

struct VSOutput {
    float4 position  : SV_POSITION;
    float3 worldPos  : WORLD_POS;
    float3 normal    : NORMAL;
    float3 color     : COLOR;
    float4 currPos   : CURR_POS;
    float4 prevPos   : PREV_POS;
#ifdef ISOLITH_SECTION_CLIP
    float retained : SV_ClipDistance0;
#endif
};

struct VSInputMesh {
    float3 position : POSITION;
#if ISOLITH_VERTEX_BYTES >= 48
    float4 color    : COLOR;
#endif
#if ISOLITH_VERTEX_BYTES >= 32
    float2 uv       : TEXCOORD;
#endif
#if ISOLITH_VERTEX_BYTES == 16
    uint normal     : NORMAL;
#else
    float3 normal   : NORMAL;
#endif
#if ISOLITH_VERTEX_BYTES == 60
    float3 tangent  : TANGENT;
#endif
};

VSOutput VSMainMesh(VSInputMesh input) {
    VSOutput output;

    output.worldPos = mul(float4(input.position, 1.0f), model).xyz;
    output.position = mul(float4(input.position, 1.0f), mvp);
#ifdef ISOLITH_SECTION_CLIP
    output.retained = dot(float4(output.worldPos,1),sectionClip);
#endif

#if ISOLITH_VERTEX_BYTES == 16
    output.normal = normalize(mul(decodeTerrainNormal(input.normal), (float3x3)model));
#else
    output.normal = normalize(mul(input.normal, (float3x3)model));
#endif

#if ISOLITH_VERTEX_BYTES >= 48
    output.color = input.color.rgb;
#else
    output.color = 1;
#endif

    output.currPos = output.position;
    output.prevPos = mul(float4(input.position, 1.0f), prevMvp);

    return output;
}

static const float3 positions[8] = {
    float3(0, 0, 0), float3(1, 0, 0), float3(1, 1, 0), float3(0, 1, 0),
    float3(0, 0, 1), float3(1, 0, 1), float3(1, 1, 1), float3(0, 1, 1)
};

static const uint indices[36] = {
    0, 2, 1,  0, 3, 2,
    1, 6, 5,  1, 2, 6,
    5, 7, 4,  5, 6, 7,
    4, 3, 0,  4, 7, 3,
    3, 6, 2,  3, 7, 6,
    4, 1, 5,  4, 0, 1
};

static const float3 normals[6] = {
    float3(0, 0, -1), float3(1, 0, 0), float3(0, 0, 1),
    float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0)
};

struct ShellInstance {
    uint packed1;
    uint packed2;
};

StructuredBuffer<ShellInstance> VoxelInstances[] : register(t0, space6);

float3 UnpackRGB565(uint color565) {
    float r = ((color565 >> 11) & 0x1F) / 31.0f;
    float g = ((color565 >> 5)  & 0x3F) / 63.0f;
    float b = (color565         & 0x1F) / 31.0f;
    return float3(r, g, b);
}

VSOutput VSMain(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID) {
    VSOutput output;

    uint voxelID = instanceID + chunkId;

    ShellInstance inst = VoxelInstances[vbIdx][voxelID];

    uint x = inst.packed1 & 0xFFFF;
    uint y = inst.packed1 >> 16;
    uint z = inst.packed2 & 0xFFFF;
    uint color565 = inst.packed2 >> 16;

    float3 voxelGridPos = float3(x, y, z);
    float3 voxelColor = UnpackRGB565(color565);

    uint vIdx = indices[vertexID % 36];
    float3 localPos = voxelGridPos + positions[vIdx];
    float3 localNormal = normals[(vertexID % 36) / 6];

    output.worldPos = mul(float4(localPos, 1.0f), model).xyz;
    output.position = mul(float4(localPos, 1.0f), mvp);
#ifdef ISOLITH_SECTION_CLIP
    output.retained = dot(float4(output.worldPos,1),sectionClip);
#endif

    output.normal = normalize(mul(localNormal, (float3x3)model));
    output.color = voxelColor;

    output.currPos = output.position;
    output.prevPos = mul(float4(localPos, 1.0f), prevMvp);

    return output;
}

struct GBufferOutput {
    float4 AlbedoMetallic  : SV_Target0;
    float4 NormalRoughness : SV_Target1;
    float4 EmissiveAO      : SV_Target2;
    float4 WorldPos        : SV_Target3;
    float2 Velocity        : SV_Target4;
};

static const uint kVoxelDebugModeOff     = 0u;
static const uint kVoxelDebugModeClass   = 1u;
static const uint kVoxelDebugModeCascade = 2u;

static const uint kVoxelDebugClassProcedural = 0u;
static const uint kVoxelDebugClassLayer      = 1u;
static const uint kVoxelDebugClassFallback   = 2u;

float3 DebugHue(float h)
{
    const float3 k = float3(3.0f, 2.0f, 1.0f) / 3.0f;
    return saturate(abs(frac(h + k) * 6.0f - 3.0f) - 1.0f);
}

// THE SAME ELEVEN COLOURS AS core::kPageIdCascadeColour, and as kCascadeColour in
// debug_view.hlsl. HLSL cannot include the header, so the literals are mirrored -- hot is
// fine, cold is coarse, and value alternates between neighbours so adjacent cascades differ
// on two axes. Do not put a digit in a trailing comment on any of these rows: the test that
// pins this table against the header parses every float out of the array body.
static const float3 kShellCascadeColour[11] =
{
    float3(1.00f, 0.00f, 0.00f),
    float3(0.68f, 0.27f, 0.00f),
    float3(1.00f, 0.80f, 0.00f),
    float3(0.54f, 0.68f, 0.00f),
    float3(0.40f, 1.00f, 0.00f),
    float3(0.00f, 0.68f, 0.00f),
    float3(0.00f, 1.00f, 0.40f),
    float3(0.00f, 0.68f, 0.54f),
    float3(0.00f, 0.80f, 1.00f),
    float3(0.00f, 0.27f, 0.68f),
    float3(0.00f, 0.00f, 1.00f)
};

float3 VoxelDebugColour(uint packed)
{
    const uint mode = packed & 0xFu;
    if (mode == kVoxelDebugModeOff) return float3(-1.0f, 0.0f, 0.0f);

    const uint cascade   = (packed >> 4) & 0xFu;
    const uint drawClass = (packed >> 8) & 0x3u;

    const float deepest = 10.0f;
    const float t = saturate((float) cascade / deepest);

    if (mode == kVoxelDebugModeCascade)
    {
        // The shared ramp, not a private one. This mode is read side by side with the
        // viewport legend, the Page LODs view and the cache treemaps, and a second
        // gradient here means the same cascade is two different colours on one screen.
        return kShellCascadeColour[min(cascade, 10u)];
    }

    if (drawClass == kVoxelDebugClassFallback)
    {
        return DebugHue(lerp(1.0f / 6.0f, 0.0f, t));
    }

    if (drawClass == kVoxelDebugClassLayer) return float3(0.15f, 0.45f, 0.95f);
    return float3(0.20f, 0.85f, 0.30f);
}

GBufferOutput ShadeVoxelSurface(VSOutput input) {
    GBufferOutput output;

    output.AlbedoMetallic = float4(0.5f, 0.5f, 0.5f, 0.0f);

    const float3 debugTint = VoxelDebugColour(extraData);
    if (debugTint.x >= 0.0f) output.AlbedoMetallic = float4(debugTint, 0.0f);
    float3 surfaceNormal = input.normal;
    if (albedoTexIdx != 0 && normalTexIdx != 0 && debugTint.x < 0.0f) {
        float2 uv = (input.worldPos.xz - worldMin.xz) / (gridDimensions.xz * voxelPageSize * voxelSize);
        float3 color = Textures[albedoTexIdx].Sample(texSampler, uv).rgb;
        output.AlbedoMetallic.rgb = pow(abs(color), 2.2);
        float3 detail = UnpackNormal(Textures[normalTexIdx].Sample(texSampler, uv).xyz);
        surfaceNormal = normalize(input.normal + float3(detail.x, detail.z - 1, -detail.y));
    }
    output.NormalRoughness = float4(surfaceNormal * 0.5f + 0.5f, 0.8f);

    output.EmissiveAO = float4(0.0f, 0.0f, 0.0f, 1.0f);

    output.WorldPos = float4(input.worldPos, 2.0f);
#ifdef ISOLITH_RASTER_LOD
    // Draw constants carry the submitted cascade. A surviving fragment keeps
    // the same terrain classification (>1.5) and unchanged world coordinates.
    output.WorldPos.w += float(1u + ((extraData >> 4) & 15u)) / 16.0f;
#endif

    output.Velocity = CalculateVelocity(input.currPos, input.prevPos);

    return output;
}

GBufferOutput PSMain(VSOutput input) {
    return ShadeVoxelSurface(input);
}

float BayerDither4x4(uint2 pixel)
{
    static const float kBayer[16] = {
         0.0f,  8.0f,  2.0f, 10.0f,
        12.0f,  4.0f, 14.0f,  6.0f,
         3.0f, 11.0f,  1.0f,  9.0f,
        15.0f,  7.0f, 13.0f,  5.0f
    };
    const uint2 p = pixel & 3u;

    return (kBayer[p.y * 4u + p.x] + 0.5f) / 16.0f;
}

GBufferOutput PSMainMeshSolid(VSOutput input
#ifdef ISOLITH_GEO_OWNERS
    ,bool front : SV_IsFrontFace
#endif
)
{
#ifdef ISOLITH_BOX_CLIP
    // Test the interpolated position. An inverted box has a non-convex
    // retained region, so clipping its vertices to six planes is incorrect.
    if (!retainedByBox(input.worldPos)) discard;
#endif
    GBufferOutput output=ShadeVoxelSurface(input);
#ifdef ISOLITH_GEO_OWNERS
    // Low bits of the terrain marker are unused. Keep the existing rounded
    // raster LOD tag, terrain threshold and world-space coordinates intact.
    output.WorldPos.w+=float(chunkId|(front?0u:4u))/512.0f;
#ifdef ISOLITH_GEO_DEPTH
    // Keep normal depth testing. Pixel shader side effects run even for
    // occluded fragments. Positive D32 depth has monotonic bit ordering.
    uint address=2u*(uint(input.position.y)*vbIdx+uint(input.position.x));
    InterlockedMin(RWUintBuffers[materialId][address+((chunkId&1u)?0u:1u)],asuint(input.position.z));
#endif
#endif
    return output;
}

GBufferOutput PSMainMesh(VSOutput input)
{
    const uint  blendSide = vbIdx;
    const float boundary  = asfloat(chunkId);
    const float halfWidth = asfloat(materialId);

    if (blendSide != 0u && halfWidth > 0.0f)
    {
        const float d = input.currPos.w;

        const float fade = saturate((d - (boundary - halfWidth)) / (2.0f * halfWidth));

        const float threshold = BayerDither4x4((uint2) input.position.xy);

        const bool keep = (blendSide == 1u) ? (threshold >= fade) : (threshold < fade);
        if (!keep) discard;
    }

    return ShadeVoxelSurface(input);
}

#ifdef ISOLITH_SECTION_CAP


struct SectionVertex {
    float4 position : SV_Position;
    float3 world : WORLD_POS;
    float3 local : TEXCOORD0; // 0..32 along the plane, 0..1 on its normal
    nointerpolation uint address : TEXCOORD1;
};

// materialId selects one boundary for the complete instance range.
// The sign is the retained side, so inversion flips all six cap normals.
float4 capPlane() {
    if (!materialId) return sectionClip;
    uint axis = (materialId-1)/2;
    bool upper = !(materialId&1);
    float side = upper ? -isolationLo.w : isolationLo.w;
    float4 result = 0;
    result[axis] = side;
    result.w = -side * (upper ? isolationHi[axis] : isolationLo[axis]);
    return result;
}

uint sectionAxis(float4 plane) {
    return plane.x != 0 ? 0u : (plane.y != 0 ? 1u : 2u);
}

SectionVertex VSSection(uint id : SV_VertexID, uint instance : SV_InstanceID) {
    SectionVertex result = (SectionVertex)0;
    uint address = 2048 + 2208 * (chunkId + instance); // Mesh::SectionBytes
    float4 header = asfloat(RawBuffers[vbIdx].Load4(address));
    if (header.w == 0) {
        result.position = float4(0,0,-1,1);
        return result;
    }
    const float2 quad[6] = {float2(0,0),float2(1,0),float2(1,1),
                            float2(0,0),float2(1,1),float2(0,1)};
    float4 plane = capPlane();
    uint axis = sectionAxis(plane);
    float2 uv = quad[id] * 32;
    float3 grid = axis == 0 ? float3(0,uv) :
                 (axis == 1 ? float3(uv.x,0,uv.y) : float3(uv,0));
    float pitch = header.w * voxelSize;
    float3 world = worldMin + (header.xyz + grid) * pitch;
    // Bound the quad on its tangential axes before rasterization. Keep
    // local coordinates in the original MC cell, including the +1 halo.
    if (materialId) {
        float3 trimmed = clamp(world,isolationLo.xyz,isolationHi.xyz);
        float3 offset = (trimmed-world)*float3(plane.xyz==0);
        grid += offset/pitch;
        world += offset;
    }
    float3 delta = plane.xyz * dot(float4(world,1),plane);
    result.world = world - delta;
    result.local = grid - delta / pitch;
    result.position = mul(float4(result.world,1),mvp);
    result.address = address + 16;
    return result;
}

// Each entry is an adjacent pair of the unmodified density bytes, packed
// two entries to a word. Use identical corner ordering and edge interpolation
// to computeMesh.hlsl, including the 127 threshold.
uint densityPair(uint address, uint index) {
    uint word = RawBuffers[vbIdx].Load(address + 4*(index >> 1));
    return (word >> (16*(index & 1))) & 65535;
}

static const uint3 sectionCorners[8] = {
    uint3(0,0,0), uint3(1,0,0), uint3(1,0,1), uint3(0,0,1),
    uint3(0,1,0), uint3(1,1,0), uint3(1,1,1), uint3(0,1,1)
};
static const uint2 sectionEnds[12] = {
    uint2(0,1), uint2(1,2), uint2(2,3), uint2(3,0),
    uint2(4,5), uint2(5,6), uint2(6,7), uint2(7,4),
    uint2(0,4), uint2(1,5), uint2(2,6), uint2(3,7)
};

bool solidSection(SectionVertex input, out float contour) {
    float4 plane = capPlane();
    uint axis = sectionAxis(plane);
    uint3 cell = uint3(clamp(input.local,0,31));
    cell *= uint3(plane.xyz == 0);
    uint index = axis == 0 ? cell.y+33*cell.z :
                (axis == 1 ? cell.x+33*cell.z : cell.x+33*cell.y);
    uint4 pairs = uint4(densityPair(input.address,index),densityPair(input.address,index+1),
                        densityPair(input.address,index+33),densityPair(input.address,index+34));
    // Both endpoints are unsigned density bytes. Test their sign bits before
    // unpacking or indexing any MC table. Most quads see no contour.
    contour = 1;
    uint4 signs = pairs & 0x8080u;
    [branch] if (all(signs==0x8080u)) return true;
    [branch] if (!any(signs)) return false;
    uint2 packedDensity = 0;
    uint cube = 0, reference = 0;
    float margin = -1;
    [unroll] for (uint k=0; k<8; ++k) {
        uint3 c = sectionCorners[k];
        uint entry = axis == 0 ? c.y+2*c.z : (axis == 1 ? c.x+2*c.z : c.x+2*c.y);
        float d = (pairs[entry] >> (8*c[axis])) & 255;
        packedDensity[k >> 2] |= uint(d) << (8*(k&3));
        if (d>127) cube |= 1u<<k;
        if (abs(d-127)>margin) {
            margin = abs(d-127);
            reference = k;
        }
    }


    // In a boundary cell trilinear thresholding does not agree with the
    // triangulated surface. Trace only within this cell towards a known
    // corner. The first oriented crossing gives the solid side, including
    // multi-contour cases. No assumption about a closed global mesh.
    float3 p = saturate(input.local-float3(cell));
    float3 ray = float3(sectionCorners[reference])-p;
    bool solid = (cube & (1u<<reference))!=0;
    float nearest = 1;
    uint2 edges = RawBuffers[vbIdx].Load2(8*cube);
    [loop] for (uint t=0; t<(edges.y>>28); t+=3) {
        float3 v[3];
        [unroll] for (uint j=0; j<3; ++j) {
            uint i = t+j;
            uint edge = ((i<8 ? edges.x : edges.y) >> (4*(i&7))) & 15;
            uint2 ends = sectionEnds[edge];
            float a = (packedDensity[ends.x >> 2] >> (8*(ends.x&3))) & 255;
            float b = (packedDensity[ends.y >> 2] >> (8*(ends.y&3))) & 255;
            v[j] = lerp(float3(sectionCorners[ends.x]),float3(sectionCorners[ends.y]),
                        saturate((127-a)/(b-a+1.e-6)));
        }
        float3 ab = v[1]-v[0], ac = v[2]-v[0], n = cross(ab,ac);
        float3 offset = p-v[0];
        float denom = dot(n,ray);
        float dist = dot(n,offset);
        float tangent = length(n-plane.xyz*dot(n,plane.xyz));
        if (tangent>1.e-6) contour = min(contour,abs(dist)/tangent);
        if (abs(denom)<1.e-8) continue;
        float hit = -dist/denom;
        if (hit<0 || hit>nearest) continue;
        float3 crossRay = cross(ray,offset);
        float2 uv = float2(dot(crossRay,ac),-dot(crossRay,ab))/denom;
        if (min(uv.x,uv.y)<-1.e-6 || uv.x+uv.y>1.000001) continue;
        nearest = hit;
        solid = denom>0;
    }
    return solid;
}

GBufferOutput PSSection(SectionVertex input) {
    float pixelWidth = min(.25,length(fwidth(input.local)));
    float4 plane = capPlane();
    if (materialId) {
        if (dot(float4(input.world,1),sectionClip)<0) discard;
    } else if (!retainedByBox(input.world)) discard;
    float distanceToEdge;
    if (!solidSection(input,distanceToEdge)) discard;
    float3 pointOnPlane = input.world - plane.xyz * dot(float4(input.world,1),plane);
    float edge = 1 - smoothstep(.5,1.5,distanceToEdge/max(pixelWidth,1.e-5));
    GBufferOutput output;
    output.AlbedoMetallic = float4(.27,.29,.32,0);
    output.NormalRoughness = float4(.5-.5*plane.xyz,.95);
    output.EmissiveAO = float4(.07 + edge*float3(.75,.49,.18),1);
    // 1.25 identifies an exposed solid for PageID and geology feedback.
    // Retain a distinct marker to exclude caps from grass and raw masks.
    output.WorldPos = float4(pointOnPlane,1.25);
    output.Velocity = CalculateVelocity(mul(float4(pointOnPlane,1),mvp),
                                        mul(float4(pointOnPlane,1),prevMvp));
    return output;
}
#endif
