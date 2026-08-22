cbuffer PushConstants : register(b0)
{
    uint dbgPad0;
    uint dbgPad1;
    uint dbgPad2;
    uint dbgPad3;
};

cbuffer DebugViewData : register(b3)
{
    uint  albedoTexIdx;
    uint  normalTexIdx;
    uint  emissiveAoTexIdx;
    uint  depthTexIdx;

    uint  mode;
    float projZ;
    float projW;
    float nearZ;

    float farZ;
    uint  pageIdBufferIdx;
    uint  pageIdTiles;
    uint  spikeBufferIdx;

    uint  spikeTiles;
    uint  maxLod;
    uint  spikePad1;
    uint  spikePad2;
};

Texture2D<float4> Textures[] : register(t0, space0);
SamplerState texSampler : register(s1);

RWStructuredBuffer<uint> RWUintBuffers[] : register(u0, space3);

#define MODE_ALBEDO     2
#define MODE_NORMALS    3
#define MODE_ROUGHNESS  4
#define MODE_METALLIC   5
#define MODE_DEPTH      6
#define MODE_PAGEID     7
#define MODE_PAGELOD    8
#define MODE_SPIKE      9
#define MODE_SILHOUETTE 10

#define PAGEID_CHUNK_BITS 28u
#define PAGEID_CHUNK_MASK ((1u << PAGEID_CHUNK_BITS) - 1u)

#define PAGEID_MAX_CASCADES 15u

#define PAGEID_PALETTE_CASCADES 11u

struct VSOutput
{
    float4 position : SV_POSITION;
    float2 uv       : TEXCOORD;
};

VSOutput VSMain(uint vertexID : SV_VertexID)
{
    VSOutput output;
    output.uv = float2((vertexID << 1) & 2, vertexID & 2);
    output.position = float4(output.uv * 2.0f - 1.0f, 0.0f, 1.0f);
    output.position.y = -output.position.y;
    return output;
}

float LinearizeDepth(float hardwareDepth)
{
    if (projZ == 0.0f || farZ <= nearZ)
    {
        return hardwareDepth;
    }

    float denominator = hardwareDepth - projZ;

    if (abs(denominator) < 1e-9f)
    {
        return 1.0f;
    }

    float viewZ = projW / denominator;
    return saturate((viewZ - nearZ) / (farZ - nearZ));
}

static const float3 kCascadeColour[11] =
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

uint LiveCascades()
{
    return (maxLod < 2u) ? PAGEID_PALETTE_CASCADES : min(maxLod, PAGEID_PALETTE_CASCADES);
}

float3 CascadeColour(uint lod)
{
    const uint span  = LiveCascades() - 1u;
    const uint last  = PAGEID_PALETTE_CASCADES - 1u;
    const uint index = (lod >= span) ? last : min((lod * last) / span, last);
    return kCascadeColour[index];
}

static const float3 kSpikeColour[6] =
{
    float3(0.00f, 0.00f, 0.00f),
    float3(0.16f, 0.42f, 0.20f),
    float3(0.30f, 0.30f, 0.34f),
    float3(1.00f, 0.00f, 0.00f),
    float3(0.20f, 0.35f, 0.62f),
    float3(0.75f, 0.55f, 0.10f),
};

bool SpikeHitGeometry(uint packed)
{
    const uint outcome = packed >> 28;
    return outcome == 1u || outcome == 2u || outcome == 3u;
}

float3 SpikeColour(uint packed)
{
    const uint outcome = packed >> 28;
    const uint holes   = (packed >> 8) & 0xFFFFFu;
    const uint lod     = packed & 0xFFu;

    const float3 base = (outcome == 3u) ? CascadeColour(lod)
                                        : kSpikeColour[min(outcome, 5u)];
    if (holes <= 1u) return base;

    const float boost = saturate((float) (holes - 1u) / 3.0f);
    return lerp(base, float3(1.0f, 1.0f, 0.85f), boost * 0.6f);
}

float3 PageIdColour(uint packed)
{
    const uint lod   = packed >> PAGEID_CHUNK_BITS;
    const uint chunk = packed & PAGEID_CHUNK_MASK;

    if (lod >= PAGEID_MAX_CASCADES) return float3(0.0f, 0.0f, 0.0f);

    uint h = (chunk ^ 61u) ^ (chunk >> 16);
    h += h << 3;
    h ^= h >> 4;
    h *= 0x27D4EB2Du;
    h ^= h >> 15;

    const float3 hue = float3((h & 255u) / 255.0f,
                              ((h >> 8) & 255u) / 255.0f,
                              ((h >> 16) & 255u) / 255.0f);

    const float span  = (float) (LiveCascades() - 1u);
    const float value = max(0.35f, 1.0f - (0.65f / span) * (float) lod);
    return normalize(hue + 0.15f) * value;
}

float3 PageLodColour(uint packed)
{
    const uint lod = packed >> PAGEID_CHUNK_BITS;

    if (lod >= PAGEID_MAX_CASCADES) return float3(0.0f, 0.0f, 0.0f);

    return CascadeColour(lod);
}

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
        float3 albedo = Textures[albedoTexIdx].SampleLevel(texSampler, input.uv, 0).rgb;
        return float4(albedo, 1.0f);
    }

    case MODE_NORMALS:
    {
        float3 encoded = Textures[normalTexIdx].SampleLevel(texSampler, input.uv, 0).rgb;
        float3 normal  = encoded * 2.0f - 1.0f;

        if (dot(normal, normal) < 0.01f)
        {
            return float4(0.0f, 0.0f, 0.0f, 1.0f);
        }

        return float4(normalize(normal) * 0.5f + 0.5f, 1.0f);
    }

    case MODE_ROUGHNESS:
    {
        float r = Textures[normalTexIdx].SampleLevel(texSampler, input.uv, 0).a;
        return float4(r, r, r, 1.0f);
    }

    case MODE_METALLIC:
    {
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

        if (!TileAt(input.uv, pageIdTiles, at)) return float4(0.0f, 0.0f, 0.15f, 1.0f);

        const uint packed = RWUintBuffers[pageIdBufferIdx][at];

        const float3 rgb = (mode == MODE_PAGELOD) ? PageLodColour(packed)
                                                  : PageIdColour(packed);
        return float4(rgb, 1.0f);
    }

    case MODE_SPIKE:
    {
        uint at = 0u;

        if (!TileAt(input.uv, spikeTiles, at)) return float4(0.0f, 0.0f, 0.15f, 1.0f);

        return float4(SpikeColour(RWUintBuffers[spikeBufferIdx][at]), 1.0f);
    }

    case MODE_SILHOUETTE:
    {
        uint spikeAt = 0u, pageAt = 0u;
        if (!TileAt(input.uv, spikeTiles,  spikeAt)) return float4(0.0f, 0.0f, 0.15f, 1.0f);
        if (!TileAt(input.uv, pageIdTiles, pageAt))  return float4(0.0f, 0.0f, 0.15f, 1.0f);

        if (!SpikeHitGeometry(RWUintBuffers[spikeBufferIdx][spikeAt]))
        {
            return float4(0.0f, 0.0f, 0.0f, 1.0f);
        }

        const uint packed = RWUintBuffers[pageIdBufferIdx][pageAt];
        if ((packed >> PAGEID_CHUNK_BITS) >= PAGEID_MAX_CASCADES)
        {
            return float4(1.0f, 0.0f, 1.0f, 1.0f);
        }

        return float4(0.10f, 0.11f, 0.13f, 1.0f);
    }

    default:
        return float4(1.0f, 0.0f, 1.0f, 1.0f);
    }
}
