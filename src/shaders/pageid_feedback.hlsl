#include "common.hlsli"

static const uint kPageIdChunkBits = 28u;
static const uint kPageIdChunkMask = (1u << kPageIdChunkBits) - 1u;

static const uint kNoPage = 0xFFFFFFFFu;

uint PackPageId(uint macroIdx, uint lod)
{
    return (lod << kPageIdChunkBits) | (macroIdx & kPageIdChunkMask);
}

static const uint kPageIdCascades = 11u;

uint DesiredLodFor(float3 worldPos)
{
    if (LodMaxWorld(0u) <= 0.0f) return 0u;

    const float d = length(worldPos - voxelCameraPos);

    for (uint lod = 0u; lod < kPageIdCascades; ++lod)
    {
        const float edge = LodMaxWorld(lod);

        if (edge <= 0.0f) return lod > 0u ? lod - 1u : 0u;
        if (d <= edge)    return lod;
    }

    return kPageIdCascades - 1u;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID)
{
    const uint tilesX = extraData & 0xFFFFu;
    const uint tilesY = extraData >> 16;
    if (tid.x >= tilesX || tid.y >= tilesY) return;

    const uint outIndex = tid.y * tilesX + tid.x;

    const uint2 jitter = uint2(materialId & 0xFFFFu, materialId >> 16);
    const uint2 pixel  = uint2(tid.x * 8u + jitter.x, tid.y * 8u + jitter.y);

    const float4 worldPos = Textures[vbIdx][pixel];

    // Sky. Alpha is written as 1.0 by every geometry shader and the render target clears
    // to 0.0 (core::kWorldPosNoGeometry) -- if that clear ever goes back to 1.0 this test
    // is dead and every sky tile requests the chunk holding the world origin.
    if (worldPos.w <= 0.0f)
    {
        RWUintBuffers[chunkId][outIndex] = kNoPage;
        return;
    }

    const float chunkSize = voxelSize * (float) voxelPageSize;
    const int3  chunk     = (int3) floor((worldPos.xyz - worldMin) / chunkSize);

    if (any(chunk < 0) || chunk.x >= (int) gridDimensions.x ||
        chunk.y >= (int) gridDimensions.y || chunk.z >= (int) gridDimensions.z)
    {
        RWUintBuffers[chunkId][outIndex] = kNoPage;
        return;
    }

    const uint lod = DesiredLodFor(worldPos.xyz);

    uint pageIdx;
    if ((coarseCascadeMask & (1u << lod)) != 0u)
    {
        const uint span = 1u << lod;
        const uint3 groups = (gridDimensions + span - 1u) / span;
        const uint3 g = (uint3) chunk / span;

        pageIdx = g.y * groups.x * groups.z + g.z * groups.x + g.x;
    }
    else
    {
        pageIdx = (uint) chunk.y * gridDimensions.x * gridDimensions.z
                + (uint) chunk.z * gridDimensions.x
                + (uint) chunk.x;
    }

    RWUintBuffers[chunkId][outIndex] = PackPageId(pageIdx, lod);
}

static const uint kPageIdHashSlots = 8192u;
static const uint kPageIdMaxUnique = 4096u;
static const uint kPageIdMaxProbes = 32u;

uint PageIdHash(uint value)
{
    value = (value ^ 61u) ^ (value >> 16);
    value += value << 3;
    value ^= value >> 4;
    value *= 0x27D4EB2Du;
    value ^= value >> 15;
    return value;
}

[numthreads(64, 1, 1)]
void CSDedupClear(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < kPageIdHashSlots) RWUintBuffers[chunkId][tid.x] = kNoPage;

    if (tid.x == 0u) RWUintBuffers[materialId][0] = 0u;
}

[numthreads(64, 1, 1)]
void CSDedup(uint3 tid : SV_DispatchThreadID)
{
    const uint tiles = extraData;
    if (tid.x >= tiles) return;

    const uint value = RWUintBuffers[vbIdx][tid.x];
    if (value == kNoPage) return;

    uint slot = PageIdHash(value) & (kPageIdHashSlots - 1u);

    for (uint probe = 0u; probe < kPageIdMaxProbes; ++probe)
    {
        uint previous = 0u;
        InterlockedCompareExchange(RWUintBuffers[chunkId][slot], kNoPage, value, previous);

        if (previous == value) return;

        if (previous == kNoPage)
        {
            uint at = 0u;
            InterlockedAdd(RWUintBuffers[materialId][0], 1u, at);
            if (at < kPageIdMaxUnique) RWUintBuffers[materialId][1u + at] = value;
            return;
        }

        slot = (slot + 1u) & (kPageIdHashSlots - 1u);
    }

}
