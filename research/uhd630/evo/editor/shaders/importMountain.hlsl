// Offline conversion only. Each cascade integrates the source footprint at
// its own world step and persists XZY density. No terrain texture at runtime.
StructuredBuffer<float> source : register(t0);
StructuredBuffer<uint4> pages : register(t1);
RWByteAddressBuffer volume : register(u0);

groupshared float heights[64];
groupshared float cosines[64];
float elevation(int2 texel) {
    texel = clamp(texel, 0, 8192);
    return source[texel.y * 8193 + texel.x] * (300.0f / (2000.0f / 4096));
}
[numthreads(8, 8, 1)]
void Import(uint3 id : SV_DispatchThreadID) {
    uint4 p = pages[id.z];
    uint scale = 1u << p.w;
    uint2 xy = (p.xz * 32 + id.xy) * scale;
    float height = -3, cosine = 1;
    if (all(xy < 4096)) {
        int2 center = 2 * int2(xy);
        int width = int(scale);
        uint samples = min(8u, 2 * scale);
        height = 0;
        for (uint j = 0; j < samples; ++j)
            for (uint i = 0; i < samples; ++i) {
                int2 delta = int2((float2(i,j) + 0.5f) * (2 * scale / samples)) - width;
                height += elevation(center + delta);
            }
        height /= scale * samples * samples;
        // Project the vertical offset onto the surface normal before
        // applying the engine's two-voxel distance band on steep cliffs.
        float dx = elevation(center+int2(width,0)) - elevation(center-int2(width,0));
        float dz = elevation(center+int2(0,width)) - elevation(center-int2(0,width));
        cosine = rsqrt(1 + (dx*dx + dz*dz) / (scale*scale));
    }
    uint offset = id.z * 32768 + id.y * 32 + id.x;
    // Each group packs four neighboring x columns into one dword per Y.
    heights[(id.y % 8) * 8 + id.x % 8] = height;
    cosines[(id.y % 8) * 8 + id.x % 8] = cosine;
    GroupMemoryBarrierWithGroupSync();
    if (id.x % 4 != 0) return;
    uint k = (id.y % 8) * 8 + id.x % 8;
    float4 h = float4(heights[k], heights[k+1], heights[k+2], heights[k+3]) - p.y * 32;
    float4 slope = float4(cosines[k],cosines[k+1],cosines[k+2],cosines[k+3]);
    for (uint y = 0; y < 32; ++y) {
        uint4 d = (uint4)clamp(127.5f + (h - y) * slope * (127.0f / 2.0f), 0.0f, 255.0f);
        volume.Store(offset + y * 1024, d.x | d.y << 8 | d.z << 16 | d.w << 24);
    }
}
