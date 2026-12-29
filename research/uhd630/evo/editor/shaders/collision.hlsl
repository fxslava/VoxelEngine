#include "mcCases.hlsli"

// One page per dispatch. Upload has a zero counter word followed by XZY
// bytes. Output has a required vertex count followed by packed float3s.
ByteAddressBuffer samples : register(t0);
RWByteAddressBuffer triangles : register(u0);
cbuffer Limits : register(b0) { uint capacity; }

static const uint3 corners[8] = {
    uint3(0,0,0), uint3(1,0,0), uint3(1,0,1), uint3(0,0,1),
    uint3(0,1,0), uint3(1,1,0), uint3(1,1,1), uint3(0,1,1)
};
static const uint2 ends[12] = {
    uint2(0,1), uint2(1,2), uint2(2,3), uint2(3,0),
    uint2(4,5), uint2(5,6), uint2(6,7), uint2(7,4),
    uint2(0,4), uint2(1,5), uint2(2,6), uint2(3,7)
};

[numthreads(256,1,1)]
void Emit(uint3 id : SV_DispatchThreadID) {
    uint3 origin = uint3(id.x & 31, id.x >> 10, (id.x >> 5) & 31);
    uint cube = 0;
    float d[8];
    [unroll]
    for (uint i = 0; i < 8; ++i) {
        uint3 p = origin + corners[i];
        uint address = (p.y * 33 + p.z) * 33 + p.x;
        d[i] = (samples.Load(4 + (address & ~3u)) >> (8 * (address & 3))) & 255;
        if (d[i] > 127) cube |= 1u << i;
    }
    uint2 edges = cases[cube];
    uint count = edges.y >> 28;
    if (!count) return;
    uint first;
    triangles.InterlockedAdd(0, count, first);
    // Keep counting after overflow. Never return a partial shape.
    if (first + count > capacity) return;
    [loop]
    for (uint j = 0; j < count; ++j) {
        uint bits = j < 8 ? edges.x : edges.y;
        uint2 pair = ends[(bits >> (4 * (j & 7))) & 15];
        float a = d[pair.x], b = d[pair.y];
        float t = saturate((127.0f - a) / (b - a + 1e-6f));
        float3 v = float3(origin) + lerp(float3(corners[pair.x]), float3(corners[pair.y]), t);
        triangles.Store3(4 + (first + j)*12, asuint(v));
    }
}
