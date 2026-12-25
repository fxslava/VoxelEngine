// Same byte quantisation, binary operations and XZY page order as density_csg.cuh.
// Job and Blend are packed by dxcompute::Density. Positive halo samples belong to
// the adjacent stored page at this cascade, including the edge and corner cases.
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer density : register(u0);
cbuffer Grid : register(b0) { float3 worldMin; }

float smoothMin(float a, float b, float k) {
    if (k <= 0) return min(a, b);
    float h = max(k - abs(a - b), 0) / k;
    return min(a,b) - h * h * k * 0.25f;
}

float combine(uint mode, float a, float b, float k) {
    if (mode == 1) return max(a, -b);
    if (mode == 2) return max(a, b);
    if (mode == 3) return smoothMin(a, b, k);
    if (mode == 4) return -smoothMin(-a, b, k);
    return min(a, b);
}

uint quantise(float d, float band) {
    return uint(clamp(127.0f - d / band * 127.0f + 0.5f, 0.0f, 255.0f));
}

uint blend(uint mode, uint a, uint b, float k, float band) {
    if (mode == 0) return max(a, b);
    if (mode == 2) return min(a, b);
    float da = (127.0f - float(a)) / 127.0f * band;
    float db = (127.0f - float(b)) / 127.0f * band;
    uint result = quantise(combine(mode, da, db, k), band);
    return mode == 3 ? max(result, max(a,b)) : min(result, min(a, quantise(-db, band)));
}

#if LIVE_CSG
// Live CSG program evaluator.
#endif

[numthreads(128,1,1)]
void Generate(uint3 id : SV_DispatchThreadID) {
    const uint dim = 33;
    const uint count = dim * dim * dim;
    if (id.x >= count) return;

    uint4 page = source.Load4(id.y * 32);
    uint4 job = source.Load4(id.y * 32 + 16);
    float stepSize = asfloat(job.x);
    float band = 2.0f * stepSize;
    uint3 local = uint3(id.x % dim, id.x / (dim*dim), (id.x / dim) % dim);
    uint value = 0;
#if LIVE_CSG
    if (job.y != 0) {
        float3 position = worldMin + float3(asint(page.xyz) * 32 + int3(local)) * stepSize;
        value = quantise(evaluate(job.y, position), band);
    }
#endif
    uint halo = (local.x >> 5) | ((local.z >> 5) << 1) | ((local.y >> 5) << 2);
    uint index = (local.x & 31) + (local.z & 31)*32 + (local.y & 31)*1024;
    [loop] for (uint i = 0; i < job.w; ++i) {
        uint address = job.z + i * 40;
        uint offset = source.Load(address + 8 + halo * 4);
        if (!offset) continue;
        uint packed = source.Load(offset + (index & ~3u));
        uint sampleByte = (packed >> ((index & 3) * 8)) & 255;
        value = blend(source.Load(address), value, sampleByte, asfloat(source.Load(address + 4)), band);
    }
    density.Store((page.w * count + id.x) * 4, value);
}
