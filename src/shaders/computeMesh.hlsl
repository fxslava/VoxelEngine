#include "mcCases.hlsli"

struct Page {
    int3 coord;
    uint lod;
    uint slot;
    uint visible;
};

struct Vertex {
    float3 position;
    float4 color;
    float2 uv;
    float3 normal;
    float3 tangent;
};

cbuffer Dispatch : register(b0) {
    uint batchCount;
    uint liveCount;
    uint vertexCapacity;
};
StructuredBuffer<Page> pages : register(t0);
RWByteAddressBuffer density : register(u0);
StructuredBuffer<Vertex> previous : register(t1);
RWStructuredBuffer<Vertex> vertices : register(u2);
RWStructuredBuffer<uint2> oldSlices : register(u3);
RWStructuredBuffer<uint2> slices : register(u4);
RWStructuredBuffer<uint> scratch : register(u5);
RWStructuredBuffer<uint4> commands : register(u6);
RWByteAddressBuffer counters : register(u7);

// Scratch for each incoming page holds cell offsets, block offsets and a total.
static const uint Cells = 32768;
static const uint Threads = 256;
static const uint Blocks = Cells / Threads;
static const uint Stride = Cells + Blocks + 1;
static const uint Samples = 33 * 33 * 33;
static const uint3 corners[8] = {
    uint3(0,0,0), uint3(1,0,0), uint3(1,0,1), uint3(0,0,1),
    uint3(0,1,0), uint3(1,1,0), uint3(1,1,1), uint3(0,1,1)
};
static const uint2 ends[12] = {
    uint2(0,1), uint2(1,2), uint2(2,3), uint2(3,0),
    uint2(4,5), uint2(5,6), uint2(6,7), uint2(7,4),
    uint2(0,4), uint2(1,5), uint2(2,6), uint2(3,7)
};

uint3 cellCoord(uint id) {
    return uint3(id & 31, id >> 10, (id >> 5) & 31);
}

// Every generated page has the same positive halo as its adjacent pages' first
// samples. The shader never has to read a neighbor's in-flight slot.
uint sampleAt(uint slot, uint3 p) {
    return density.Load(4 * (slot * Samples + (p.y * 33 + p.z) * 33 + p.x)) & 255;
}

groupshared uint prefix[2][Threads];

uint exclusiveScan(uint tid, uint n) {
    prefix[0][tid] = n;
    GroupMemoryBarrierWithGroupSync();
    uint src = 0;
    [unroll]
    for (uint offset = 1; offset < Threads; offset <<= 1) {
        uint next = prefix[src][tid];
        if (tid >= offset) next += prefix[src][tid - offset];
        prefix[1 - src][tid] = next;
        GroupMemoryBarrierWithGroupSync();
        src = 1 - src;
    }
    return prefix[src][tid] - n;
}

[numthreads(256,1,1)]
void Count(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    uint base = group.y * Stride;
    uint slot = pages[group.y].slot;
    uint id = group.x * Threads + tid;
    uint3 p = cellCoord(id);
    uint cube = 0;
    [unroll]
    for (uint i = 0; i < 8; ++i)
        if (sampleAt(slot, p + corners[i]) > 127) cube |= 1u << i;
    uint n = cases[cube].y >> 28;
    uint start = exclusiveScan(tid, n);
    // At most 15 vertices per cell: a 256-cell block offset needs 12 bits.
    scratch[base + id] = (start << 8) | cube;
    if (tid == Threads - 1) scratch[base + Cells + group.x] = start + n;
}

[numthreads(256,1,1)]
void ScanPages(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    uint base = group.x * Stride + Cells;
    uint n = 0;
    if (tid < Blocks) n = scratch[base + tid];
    uint start = exclusiveScan(tid, n);
    if (tid < Blocks) scratch[base + tid] = start;
    if (tid == Blocks) scratch[base + Blocks] = start;
}

// Same scan drives stable handle resolution, vertex movement and indirect args.
// The ordered live list is the survivor mask, with the freshly baked head first.
groupshared uint carry, emitted, overflow, center, visibleVertices, visiblePages;
[numthreads(256,1,1)]
void Compact(uint tid : SV_GroupIndex) {
    if (tid == 0) {
        carry = emitted = overflow = center = visibleVertices = visiblePages = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint hash = 2166136261u;
    for (uint base = 0; base < liveCount; base += Threads) {
        uint i = base + tid;
        uint n = 0;
        Page page = (Page)0;
        if (i < liveCount) {
            page = pages[i];
            [branch]
            if (i < batchCount) n = scratch[i * Stride + Cells + Blocks];
            else n = oldSlices[page.slot].y;
        }
        uint first = carry + exclusiveScan(tid, n);
        if (i < liveCount) {
            // Reject an entire run on overflow. A partial triangle or a surviving
            // handle into recycled storage must never reach ExecuteIndirect.
            uint kept = n;
            if (n > 0 && first + n > vertexCapacity) {
                kept = 0;
                InterlockedAdd(overflow, 1);
            }
            uint draw = page.visible != 0 ? kept : 0;
            slices[page.slot] = uint2(kept ? first : 0, kept);
            commands[i] = uint4(draw, 1, draw ? first : 0, 0);
            InterlockedAdd(emitted, kept);
            if (draw) {
                InterlockedAdd(visibleVertices, draw);
                InterlockedAdd(visiblePages, 1);
            }
            if (page.slot == 0) center = sampleAt(0, uint3(16,16,16));
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid == Threads - 1) carry = first + n;
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0) {
        for (uint j = 0; j < liveCount; ++j) {
            uint d = sampleAt(pages[j].slot, uint3(16,16,16));
            hash = (hash ^ d) * 16777619u;
        }
        counters.Store4(0, uint4(carry, emitted, overflow, liveCount));
        counters.Store4(16, uint4(center, visibleVertices, visiblePages, hash));
    }
}

float3 unitVector(float3 v) {
    return v * rsqrt(dot(v, v) + 1e-12f);
}

float3 intersection(uint2 edges, uint index, float3 origin, float d[8]) {
    uint bits = index < 8 ? edges.x : edges.y;
    uint edge = (bits >> (4 * (index & 7))) & 15;
    uint2 pair = ends[edge];
    float d0 = d[pair.x], d1 = d[pair.y];
    float t = saturate((127.0f - d0) / (d1 - d0 + 1e-6f));
    return origin + lerp(float3(corners[pair.x]), float3(corners[pair.y]), t);
}

[numthreads(256,1,1)]
void Emit(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    uint base = group.y * Stride;
    uint id = group.x * Threads + tid;
    uint packed = scratch[base + id];
    uint cube = packed & 255;
    if (cube == 0 || cube == 255) return;
    Page page = pages[group.y];
    uint2 slice = slices[page.slot];
    if (!slice.y) return;

    uint first = slice.x + scratch[base + Cells + group.x] + (packed >> 8);
    uint3 p = cellCoord(id);
    float d[8];
    [unroll]
    for (uint i = 0; i < 8; ++i)
        d[i] = sampleAt(page.slot, p + corners[i]);

    float3 origin = float3(page.coord * 32 + int3(p));
    uint2 edges = cases[cube];
    [loop]
    for (uint t = 0; t < (edges.y >> 28); t += 3) {
        float3 v[3];
        [unroll]
        for (uint k = 0; k < 3; ++k)
            v[k] = intersection(edges, t + k, origin, d);
        float3 n = unitVector(cross(v[1] - v[0], v[2] - v[0]));
        float3 tangent = float3(1,0,0) - n.x * n;
        if (dot(tangent,tangent) < 0.01f) tangent = float3(0,1,0) - n.y * n;

        Vertex result;
        result.color = 1;
        result.normal = n;
        result.tangent = unitVector(tangent);
        float3 a = abs(n);
        [unroll]
        for (uint j = 0; j < 3; ++j) {
            result.position = v[j];
            result.uv = ((a.x >= a.y && a.x >= a.z) ? v[j].zy :
                         (a.y >= a.z ? v[j].xz : v[j].xy)) / 32.0f;
            vertices[first + t + j] = result;
        }
    }
}

[numthreads(256,1,1)]
void CopySurvivors(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    uint slot = pages[batchCount + group.x].slot;
    uint2 dst = slices[slot];
    uint src = oldSlices[slot].x;
    for (uint i = tid; i < dst.y; i += Threads)
        vertices[dst.x + i] = previous[src + i];
}
