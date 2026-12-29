#include "mcCases.hlsli"

struct Page {
    int3 coord;
    uint lod;
    uint slot;
    uint visible;
};

#ifndef ISOLITH_VERTEX_BYTES
#define ISOLITH_VERTEX_BYTES 60
#endif

struct Vertex {
    float3 position;
#if ISOLITH_VERTEX_BYTES >= 48
    float4 color;
#endif
#if ISOLITH_VERTEX_BYTES >= 32
    float2 uv;
#endif
#if ISOLITH_VERTEX_BYTES == 16
    uint normal;
#else
    float3 normal;
#endif
#if ISOLITH_VERTEX_BYTES == 60
    float3 tangent;
#endif
};

cbuffer Dispatch : register(b0) {
    uint batchCount;
    uint liveCount;
    uint vertexCapacity;
    uint jobBase;
};
StructuredBuffer<Page> pages : register(t0);
RWByteAddressBuffer density : register(u0);
#ifdef ISOLITH_COPY_WORDS
ByteAddressBuffer previous : register(t1);
RWByteAddressBuffer vertices : register(u2);
#else
StructuredBuffer<Vertex> previous : register(t1);
RWStructuredBuffer<Vertex> vertices : register(u2);
#endif
RWStructuredBuffer<uint2> oldSlices : register(u3);
RWStructuredBuffer<uint2> slices : register(u4);
RWStructuredBuffer<uint> scratch : register(u5);
RWStructuredBuffer<uint4> commands : register(u6);
RWByteAddressBuffer counters : register(u7);

// Scratch for each incoming page holds cell offsets, block offsets and a total.
static const uint Cells = 32768;
static const uint Threads = 256;
static const uint Blocks = Cells / Threads;
#ifdef ISOLITH_PACK_CELLS
static const uint CellWords = Cells / 2 + Cells / 16;
#else
static const uint CellWords = Cells;
#endif
static const uint Stride = CellWords + Blocks + 1;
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

uint3 bodyGroup(uint3 group) {
#ifdef ISOLITH_FLAT_GROUPS
    group.y = group.x / Blocks;
    group.x %= Blocks;
#endif
    group.y += jobBase;
    return group;
}

[numthreads(256,1,1)]
void Count(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    group = bodyGroup(group);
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
#ifdef ISOLITH_PACK_CELLS
    // At 256 lanes the eight scan steps end with inclusive sums in bank
    // zero. The final barrier releases bank one for a coalesced pair store.
    // Keep an absolute offset every 16 cells. The relative start is at most
    // 15 previous cells * 15 vertices = 225, leaving eight bits for the case.
    uint anchor = tid & ~15u;
    uint origin = anchor ? prefix[0][(anchor - 1) & 255] : 0;
    if (tid == anchor) scratch[base + Cells / 2 + id / 16] = start;
    prefix[1][tid] = ((start - origin) << 8) | cube;
    GroupMemoryBarrierWithGroupSync();
    if (tid < Threads / 2) {
        uint pair = prefix[1][2 * tid] | (prefix[1][2 * tid + 1] << 16);
        scratch[base + group.x * (Threads / 2) + tid] = pair;
    }
#else
    // At most 15 vertices per cell: a 256-cell block offset needs 12 bits.
    scratch[base + id] = (start << 8) | cube;
#endif
    if (tid == Threads - 1) scratch[base + CellWords + group.x] = start + n;
}

[numthreads(256,1,1)]
void ScanPages(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    uint base = (jobBase + group.x) * Stride + CellWords;
    uint n = 0;
    if (tid < Blocks) n = scratch[base + tid];
    uint start = exclusiveScan(tid, n);
    if (tid < Blocks) scratch[base + tid] = start;
    if (tid == Blocks) scratch[base + Blocks] = start;
}

// Each cross-LOD face gets a planar cap on its solid side. The two pages
// can have different contours (e.g. filtered coarse data). Opposing winding
// leaves only their exposed difference visible from outside solid matter.
// A virtual layer of empty samples lets the same MC table close a boundary
// on every axis, including caves and disconnected face contours.
bool needsCaps(Page page) {
    return (page.visible & 1u) && (page.visible & 126u);
}

uint capBase(uint pageIndex) {
    // Each live page needs a per-thread offset and the page sum.
    return batchCount * Stride + pageIndex * (Threads + 2);
}

uint capCell(Page page, uint face, uint cell, out float d[8], out float3 origin) {
    uint axis = face >> 1;
    uint side = face & 1;
    uint u = cell & 31, v = cell >> 5, w = side * 32;
    uint3 p = axis == 0 ? uint3(w,u,v) : (axis == 1 ? uint3(u,w,v) : uint3(u,v,w));
    origin = float3(page.coord * 32 + int3(p));
    uint cube = 0;
    [unroll]
    for (uint k = 0; k < 8; ++k) {
        uint3 offset = corners[k];
        bool interior = (axis == 0 ? offset.x : (axis == 1 ? offset.y : offset.z)) != side;
        offset = offset * uint3(axis != 0, axis != 1, axis != 2);
        d[k] = interior ? sampleAt(page.slot, p + offset) : 0;
        if (d[k] > 127) cube |= 1u << k;
    }
    return cube;
}

void countFaces(Page page, uint pageIndex, uint tid) {
    if (!needsCaps(page)) return;
    uint n = 0;
    [loop]
    for (uint face = 0; face < 6; ++face) {
        if (!(page.visible & (2u << face))) continue;
        for (uint cell = tid; cell < 1024; cell += Threads) {
            float d[8];
            float3 origin;
            uint cube = capCell(page, face, cell, d, origin);
            n += cases[cube].y >> 28;
        }
    }
    uint base = capBase(pageIndex);
    uint start = exclusiveScan(tid, n);
    scratch[base + tid] = start;
    if (tid == Threads - 1) scratch[base + Threads] = start + n;
}

[numthreads(256,1,1)]
void CountCaps(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    countFaces(pages[group.x], group.x, tid);
}

// Count every body and cap before touching either the output table or
// ExecuteIndirect arguments. A single cut across all subtrees preserves
// the antichain: draw pages above the cut, and substitute each hidden
// ancestor at the cut exactly once for its selected descendants.
static const uint LodCount = 11;
static const uint Deferred = 0xfffffffeu;
static const uint Empty = 0xffffffffu;
groupshared uint body[LodCount], totalCaps, firstLevel, lastDraw, available, missingThrough;

uint bodyCount(uint i, Page page) {
    uint n;
    [branch]
    if (i < batchCount) n = scratch[i * Stride + CellWords + Blocks];
    else n = oldSlices[page.slot].y;
    return n;
}

[numthreads(256,1,1)]
void Preflight(uint tid : SV_GroupIndex) {
    if (tid < LodCount) body[tid] = 0;
    if (!tid) {
        firstLevel = LodCount;
        lastDraw = totalCaps = missingThrough = 0;
        available = (1u << LodCount) - 1;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = tid; i < liveCount; i += Threads) {
        Page page = pages[i];
        InterlockedMin(firstLevel, page.lod);
        InterlockedAdd(body[page.lod], bodyCount(i, page));
        if (i >= batchCount && oldSlices[page.slot].x == Deferred)
            InterlockedMax(missingThrough, page.lod + 1);
        if (needsCaps(page)) InterlockedAdd(totalCaps, scratch[capBase(i) + Threads]);
        if (page.visible & 1) {
            InterlockedMax(lastDraw, page.lod);
            InterlockedAnd(available, ((2u << page.lod) - 1) | (page.visible >> 8));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid != 0) return;

    uint bodies = 0, cut = LodCount, uniformCut = LodCount, retained = 0;
    for (int lod = LodCount - 1; lod >= 0; --lod) {
        bodies += body[lod];
        if (bodies > vertexCapacity || lod < int(missingThrough) || !(available & (1u << lod))) continue;
        if (lod >= int(lastDraw)) uniformCut = lod;
        if (lod > int(firstLevel)) {
            cut = lod;
            retained = bodies;
        }
    }
    uint required = bodies + totalCaps;
    if (required <= vertexCapacity && !missingThrough) cut = 0;
    uint plan = capBase(liveCount);
    scratch[plan] = cut;
    scratch[plan + 1] = required;
    scratch[plan + 2] = retained;
    scratch[plan + 3] = uniformCut;
    scratch[plan + 4] = bodies;
}

bool selected(Page page, uint cut) {
    return page.lod >= cut && ((page.visible & 1) || (page.lod == cut && (page.visible & 128)));
}

// Only a pressure frame needs a second cap pass. Compare aligned, half-open
// boxes in LOD0 coordinates. Require positive overlap on both tangents so
// that edge/corner contacts never generate a face.
groupshared uint faces;
[numthreads(256,1,1)]
void CountFallbackCaps(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    if (!tid) faces = scratch[capBase(liveCount)];
    GroupMemoryBarrierWithGroupSync();
    uint cut = faces;
    GroupMemoryBarrierWithGroupSync();
    if (!cut || cut == LodCount) return;
    Page page = pages[group.x];
    if (!selected(page, cut)) return;
    int3 lo = page.coord << page.lod, hi = (page.coord + 1) << page.lod;
    if (!tid) faces = 0;
    GroupMemoryBarrierWithGroupSync();
    uint mask = 0;
    for (uint j = tid; j < liveCount; j += Threads) {
        Page other = pages[j];
        if (page.lod == other.lod || !selected(other, cut)) continue;
        int3 a = other.coord << other.lod, b = (other.coord + 1) << other.lod;
        bool3 overlap = min(hi, b) > max(lo, a);
        if (overlap.y && overlap.z) mask |= (lo.x == b.x ? 2 : 0) | (hi.x == a.x ? 4 : 0);
        if (overlap.x && overlap.z) mask |= (lo.y == b.y ? 8 : 0) | (hi.y == a.y ? 16 : 0);
        if (overlap.x && overlap.y) mask |= (lo.z == b.z ? 32 : 0) | (hi.z == a.z ? 64 : 0);
    }
    InterlockedOr(faces, mask);
    GroupMemoryBarrierWithGroupSync();
    page.visible = 1 | faces;
    GroupMemoryBarrierWithGroupSync();
    if (!tid) scratch[capBase(group.x) + Threads + 1] = page.visible;
    countFaces(page, group.x, tid);
}

groupshared uint carry, emitted, overflow, center, visibleVertices, visiblePages;
groupshared uint deferred, replaced, fallbackCaps;

#ifdef ISOLITH_ALLOCATOR
// Keep the graphics-readable t-1 buffer immutable. The mirror, last drawn
// at t-2, is writable only after the existing consumption fence. Retain
// disjoint reservations from that mirror and append above their high end.
groupshared uint mirrorEnd, appendSize;
struct Placement {
    uint first, capacity;
    bool keep, same;
};

Placement placement(uint i, uint n, uint count) {
    Placement p = (Placement)0;
    [branch]
    if (!n) return p;
    Page job = pages[i];
    bool prior = false;
    [branch]
    if (job.visible & (1u << 30)) {
        uint2 dst = slices[job.slot];
        prior = dst.x < Deferred;
        uint reserved = slices[ISOLITH_MESH_SLOTS + job.slot].x;
        p.first = dst.x;
        p.same = prior && (job.visible & (1u << 31)) && dst.y == count;
        p.keep = prior && (ISOLITH_ALLOCATOR == 2 || p.same) && n <= reserved;
        if (p.keep) p.capacity = reserved;
    }
    if (!p.keep) {
        p.capacity = n;
        if (ISOLITH_ALLOCATOR == 2 && prior && i < batchCount)
            p.capacity += (n * ISOLITH_HEADROOM + 7u) / 8u;
    }
    return p;
}
#endif

[numthreads(256,1,1)]
void Compact(uint tid : SV_GroupIndex) {
    if (tid == 0) {
        carry = emitted = overflow = center = visibleVertices = visiblePages = 0;
        deferred = replaced = fallbackCaps = 0;
#ifdef ISOLITH_ALLOCATOR
        mirrorEnd = appendSize = 0;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    uint plan = capBase(liveCount);
    uint cut = scratch[plan], required = scratch[plan + 1];
    bool uniformOnly = false;
    if (cut && cut < LodCount) {
        for (uint k = tid; k < liveCount; k += Threads) {
            if (selected(pages[k], cut) && (scratch[capBase(k) + Threads + 1] & 126))
                InterlockedAdd(fallbackCaps, scratch[capBase(k) + Threads]);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // If even the new boundary exceeds the remainder, use a uniform
    // ancestor level. A uniform cover has no cross-LOD faces.
    if (cut && scratch[plan + 2] + fallbackCaps > vertexCapacity) {
        cut = scratch[plan + 3];
        uniformOnly = true;
    }
    bool keepBodies = scratch[plan + 4] + (uniformOnly ? 0 : fallbackCaps) <= vertexCapacity;
#ifdef ISOLITH_ALLOCATOR
    // Count reservations only after the original cut and cap decisions.
    // Overcommit drops all padding and uses the exact scan for every run.
    for (uint j = tid; j < liveCount; j += Threads) {
        Page job = pages[j];
        uint count = bodyCount(j, job);
        uint n = count;
        if (cut) {
            if (job.lod < cut && (!keepBodies ||
                    (j >= batchCount && oldSlices[job.slot].x == Deferred))) n = 0;
            job.visible = selected(job, cut) ?
                (uniformOnly ? 1 : scratch[capBase(j) + Threads + 1]) : 0;
        }
        if (needsCaps(job)) n += scratch[capBase(j) + Threads];
        Placement p = placement(j, n, count);
        if (p.keep) InterlockedMax(mirrorEnd, p.first + p.capacity);
        else InterlockedAdd(appendSize, p.capacity);
    }
    GroupMemoryBarrierWithGroupSync();
    bool packAll = mirrorEnd + appendSize > vertexCapacity;
    if (!tid && !packAll) carry = mirrorEnd;
    GroupMemoryBarrierWithGroupSync();
#endif
    for (uint base = 0; base < liveCount; base += Threads) {
        uint i = base + tid;
        uint n = 0, count = 0;
        bool defer = false;
        Page page = (Page)0;
        if (i < liveCount) {
            page = pages[i];
            count = bodyCount(i, page);
            if (cut) {
                if ((page.visible & 1) && page.lod < cut) InterlockedAdd(replaced, 1);
                defer = page.lod < cut && (!keepBodies ||
                        (i >= batchCount && oldSlices[page.slot].x == Deferred));
                page.visible = selected(page, cut) ?
                    (uniformOnly ? 1 : scratch[capBase(i) + Threads + 1]) : 0;
            }
            scratch[capBase(i) + Threads + 1] = page.visible;
            if (!defer) n = count;
            if (needsCaps(page)) n += scratch[capBase(i) + Threads];
        }
        // Capture the carry in every lane before the scan's first barrier.
        uint start = carry;
#ifdef ISOLITH_ALLOCATOR
        Placement place = placement(i, n, count);
        uint reserved = packAll ? n : place.capacity;
        bool retain = !packAll && place.keep;
        uint need = retain ? 0 : reserved;
        uint cursor = start + exclusiveScan(tid, need);
        uint first = retain ? place.first : cursor;
#else
        uint first = start + exclusiveScan(tid, n);
#endif
        if (i < liveCount) {
            // A failed range check after preflight is an invariant violation.
            if (n > 0 && (first > vertexCapacity || n > vertexCapacity - first)) {
                n = 0;
                defer = true;
                InterlockedAdd(overflow, 1);
            }
            if (defer) InterlockedAdd(deferred, 1);
            uint draw = (page.visible & 1) ? n : 0;
            // Keep the intended body count of a deferred handle until the
            // CPU retires it. It must never be treated as an empty MC page.
            slices[page.slot] = uint2(defer ? Deferred : (n ? first : Empty), count);
#ifdef ISOLITH_ALLOCATOR
            // Caps are always regenerated on a changed frame. Body identity
            // additionally requires two successive survivor publications.
            bool copied = n && i >= batchCount && !(place.same && first == place.first);
            slices[ISOLITH_MESH_SLOTS + page.slot] =
                uint2(reserved, (packAll ? 0x80000000u : 0u) | (copied ? count : 0u));
#endif
            commands[i] = uint4(draw, 1, draw ? first : 0, 0);
            InterlockedAdd(emitted, n);
            if (draw) {
                InterlockedAdd(visibleVertices, draw);
                InterlockedAdd(visiblePages, 1);
            }
            if (page.slot == 0) center = sampleAt(0, uint3(16,16,16));
        }
        GroupMemoryBarrierWithGroupSync();
#ifdef ISOLITH_ALLOCATOR
        if (tid == Threads - 1) carry = cursor + need;
#else
        if (tid == Threads - 1) carry = first + n;
#endif
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0) {
        uint hash = 2166136261u;
        for (uint j = 0; j < liveCount; ++j) {
            uint d = sampleAt(pages[j].slot, uint3(16,16,16));
            hash = (hash ^ d) * 16777619u;
        }
        counters.Store4(0, uint4(required, emitted, overflow, liveCount));
        counters.Store4(16, uint4(center, visibleVertices, visiblePages, hash));
        counters.Store4(32, uint4(deferred, replaced, cut, cut == LodCount ? replaced : 0));
    }
}
#ifndef ISOLITH_COPY_WORDS
float3 unitVector(float3 v) {
    return v * rsqrt(dot(v, v) + 1e-12f);
}

#if ISOLITH_VERTEX_BYTES == 16
// Octahedral biased SNORM15 x 2. Keep the two high bits for the exact GI
// projection axis, including its tie break. Code 3 marks a zero normal.
uint packTerrainNormal(float3 n) {
    float3 a = abs(n);
    float sum = a.x + a.y + a.z;
    if (sum == 0) return 3u << 30;
    uint axis = a.x >= max(a.y,a.z) ? 0u : (a.y >= a.z ? 1u : 2u);
    float2 p = n.xy / sum;
    if (n.z < 0)
        p = (1 - abs(p.yx)) * float2(p.x < 0 ? -1 : 1, p.y < 0 ? -1 : 1);
    uint2 q = uint2(round(clamp(p, -1.f, 1.f) * 16383.f) + 16383.f);
    return q.x | (q.y << 15) | (axis << 30);
}
#endif

float3 intersection(uint2 edges, uint index, float3 origin, float d[8]) {
    uint bits = index < 8 ? edges.x : edges.y;
    uint edge = (bits >> (4 * (index & 7))) & 15;
    uint2 pair = ends[edge];
    float d0 = d[pair.x], d1 = d[pair.y];
    float t = saturate((127.0f - d0) / (d1 - d0 + 1e-6f));
    return origin + lerp(float3(corners[pair.x]), float3(corners[pair.y]), t);
}

void emitCell(uint first, uint cube, float3 origin, float d[8], uint planeAxis) {
    uint2 edges = cases[cube];
    [loop]
    for (uint t = 0; t < (edges.y >> 28); t += 3) {
        float3 v[3];
        [unroll]
        for (uint k = 0; k < 3; ++k) {
            v[k] = intersection(edges, t + k, origin, d);
            if (planeAxis == 0) v[k].x = origin.x;
            if (planeAxis == 1) v[k].y = origin.y;
            if (planeAxis == 2) v[k].z = origin.z;
        }
        float3 n = unitVector(cross(v[1] - v[0], v[2] - v[0]));
        Vertex result;
#if ISOLITH_VERTEX_BYTES >= 48
        result.color = 1;
#endif
#if ISOLITH_VERTEX_BYTES == 16
        result.normal = packTerrainNormal(n);
#else
        result.normal = n;
#endif
#if ISOLITH_VERTEX_BYTES == 60
        float3 tangent = float3(1,0,0) - n.x * n;
        if (dot(tangent,tangent) < 0.01f) tangent = float3(0,1,0) - n.y * n;
        result.tangent = unitVector(tangent);
#endif
#if ISOLITH_VERTEX_BYTES >= 32
        float3 a = abs(n);
#endif
        [unroll]
        for (uint j = 0; j < 3; ++j) {
            result.position = v[j];
#if ISOLITH_VERTEX_BYTES >= 32
            result.uv = ((a.x >= a.y && a.x >= a.z) ? v[j].zy :
                         (a.y >= a.z ? v[j].xz : v[j].xy)) / 32.0f;
#endif
            vertices[first + t + j] = result;
        }
    }
}

[numthreads(256,1,1)]
void EmitCaps(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    Page page = pages[group.x];
    page.visible = scratch[capBase(group.x) + Threads + 1];
    if (!needsCaps(page)) return;
    uint2 slice = slices[page.slot];
    if (slice.x >= Deferred) return;
    uint first = slice.x + slice.y + scratch[capBase(group.x) + tid];
    [loop]
    for (uint face = 0; face < 6; ++face) {
        if (!(page.visible & (2u << face))) continue;
        for (uint cell = tid; cell < 1024; cell += Threads) {
            float d[8];
            float3 origin;
            uint cube = capCell(page, face, cell, d, origin);
            if (cube == 0) continue;
            emitCell(first, cube, origin, d, face >> 1);
            first += cases[cube].y >> 28;
        }
    }
}

[numthreads(256,1,1)]
void Emit(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    group = bodyGroup(group);
    uint base = group.y * Stride;
    uint id = group.x * Threads + tid;
#ifdef ISOLITH_PACK_CELLS
    uint packed = (scratch[base + id / 2] >> ((id & 1) * 16)) & 65535;
#else
    uint packed = scratch[base + id];
#endif
    uint cube = packed & 255;
    if (cube == 0 || cube == 255) return;
    Page page = pages[group.y];
    uint2 slice = slices[page.slot];
    if (!slice.y || slice.x >= Deferred) return;

    uint first = slice.x + scratch[base + CellWords + group.x] + (packed >> 8);
#ifdef ISOLITH_PACK_CELLS
    first += scratch[base + Cells / 2 + id / 16];
#endif
    uint3 p = cellCoord(id);
    float d[8];
    [unroll]
    for (uint i = 0; i < 8; ++i)
        d[i] = sampleAt(page.slot, p + corners[i]);

    float3 origin = float3(page.coord * 32 + int3(p));
    emitCell(first, cube, origin, d, 3);
}

#endif

[numthreads(256,1,1)]
void CopySurvivors(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    uint slot = pages[batchCount + group.x].slot;
#ifdef ISOLITH_ALLOCATOR
    if (!(slices[ISOLITH_MESH_SLOTS + slot].y & 0x7fffffffu)) return;
#endif
    uint2 dst = slices[slot];
    uint src = oldSlices[slot].x;
    if (dst.x >= Deferred || src >= Deferred) return;
#ifdef ISOLITH_COPY_WORDS
    // Every stride is DWORD aligned. Neighboring lanes copy adjacent
    // 16-byte spans starting on DWORD boundaries, even for odd offsets.
    // Never round up into the adjacent run or a concurrently emitted cap.
    uint source = src * ISOLITH_VERTEX_BYTES;
    uint target = dst.x * ISOLITH_VERTEX_BYTES;
    uint bytes = dst.y * ISOLITH_VERTEX_BYTES;
    uint bulk = bytes & ~15u;
    for (uint pos = tid * 16u; pos < bulk; pos += Threads * 16u)
        vertices.Store4(target + pos, previous.Load4(source + pos));
    uint tail = bulk + tid * 4u;
    if (tail < bytes) vertices.Store(target + tail, previous.Load(source + tail));
#else
    for (uint i = tid; i < dst.y; i += Threads)
        vertices[dst.x + i] = previous[src + i];
#endif
}

// Capture both endpoints of the 33 x 33 normal edges crossing the plane,
// including the MC positive halo. The byte pairs retain the original signs
// and distances so the pixel shader can reconstruct the *same* MC cases.
uint sectionPair(uint slot, uint axis, uint layer, uint index) {
    uint u = index % 33, v = index / 33;
    uint3 at = axis == 0 ? uint3(layer,u,v) :
              (axis == 1 ? uint3(u,layer,v) : uint3(u,v,layer));
    uint lo = sampleAt(slot, at);
    at += axis == 0 ? uint3(1,0,0) : (axis == 1 ? uint3(0,1,0) : uint3(0,0,1));
    return lo | (sampleAt(slot, at) << 8);
}

[numthreads(256,1,1)]
void CaptureSection(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    Page page = pages[group.x];
    // Compact's final draw mask is authoritative even for zero-triangle
    // homogeneous solids. In particular, do not draw parent and child twice.
    // t0 now holds face candidates. visible stores the original index into
    // Compact's draw mask and liveCount is the output base in this snapshot.
    uint drawn = scratch[capBase(page.visible) + Threads + 1] & 1;
    uint axis = jobBase & 3u;
    float pitch = float(1u << page.lod);
    float slice = asfloat(vertexCapacity) / pitch - page.coord[axis] * 32;
    // At an exact boundary the retained half owns its face.
    bool belongs = (jobBase & 4u) ? (slice > 0 && slice <= 32) : (slice >= 0 && slice < 32);
    // Publish the compact MC lookup once per snapshot. Dynamic indexing of
    // a local 256-entry pixel shader table spills on UHD 630.
    uint target = liveCount + group.x;
    if (!target) counters.Store2(tid * 8, cases[tid]);
    uint address = 2048 + target * 2208; // Mesh::SectionBytes
    // u7 is rebound to the frame's private snapshot after copying mesh stats.
    if (!drawn || !belongs) {
        if (!tid) counters.Store4(address, uint4(0,0,0,0));
        return;
    }
    uint layer = min(31u, uint(slice));
    if (!tid) {
        float3 origin = float3(page.coord * 32);
        origin += axis == 0 ? float3(layer,0,0) : (axis == 1 ? float3(0,layer,0) : float3(0,0,layer));
        counters.Store4(address, asuint(float4(origin, pitch)));
    }
    [loop] for (uint i = 2*tid; i < 1089; i += 512) {
        uint pair = sectionPair(page.slot, axis, layer, i);
        pair |= sectionPair(page.slot, axis, layer, min(1088u, i+1)) << 16;
        counters.Store(address + 16 + 2*i, pair);
    }
}
