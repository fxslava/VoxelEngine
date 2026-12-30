// Same byte quantisation, binary operations and XZY page order as density_csg.cuh.
// Job and Blend are packed by dxcompute::Density. Positive halo samples belong to
// the adjacent stored page at this cascade, including the edge and corner cases.
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer density : register(u0);
cbuffer Grid : register(b0) { float3 worldMin; float baseStep; float3 center; float radiusDab; float strength; uint flattenDab; uint stencil; uint smoothPass; uint jobBase; uint jobCount; uint sourceBytes; uint poolSlots; }

float smoothMin(float a, float b, float k) {
    float result = min(a, b);
    if (k > 0) {
        float h = max(k - abs(a - b), 0) / k;
        result -= h * h * k * 0.25f;
    }
    return result;
}

float combine(uint mode, float a, float b, float k) {
    float result = min(a,b);
    if (mode == 1) result = max(a, -b);
    else if (mode == 2) result = max(a, b);
    else if (mode == 3) result = smoothMin(a, b, k);
    else if (mode == 4) result = -smoothMin(-a, b, k);
    return result;
}

uint quantise(float d, float band) {
    return uint(clamp(127.0f - d / band * 127.0f + 0.5f, 0.0f, 255.0f));
}

uint blend(uint mode, uint a, uint b, float k, float band) {
    uint result = max(a,b);
    [branch] if (mode != 0) {
        float da = (127.0f - float(a)) / 127.0f * band;
        float db = (127.0f - float(b)) / 127.0f * band;
        uint mixed = quantise(combine(mode, da, db, k), band);
        result = mode == 2 ? min(a,b) :
                 mode == 3 ? max(mixed, result) : min(mixed, min(a, quantise(-db, band)));
    }
    return result;
}

uint terrainRow(uint offset, uint value, uint index, float worldY, float stepSize) {
    // TerrainInput followed by 32x32 world heights or by a 32^3
    // XZY byte brick and an equally sized mask. Outside local support
    // even intersection is identity. No clip at an internal Y boundary.
    uint3 header = source.Load3(offset);
    uint payload = offset + 12;
    uint b = 0;
    bool present = false;
    [branch] if (header.x == 0) {
        uint bits = source.Load(payload + (index & 1023u)*4);
        present = bits != 0xff7fffffu && worldY >= asfloat(header.z);
        if (present) b = quantise(worldY - asfloat(bits), 2.0f*stepSize);
    } else {
        uint pos = payload + (index & ~3u);
        uint shift = (index & 3u) * 8;
        present = ((source.Load(pos + 32768) >> shift) & 255) != 0;
        b = (source.Load(pos) >> shift) & 255;
    }
    uint result = header.y == 0 ? max(value,b) :
                  header.y == 1 ? min(value,254u-min(b,254u)) :
                  header.y == 2 ? min(value,b) : b;
    return present ? result : value;
}

#if LIVE_CSG
#include "splineDistance.hlsli"
#include "meshDistance.hlsli"
// rock_sdf.cuh gradient lattice. Seed and lattice arithmetic intentionally wrap.
float gradient(int3 q, float3 r, uint seed) {
    uint3 t = asuint(q) * uint3(73856093,19349663,83492791);
    uint h = t.x ^ t.y ^ t.z ^ (seed * 0x9e3779b9u);
    h ^= h >> 16; h *= 0x7feb352du;
    h ^= h >> 15; h *= 0x846ca68bu;
    h ^= h >> 16;
    h &= 15;
    float a = h < 8 ? r.x : r.y;
    float b = h < 4 ? r.y : r.z;
    float result = ((h & 1) ? -a : a) + ((h & 2) ? -b : b);
    if (h == 12 || h == 14) result = (h == 12 ? r.x : -r.x) + r.y;
    return result;
}

float perlin(float3 p, uint seed) {
    int3 q = int3(floor(p));
    float3 r = frac(p);
    float3 a = r*r*r*(r*(r*6.0f - 15.0f) + 10.0f);
    float x00 = lerp(gradient(q, r, seed),
                     gradient(q + int3(1,0,0), r - float3(1,0,0), seed), a.x);
    float x10 = lerp(gradient(q + int3(0,1,0), r - float3(0,1,0), seed),
                     gradient(q + int3(1,1,0), r - float3(1,1,0), seed), a.x);
    float x01 = lerp(gradient(q + int3(0,0,1), r - float3(0,0,1), seed),
                     gradient(q + int3(1,0,1), r - float3(1,0,1), seed), a.x);
    float x11 = lerp(gradient(q + int3(0,1,1), r - float3(0,1,1), seed),
                     gradient(q + int3(1,1,1), r - float3(1,1,1), seed), a.x);
    return lerp(lerp(x00, x10, a.y), lerp(x01, x11, a.y), a.z);
}

float rock(float3 p, float radius, uint leaf) {
    float3 noiseParams = asfloat(source.Load3(leaf + 112));
    uint octaves = source.Load(leaf + 124);
    uint seed = source.Load(leaf + 128);
    if (noiseParams.z != 0.0f) {
        float3 v = p * (noiseParams.y * 0.5f);
        float3 warp = float3(
            perlin(v, seed ^ 0x1b873593u),
            perlin(v + float3(31.416f, -17.29f, 5.813f), seed ^ 0xcc9e2d51u),
            perlin(v + float3(-7.777f, 42.42f, -23.05f), seed ^ 0x85ebca6bu));
        p += warp * (noiseParams.z * 0.57735027f);
    }
    float total = 0, norm = 0, amplitude = 1;
    float3 v = p * noiseParams.y;
    [loop] for (uint i = 0; i < octaves; ++i) {
        float r = 1 - abs(perlin(v, seed + i * 101u));
        total += r * r * amplitude;
        norm += amplitude;
        amplitude *= 0.5f;
        v *= 2;
    }
    return length(p) - radius - noiseParams.x * radius * (2 * total / norm - 1);
}

// Match compute/svo/csgProfile.h. Project onto the sloping segment and
// both cap discs. No division by a radius, even for an inverted point.
float cappedCone(float2 q, float halfHeight, float lower, float upper) {
    float2 side = float2(upper - lower, 2 * halfHeight);
    float2 u = q - float2(lower, -halfHeight);
    float2 v = q - float2(upper, halfHeight);
    float2 delta = u - side * saturate(dot(u, side) / dot(side, side));
    float cap2 = min(max(u.x, 0) * max(u.x, 0) + u.y*u.y,
                     max(v.x, 0) * max(v.x, 0) + v.y*v.y);
    float d = sqrt(min(cap2, dot(delta, delta)));
    return abs(q.y) <= halfHeight && u.x * side.y <= u.y * side.x ? -d : d;
}

// csgContracts.h CsgLeaf binary layout, shared with the engine CSG compiler.
float localDistance(uint program, uint op, uint leaf, float3 position, float band) {
    float4 w = float4(position,1);
    float3 p = float3(dot(asfloat(source.Load4(leaf)), w),
                      dot(asfloat(source.Load4(leaf + 16)), w),
                      dot(asfloat(source.Load4(leaf + 32)), w)) - asfloat(source.Load3(leaf + 72));
    float4 params = asfloat(source.Load4(leaf + 96));
    float radius = params.x, halfHeight = params.y, corner = params.z;
    float d = length(p) - radius;
    [branch] if (op == 13) {
        d = meshField(program + source.Load(leaf+140),source.Load(leaf+124),
                      (1.01f*band+radius)/params.w,p.x,p.y,p.z);
    } else if (op == 12) {
        d = sweepField(program + source.Load(leaf + 140), source.Load(leaf+124), source.Load(leaf+128),
                       corner,halfHeight,asfloat(source.Load(leaf+84)),asfloat(source.Load(leaf+88)),
                       radius,p.x,p.y,p.z);
    } else if (op == 3) {
        d = rock(p, radius, leaf);
    } else if (op == 4) {
        float3 q = abs(p) - asfloat(source.Load3(leaf + 84)) + corner;
        d = length(max(q,0)) + min(max(q.x,max(q.y,q.z)),0) - corner;
    } else if (op == 5) {
        float2 q = float2(length(p.xz)-radius, abs(p.y)-halfHeight) + corner;
        d = length(max(q,0)) + min(max(q.x,q.y),0) - corner;
    } else if (op == 6) {
        p.y -= clamp(p.y, -halfHeight, halfHeight);
        d = length(p) - radius;
    } else if (op == 10) {
        d = cappedCone(float2(length(p.xz), p.y), halfHeight, radius, asfloat(source.Load(leaf + 136)));
    } else if (op == 11) {
        d = length(float2(length(p.xz) - radius, p.y)) - asfloat(source.Load(leaf + 136));
    }
    return d * params.w;
}

float shape(uint program, uint op, uint leaf, float3 position, float band) {
    float result = 1e9f;
    [branch] if (op != 0 && all(position >= asfloat(source.Load3(leaf + 48))) &&
                 all(position <= asfloat(source.Load3(leaf + 60)))) {
        result = localDistance(program, op, leaf, position, band);
    }
    return result;
}

float evaluate(uint program, float3 position, float baseDistance, float band) {
    float stack[8] = {0,0,0,0,0,0,0,0};
    uint sp = 0;
    uint header = source.Load(program);
    uint count = header & 65535;
    // A hard union is associative. Accumulate in metres, then quantise
    // once using exactly the ordinary per-sample band and filtering.
    [branch] if (!count) {
        float nearest = baseDistance;
        [loop] for (uint j=0; j<(header>>16); ++j)
            nearest = min(nearest, shape(program, 2, program+16+j*144, position, band));
        return nearest;
    }
    [loop] for (uint i = 0; i < count; ++i) {
        uint word = source.Load(program + 16 + i * 4);
        uint op = word & 255;
        uint index = (word >> 8) & 65535;
        if (op < 16) {
            [branch] if (op == 9) stack[sp] = baseDistance; // CSG_OP_PUSH_DENSITY
            else if (op == 0) stack[sp] = 1e9f;
            else stack[sp] = shape(program, op, program + 1040 + index * 144, position, band);
            ++sp;
        } else {
            float k = asfloat(source.Load(program + 528 + index * 4));
            --sp;
            stack[sp - 1] = combine(op - 16, stack[sp - 1], stack[sp], k);
        }
    }
    return stack[0];
}

uint proceduralDensity(uint program, float3 position, float stepSize, float band, uint value) {
    // Match densityDequantise. Empty air is the smooth union identity.
    float baseDistance = value ? (127.0f - float(value)) / 127.0f * band : 1e9f;
#if FILTER_CSG
    // Four-point tetrahedral quadrature matches the first two moments
    // of the voxel box. Integrate the bounded field after CSG, using the
    // same world-space stencil for a shared sample on either side of a page.
    // This is an approximate low-pass, not closed-form leaf integration.
    [branch] if (stepSize > baseStep) {
        float sum = 0;
        [loop] for (uint i = 0; i < 4; ++i) {
            float x = (i & 1) ? 1 : -1;
            float y = (i & 2) ? 1 : -1;
            float3 offset = float3(x, y, x*y) * (0.288675135f * stepSize);
            float d = evaluate(program, position + offset, baseDistance, band);
            sum += clamp(127.0f - d / band * 127.0f, 0.0f, 255.0f);
        }
        return uint(sum * 0.25f + 0.5f);
    }
#endif
    return quantise(evaluate(program, position, baseDistance, band), band);
}
#endif

[numthreads(128,1,1)]
void Generate(uint3 id : SV_DispatchThreadID) {
    const uint dim = 33;
    const uint count = dim * dim * dim;
#if ISOLITH_FLAT_GROUPS
    // Preserve the tail lanes on each page so XY and flat run identical groups.
    const uint padded = ((count + 127) / 128) * 128;
    id.y = id.x / padded;
    id.x %= padded;
#endif
    if (id.x >= count || jobBase+id.y >= jobCount) return;

    uint addressJob = (jobBase + id.y) * 32;
    uint4 page = source.Load4(addressJob);
    uint4 job = source.Load4(addressJob + 16);
    if (page.w >= poolSlots || job.z > sourceBytes || job.w > (sourceBytes-job.z)/40u) return;
    float stepSize = asfloat(job.x);
    float band = 2.0f * stepSize;
    uint3 local = uint3(id.x % dim, id.x / (dim*dim), (id.x / dim) % dim);
    uint value = 0;
#if !FROZEN_ONLY
    if (smoothPass != 0) {
        if (any(local >= 32)) return;
        uint before = density.Load((page.w*count + id.x)*4) & 255;
        float3 delta = worldMin + float3(asint(page.xyz)*32 + int3(local))*baseStep - center;
        uint result = before;
        if (dot(delta,delta) <= radiusDab*radiusDab) {
            uint total = 2*before;
            [unroll] for (uint f=0; f<6; ++f) {
                uint axis = f/2;
                uint coordinate = axis==0 ? local.x : axis==1 ? local.z : local.y;
                uint stride = axis==0 ? 1 : axis==1 ? 33 : 1089;
                bool positive = (f&1)!=0;
                if (coordinate != (positive ? 31 : 0)) {
                    total += density.Load((page.w*count + (positive ? id.x+stride : id.x-stride))*4) & 255;
                    continue;
                }
                uint oldFace = source.Load(stencil + (7+axis)*4);
                uint peer = source.Load(stencil + (1+f)*4);
                if (!positive && oldFace) {
                    uint i = axis==0 ? local.z+32*local.y :
                             axis==1 ? local.x+32*local.y : local.x+32*local.z;
                    total += (source.Load(oldFace+(i&~3u)) >> (8*(i&3))) & 255;
                } else if (peer != 0xffffffffu) {
                    uint j = positive ? id.x-31*stride : id.x+31*stride;
                    total += density.Load((peer*count+j)*4) & 255;
                } else total += before;
            }
            result = uint(lerp(float(before),float((total+4)>>3),abs(strength))+0.5f);
        }
        density.Store((source.Load(stencil)*count+id.x)*4,result | (before!=result ? 256u : 0u));
        return;
    }
    if (job.z == 1) {
        value = density.Load((page.w * count + id.x) * 4) & 255;
    }
#endif
    uint halo = (local.x >> 5) | ((local.z >> 5) << 1) | ((local.y >> 5) << 2);
    uint index = (local.x & 31) + (local.z & 31)*32 + (local.y & 31)*1024;
    [loop] for (uint i = 0; i < job.w; ++i) {
        uint address = job.z + i * 40;
        uint offset = source.Load(address + 8 + halo * 4);
        if (!offset) {
            if (source.Load(address) == 2) value = 0;
            continue;
        }
        uint mode = source.Load(address);
#if !FROZEN_ONLY
        [branch] if (mode == 0xfffffffeu) {
            precise float y = worldMin.y + float(asint(page.y)*32 + int(local.y))*stepSize;
            value = terrainRow(offset, value, index, y, stepSize);
            continue;
        }
#endif
        if (offset > sourceBytes || sourceBytes-offset < 32768u) continue;
        uint packed = source.Load(offset + (index & ~3u));
        uint sampleByte = (packed >> ((index & 3) * 8)) & 255;
        value = mode == 0xffffffffu ? sampleByte : blend(mode, value, sampleByte, asfloat(source.Load(address + 4)), band);
    }
#if LIVE_CSG
    if (job.y != 0) {
        float3 position = worldMin + float3(asint(page.xyz) * 32 + int3(local)) * stepSize;
        value = proceduralDensity(job.y, position, stepSize, band, value);
    }
#endif
#if !FROZEN_ONLY
    if (stencil == 0 && radiusDab > 0 && stepSize == baseStep) {
        float3 pos = worldMin + float3(asint(page.xyz) * 32 + int3(local)) * stepSize;
        float d = distance(center, pos) - radiusDab;
        if (d <= (flattenDab ? 0 : band)) {
            uint after = flattenDab ? quantise(pos.y-center.y,band) : strength < 0 ? min(value, quantise(-d, band)) : max(value, quantise(d, band));
            uint changed = uint(lerp(float(value), float(after), abs(strength)) + 0.5f);
            // Bit 8 is private to the authoring UAV. A no-op never publishes an override.
            value = changed | (changed != value ? 256u : 0u);
        }
    }
#endif
    density.Store((page.w * count + id.x) * 4, value);
}
