// Positive clip W increases with distance. A background texel must never
// occlude anything, even when it is the only empty sample under a coarse cell.
[numthreads(8,8,1)]
void HiZ(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= hizWidth || tid.y >= hizHeight) return;
    uint address = hizOffset + tid.y*hizWidth + tid.x;
    if (level == 0) {
        float4 p = worldTex.Load(int3(tid.xy,0));
        float w = mul(float4(p.xyz,1),vp).w;
        hiz[address] = asuint(p.w > 0 && w > 0 && isfinite(w) ? w : 1e30f);
        return;
    }

    uint2 lo = tid.xy*2;
    uint2 hi = min(lo+1, uint2(prevWidth,prevHeight)-1);
    uint top = hizPrev + prevWidth*lo.y;
    uint bottom = hizPrev + prevWidth*hi.y;
    // IEEE positive floats have the same ordering as their uint bit patterns.
    hiz[address] = max(max(hiz[top+lo.x],hiz[top+hi.x]),
                       max(hiz[bottom+lo.x],hiz[bottom+hi.x]));
}

// The 16x16 placement lattice repeats exactly at chunk boundaries. Indexing
// by lane makes the pattern independent of camera motion and recycled slots.
float grassBayer16(uint lane) {
    uint x = lane & 15, y = lane >> 4;
    uint rank = 0;
    [unroll] for (uint i=0; i<4; ++i) {
        rank = (rank << 2) | (((x^y)&1)<<1) | (y&1);
        x >>= 1;
        y >>= 1;
    }
    return (float(rank)+.5f)/256.f;
}

// Return 0 for visible, 2 for outside the frustum, 3 for occluded.
// The complete blade, including rotation, fits a 1.15 metre sphere at the
// root. Its support along each clip coordinate is the corresponding VP
// column length. Interval division bounds both signs of the numerator.
uint grassDepthTest(float3 root) {
    float4 c = mul(float4(root,1),vp);
    float4 r = 1.15*sqrt(vp[0]*vp[0]+vp[1]*vp[1]+vp[2]*vp[2]);
    float4 lo = c-r, hi = c+r;
    if (hi.w <= 0 || hi.z < 0 || lo.z > hi.w ||
        any(lo.xy > hi.w) || any(hi.xy < -hi.w)) return 2;
    if (lo.w <= 0 || lo.z <= 0) return 0;

    float2 lower = min(lo.xy/lo.w,lo.xy/hi.w);
    float2 upper = max(hi.xy/lo.w,hi.xy/hi.w);
    float2 size = float2(width,height);
    // Include a guard for jitter and pixel quantization before mip selection.
    uint2 a = uint2(clamp((float2(lower.x,-upper.y)*.5f+.5f)*size-2,0,size-1));
    uint2 b = uint2(clamp((float2(upper.x,-lower.y)*.5f+.5f)*size+2,0,size-1));
    uint2 extent = b-a;
    uint mip = uint(1 + firstbithigh(max(extent.x,extent.y)));
    uint2 dim = uint2(width,height);
    uint offset = 0;
    [loop] for (uint i=0; i<mip; ++i) {
        offset += dim.x*dim.y;
        dim = (dim+1)>>1;
    }
    // Inclusive pixel span <= 2^mip, so at most two cells per axis touch
    // the rectangle. Shift original pixel coordinates even for odd mips.
    a >>= mip;
    b >>= mip;
    uint top = offset + a.y*dim.x;
    uint bottom = offset + b.y*dim.x;
    uint farthest = max(max(hiz[top+a.x],hiz[top+b.x]),
                        max(hiz[bottom+a.x],hiz[bottom+b.x]));
    return lo.w > asfloat(farthest) + .02f ? 3 : 0;
}

// Local totals 0..4: live, out of range, frustum, occluded, thinned.
// Totals 5..7 request geometry even when no physical slot is available.
groupshared uint grassTotals[8];

[numthreads(256,1,1)]
void Visibility(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint chunk = group.x;
#ifdef GRASS_WAVE_PROBE
    if(chunk==0 && lane==0) stats[31]=WaveGetLaneCount();
#endif
    uint identity = chunks[chunk].identity;
    if (lane<8) grassTotals[lane] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint index = chunk*256+lane;
    Instance plant = instances[index];
    if (identity && plant.weight>0) {
        InterlockedAdd(grassTotals[0],1);
        float d = distance(plant.pos,eye);
        uint reason = 1;
        if (d<rangeM) {
            // Different permutations decorrelate density and LOD selection.
            float fade=saturate(1-smoothstep(thinStart,rangeM,d));
            float keep=lerp(thinFloor,1,pow(fade,thinPower));
            reason = 4;
            if (grassBayer16((lane*149u+73u)&255u)<keep)
                reason = grassDepthTest(plant.pos);
        }
        if (reason) {
            InterlockedAdd(grassTotals[reason],1);
        } else {
            float t = grassBayer16(lane);
            uint lod = (t<smoothstep(lod0End*(5.0/7.0),lod0End,d) ? 1u : 0u)
                     + (t<smoothstep(max(lod0End,lod1End*.75),lod1End,d) ? 1u : 0u);
            InterlockedOr(bits[lod*bitWords+(index>>5)],1u<<(index&31));
            InterlockedAdd(grassTotals[5+lod],1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane==0) feedback[4*chunk] = identity;
    if (lane<3) feedback[4*chunk+1+lane] = grassTotals[5+lane];
    if (lane<5) InterlockedAdd(stats[8+lane],grassTotals[lane]);
}

// One reservation per non-empty chunk/LOD. Within the reservation references
// are written in lattice order using a prefix over eight 32-bit words.
groupshared uint grassWords[24];
groupshared uint grassPrefixes[24];

[numthreads(256,1,1)]
void Compact(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint chunk = group.x;
    Chunk info = chunks[chunk];
    bool debugRoots = displayMode==1 || displayMode==2;
    if (lane<24) {
        uint lod = lane>>3;
        uint word = chunk*8+(lane&7);
        uint mask = bits[lod*bitWords+word];
        if (debugRoots) {
            mask = lod==0 ? (mask | bits[bitWords+word] | bits[2*bitWords+word]) : 0;
        } else if (info.slot[lod]==0xffffffffu) {
            mask = 0;
        }
        grassWords[lane] = info.identity ? mask : 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane<3) {
        uint total = 0;
        [unroll] for (uint j=0; j<8; ++j) {
            grassPrefixes[8*lane+j] = total;
            total += countbits(grassWords[8*lane+j]);
        }
        if (total) {
            uint start;
            args.InterlockedAdd(lane*16+4,total,start);
            InterlockedAdd(stats[13+lane],total);
            [unroll] for (uint k=0; k<8; ++k)
                grassPrefixes[8*lane+k] += start;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint bit = 1u<<(lane&31);
    [unroll] for (uint draw=0; draw<3; ++draw) {
        uint key = draw*8+(lane>>5);
        uint mask = grassWords[key];
        if (mask&bit) {
            uint destination = grassPrefixes[key]+countbits(mask&(bit-1));
            refs[draw*patchCount+destination] = chunk*256+lane;
        }
    }
}
