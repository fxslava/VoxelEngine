#include "common.hlsli"
#include "w6Address.hlsli"
#ifndef W6_KEY_COUNT
#define W6_KEY_COUNT 65536
#endif
static const uint keyCount=W6_KEY_COUNT;
#if W6_WIDE_KEYS
static const uint coverageOffset=2*keyCount+2;
#else
static const uint coverageOffset=keyCount+2;
#endif
#ifdef ISOLITH_GEO_DISTANCE
static const uint bandWords=32*6*12;
#else
static const uint bandWords=0;
#endif
#ifdef W6_MOTION
float motionLevel(float desired) {
    return clamp(desired+clamp(cine[4].y,0.f,4.f),0.f,float(w6MaxLevel()));
}
#endif
#if defined(ISOLITH_GEO_DISTANCE) && defined(W6_MOTION)
static const uint motionWords=32*6*4;
#else
static const uint motionWords=0;
#endif
static const uint bucketOffset=coverageOffset+3+bandWords+motionWords;
#ifdef ISOLITH_GEO_OWNERS
// One bucket reference per compact key, two hash buckets per key. A
// duplicate can arrive before the first claimant has allocated its index.
static const uint maskOffset=bucketOffset+keyCount;
static const uint pixelOffset=maskOffset+2*keyCount;
uint ownership(float marker) {
    // A solid cap has no mesh owner. Clamp before float-to-uint conversion.
    return uint(round(max(0.,marker-2.f)*512.f))&15u;
}
#endif

[numthreads(8,8,1)]
void ClearOwnerDepth(uint3 tid:SV_DispatchThreadID) {
    if(tid.x>=vbIdx || tid.y>=chunkId) return;
    uint address=2*(tid.y*vbIdx+tid.x);
    RWUintBuffers[materialId][address]=~0u;
    RWUintBuffers[materialId][address+1]=~0u;
}

// Compact camera-relative signed feedback. Zero denotes an unused bucket.
// Only visible terrain pixels submit requests, including trilinear support.
[numthreads(128,1,1)]
void Clear(uint tid:SV_DispatchThreadID) {
    RWUintBuffers[chunkId][tid]=0;
#if W6_WIDE_KEYS
    RWUintBuffers[chunkId][2*keyCount+tid]=0;
#endif
    if(tid<2)RWUintBuffers[materialId][tid]=0;
    if(tid<3)RWUintBuffers[materialId][coverageOffset+tid]=0;
#ifdef ISOLITH_GEO_DISTANCE
    if(tid<bandWords+motionWords) RWUintBuffers[materialId][coverageOffset+3+tid]=0;
#endif
#ifdef ISOLITH_GEO_OWNERS
    RWUintBuffers[materialId][maskOffset+tid]=0;
#endif
}
#ifdef W6_COALESCE
groupshared uint tileTags[128];
#if W6_WIDE_KEYS
groupshared uint tileXZ[128];
#endif
#endif
void requestBrick(int3 key,uint lod,int3 origin,uint owner) {
#if W6_WIDE_KEYS
    int3 r=key-origin;
    if(any(r<-32768)||any(r>32767)) {
        InterlockedAdd(RWUintBuffers[materialId][1],1);
        return;
    }
    uint xz=(asuint(r.x)&65535u)|(asuint(r.z)<<16);
    uint yl=(asuint(r.y)&65535u)|((lod+1u)<<16);
    // Both atomic planes need nonzero sentinels. Reserve an unused high
    // bit in the table for xz==0. The output retains the original xz,yl.
    uint tag=yl|(xz==0?0x80000000u:0u);
    uint id=max(xz,1u);
#else
    int3 r=key-origin+int3(512,256,512);
    if(any(r<0)||any(r>=int3(1024,512,1024))) {
        InterlockedAdd(RWUintBuffers[materialId][1],1);
        return;
    }
    uint id=1u+uint(r.x)+(uint(r.y)<<10)+(uint(r.z)<<19)+(lod<<29);
    // The all-ones relative key would wrap to the reserved empty value.
    if(!id) {
        InterlockedAdd(RWUintBuffers[materialId][1],1);
        return;
    }
#endif
    uint h=w6Hash(key,lod);
#ifdef W6_COALESCE
    // A hit is proof that another invocation in this tile already undertook
    // the same insertion. Collisions fall through to the
    // global table. No brick support or LOD is removed from the request set.
    uint previous;
#if W6_WIDE_KEYS
    InterlockedCompareExchange(tileTags[h&127u],0,tag,previous);
    if(!previous||previous==tag) {
        InterlockedCompareExchange(tileXZ[h&127u],0,id,previous);
        if(previous==id) return;
    }
#else
    InterlockedExchange(tileTags[h&127u],id,previous);
    if(previous==id)return;
#endif
#endif
    for(uint i=0;i<32;++i){
        uint old;
        uint bucket=(h+i)&(2*keyCount-1);
#if W6_WIDE_KEYS
        // Tags are immutable until Clear. Any lane with a matching tag may
        // reserve the second word. The winner of the *second* CAS appends.
        // No spin or non-atomic read of an incompletely published pair.
        InterlockedCompareExchange(RWUintBuffers[chunkId][bucket],0,tag,old);
        if(old && old!=tag) continue;
        bucket+=2*keyCount;
#endif
        InterlockedCompareExchange(RWUintBuffers[chunkId][bucket],0,id,old);
#ifdef ISOLITH_GEO_OWNERS
        uint hashSlot=bucket&(2*keyCount-1);
        if(!old || old==id) InterlockedOr(RWUintBuffers[materialId][maskOffset+hashSlot],owner);
#endif
        if(old==id)return;
        if(!old) {
#ifdef W6_REDUCTION
            // Only successful claimants participate. A wave can re-enter
            // here at a different probe depth with a different active mask.
            uint first=0;
            uint count=WaveActiveCountBits(true);
            uint offset=WavePrefixCountBits(true);
            if(WaveIsFirstLane()) InterlockedAdd(RWUintBuffers[materialId][0],count,first);
            uint index=WaveReadLaneFirst(first)+offset;
#else
            uint index;
            InterlockedAdd(RWUintBuffers[materialId][0],1,index);
#endif
            if(index<keyCount) {
#ifdef ISOLITH_GEO_OWNERS
                RWUintBuffers[materialId][bucketOffset+index]=hashSlot;
#endif
#if W6_WIDE_KEYS
                RWUintBuffers[materialId][2+index*2]=xz;
                RWUintBuffers[materialId][3+index*2]=yl;
#else
                RWUintBuffers[materialId][2+index]=id;
#endif
            }
            else InterlockedAdd(RWUintBuffers[materialId][1],1);
            return;
        }
    }
    InterlockedAdd(RWUintBuffers[materialId][1],1);
}
#ifdef W6_REDUCTION
#if W6_REDUCTION != 1 && W6_REDUCTION != 2 && W6_REDUCTION != 4 && W6_REDUCTION != 8
#error Invalid W6_REDUCTION
#endif
static const uint side=W6_REDUCTION;
uint2 sampleExtent() {
    return (uint2(extraData&65535,extraData>>16)+side-1u)/side;
}
uint2 feedbackPixel(uint2 tile) {
#if W6_REDUCTION == 1
    return tile;
#else
    // Invert the Bayer rank one quadrant at a time. XOR permutes the
    // quadrants without changing the coverage of any complete cycle.
    uint t=uint(cine[3].x)-1u;
    uint salt=w6Hash(int3(tile,0),4);
    uint cycle=t/(side*side);
#if W6_REDUCTION == 2
    // Four 2x2 cycles fit a jitter period. Advance once more every 16
    // frames so the same Halton phase sees a different spatial sample.
    cycle+=t/16u;
#endif
    uint rank=t^(salt+cycle*((salt>>8)|1u));
    uint2 pos=0;
    [unroll] for(uint span=side;span>1u;span>>=1u) {
        pos=2u*pos+uint2((rank^(rank>>1))&1u,rank&1u);
        rank>>=2;
    }
    // Redistribute a clipped right/bottom tile over its valid pixels.
    uint2 base=tile*side;
    uint2 extent=min(uint2(extraData&65535,extraData>>16)-base,side);
    return base+pos*extent/side;
#endif
}

// This tail is UAV-only. It is dead after CompactSamples, before Inspect.
// Four structure-of-arrays planes keep neighboring reads/writes adjacent.
[numthreads(8,8,1)]
void GatherSamples(uint3 tid:SV_DispatchThreadID) {
    uint2 size=sampleExtent();
    if(any(tid.xy>=size)) return;
    uint area=size.x*size.y;
    uint dst=bucketOffset+tid.y*size.x+tid.x;
    uint2 pixel=feedbackPixel(tid.xy);
    float4 p=Textures[vbIdx][pixel];
    if(!w6MaterialPixel(p.w)) {
        RWUintBuffers[materialId][dst]=0;
        return;
    }
    float rho;
    float level=w6ScreenLevel(p.xyz,int2(pixel),vbIdx,rho);
#ifdef W6_MOTION
    // Measure derivatives in full-resolution pixels before relaxing demand.
    level=motionLevel(level);
#endif
    uint lod=uint(level);
    float pitch=w6Grid.w*float(1u<<lod);
    int3 q=int3(floor((p.xyz-w6Grid.xyz)/pitch));
    RWUintBuffers[materialId][dst]=(lod+1u)|(uint(ceil(level))<<8);
    RWUintBuffers[materialId][dst+area]=asuint(q.x);
    RWUintBuffers[materialId][dst+2*area]=asuint(q.y);
    RWUintBuffers[materialId][dst+3*area]=asuint(q.z);
}
[numthreads(8,8,1)]
void CompactSamples(uint3 tid:SV_DispatchThreadID,uint lane:SV_GroupIndex) {
#ifdef W6_COALESCE
    tileTags[lane]=0;
    tileTags[lane+64]=0;
#if W6_WIDE_KEYS
    tileXZ[lane]=0;
    tileXZ[lane+64]=0;
#endif
    GroupMemoryBarrierWithGroupSync();
#endif
    uint2 size=sampleExtent();
    if(any(tid.xy>=size)) return;
    uint area=size.x*size.y;
    uint src=bucketOffset+tid.y*size.x+tid.x;
    uint levels=RWUintBuffers[materialId][src];
    if(!levels) return;
    int3 q=int3(asint(RWUintBuffers[materialId][src+area]),
                asint(RWUintBuffers[materialId][src+2*area]),
                asint(RWUintBuffers[materialId][src+3*area]));
    for(uint lod=(levels&255u)-1u;lod<=(levels>>8);++lod) {
        float pitch=w6Grid.w*float(1u<<lod);
        int3 origin=int3(floor((cameraPos.xyz-w6Grid.xyz)/(pitch*4)));
        int3 lo=q>>2,hi=(q+1)>>2;
        for(int z=lo.z;z<=hi.z;++z)
        for(int y=lo.y;y<=hi.y;++y)
        for(int x=lo.x;x<=hi.x;++x)requestBrick(int3(x,y,z),lod,origin,0);
        q=q>>1; // floor(floor(x)/2) == floor(x/2), including negative x.
    }
}
#endif
[numthreads(8,8,1)]
void Gather(uint3 tid:SV_DispatchThreadID,uint lane:SV_GroupIndex) {
#ifdef W6_COALESCE
    // Every thread participates, including sky and partial boundary tiles.
    tileTags[lane]=0;
    tileTags[lane+64]=0;
#if W6_WIDE_KEYS
    tileXZ[lane]=0;
    tileXZ[lane+64]=0;
#endif
    GroupMemoryBarrierWithGroupSync();
#endif
#ifdef W6_REDUCTION
    if(any(tid.xy>=sampleExtent())) return;
    tid.xy=feedbackPixel(tid.xy);
#endif
    if(tid.x>=(extraData&65535)||tid.y>=(extraData>>16))return;
    float4 p=Textures[vbIdx][tid.xy];
    if(!w6MaterialPixel(p.w))return;
    float rho;
    float level=w6ScreenLevel(p.xyz,int2(tid.xy),vbIdx,rho);
    uint owner=0;
#ifdef ISOLITH_GEO_OWNERS
    owner=ownership(p.w);
#endif
    for(uint lod=uint(level);lod<=uint(ceil(level));++lod){
        float pitch=w6Grid.w*float(1u<<lod);
        int3 origin=int3(floor((cameraPos.xyz-w6Grid.xyz)/(pitch*4)));
        int3 q=int3(floor((p.xyz-w6Grid.xyz)/pitch));
        int3 lo=q>>2, hi=(q+1)>>2;
        for(int z=lo.z;z<=hi.z;++z)
        for(int y=lo.y;y<=hi.y;++y)
        for(int x=lo.x;x<=hi.x;++x)requestBrick(int3(x,y,z),lod,origin,owner);
    }
}

#define W6_TABLE RawBuffers[w6Table]
#include "w6Slots.hlsli"

bool completeLevel(float3 world,uint lod) {
    int3 q=int3(floor((world-w6Grid.xyz)/(w6Grid.w*float(1u<<lod))));
    int3 lo=q>>2,hi=(q+1)>>2;
    [loop] for(int z=lo.z;z<=hi.z;++z)
    [loop] for(int y=lo.y;y<=hi.y;++y)
    [loop] for(int x=lo.x;x<=hi.x;++x)
        if(w6Slot(int3(x,y,z),lod)==~0u)return false;
    return true;
}

#ifdef ISOLITH_GEO_DISTANCE
// Q8 values use the same zero-based scale as w6ScreenLevel. Shard by
// 8x8 group to bound integer accumulation and reduce atomic contention.
void bandAdd(uint dst,uint value) {
    uint total=WaveActiveSum(value);
    if(WaveIsFirstLane() && total) InterlockedAdd(RWUintBuffers[materialId][dst],total);
}
void recordBand(uint2 tid,uint band,uint state,uint request,uint resolved,float desired) {
    uint stripe=((tid.x>>3)+(((extraData&65535)+7)>>3)*(tid.y>>3))&31;
    uint deficit=resolved>request?resolved-request:0;
#ifdef W6_MOTION
    uint goal=uint(round(motionLevel(desired)*256.f));
    uint loss=resolved>goal?resolved-goal:0;
#endif
    uint todo=WaveActiveBitOr(1u<<band);
    [loop] while(todo) {
        uint current=firstbitlow(todo);
        todo&=todo-1;
        uint base=coverageOffset+3+12*(stripe*6+current);
        bool hit=current==band;
        bandAdd(base+0,uint(hit));
        bandAdd(base+1,uint(hit && state==1));
        bandAdd(base+2,uint(hit && state==2));
        bandAdd(base+3,uint(hit && state==3));
        bandAdd(base+4,uint(hit && state==4));
        bandAdd(base+5,hit?request:0);
        bandAdd(base+6,hit && state!=4?request:0);
        bandAdd(base+7,hit?resolved:0);
        bandAdd(base+8,hit?deficit:0);
        uint peak=WaveActiveMax(hit?deficit:0);
        if(WaveIsFirstLane() && peak) InterlockedMax(RWUintBuffers[materialId][base+9],peak);
        bandAdd(base+10,uint(hit && state==3 && deficit<=256));
        bandAdd(base+11,uint(hit && state==3 && deficit<=512));
#ifdef W6_MOTION
        // Compare the actual unbiased resolver with the relaxed level.
        // A missing blend parent can still leave a finer footprint.
        uint dst=coverageOffset+3+bandWords+4*(stripe*6+current);
        bandAdd(dst,hit?goal:0);
        bandAdd(dst+1,hit && state!=4?goal:0);
        bandAdd(dst+2,hit && state!=4?loss:0);
        bandAdd(dst+3,uint(hit && state!=4 && resolved<=goal));
#endif
    }
}
#endif

// Same eligibility and complete filter footprints as w6Resolve. An exact
// pixel needs both adjacent levels unless the fine level has unit weight.
[numthreads(8,8,1)]
void Inspect(uint3 tid:SV_DispatchThreadID) {
#ifdef W6_DEMO_COVERAGE
    // A rotating point in each 8x8 tile, independent of feedback admission.
    uint phase=uint(cine[3].x)*29u;
    tid.xy=tid.xy*8+uint2(phase&7u,(phase>>3)&7u);
#endif
    if(tid.x>=(extraData&65535)||tid.y>=(extraData>>16))return;
    float4 p=Textures[vbIdx][tid.xy];
#ifdef ISOLITH_GEO_DISTANCE
    bool capture=(chunkId&0x80000000u)!=0;
    uint heat=bucketOffset;
#ifdef ISOLITH_GEO_OWNERS
    uint area=(extraData&65535)*(extraData>>16);
    heat=pixelOffset+area;
#ifdef ISOLITH_GEO_DEPTH
    heat+=area;
#endif
#endif
    heat+=tid.y*(extraData&65535)+tid.x;
    if(capture && !w6MaterialPixel(p.w)) RWUintBuffers[materialId][heat]=0;
#endif
#ifdef ISOLITH_GEO_OWNERS
    uint pixel=tid.y*(extraData&65535)+tid.x;
#ifdef ISOLITH_GEO_DEPTH
    uint address=pixelOffset+2*pixel;
#else
    uint address=pixelOffset+pixel;
#endif
    if(!w6MaterialPixel(p.w)) {
        RWUintBuffers[materialId][address]=0;
#ifdef ISOLITH_GEO_DEPTH
        RWUintBuffers[materialId][address+1]=~0u;
#endif
        return;
    }
#else
    if(!w6MaterialPixel(p.w))return;
#endif
    float rho;
    float level=w6ScreenLevel(p.xyz,int2(tid.xy),vbIdx,rho);
    uint lod=uint(level);
    bool covered=completeLevel(p.xyz,lod);
    bool exact=covered;
    if(covered && frac(level)>0) exact=completeLevel(p.xyz,lod+1);
#ifdef ISOLITH_GEO_DISTANCE
    // As in w6ResolveLevel, a missing blend neighbor retains the fine
    // footprint alone. If the fine footprint is absent, use the first
    // complete coarser footprint. Holes have no resolved LOD.
    uint winner=lod;
    [loop] for(uint i=lod+1;!covered && i<=w6MaxLevel();++i) {
        covered=completeLevel(p.xyz,i);
        winner=i;
    }
    float3 delta=p.xyz-cameraPos.xyz;
    float d2=dot(delta,delta);
    uint band=d2<4?0:d2<25?1:d2<225?2:d2<2500?3:d2<40000?4:5;
    uint state=exact?1:!covered?4:winner==lod?2:3;
    uint request=uint(round(level*256.f));
    uint resolved=exact?request:covered?(winner<<8):0;
    recordBand(tid.xy,band,state,request,resolved,level);
    if(capture) RWUintBuffers[materialId][heat]=state|(band<<3)|(request<<6)|(resolved<<18);
#else
    [loop] for(uint i=lod+1;!covered && i<=w6MaxLevel();++i)covered=completeLevel(p.xyz,i);
#endif
#ifdef ISOLITH_GEO_OWNERS
    uint rasterLod=uint(round(max(0.,p.w-2.f)*16.f));
    uint tag=ownership(p.w)|(((rasterLod-1u)&15u)<<4)
        |((exact?1u:covered?2u:3u)<<8);
#ifdef ISOLITH_GEO_DEPTH
    uint depthIndex=chunkId&0x7fffffffu;
    uint aDepth=RWUintBuffers[depthIndex][2*pixel],bDepth=RWUintBuffers[depthIndex][2*pixel+1];
    if(max(aDepth,bDepth)!=~0u)
        tag|=(1+min(max(aDepth,bDepth)-min(aDepth,bDepth),0x3ffffeu))<<10;
    RWUintBuffers[materialId][address+1]=min(aDepth,bDepth);
#endif
    RWUintBuffers[materialId][address]=tag;
#endif
    uint a=WaveActiveCountBits(exact);
    uint b=WaveActiveCountBits(covered && !exact);
    uint c=WaveActiveCountBits(!covered);
    if(WaveIsFirstLane()) {
        if(a) InterlockedAdd(RWUintBuffers[materialId][coverageOffset],a);
        if(b) InterlockedAdd(RWUintBuffers[materialId][coverageOffset+1],b);
        if(c) InterlockedAdd(RWUintBuffers[materialId][coverageOffset+2],c);
    }
}
