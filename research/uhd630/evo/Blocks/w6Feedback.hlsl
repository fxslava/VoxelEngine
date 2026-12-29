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
}
#ifdef W6_COALESCE
groupshared uint tileTags[128];
#if W6_WIDE_KEYS
groupshared uint tileXZ[128];
#endif
#endif
void requestBrick(int3 key,uint lod,int3 origin) {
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
        if(old==id)return;
        if(!old) {
            uint index;
            InterlockedAdd(RWUintBuffers[materialId][0],1,index);
            if(index<keyCount) {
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
    if(tid.x>=(extraData&65535)||tid.y>=(extraData>>16))return;
    float4 p=Textures[vbIdx][tid.xy];
    if(p.w<=1.5)return;
    float rho;
    float level=w6ScreenLevel(p.xyz,int2(tid.xy),vbIdx,rho);
    for(uint lod=uint(level);lod<=uint(ceil(level));++lod){
        float pitch=w6Grid.w*float(1u<<lod);
        int3 origin=int3(floor((cameraPos.xyz-w6Grid.xyz)/(pitch*4)));
        int3 q=int3(floor((p.xyz-w6Grid.xyz)/pitch));
        int3 lo=q>>2, hi=(q+1)>>2;
        for(int z=lo.z;z<=hi.z;++z)
        for(int y=lo.y;y<=hi.y;++y)
        for(int x=lo.x;x<=hi.x;++x)requestBrick(int3(x,y,z),lod,origin);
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

// Same eligibility and complete filter footprints as w6Resolve. An exact
// pixel needs both adjacent levels unless the fine level has unit weight.
[numthreads(8,8,1)]
void Inspect(uint3 tid:SV_DispatchThreadID) {
    if(tid.x>=(extraData&65535)||tid.y>=(extraData>>16))return;
    float4 p=Textures[vbIdx][tid.xy];
    if(p.w<=1.5)return;
    float rho;
    float level=w6ScreenLevel(p.xyz,int2(tid.xy),vbIdx,rho);
    uint lod=uint(level);
    bool covered=completeLevel(p.xyz,lod);
    bool exact=covered;
    if(covered && frac(level)>0) exact=completeLevel(p.xyz,lod+1);
    [loop] for(uint i=lod+1;!covered && i<=w6MaxLevel();++i)covered=completeLevel(p.xyz,i);
    uint a=WaveActiveCountBits(exact);
    uint b=WaveActiveCountBits(covered && !exact);
    uint c=WaveActiveCountBits(!covered);
    if(WaveIsFirstLane()) {
        if(a) InterlockedAdd(RWUintBuffers[materialId][coverageOffset],a);
        if(b) InterlockedAdd(RWUintBuffers[materialId][coverageOffset+1],b);
        if(c) InterlockedAdd(RWUintBuffers[materialId][coverageOffset+2],c);
    }
}
