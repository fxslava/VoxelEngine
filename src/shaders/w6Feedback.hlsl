#include "common.hlsli"
#include "w6Address.hlsli"
// Compact camera-relative signed feedback. Zero denotes an unused bucket.
// Only visible terrain pixels submit requests, including trilinear support.
[numthreads(128,1,1)]
void Clear(uint tid:SV_DispatchThreadID) {
    RWUintBuffers[chunkId][tid]=0;
    if(tid<2)RWUintBuffers[materialId][tid]=0;
}
#ifdef W6_COALESCE
groupshared uint tileTags[128];
#endif
void requestBrick(int3 key,uint lod,int3 origin) {
    int3 r=key-origin+int3(512,256,512);
    if(any(r<0)||any(r>=int3(1024,512,1024))) {
        InterlockedAdd(RWUintBuffers[materialId][1],1);
        return;
    }
    uint id=1u+uint(r.x)+(uint(r.y)<<10)+(uint(r.z)<<19)+(lod<<29);
    uint h=w6Hash(key,lod);
#ifdef W6_COALESCE
    // A hit is proof that another invocation in this tile already undertook
    // the same insertion. Collisions replace the tag and fall through to the
    // global table. No brick support or LOD is removed from the request set.
    uint previous;
    InterlockedExchange(tileTags[h&127u],id,previous);
    if(id!=0 && previous==id)return;
#endif
    for(uint i=0;i<32;++i){
        uint old;
        InterlockedCompareExchange(RWUintBuffers[chunkId][(h+i)&131071],0,id,old);
        if(old==id)return;
        if(!old) {
            uint index;
            InterlockedAdd(RWUintBuffers[materialId][0],1,index);
            if(index<65536)RWUintBuffers[materialId][2+index]=id;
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
    GroupMemoryBarrierWithGroupSync();
#endif
    if(tid.x>=(extraData&65535)||tid.y>=(extraData>>16))return;
    float4 p=Textures[vbIdx][tid.xy];
    if(p.w<1.5)return;
    float level=w6Level(p.xyz);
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
