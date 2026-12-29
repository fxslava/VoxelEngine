#include "common.hlsli"
// One 16-byte header shared by lighting, diagnostic, detail and grass.
[numthreads(128,1,1)]
void ResetIndex(uint tid:SV_DispatchThreadID) {
    if(tid==0) RWRawBuffers[materialId].Store4(0,uint4(extraData-1,chunkId,vbIdx,16+extraData*16));
    if(tid<extraData) RWRawBuffers[materialId].Store4(16+tid*16,0);
}
// Clear only newly allocated or recycled chunk addresses, before scatter.
[numthreads(128,1,1)]
void ClearChunks(uint3 group:SV_GroupID,uint lane:SV_GroupIndex) {
    uint page=group.x+group.y*65535u;
    if(page>=extraData) return;
    uint address=RawBuffers[vbIdx].Load(page*4);
    uint cells=1u<<(3*chunkId);
    for(uint i=lane;i<cells;i+=128) RWRawBuffers[materialId].Store(address+i*4,0u);
}
[numthreads(128,1,1)]
void PatchIndex(uint3 dispatch:SV_DispatchThreadID) {
    uint tid=dispatch.x+dispatch.y*(65535u*128u);
    if(tid>=extraData)return;
    uint4 patch=RawBuffers[vbIdx].Load4(tid*24);
    uint2 entry=RawBuffers[vbIdx].Load2(tid*24+16);
    if(!(patch.x&0x80000000u)) {
        RWRawBuffers[materialId].Store4(16+patch.x*16,uint4(patch.yzw,entry.x));
        if(entry.x) RWRawBuffers[materialId].Store(chunkId+4*((entry.x>>4)-1),entry.y);
        return;
    }
    uint address=patch.x&0x7ffffffcu;
    uint kind=patch.x&3u;
    if(kind==2u) {
        RWRawBuffers[materialId].Store4(address,uint4(patch.yzw,entry.x));
        return;
    }
    if(kind==1u) RWRawBuffers[materialId].Store2(address,patch.yz);
    else RWRawBuffers[materialId].Store(address,entry.x);
    if(entry.x) RWRawBuffers[materialId].Store(chunkId+4*(entry.x-1),entry.y);
}
