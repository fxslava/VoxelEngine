#include "common.hlsli"
// Directory starts with a 16-byte header. All consumers, including grass,
// share the mask and preview offset from this same versioned resource.
[numthreads(128,1,1)]
void ResetIndex(uint tid:SV_DispatchThreadID) {
    if(tid==0) RWRawBuffers[materialId].Store4(0,uint4(extraData-1,16+extraData*16,0,0));
    if(tid<extraData) RWRawBuffers[materialId].Store4(16+tid*16,0);
}
[numthreads(128,1,1)]
void PatchIndex(uint tid:SV_DispatchThreadID) {
    if(tid>=extraData)return;
    uint4 patch=RawBuffers[vbIdx].Load4(tid*24);
    uint2 entry=RawBuffers[vbIdx].Load2(tid*24+16);
    RWRawBuffers[materialId].Store4(16+patch.x*16,uint4(patch.yzw,entry.x));
    if(entry.x) RWRawBuffers[materialId].Store(chunkId+4*((entry.x>>4)-1),entry.y);
}
