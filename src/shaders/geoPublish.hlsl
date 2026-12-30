#include "common.hlsli"
#include "w6Address.hlsli"
#include "geoPlan.hlsli"

// Publication uses the existing flat directory ABI. No shader probing
// the public table runs between withdrawal and completion of Scatter.
#define State RWRawBuffers[chunkId]
#define OutputBuffer RWRawBuffers[materialId]
#define DispatchBuffer RWRawBuffers[extraData]
static const uint tableSize=1048576u;
static const uint repairBase=524288u*4u;

[numthreads(256,1,1)]
void ResetMap(uint i:SV_DispatchThreadID) {
    if(!i) {
        OutputBuffer.Store4(0,uint4(tableSize-1,uint(cine[3].y),0,0));
        State.Store4(128,0);
    }
    OutputBuffer.Store(16*i+28,0);
}

[numthreads(256,1,1)]
void InitStamp(uint i:SV_DispatchThreadID) {
    OutputBuffer.Store(i*4,0);
}

[numthreads(1,1,1)]
void BakeArgs() {
    uint cameraJobs=State.Load(68);
    uint total=State.Load(0);
    uint cameraLimit=min(uint(cine[3].z),GP_MAX_JOBS);
    uint editLimit=min(uint(cine[4].z),GP_MAX_JOBS-cameraLimit);
    // Fail closed on an invalid append counter. Never feed an unsigned
    // subtraction underflow or an out-of-range start into ExecuteIndirect.
    if(cameraJobs>cameraLimit || total<cameraJobs || total-cameraJobs>editLimit) {
        State.InterlockedOr(12,64u);
        total=cameraJobs=0;
    }
    uint edits=total-cameraJobs;
    DispatchBuffer.Store3(0,uint3(cameraJobs,1,1));
    DispatchBuffer.Store3(GP_EDIT_DISPATCH,uint3(edits,1,1));
    State.Store(GP_PUBLISHED,edits);
    State.Store(GP_UNFINISHED,State.Load(GP_DIRECT_WAIT)+State.Load(GP_SUPPORT_WAIT)+State.Load(GP_HIDDEN_WAIT));
    State.Store4(128,0);
}

[numthreads(256,1,1)]
void Scatter(uint slot:SV_DispatchThreadID) {
    if(slot>=uint(cine[3].y))return;
    uint4 data=State.Load4(GP_SLOT_BASE+16*slot);
    bool active=data.w!=~0u;
    uint n=WaveActiveCountBits(active);
    if(WaveIsFirstLane() && n) State.InterlockedAdd(136,n);
    if(!active)return;
    uint tag=((slot+1)<<4)|data.w;
    if(State.Load(GP_DIRTY+4*slot)) tag|=GP_STALE_TAG;
    uint h=w6Hash(asint(data.xyz),data.w);
    [loop] for(uint j=0;j<tableSize;++j) {
        uint address=16+16*((h+j)&(tableSize-1)),old;
        OutputBuffer.InterlockedCompareExchange(address+12,0,tag,old);
        if(!old) {
            OutputBuffer.Store3(address,data.xyz);
            return;
        }
    }
    State.InterlockedAdd(132,1);
}

#define W6_TABLE RawBuffers[w6Table]
#include "w6Slots.hlsli"

// Re-evaluate the exact same finite-difference and AO neighbors on both
// insertion and withdrawal. Deduplicate by the *new* slot, after scatter.
[numthreads(64,1,1)]
void Repairs(uint group:SV_GroupID,uint lane:SV_GroupIndex) {
    if(group>=State.Load(0) || lane>=54)return;
    uint4 k;
    if(lane>=27) k=State.Load4(GP_REMOVED_BASE+group*16);
    else {
        k=RawBuffers[vbIdx].Load4(group*112);
        k.w+=4;
    }
    if(k.w==~0u)return;
    uint i=lane%27;
    int3 d=int3(i%3,(i/3)%3,i/9)-1;
    if(dot(abs(d),int3(1,1,1))>(geoQuality==2?2:1))return;
    int3 p=asint(k.xyz)+d;
    uint slot=w6Slot(p,k.w);
    if(slot==~0u)return;
    uint old;
    OutputBuffer.InterlockedExchange(slot*4,uint(cine[3].x),old);
    if(old==uint(cine[3].x))return;
    uint offset=WavePrefixCountBits(true);
    uint n=WaveActiveCountBits(true),start=0;
    if(WaveIsFirstLane())State.InterlockedAdd(128,n,start);
    uint dst=WaveReadLaneFirst(start)+offset;
    if(dst>=min(uint(cine[3].y),GP_MAX_SLOTS)) {
        State.InterlockedOr(132,8u);
        return;
    }
    OutputBuffer.Store4(repairBase+dst*16,uint4(asuint(p),(slot<<4)|k.w));
}

[numthreads(1,1,1)]
void DetailArgs() {
    uint count=min(State.Load(128),min(uint(cine[3].y),GP_MAX_SLOTS));
    [unroll] for(uint j=0;j<9;++j) {
        uint first=j*65535u;
        DispatchBuffer.Store3(16*j,uint3(min(65535u,max(first,count)-first),1,1));
    }
}
// Optional independent integrity test. Check every slot, including retired
// views, after generation and publication. Never used to drive admission.
[numthreads(256,1,1)]
void CheckMap(uint slot:SV_DispatchThreadID) {
    if(slot>=uint(cine[3].y))return;
    uint4 data=State.Load4(GP_SLOT_BASE+16*slot);
    if(data.w==~0u)return;
    int3 k=asint(data.xyz);
    uint tag=w6Directory(k,data.w,tableSize-1);
    bool dirty=State.Load(GP_DIRTY+4*slot)!=0;
    if(data.w>w6MaxLevel() || ((tag&~GP_STALE_TAG)>>4)!=slot+1 ||
       ((tag&GP_STALE_TAG)!=0)!=dirty) {
        State.InterlockedOr(132,2u);
        return;
    }
    if(data.w==w6MaxLevel())return;
    int3 lo=k>>1,hi=lo+(k&1);
    [loop] for(int z=lo.z;z<=hi.z;++z)
    [loop] for(int y=lo.y;y<=hi.y;++y)
    [loop] for(int x=lo.x;x<=hi.x;++x)
        if(!w6Directory(int3(x,y,z),data.w+1,tableSize-1))State.InterlockedOr(132,4u);
}
