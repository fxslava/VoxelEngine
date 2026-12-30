#include "common.hlsli"
#include "w6Address.hlsli"
#include "geoPlan.hlsli"
#include "geoSupport.hlsli"

// vbIdx = wide Gather, chunkId = persistent plan, materialId = previous
// flat resident index, extraData = Bake jobs. UAV order between passes.
#define GP_STATE RWRawBuffers[chunkId]
#define GP_INDEX RWRawBuffers[materialId]
#define GP_KEYS RWUintBuffers[vbIdx]
#define GP_JOBS RWRawBuffers[extraData]
static const uint GP_N=524288u, GP_HASH=2097152u;
static const uint GP_INVALID=0xffffffffu;
static const uint GP_STAMP=GP_SLOT_BASE+16*GP_MAX_SLOTS;
static const uint GP_VICTIM=GP_STAMP+4*GP_MAX_SLOTS;
static const uint GP_ORDER=GP_REMOVED_BASE+16*GP_MAX_JOBS;
static const uint GP_TARGET=GP_ORDER+16*GP_MAX_JOBS;
static const uint GP_COUNT=13200000u, GP_PREFIX=GP_COUNT+4096;
static const uint GP_SRC=14u<<20, GP_KEEP=38u<<20; // 2N and N records of 24 bytes
static const uint GP_MERGE=50u<<20, GP_REQ=66u<<20; // 2M pairs per hash
static const uint GP_ORD=82u<<20, GP_SOURCE_BUCKET=90u<<20; // 2N source to merged-row IDs
static const uint GP_TOUCH=94u<<20; // provisional pin until GPScan validates the entire closure
static const uint GP_RETAIN=64u, GP_MOVING=4u, GP_GRACE=2u;
static const uint GP_POSE=96u<<20; // previous position, forward and most recent motion frame
static const uint GP_COLD=48u*13u, GP_FREE=64u*13u;
uint gpFrame() { return uint(cine[3].x); }
uint gpPool() { return uint(cine[3].y); }
bool gpEditCoverage() { return (uint(cine[4].w)&2u)!=0; }
uint gpRoot() { return 7u+uint(geoFootprint.z); }
uint gpBudget() { return min(uint(cine[3].z),GP_MAX_JOBS); }
uint gpEditBudget() { return min(uint(cine[4].z),GP_MAX_JOBS-gpBudget()); }
void gpFail(uint bit) {
    uint old;
    GP_STATE.InterlockedOr(12,bit,old);
}
// Caller supplies a uniform address across the active lanes.
uint gpAppend(uint address) {
    uint count=WaveActiveCountBits(true);
    uint prefix=WavePrefixCountBits(true);
    uint first=0;
    if(WaveIsFirstLane()) GP_STATE.InterlockedAdd(address,count,first);
    return WaveReadLaneFirst(first)+prefix;
}
uint gpRank(uint bin) {
    uint addr=GP_COUNT+4*bin, ordinal;
    if(WaveActiveAllEqual(bin)) return gpAppend(addr);
    GP_STATE.InterlockedAdd(addr,1,ordinal);
    return ordinal;
}
uint gpResident(int4 key) {
    uint mask=GP_INDEX.Load(0);
    uint h=w6Hash(key.xyz,uint(key.w));
    [loop] for(uint j=0;j<128;j++) {
        uint4 row=GP_INDEX.Load4(16+16*((h+j)&mask));
        if(!row.w) return GP_INVALID;
        if((row.w&15)==uint(key.w) && all(row.xyz==asuint(key.xyz))) {
            uint slot=((row.w&~GP_STALE_TAG)>>4)-1;
            if(slot<gpPool()) return slot;
            break;
        }
    }
    // A long cluster is not proof of absence. Do not duplicate its slot.
    gpFail(2u);
    return GP_INVALID;
}
int4 gpSource(uint n) {
    return asint(GP_STATE.Load4(GP_SRC+24*n));
}
// A token addresses an immutable source and a projected support corner.
// Publish it in one CAS. No lane ever waits for another lane's stores.
int4 gpResolve(uint token) {
    uint v=token-1, level=(v>>3)&15, corner=v&7;
    int4 k=gpSource(v>>7);
    int3 delta=int3(corner&1,(corner>>1)&1,corner>>2);
    return int4((k.xyz>>(int(level)-k.w))+delta,int(level));
}
uint gpBucket(uint h,uint i) {
    return (h+((i*(i+1u))>>1))&(GP_HASH-1);
}

[numthreads(256,1,1)]
void GPInit(uint i:SV_DispatchThreadID) {
    if(!i) {
        GP_STATE.Store4(GP_POSE,0);
        GP_STATE.Store4(GP_POSE+16,0);
    }
    GP_STATE.Store4(GP_SLOT_BASE+16*i,uint4(0,0,0,GP_INVALID));
    GP_STATE.Store(GP_STAMP+4*i,0);
    GP_STATE.Store(GP_DIRTY+4*i,0);
    GP_STATE.Store(GP_TOUCH+4*i,0);
    GP_STATE.Store2(GP_VISIBILITY+8*i,0);
    GP_STATE.Store2(GP_EDIT_HISTORY+8*i,0);
    GP_STATE.Store(GP_LAST_REBAKE+4*i,0);
    GP_STATE.Store(GP_KEEP+24*i+12,GP_INVALID);
}

[numthreads(256,1,1)]
void GPClear(uint i:SV_DispatchThreadID) {
    GP_STATE.Store2(GP_MERGE+8*i,uint2(0,GP_INVALID));
    GP_STATE.Store2(GP_REQ+8*i,uint2(0,GP_INVALID));
    GP_STATE.Store(GP_ORD+4*i,0);
    if(i<1024) GP_STATE.Store(GP_COUNT+4*i,0);
    if(i<GP_REFRESH_BINS) GP_STATE.Store(GP_REFRESH_COUNT+4*i,0);
    if(i<12) GP_STATE.Store(GP_PUBLISHED+4*i,0);
    if(i<32) {
        uint value=0;
        if(i==3 && (GP_KEYS[1]!=0 || GP_KEYS[0]>GP_N || gpPool()>GP_MAX_SLOTS ||
                    gpRoot()>12 || uint(cine[3].z)>GP_MAX_JOBS)) value=1;
        if(i==4) value=min(GP_N,GP_KEYS[0]);
        if(i==15) {
            uint4 prior=GP_STATE.Load4(GP_POSE),axis=GP_STATE.Load4(GP_POSE+16);
            float3 d=cameraPos.xyz-asfloat(prior.xyz),r=cine[0].xyz-asfloat(axis.xyz);
            bool moving=prior.w!=0 && (dot(d,d)>1e-8f || dot(r,r)>1e-8f);
            value=moving ? GP_MOVING : GP_RETAIN;
            GP_STATE.Store4(GP_POSE,uint4(asuint(cameraPos.xyz),1));
            GP_STATE.Store4(GP_POSE+16,uint4(asuint(cine[0].xyz),moving ? gpFrame() : axis.w));
        }
        GP_STATE.Store(4*i,value);
    }
}

// One outstanding record per physical owner, independent of stroke length.
// The latest source always supersedes the earlier one. Keep the first
// request time for fairness, and the last core hit through trailing halos.
void gpMarkDirty(uint slot,bool core,uint radius) {
    uint2 history=GP_STATE.Load2(GP_EDIT_HISTORY+8*slot);
    if(GP_STATE.Load(GP_DIRTY+4*slot)) gpAppend(GP_COALESCED);
    else history=uint2(gpFrame(),0);
    if(core) history.y=gpFrame();
    if(core || !history.y) GP_STATE.Store(GP_RADIUS_BIN+4*slot,radius);
    GP_STATE.Store2(GP_EDIT_HISTORY+8*slot,history);
    GP_STATE.Store(GP_DIRTY+4*slot,gpFrame());
    gpAppend(64);
}

// Direct queue, after GPClear. Mark every persistent owner whose 4^3
// samples could reach edited support, independent of the current gather
// phase. Derivatives reach one sample, baked AO up to four at this LOD.
// Generator anchors use tiled metres, field bounds are in world metres.
[numthreads(256,1,1)]
void GPInvalidate(uint i:SV_DispatchThreadID) {
    if(i>=gpPool()) return;
    uint4 key=GP_STATE.Load4(GP_SLOT_BASE+16*i);
    if(key.w==GP_INVALID) return;
    float pitch=w6Grid.w*float(1u<<key.w);
    float3 lo=w6Grid.xyz+float3(asint(key.xyz))*(4.*pitch);
    float3 hi=lo+3.*pitch;
    // All uploaded regions share the old/new maxima for this revision.
    float2 support=asfloat(RawBuffers[vbIdx].Load2(24));
    float radius=geoSupportRadius(pitch,support.x,support.y);
    float3 pad=.00001f*(1.f+abs(w6Grid.xyz)+abs(lo)+radius);
    bool halo=false;
    uint distanceBin=63;
    [loop] for(uint j=0;j<extraData;++j) {
        float3 a=asfloat(RawBuffers[vbIdx].Load3(32*j));
        float3 b=asfloat(RawBuffers[vbIdx].Load3(32*j+12));
        if(all(hi+radius+pad>=a) && all(lo-radius-pad<=b)) {
            // Adjacent taps must land together for a complete shading
            // footprint. Rank concentric shells before arbitrary slot IDs.
            float extent=max(4.*pitch,max(b.x-a.x,max(b.y-a.y,b.z-a.z)));
            float dist=length((lo-a)+(hi-b))/extent;
            uint shell=uint(63.*saturate(dist*.67));
            if(all(hi+pitch+pad>=a) && all(lo-pitch-pad<=b)) {
                gpMarkDirty(i,true,shell);
                return;
            }
            distanceBin=min(distanceBin,shell);
            halo=true;
        }
    }
    if(halo) gpMarkDirty(i,false,distanceBin);
}

[numthreads(256,1,1)]
void GPDirect(uint i:SV_DispatchThreadID) {
    uint src=GP_SRC+24*i;
    if(i<GP_STATE.Load(16)) {
        uint xz=GP_KEYS[2+2*i],yl=GP_KEYS[3+2*i];
        int3 d=int3(asint(xz<<16)>>16,asint(yl<<16)>>16,asint(xz)>>16);
        uint level=(yl>>16)-1u;
        if(level>gpRoot()) {
            gpFail(4u);
            GP_STATE.Store(src+12,GP_INVALID);
        } else {
            float pitch=w6Grid.w*float(4u<<level);
            int3 pos=d+int3(floor((cameraPos.xyz-w6Grid.xyz)/pitch));
            GP_STATE.Store4(src,uint4(asuint(pos),level));
            GP_STATE.Store2(src+16,uint2(gpFrame(),gpFrame()));
        }
    } else GP_STATE.Store(src+12,GP_INVALID);
    uint prev=GP_KEEP+24*i;
    src+=24*GP_N;
    uint4 prior=GP_STATE.Load4(prev);
    // A changed screen grid invalidates outstanding screen demand only.
    // Keep occupied slots and pending edit revisions. GPExpand overwrites
    // this list with requests from the new viewport after the UAV barrier.
    if(uint(cine[4].w)&1u) {
        GP_STATE.Store(src+12,GP_INVALID);
        GP_STATE.Store(prev+12,GP_INVALID);
    } else if(prior.w!=GP_INVALID) {
        uint2 times=GP_STATE.Load2(prev+16);
        // Do not extend unseen in-flight work to a whole sparse cycle
        // just because the camera stopped. Fresh taps renew their window.
        uint lifetime=times.y<=GP_STATE.Load(GP_POSE+28) ? GP_MOVING : GP_RETAIN;
        if(gpFrame()-times.y<lifetime && gpResident(asint(prior))==GP_INVALID) {
            GP_STATE.Store4(src,prior);
            GP_STATE.Store2(src+16,times);
        } else GP_STATE.Store(src+12,GP_INVALID);
        GP_STATE.Store(prev+12,GP_INVALID);
    } else GP_STATE.Store(src+12,GP_INVALID);
}

// Union current and outstanding demand. A current token always sorts
// before its stale duplicate. The earlier origin survives either winner.
[numthreads(256,1,1)]
void GPMerge(uint i:SV_DispatchThreadID) {
    GP_STATE.Store(GP_SOURCE_BUCKET+4*i,GP_INVALID);
    int4 key=gpSource(i);
    if(key.w<0) return;
    uint h=w6Hash(key.xyz,key.w);
    [loop] for(uint j=0;j<64;j++) {
        uint addr=GP_MERGE+8*gpBucket(h,j),old;
        GP_STATE.InterlockedCompareExchange(addr,0,i+1,old);
        if(old) { if(any(gpSource(old-1)!=key)) continue; }
        if(old>i+1) GP_STATE.InterlockedMin(addr,i+1,old);
        uint birth=GP_STATE.Load(GP_SRC+24*i+16);
        GP_STATE.InterlockedMin(addr+4,birth,old);
        GP_STATE.Store(GP_SOURCE_BUCKET+4*i,addr);
        return;
    }
    gpFail(8u);
}
bool gpOffer(int4 key,uint token,uint bin,bool direct) {
    // At coarse levels many visible keys share support. Combine uniform
    // contributions with identical priorities. The chosen lane must
    // propagate the winning priority into the next level itself.
    if(uint(key.w)+3>=gpRoot() && all(WaveActiveAllEqual(key)) && WaveActiveAllEqual(bin)) {
        direct=WaveActiveAnyTrue(direct);
        if(!WaveIsFirstLane()) return false;
    }
    uint h=w6Hash(key.xyz,key.w);
    [loop] for(uint j=0;j<64;j++) {
        uint b=gpBucket(h,j),addr=GP_REQ+8*b,old;
        // The key token only transitions from zero to one immutable source.
        // Priority only decreases. A stale empty or too-high observation
        // takes the atomic path. A winning observation needs no atomic op.
        uint2 observed=GP_STATE.Load2(addr);
        if(observed.x) {
            if(any(gpResolve(observed.x)!=key)) continue;
            if(observed.y<=bin && !direct) return false;
        } else {
            GP_STATE.InterlockedCompareExchange(addr,0,token,old);
            if(old) { if(any(gpResolve(old)!=key)) continue; }
        }
        GP_STATE.InterlockedMin(addr+4,bin,old);
        bool improved=bin<old;
        if(direct) GP_STATE.InterlockedOr(GP_ORD+4*b,0x80000000u,old);
        return improved;
    }
    gpFail(16u);
    return false;
}

// Bin zero is reserved for current roots. Quantize the contributor
// distance once, before projection. All contributors in the same tier
// receive the same additive level cost, without clipping. A comparison at
// a shared corner therefore remains valid at every coarser level.
uint2 gpScores(float metres,uint age) {
    uint policy=uint(cine[4].x);
    float logDistance=log2(max(.125f,metres));
    if(!policy) return uint2(1u+uint(clamp(12.f+4.f*logDistance-float(age),0.f,46.f)),0u);
    if(age>=64u) return uint2(1,0); // overdue beats ordinary work at every non-root level
    float coverage=policy==2u ? 1.f : policy==3u ? saturate(cine[4].y*.25f) : 0.f;
    uint spread=uint(round(43.f*coverage));
    uint tiers=46u-spread;
    float distanceScore=saturate((logDistance+3.f)/14.f-float(age)/128.f);
    return uint2(2u+min(tiers-1u,uint(distanceScore*float(tiers))),spread);
}

[numthreads(256,1,1)]
void GPExpand(uint i:SV_DispatchThreadID) {
    // Current keys retain their compact raster order. Hash-order expansion
    // scatters neighboring requests across mostly inactive waves.
    if(i>=2*GP_N) return;
    uint addr=GP_STATE.Load(GP_SOURCE_BUCKET+4*i);
    if(addr==GP_INVALID) return;
    uint2 row=GP_STATE.Load2(addr);
    if(row.x!=i+1) return; // suppress the stale copy of a current request
    uint source=i;
    int4 key=gpSource(source);
    uint last=GP_STATE.Load(GP_SRC+24*source+20);
    bool active=source<GP_N;
    bool ready=gpResident(key)!=GP_INVALID;
    if(active && ready) gpAppend(32);
    if(!active) gpAppend(36);
    if(!ready) {
        uint dst=source;
        if(!active) dst=GP_STATE.Load(16)+gpAppend(48);
        if(dst<GP_N) {
            GP_STATE.Store4(GP_KEEP+24*dst,asuint(key));
            GP_STATE.Store2(GP_KEEP+24*dst+16,uint2(row.y,last));
        } else { gpAppend(40); return; }
    }
    float3 center=w6Grid.xyz+(float3(key.xyz)+.5)*(w6Grid.w*float(4u<<key.w));
    float metres=distance(center,cameraPos.xyz);
    uint age=min(64u,gpFrame()-row.y);
    // Retention and miss ages are independent of this frame's grant.
    // A reappearing request inherits its original birth through GPMerge.
    uint2 score=gpScores(metres,age);
    if(!active) score=uint2(48u+min(15u,(gpFrame()-last)/4),0u);
    uint root=gpRoot();
    [loop] for(uint level=uint(key.w);level<=root;level++) {
        int shift=int(level)-key.w;
        int3 lo=key.xyz>>shift;
        int3 hi=lo+int3((key.xyz&((int(1)<<shift)-1))!=0);
        uint bin=score.x;
        if(active && level==root) bin=0u;
        else if(score.y) bin+=(score.y*(root-1u-level))/(root-1u);
        bool propagate=false;
        [loop] for(int z=0;z<=hi.z-lo.z;z++)
        [loop] for(int y=0;y<=hi.y-lo.y;y++)
        [loop] for(int x=0;x<=hi.x-lo.x;x++) {
            uint token=1u+((source<<7)|(level<<3)|uint(x+2*y+4*z));
            if(gpOffer(int4(lo+int3(x,y,z),int(level)),token,bin,active && level==uint(key.w)))
                propagate=true;
        }
        // Floor/ceil projection composes. Each winning contributor at
        // this level covers every coarser tap of its winning corner.
        // If all corners already won elsewhere at equal or better bins,
        // none of this source's remaining offers could improve the map.
        if(!propagate) break;
    }
}

// Lower bin wins. Within each bin coarser levels precede finer ones.
// Projecting floor and ceil at every ratio includes the entire transitive
// closure. A shared ancestor's minimum bin cannot trail a child.
uint gpPriority(uint priority,int lod) {
    return 13*priority+(12u-uint(lod));
}
[numthreads(256,1,1)]
void GPCount(uint i:SV_DispatchThreadID) {
    uint2 row=GP_STATE.Load2(GP_REQ+8*i);
    if(!row.x) return;
    int4 k=gpResolve(row.x);
    uint slot=gpResident(k);
    if(slot!=GP_INVALID) {
        gpAppend(8);
        // This includes support for retained misses. It is then safe for
        // spare grants to evict unrelated owners for retained work too.
        GP_STATE.Store(GP_TOUCH+4*slot,gpFrame());
        // Retained misses can pin an ancestor but cannot renew visibility.
        // GP_ORD's direct bit covers both requested trilinear shading LODs.
        if(row.y<48u) {
            GP_STATE.Store(GP_VISIBILITY+8*slot,gpFrame());
            if(GP_STATE.Load(GP_ORD+4*i)&GP_STALE_TAG)
                GP_STATE.Store(GP_VISIBILITY+8*slot+4,gpFrame());
        }
        GP_STATE.Store(GP_ORD+4*i,GP_INVALID);
        return;
    }
    uint addr=GP_ORD+4*i;
    uint ordinal=gpRank(gpPriority(row.y,k.w));
    GP_STATE.Store(addr,GP_STATE.Load(addr)|ordinal);
}

bool gpRecent(uint frame) {
    uint lifetime=frame<=GP_STATE.Load(GP_POSE+28)?GP_MOVING:GP_RETAIN;
    return frame && gpFrame()-frame<lifetime;
}
uint gpRefreshPriority(uint slot,uint lod) {
    uint2 seen=GP_STATE.Load2(GP_VISIBILITY+8*slot);
    uint level=gpRoot()-min(gpRoot(),lod);
    if(!gpRecent(seen.x)) return GP_HIDDEN_BIN+level;
    if(!gpRecent(seen.y)) return GP_SUPPORT_BIN+level;
    uint2 dirty=GP_STATE.Load2(GP_EDIT_HISTORY+8*slot);
    bool trajectory=dirty.y && gpFrame()-dirty.y<GP_RETAIN;
    uint tier=dirty.y==gpFrame()?0u:trajectory?1u:2u;
    uint wait=gpFrame()-dirty.x;
    uint shell=GP_STATE.Load(GP_RADIUS_BIN+4*slot);
    shell-=min(shell,wait/4u);
    // Keep neighboring trilinear footprints together. Within each radial
    // band serve coarser direct taps before their finer dependencies.
    if(gpEditCoverage()) shell=(shell&60u)+(3u-min(3u,lod/2u));
    return 64u*tier+shell;
}

[numthreads(256,1,1)]
void GPEvict(uint i:SV_DispatchThreadID) {
    if(i>=min(gpPool(),GP_MAX_SLOTS)) return;
    uint lod=GP_STATE.Load(GP_SLOT_BASE+16*i+12);
    uint stamp=GP_STATE.Load(GP_STAMP+4*i);
    uint bin=GP_FREE;
    if(lod!=GP_INVALID) {
        if(lod>gpRoot()) gpFail(32u);
        if(GP_STATE.Load(GP_DIRTY+4*i)) {
            // Never insert requests for invisible edits. Existing owners
            // can be renewed at the tail without pinning or promoting them.
            uint bucket=gpRefreshPriority(i,lod);
            uint order;
            GP_STATE.InterlockedAdd(GP_REFRESH_COUNT+4*bucket,1,order);
            GP_STATE.Store(GP_REFRESH_ORD+4*i,(bucket<<20)|order);
        }
        // An owner touched in the preceding two frames has a stamped
        // ancestor closure too. Keep this sparse sample through short gaps.
        if(lod>gpRoot() || gpFrame()-stamp<=GP_GRACE || GP_STATE.Load(GP_TOUCH+4*i)==gpFrame()) {
            GP_STATE.Store(GP_VICTIM+4*i,GP_INVALID);
            return;
        }
        // Every touch and every admission stamps its full closure, so
        // parent stamp >= child stamp by induction. Oldest band first,
        // finest level within a band still evicts children before parents.
        // 14 bands * 13 levels fit after the 833 request/free bins.
        uint age=gpFrame()-stamp;
        uint band=age>=GP_RETAIN ? 0u : age>=48 ? 1u : age>=32 ? 2u :
                  age>=24 ? 3u : age>=16 ? 4u : age>=11 ? 5u : 16u-age;
        // Distinguish stale owners beyond one sampling cycle. The longest
        // history spans sparse Halton revisits. Never change Legacy order.
        if(cine[4].x>0.f) band=13u-min(13u,uint(firstbithigh(age)));
        bin+=1+13*band+lod;
    }
    GP_STATE.Store(GP_VICTIM+4*i,(bin<<20)|gpRank(bin));
}

// Scan 1024 bins in one group. There is no dependency on wave width,
// persistent workgroups or CPU dispatches between levels.
groupshared uint gpSums[256];
[numthreads(256,1,1)]
void GPScan(uint lane:SV_GroupIndex) {
    uint4 counts=GP_STATE.Load4(GP_COUNT+16*lane);
    uint4 local=uint4(0,counts.x,counts.x+counts.y,counts.x+counts.y+counts.z);
    uint sum=local.w+counts.w;
    gpSums[lane]=sum;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint offset=1;offset<256;offset*=2) {
        uint add=0;
        if(lane>=offset) add=gpSums[lane-offset];
        GroupMemoryBarrierWithGroupSync();
        gpSums[lane]+=add;
        GroupMemoryBarrierWithGroupSync();
    }
    GP_STATE.Store4(GP_PREFIX+16*lane,local+(gpSums[lane]-sum));
    DeviceMemoryBarrierWithGroupSync();
    if(lane==0) {
        uint misses=GP_STATE.Load(GP_PREFIX+4*GP_FREE);
        uint current=GP_STATE.Load(GP_PREFIX+4*GP_COLD);
        uint empty=GP_STATE.Load(GP_COUNT+4*GP_FREE);
        uint supply=gpSums[255]-misses;
        // Lower bins serve every current miss first. Retained misses may
        // consume remaining grants under pressure with their support pinned.
        uint dirty=0;
        [loop] for(uint bin=0;bin<GP_REFRESH_BINS;++bin) {
            GP_STATE.Store(GP_REFRESH_PREFIX+4*bin,dirty);
            dirty+=GP_STATE.Load(GP_REFRESH_COUNT+4*bin);
        }
        // Admission remains entirely governed by the camera controller.
        // Edit work has a separate bounded grant, including after release.
        bool valid=!GP_STATE.Load(12);
        uint count=valid?min(gpBudget(),min(supply,misses)):0u;
        uint renew=valid?min(dirty,gpEditBudget()):0u;
        // Restore visible fallback footprints concurrently
        // with the direct taps. Never serialize the batch by mip level.
        uint support=GP_STATE.Load(GP_REFRESH_PREFIX+4*GP_HIDDEN_BIN)
                    -GP_STATE.Load(GP_REFRESH_PREFIX+4*GP_SUPPORT_BIN);
        uint reserve=renew>=2?max(1u,renew/3u):uint((gpFrame()&7u)==0);
        if(gpEditCoverage() && renew>1) {
            // Reserve extra work only while the coarser half of visible
            // support is incomplete. Leave a third of BrushFirst for
            // direct taps even during repeated invalidation of the roots.
            uint coarseEnd=GP_SUPPORT_BIN+1u+gpRoot()/2u;
            uint coarse=GP_STATE.Load(GP_REFRESH_PREFIX+4*coarseEnd)
                       -GP_STATE.Load(GP_REFRESH_PREFIX+4*GP_SUPPORT_BIN);
            reserve=max(reserve,min(coarse,(2u*renew)/3u));
        }
        GP_STATE.Store(80,min(support,min(renew,reserve)));
        GP_STATE.Store(68,count);
        GP_STATE.Store(72,dirty);
        GP_STATE.Store(76,renew);
        GP_STATE.Store(0,count);
        GP_STATE.Store(4,misses+GP_STATE.Load(8));
        GP_STATE.Store(20,supply);
        GP_STATE.Store(24,count-min(count,empty));
        GP_STATE.Store(28,misses);
        GP_STATE.Store(52,current);
        GP_STATE.Store(56,count-min(count,current));
    }
}

[numthreads(256,1,1)]
void GPPick(uint i:SV_DispatchThreadID) {
    uint count=GP_STATE.Load(68);
    // Never carry partial dependency pins from an overflow into the
    // grace period. A valid frame can touch owners even with zero grants.
    if(i<min(gpPool(),GP_MAX_SLOTS)) {
        if(GP_STATE.Load(GP_TOUCH+4*i)==gpFrame() && !GP_STATE.Load(12))
            GP_STATE.Store(GP_STAMP+4*i,gpFrame());
    }
    if(i<gpPool()) {
        bool evicted=false;
        uint victim=GP_STATE.Load(GP_VICTIM+4*i);
        if(victim!=GP_INVALID) {
            uint rank=GP_STATE.Load(GP_PREFIX+4*(victim>>20))+(victim&0xfffffu)-GP_STATE.Load(28);
            evicted=rank<count;
            if(evicted) GP_STATE.Store(GP_TARGET+4*rank,i);
        }
        // Eviction always wins a race with refresh. Append only survivors
        // so no two jobs can write a slot, even in a completely full pool.
        if(!evicted && GP_STATE.Load(GP_DIRTY+4*i)) {
            uint packed=GP_STATE.Load(GP_REFRESH_ORD+4*i);
            uint bin=packed>>20, ordinal=packed&0xfffffu;
            uint rank=GP_STATE.Load(GP_REFRESH_PREFIX+4*bin)+ordinal;
            uint reserve=GP_STATE.Load(80);
            // Rotate the reserved prefix ahead of direct work without
            // creating holes or changing the order of the other bins.
            if(bin<GP_SUPPORT_BIN) rank+=reserve;
            else {
                uint offset=rank-GP_STATE.Load(GP_REFRESH_PREFIX+4*GP_SUPPORT_BIN);
                if(offset<reserve) rank=offset;
            }
            bool selected=rank<GP_STATE.Load(76);
            if(selected) {
                uint job=gpAppend(0);
                GP_STATE.Store(GP_TARGET+4*job,i);
                GP_STATE.Store4(GP_ORDER+16*job,GP_STATE.Load4(GP_SLOT_BASE+16*i));
            }
            if(bin<GP_HIDDEN_BIN) {
                uint age=gpFrame()-GP_STATE.Load(GP_DIRTY+4*i);
                if(selected) GP_STATE.InterlockedMax(GP_DONE_AGE,age);
                else GP_STATE.InterlockedMax(GP_WAIT_AGE,age);
                if(bin<GP_SUPPORT_BIN) {
                    if(selected) gpAppend(GP_DIRECT_DONE);
                    else gpAppend(GP_DIRECT_WAIT);
                } else {
                    if(selected) gpAppend(GP_SUPPORT_DONE);
                    else gpAppend(GP_SUPPORT_WAIT);
                }
            } else if(!selected) gpAppend(GP_HIDDEN_WAIT);
        }
    }
    if(!count) return;
    uint2 row=GP_STATE.Load2(GP_REQ+8*i);
    uint order=GP_STATE.Load(GP_ORD+4*i);
    if(!row.x || order==GP_INVALID) return;
    uint level=((row.x-1)>>3)&15;
    uint rank=GP_STATE.Load(GP_PREFIX+4*gpPriority(row.y,int(level)))+(order&0x7fffffffu);
    if(rank>=count) return;
    if(order&0x80000000u) gpAppend(44);
    GP_STATE.Store2(GP_JOB_VISIBILITY+8*rank,
        uint2(row.y<48u?gpFrame():0u,(order&0x80000000u)?gpFrame():0u));
    GP_STATE.Store4(GP_ORDER+16*rank,asuint(gpResolve(row.x)));
}

[numthreads(256,1,1)]
void GPCommit(uint i:SV_DispatchThreadID) {
    if(i>=GP_STATE.Load(0)) return;
    uint slot=GP_STATE.Load(GP_TARGET+4*i), address=GP_SLOT_BASE+16*slot;
    uint4 key=GP_STATE.Load4(GP_ORDER+16*i);
    GP_STATE.Store4(GP_REMOVED_BASE+16*i,GP_STATE.Load4(address));
    GP_STATE.Store4(address,key);
    uint cameraJobs=GP_STATE.Load(68);
    if(i<cameraJobs) {
        GP_STATE.Store(GP_STAMP+4*slot,gpFrame());
        GP_STATE.Store2(GP_VISIBILITY+8*slot,GP_STATE.Load2(GP_JOB_VISIBILITY+8*i));
        GP_STATE.Store(GP_LAST_REBAKE+4*slot,0);
    } else {
        // Refresh never advances the eviction stamp of a hidden child.
        uint previous=GP_STATE.Load(GP_LAST_REBAKE+4*slot);
        if(previous && gpFrame()-previous<=GP_RETAIN) gpAppend(GP_REBAKED);
        GP_STATE.Store(GP_LAST_REBAKE+4*slot,gpFrame());
        GP_STATE.InterlockedMax(GP_LATEST_DONE,GP_STATE.Load(GP_DIRTY+4*slot));
    }
    GP_STATE.Store(GP_DIRTY+4*slot,0);
    GP_STATE.Store2(GP_EDIT_HISTORY+8*slot,0);
    // Job ABI: signed logical LOD at byte 12 and base step at byte 92.
    // The slot directory retains the biased GPU level.
    uint job=i*112;
    GP_JOBS.Store4(job,uint4(key.xyz,key.w-4u));
    GP_JOBS.Store4(job+16,uint4(slot,asuint(cine[3].w),5,32));
    GP_JOBS.Store4(job+32,0);
    GP_JOBS.Store4(job+48,0);
    GP_JOBS.Store4(job+64,0);
    GP_JOBS.Store4(job+80,asuint(float4(w6Grid.xyz,w6Grid.w*16.f)));
    // The edit dispatch reads its offset from job zero, even when the
    // batch contains no camera admissions. No CPU readback is involved.
    GP_JOBS.Store4(job+96,uint4(asuint(1.f),1,0,i==0?cameraJobs:0));
}
