// Included after grassContracts.hlsli and sampleMask. Cell identity and jitter
// depend only on absolute lattice coordinates, never on a frame or pool slot.
uint distributionMix(uint a) {
    a ^= a >> 16;
    a *= 0x7feb352du;
    a ^= a >> 15;
    a *= 0x846ca68bu;
    return a ^ (a >> 16);
}
float distributionRandom(uint id, uint salt) {
    return float(distributionMix(id ^ salt) >> 8) * (1.0 / 16777216.0);
}

#include "grassVolume.hlsli"

float distributionHeight(float2 xz,out float3 N) {
    const float invPitch=4096.0/2000.0;
    float2 q=clamp((xz+1000)*invPitch,0,4096);
    uint2 baseCell=min(uint2(q),4095u);
    float2 f=q-float2(baseCell);
    uint address=4u*(baseCell.x+4097u*baseCell.y);
    float2 north=asfloat(heights.Load2(address));
    float2 south=asfloat(heights.Load2(address+4097u*4u));
    float2 lineHeights=lerp(north,south,f.y);
    float y=lerp(lineHeights.x,lineHeights.y,f.x);
    float dhx=lineHeights.y-lineHeights.x;
    float dhz=lerp(south.x-north.x,south.y-north.y,f.x);
    N=normalize(float3(-dhx*invPitch,1,-dhz*invPitch));
    return y;
}

Instance distributionSeed(int2 chunkKey, uint lane) {
    int2 cell=chunkKey*16 + int2(lane&15u,lane>>4);
    Instance root=(Instance)0;
    // Signed absolute 16-bit cells are unique over Mountain for spacing
    // above 3.1 cm. The finalizer is a permutation of unsigned 32-bit IDs.
    root.id=distributionMix((uint(cell.x)&65535u) | (uint(cell.y)<<16));
    float2 jitter=float2(distributionRandom(root.id,0x134ab36fu),
                         distributionRandom(root.id,0x91c76083u));
    root.pos.xz=(float2(cell)+.06 + .88*jitter)*spacing;

    float3 N;
    root.pos.y=distributionHeight(root.pos.xz,N);
    // Shortest arc from +Y, then compose a local yaw. Quaternion order xyzw.
    float4 tilt=normalize(float4(N.z,0,-N.x,1+N.y));
    float s,c;
    sincos(3.14159265*distributionRandom(root.id,0x38caf21bu),s,c);
    root.quat=float4(c*tilt.x-s*tilt.z,s*tilt.w,s*tilt.x+c*tilt.z,c*tilt.w);
    if(legacyTint) root.stamps=asuint(float3(.10,.12,.065));
    return root;
}

bool distributionPixel(float3 pos,out int2 pixel) {
    float4 h=mul(float4(pos,1),vp);
    pixel=0;
    if(h.w<=0 || any(abs(h.xy)>=h.w) || h.z<0 || h.z>h.w) return false;
    int2 size=int2(width,height);
    pixel=min(int2((.5+float2(.5,-.5)*h.xy/h.w)*size),size-1);
    return true;
}

// Intersect a world vertical with a local triangle in the actual GBuffer.
// No extrapolation across sky, unrelated geometry or a depth discontinuity.
bool distributionPlane(int2 pixel,float3 p,float2 xz,out float y) {
    int2 size=int2(width,height);
    float4 a=worldTex.Load(int3(pixel+int2(pixel.x+1<size.x?1:-1,0),0));
    float4 b=worldTex.Load(int3(pixel+int2(0,pixel.y+1<size.y?1:-1),0));
    float3 u=a.xyz-p, v=b.xyz-p;
    float3 n=cross(u,v);
    y=p.y;
    if(a.w<1.5 || b.w<1.5 || max(dot(u,u),dot(v,v))>.25 || abs(n.y)<1e-10)
        return all(abs(p.xz-xz)<.045);
    y+=dot(n.xz,p.xz-xz)/n.y;
    return abs(y-p.y)<.5;
}

// Refine from the immutable world anchor, never from last frame's corrected Y.
// An oblique camera may project an excavated surface well away from its old
// pixel. Probe the projected vertical interval on misses only.
bool distributionSurface(inout Instance root,bool dirty,float radiusM,out bool inView,out bool fringe) {
    inView=false;
    fringe=false;
    float limit=realMask ? max(.1,tolerance+.15) : 1.0;
    float4 h=mul(float4(root.pos,1),vp);
    float4 radius=radiusM*sqrt(vp[0]*vp[0]+vp[1]*vp[1]+vp[2]*vp[2]);
    fringe=h.w+radius.w>0 && all(abs(h.xy)<=h.w+radius.w+radius.xy);
    if(!fringe && any(abs(h.xy)>h.w+2*limit*(abs(vp[1].xy)+abs(vp[1].w)))) return false;
    float3 anchor=root.pos;
    if(!dirty) {
        float3 unused;
        anchor.y=distributionHeight(anchor.xz,unused);
    }
    int2 pixel;
    inView=distributionPixel(anchor,pixel);
    // Keep roots just outside the image. Visible blade tips may project
    // inside even when a patch center is below the lower screen edge.
    // Re-evaluate the mask in that fringe as pending pages become resident.
    if(!inView) return false;
    root.pos.y=anchor.y;
    [loop] for(int probeIndex=0;probeIndex<7;++probeIndex) {
        float3 probe=anchor;
        if(probeIndex>0) {
            probe.y+=float((probeIndex+1)/2)*((probeIndex&1)!=0 ? .3 : -.3)*limit;
            if(!distributionPixel(probe,pixel)) continue;
        }
        float4 p=worldTex.Load(int3(pixel,0));
        if(p.w<1.5 || any(abs(p.xz-anchor.xz)>.65) || abs(p.y-anchor.y)>limit+.25) continue;
        float y;
        if(!distributionPlane(pixel,p.xyz,anchor.xz,y) || abs(y-anchor.y)>limit) continue;
        // Verify the projected solution before accepting a remote plane.
        if(any(abs(p.xz-anchor.xz)>.09) || abs(y-p.y)>.05) {
            if(!distributionPixel(float3(anchor.x,y,anchor.z),pixel)) continue;
            float4 q=worldTex.Load(int3(pixel,0));
            if(q.w<1.5 || any(abs(q.xz-anchor.xz)>.25) || abs(q.y-y)>.13) continue;
            if(!distributionPlane(pixel,q.xyz,anchor.xz,y) || abs(y-anchor.y)>limit) continue;
        }
        root.pos.y=y;
        if(legacyTint) root.stamps=asuint(albedoTex.Load(int3(pixel,0)).rgb);
        return true;
    }
    return false;
}

// VS: each blade's vertices share one packed root offset. Intersect the
// patch tangent first. One coherent world read suffices on planar ground.
// On changed slopes, solve for the actual vertical hit at this blade's XZ.
float3 bladeRoot(Instance patchData,float2 xz) {
    if(voxelMode) return patchData.pos+rotateGrass(patchData.quat,float3(xz.x,0,xz.y));
    float3 n=rotateGrass(patchData.quat,float3(0,1,0));
    float dy=-dot(n.xz,xz)/max(n.y,.01);
    float3 pos=patchData.pos+float3(xz.x,clamp(dy,-.38,.38),xz.y);
    int2 pixel;
    if(!distributionPixel(pos,pixel)) return pos;
    float4 p=worldTex.Load(int3(pixel,0));
    // Reject the whole blade behind the eye, never stretch it over an
    // excavation. Column W of this row-vector perspective VP faces forward.
    float3 reject=eye-4*float3(vp[0].w,vp[1].w,vp[2].w);
    if(p.w<1.5 || any(abs(p.xz-pos.xz)>.65) || abs(p.y-patchData.pos.y)>.63) return reject;
    float y=p.y+dot(n.xz,p.xz-pos.xz)/max(n.y,.01);
    [branch] if(abs(y-pos.y)>.018 || any(abs(p.xz-pos.xz)>.15)) {
        if(!distributionPlane(pixel,p.xyz,pos.xz,y)) return reject;
    }
    if(abs(y-patchData.pos.y)>.38) return reject;
    pos.y=y;
    return pos;
}

// Every jittered root lies inside its chunk's XZ rectangle. Only skip
// retained chunks. Newly seeded chunks still initialize every instance.
bool grassOutsideRange(Chunk chunk) {
    if(voxelMode) return !chunk.identity;
    float edge=16.f*spacing;
    float2 delta=max(abs(eye.xz-(float2(chunk.key)+.5f)*edge)-.5f*edge,0);
    return !(chunk.dirty&1u) && dot(delta,delta)>(rangeM+.01f)*(rangeM+.01f);
}

// Counters 0..7: resident chunks, regenerated chunks, generated candidates,
// retained candidates, projected roots, terrain matches, mask evaluations,
// live instances. Aggregate in shared memory before publishing per group.
// s30 counts all logical instance stores, including refreshes without reseeding.
groupshared uint distributionCounts[5];
[numthreads(256,1,1)]
void Distribute(uint3 groupId : SV_GroupID, uint lane : SV_GroupIndex) {
    Chunk chunk=chunks[groupId.x];
    if(chunk.identity==0) return;
    [branch] if(voxelMode) {
        placeVolume(chunk,groupId.x*256u+lane,lane);
        return;
    }
    [branch] if(grassOutsideRange(chunk)) {
        if(lane==0) {
            InterlockedAdd(stats[0],1);
            InterlockedAdd(stats[3],256);
        }
        return;
    }
    if(lane<5) distributionCounts[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    uint index=groupId.x*256u + lane;
    bool dirty=(chunk.dirty&1u)!=0;
    Instance root;
    [branch] if(dirty) root=distributionSeed(chunk.key,lane);
    else root=instances[index];
    float2 previous=float2(root.pos.y,root.weight);
    bool inside=all(abs(root.pos.xz)<1000.0);
    bool inView=false, matched=false, fringe=false;
    [branch] if(inside) matched=distributionSurface(root,dirty,1.15*bladeScale,inView,fringe);
    if(inView) InterlockedAdd(distributionCounts[0],1);
    if(matched) InterlockedAdd(distributionCounts[1],1);
    // Refresh visible roots even without an edit. Streamed mask pages can
    // arrive at any time. Material sampling is independent, in Generate.
    [branch] if(dirty || (chunk.dirty&16u) || inView || fringe) {
        root.weight=0;
        if(inside && (!inView || matched)) {
            float base=suitability(root.pos);
            float threshold=distributionRandom(root.id,0x602c7f1du);
            // Preserve a single admission lottery across overlapping Grass
            // layers. A positive weight identifies the winning appearance.
            if(!vegetationEdit.padding) root.weight=!onlyMesh && threshold<base ? 1 : 0;
            float up=saturate(rotateGrass(root.quat,float3(0,1,0)).y);
            [loop] for(uint j=0;j<vegetationEdit.padding;j++) {
                threshold-=ruleDensity(ruleBytes*j,root.pos,up,base);
                if(threshold<0) {root.weight=float(j+1); break;}
            }
            InterlockedAdd(distributionCounts[2],1);
        }
        // The entire record is immutable except for projected height,
        // mask weight and material stamps (owned by Generate).
        if(dirty || legacyTint || any(previous!=float2(root.pos.y,root.weight))) {
            if(dirty || legacyTint) instances[index]=root;
            else {
                instances[index].pos.y=root.pos.y;
                instances[index].weight=root.weight;
            }
#ifdef GRASS_TRACE_WRITES
            InterlockedAdd(distributionCounts[4],1);
#endif
        }
    }
    if(root.weight>0) InterlockedAdd(distributionCounts[3],1);
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) {
#ifdef GRASS_TRACE_WRITES
        InterlockedAdd(stats[30],distributionCounts[4]);
#endif
        InterlockedAdd(stats[0],1);
        if(dirty) InterlockedAdd(stats[1],1);
        InterlockedAdd(stats[dirty?2:3],256);
    }
    if(lane<4) InterlockedAdd(stats[4+lane],distributionCounts[lane]);
}
