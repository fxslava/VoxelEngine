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

Instance distributionSeed(int2 chunkKey, uint lane) {
    int2 cell=chunkKey*16 + int2(lane&15u,lane>>4);
    Instance root=(Instance)0;
    // Signed absolute 16-bit cells are unique over Mountain for spacing
    // above 3.1 cm. The finalizer is a permutation of unsigned 32-bit IDs.
    root.id=distributionMix((uint(cell.x)&65535u) | (uint(cell.y)<<16));
    float2 jitter=float2(distributionRandom(root.id,0x134ab36fu),
                         distributionRandom(root.id,0x91c76083u));
    root.pos.xz=(float2(cell)+.06 + .88*jitter)*spacing;

    const float invPitch=4096.0/2000.0;
    float2 q=clamp((root.pos.xz+1000)*invPitch,0,4096);
    uint2 baseCell=min(uint2(q),4095u);
    float2 f=q-float2(baseCell);
    uint address=4u*(baseCell.x+4097u*baseCell.y);
    float2 north=asfloat(heights.Load2(address));
    float2 south=asfloat(heights.Load2(address+4097u*4u));
    float2 lineHeights=lerp(north,south,f.y);
    root.pos.y=lerp(lineHeights.x,lineHeights.y,f.x);
    float dhx=lineHeights.y-lineHeights.x;
    float dhz=lerp(south.x-north.x,south.y-north.y,f.x);
    float3 N=normalize(float3(-dhx*invPitch,1,-dhz*invPitch));
    // Shortest arc from +Y, then compose a local yaw. Quaternion order xyzw.
    float4 tilt=normalize(float4(N.z,0,-N.x,1+N.y));
    float s,c;
    sincos(3.14159265*distributionRandom(root.id,0x38caf21bu),s,c);
    root.quat=float4(c*tilt.x-s*tilt.z,s*tilt.w,s*tilt.x+c*tilt.z,c*tilt.w);
    root.tint=float3(.10,.12,.065);
    return root;
}

// Refine vertical placement against the currently drawn terrain. A local
// tangent-plane intersection avoids changing XZ or snapping to pixel centers.
// Ignore unrelated hits across silhouettes and missing terrain.
bool distributionSurface(inout Instance root, out bool inView) {
    float4 clip=mul(float4(root.pos,1),vp);
    inView=clip.w>0 && all(abs(clip.xy)<clip.w) && clip.z>=0 && clip.z<=clip.w;
    if(!inView) return false;
    int2 size=int2(width,height);
    int2 pixel=min(int2((.5+float2(.5,-.5)*clip.xy/clip.w)*size),size-1);
    float4 p=worldTex.Load(int3(pixel,0));
    if(p.w<1.5 || any(abs(p.xz-root.pos.xz)>1.0) || abs(p.y-root.pos.y)>1.0) return false;
    float4 a=worldTex.Load(int3(pixel+int2(pixel.x+1<size.x?1:-1,0),0));
    float4 b=worldTex.Load(int3(pixel+int2(0,pixel.y+1<size.y?1:-1),0));
    float3 u=a.xyz-p.xyz, v=b.xyz-p.xyz;
    float3 n=cross(u,v);
    float y=p.y;
    if(a.w>1.5 && b.w>1.5 && max(dot(u,u),dot(v,v))<.25 && abs(n.y)>1e-10) {
        float dy=dot(n.xz,p.xz-root.pos.xz)/n.y;
        if(abs(dy)>.5) return false;
        y+=dy;
    } else if(any(abs(p.xz-root.pos.xz)>.12)) return false;
    root.pos.y=y;
    root.tint=albedoTex.Load(int3(pixel,0)).rgb;
    return true;
}

// Counters 0..7: resident chunks, regenerated chunks, generated candidates,
// retained candidates, projected roots, terrain matches, mask evaluations,
// live instances. Aggregate in shared memory before publishing per group.
groupshared uint distributionCounts[4];
[numthreads(256,1,1)]
void Distribute(uint3 groupId : SV_GroupID, uint lane : SV_GroupIndex) {
    Chunk chunk=chunks[groupId.x];
    if(chunk.identity==0) return;
    if(lane<4) distributionCounts[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    uint index=groupId.x*256u + lane;
    bool dirty=(chunk.dirty&1u)!=0;
    Instance root;
    [branch] if(dirty) root=distributionSeed(chunk.key,lane);
    else root=instances[index];
    bool inside=all(abs(root.pos.xz)<1000.0);
    bool inView=false, matched=false;
    [branch] if(inside) matched=distributionSurface(root,inView);
    if(inView) InterlockedAdd(distributionCounts[0],1);
    if(matched) InterlockedAdd(distributionCounts[1],1);
    // Refresh visible roots even without an edit. Streamed mask pages can
    // arrive at any time and the base material can change independently.
    [branch] if(dirty || inView) {
        root.weight=0;
        if(inside && (!inView || matched || realMask==0)) {
            float weight=saturate(sampleMask(root.pos));
            if(realMask==0 || distributionRandom(root.id,0x602c7f1du)<weight)
                root.weight=weight;
            InterlockedAdd(distributionCounts[2],1);
        }
        instances[index]=root;
    }
    if(root.weight>0) InterlockedAdd(distributionCounts[3],1);
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) {
        InterlockedAdd(stats[0],1);
        if(dirty) InterlockedAdd(stats[1],1);
        InterlockedAdd(stats[dirty?2:3],256);
    }
    if(lane<4) InterlockedAdd(stats[4+lane],distributionCounts[lane]);
}
