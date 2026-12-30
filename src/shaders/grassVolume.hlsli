// Sample the same positive halo and iso value as the native L0 mesher.
// The page address is ephemeral. Only world lattice coordinates feed RNG.
// The same 16-byte instance field stores a legacy height quaternion or
// the voxel surface normal and original exterior density. Never derive
// eligibility from an asset transform.
float3 surfaceNormal(Instance r) {
    return voxelMode ? r.quat.xyz : rotateGrass(r.quat,float3(0,1,0));
}
float4 volumeTilt(float3 n) {
    return n.y<-.999999 ? float4(1,0,0,0) : normalize(float4(n.z,0,-n.x,1+n.y));
}
float3 alignedNormal(float3 n,float factor) {
    // Interpolate angles, including a deterministic arc at the south pole.
    if(factor>=1) return n;
    if(factor<=0) return float3(0,1,0);
    float2 dir=dot(n.xz,n.xz)<1.e-10 ? float2(0,1) : normalize(n.xz);
    float s,c;
    sincos(factor*acos(clamp(n.y,-1.,1.)),s,c);
    return float3(dir.x*s,c,dir.y*s);
}
float4 volumeSlice(uint addr,uint du,uint dv) {
    return float4(heights.Load(addr),heights.Load(addr+du),
                  heights.Load(addr+dv),heights.Load(addr+du+dv));
}
float bilinearDensity(float4 taps,float2 uv) {
    float2 v=lerp(taps.xy,taps.zw,uv.y);
    return lerp(v.x,v.y,uv.x);
}
uint volumeHash(uint3 q) {
    return distributionMix(distributionMix(q.x)^distributionMix(q.y+0x171295edu)^distributionMix(q.z+0x56a49c5du));
}

// Sweep all three axes. Each interval between adjacent planes is linear
// along the ray even for saturated density, tangencies and CSG cuts.
// Use a fixed hash lottery per lane when several surfaces share its budget.
Instance volumeRoot(Chunk chunk,uint lane,out uint crossings,out uint accepted) {
    uint3 key=uint3(chunk.key.x,chunk.y,chunk.key.y);
    uint3 page=key/subdivisions;
    float edge=32./subdivisions;
    uint3 sub=key%subdivisions;
    float3 lower=float3(sub)*edge;
    Instance root=(Instance)0;
    root.weight=-1;
    uint best=0xffffffffu;
    crossings=accepted=0;
    [loop] for(uint axis=0;axis<3;axis++) {
        // Tangent coordinates (u,v) are XZ, YZ and XY respectively.
        uint3 stride=axis==0 ? uint3(4,132,4356) :
                     axis==1 ? uint3(4356,132,4) : uint3(4,4356,132);
        float3 corner=axis==0 ? lower.xzy : axis==1 ? lower.yzx : lower.xyz;
        uint2 tiles=axis==0 ? key.xz : axis==1 ? key.yz : key.xy;
        uint2 cell=16*tiles+uint2(lane&15u,lane>>4);
        uint seed=volumeHash(uint3(cell,axis));
        float2 uv=corner.xy+(float2(lane&15u,lane>>4)+.06+.88*float2(
            distributionRandom(seed,0x134ab36fu),distributionRandom(seed,0x91c76083u)))*(edge/16);
        uint2 ij=min(uint2(uv),31u);
        float2 f=uv-ij;
        uint split=axis==0 ? sub.y : axis==1 ? sub.x : sub.z;
        float boundary=(split+1)*edge;
        uint begin=uint(corner.z),end=min(32u,uint(ceil(boundary)));
        uint addr=143748u*chunk.pageSlot+ij.x*stride.x+ij.y*stride.y+begin*stride.z;
        float4 a=volumeSlice(addr,stride.x,stride.y);
        float da=bilinearDensity(a,f);
        [loop] for(uint k=begin;k<end;k++) {
            addr+=stride.z;
            float4 b=volumeSlice(addr,stride.x,stride.y);
            float db=bilinearDensity(b,f);
            [branch] if((da>127.)!=(db>127.)) {
                float t=saturate((127.-da)/(db-da));
                float depth=k+t;
                // An exact endpoint belongs to the crossing interval.
                // A fractional split within an interval belongs to its upper subcube.
                if((k>=corner.z || depth>=corner.z) &&
                   (k+1<=boundary || depth<boundary)) {
                    crossings++;
                    float4 v=lerp(a,b,t);
                    float3 g=float3(lerp(v.y-v.x,v.w-v.z,f.y),lerp(v.z-v.x,v.w-v.y,f.x),db-da);
                    // The mesher classifies rho>127 as solid. Differentiate the
                    // trilinear interpolant at the hit and point toward air.
                    float3 n=-(axis==0 ? g.xzy : axis==1 ? g.zxy : g);
                    float3 w=abs(n);
                    uint owner=w.y>=max(w.x,w.z) ? 0 : w.x>=w.z ? 1 : 2;
                    if(owner==axis) {
                        accepted++;
                        uint levelIndex=(axis==0 ? page.y : axis==1 ? page.x : page.z)*32+k;
                        uint id=distributionMix(seed^distributionMix(levelIndex+0x9e3779b9u));
                        uint priority=distributionMix(id^0x35238191u);
                        if(root.weight<0 || priority<best) {
                            best=priority;
                            root.weight=0;
                            root.id=id;
                            float3 q=float3(uv,depth);
                            root.pos=volumeMin+(float3(page*32)+(axis==0 ? q.xzy : axis==1 ? q.zxy : q))*(pagePitch/32.);
                            root.quat=float4(normalize(n),0);
                        }
                    }
                }
            }
            a=b;
            da=db;
        }
    }
    [branch] if(root.weight>=0) root.quat.w=originalExterior(root.pos);
    return root;
}

groupshared uint volumeTotals[5];
void placeVolume(Chunk chunk,uint index,uint lane) {
    bool generate=(chunk.dirty&1u)!=0;
    // The sign of weight records a miss independently of admission.
    uint crossings=0,accepted=0;
    Instance plant;
    [branch] if(generate) plant=volumeRoot(chunk,lane,crossings,accepted);
    else plant=instances[index];
    bool update=generate || (chunk.dirty&16u);
    if(update && plant.weight>=0) {
        float threshold=distributionRandom(plant.id,0x602c7f1du);
        float3 outward=surfaceNormal(plant);
        plant.weight=(!vegetationEdit.padding && !onlyMesh &&
                      eligibleSurface(float4(0,1,-1.e30,1.e30),plant.pos,outward)) ? 1 : 0;
        [loop] for(uint j=0;j<vegetationEdit.padding;j++) {
            threshold-=ruleDensity(ruleBytes*j,plant.pos,outward,plant.quat.w);
            if(threshold<0) { plant.weight=float(j+1); break; }
        }
    }
#ifdef GRASS_TRACE_WRITES
    if(plant.weight>0 && signedUp(surfaceNormal(plant))<0) InterlockedAdd(stats[39],1);
#ifdef GRASS_AUDIT
    // Opt-in whole-cache digest. It is independent of physical indices,
    // draw order, occlusion, camera jitter and the age of demand feedback.
    if(plant.weight>=0) {
        uint h=distributionMix(plant.id^volumeHash(asuint(plant.pos)));
        uint a=distributionMix(h^volumeHash(asuint(surfaceNormal(plant)))^asuint(plant.weight));
        InterlockedAdd(stats[36],1);
        InterlockedXor(stats[37],h);
        InterlockedAdd(stats[38],a);
        if(all(abs(plant.pos-float3(-113.5,36.7,18))<2.5)) {
            InterlockedAdd(stats[40],1);
            if(signedUp(surfaceNormal(plant))>0) InterlockedAdd(stats[41],1);
            if(signedUp(surfaceNormal(plant))<0) InterlockedAdd(stats[42],1);
        }
        uint meshHash=h;
        [loop] for(uint m=0;m<meshRules;++m) {
            float d=ruleDensity(ruleBytes*(vegetationEdit.padding+m),plant.pos,surfaceNormal(plant),plant.quat.w);
            meshHash=distributionMix(meshHash^asuint(d));
        }
        InterlockedAdd(stats[43],meshHash);
    }
#else
    // Unordered reduction over the same world box before admission, independent
    // of view, LOD, slot and draw order. No additional readback or fence.
    if(plant.weight>=0 && all(abs(plant.pos-float3(-105,30,20))<6.)) {
        uint h=distributionMix(plant.id ^ volumeHash(asuint(plant.pos)));
        InterlockedAdd(stats[36],1);
        InterlockedXor(stats[37],h);
        InterlockedAdd(stats[38],distributionMix(h^asuint(volumeTilt(surfaceNormal(plant)).w)));
    }
#endif
#endif
    if(generate) instances[index]=plant;
    else if(update) instances[index].weight=plant.weight;
    if(lane<5) volumeTotals[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    if(crossings) InterlockedAdd(volumeTotals[0],crossings);
    if(accepted) InterlockedAdd(volumeTotals[1],accepted);
    if(plant.weight>=0) InterlockedAdd(volumeTotals[2],1);
    if(plant.weight>0) InterlockedAdd(volumeTotals[3],1);
    if(generate && plant.weight>=0) InterlockedAdd(volumeTotals[4],1);
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) {
        InterlockedAdd(stats[0],1);
        if(generate) InterlockedAdd(stats[1],1);
        InterlockedAdd(stats[generate?2:3],256);
        if(update) InterlockedAdd(stats[30],256);
        InterlockedAdd(stats[31],volumeTotals[4]);
    }
    if(lane<4) InterlockedAdd(stats[4+lane],volumeTotals[lane]);
}
