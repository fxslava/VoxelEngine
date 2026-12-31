uint bladeHalf2(float2 v) {
    return f32tof16(v.x) | (f32tof16(v.y)<<16u);
}

// A translated, jittered R2 sequence gives the first two or three samples
// broad separation as well as an even footprint for the longer prefixes.
// Map the square to a disk without tying blade headings to the patch center.
float2 bladeFootprint(float2 shift,uint ordinal,uint seed) {
    float2 jitter=float2(distributionRandom(seed,0x2938be69u),
                         distributionRandom(seed,0x56abc5a1u))-.5f;
    float2 p=2.f*frac(shift+float(ordinal)*float2(.75487767f,.56984029f)+.08f*jitter)-1.f;
    float2 disk=p*sqrt(1.f-.5f*p.yx*p.yx);
    // Leave room for half-precision rounding at the outer edge.
    return disk*(patchRadius*.999f);
}

// The root is horizontal in world space. Only the local ribbon rotates with
// the patch. The VS resamples each root against the current terrain surface.
BladeVertex grassVertex(float4 orientation,uint rootXZ,uint albedo,float3 offset,float3 rgb,float height) {
    float3 v=voxelMode ? offset : rotateGrass(orientation,offset);
    uint4 rgba=uint4(saturate(float4(rgb,height))*255.f+.5f);
    BladeVertex result;
    result.xy=bladeHalf2(v.xy);
    result.z=f32tof16(v.z)|albedo;
    result.rootXZ=rootXZ;
    result.color=rgba.r | (rgba.g<<8u) | (rgba.b<<16u) | (rgba.a<<24u);
    return result;
}

// Grass keeps its original physical distance bands, even when the terrain
// adds finer levels. Only the table code shifts, never the retry stamp.
float grassMaterialLevel(float3 pos) {
    float pitch=w6Grid.w*float(1u<<terrainRefinement);
    return clamp(log2(max(distance(eye,pos)/(pitch*170.),1.)),0.,7.);
}

// Read the same trilinear footprint as deferred lighting. Missing taps
// simply leave the coarse field in control. No feedback or page admission.
bool refineRoot(float3 pos,inout float3 rgb,out float covered) {
    covered=0;
    float level=grassMaterialLevel(pos);
    uint lod=uint(level)+terrainRefinement;
    W6Material fine,coarse;
    if(!w6Filter(pos,lod,fine)) return false;
    float f=frac(level);
    float3 value=fine.color.rgb;
#ifdef GRASS_AUDIT
    covered=fine.coated;
#endif
    if(f>0) {
        if(!w6Filter(pos,lod+1,coarse)) return false;
        value=lerp(value,coarse.color.rgb,smoothstep(0,1,f));
#ifdef GRASS_AUDIT
        covered=lerp(covered,coarse.coated,smoothstep(0,1,f));
#endif
    }
    rgb=lerp(rgb,value,materialRefinement);
    return true;
}

// The surface field follows the original world lattice even outside the
// viewport. A projected hit can refine its height after local sculpting.
uint bakeGrassRoot(Instance plant,uint rootXZ,uint old,inout uint3 samples,
                   inout bool pending,inout bool blending) {
    float2 xz=f16tof32(uint2(rootXZ,rootXZ>>16)&65535u);
    float3 pos=bladeRoot(plant,xz);
    bool rejected=any(abs(pos-plant.pos)>.65);
    if(rejected) {
        float3 n=surfaceNormal(plant);
        pos=plant.pos+float3(xz.x,clamp(-dot(n.xz,xz)/max(n.y,.01),-.38,.38),xz.y);
    }
    bool missing,attached;
    float coverage,dy;
    float3 rgb=colorSample(pos,coverage,dy,missing,attached);
    pending=pending || missing;
    // Keep Generate identical with and without CSV output. On the RTX 5070
    // the counter-free variant failed at DX12 pipeline creation.
    int2 pixel;
    if(!distributionPixel(pos,pixel)) InterlockedAdd(stats[attached ? 32 : 33],1);
    if(!attached) rgb=sceneFallback;
    [branch] if(albedoEdit.buckets) {
        float4 edit=correction(albedoEdit,pos,0);
        rgb=lerp(rgb,edit.rgb,edit.a);
    }
    bool refined=false;
    [branch] if(materialRefinement>0 && w6Grid.w>0 && !rejected) {
        float covered;
        refined=refineRoot(pos,rgb,covered);
#ifdef GRASS_AUDIT
        if(refined && covered>0) InterlockedAdd(stats[44],1);
#endif
        pending=pending || !refined;
        if(!refined) InterlockedAdd(stats[35],1);
    }
    if(refined) samples.x++;
    else if(attached) samples.y++;
    else samples.z++;

    // A cached color moves by at most one gamma-space code per refresh.
    // It never snaps to a newly published page or an eviction placeholder.
    int3 target=int3(sqrt(saturate(rgb))*31.f+.5f);
    if(old&0x80000000u) {
        int3 current=int3((old>>uint3(16,21,26))&31u);
        int3 delta=target-current;
        blending=blending || any(abs(delta)>1);
        target=current+clamp(delta,-1,1);
    }
    uint3 code=uint3(target);
    return 0x80000000u | (code.x<<16) | (code.y<<21) | (code.z<<26);
}

void emitGrassBlade(Instance plant,uint address,uint lod,uint seed,uint rootXZ,uint albedo,float widening) {
    // All shape attributes are functions of (patch ID, ordinal). LOD only
    // changes the number of segments, ribbon width and prefix length.
    float size=distributionRandom(seed,0x38d08967u);
    float hue=distributionRandom(seed,0xe721ab19u);
    float bend=distributionRandom(seed,0xac2f11fdu);
    float lean=distributionRandom(seed,0xba21040du);
    float twist=distributionRandom(seed,0x911adc45u)-.5f;
    float lengthM=.26f+.31f*size;
    float halfWidth=(.005f+.004f*distributionRandom(seed,0x839d3207u))*widening;
    float s,c;
    sincos(6.28318531f*distributionRandom(seed,0x6987c1d3u),s,c);
    float3 side=float3(c,0,s);
    float3 forward=float3(-s,0,c);
    const float3 up=float3(0,1,0);

    // Cubic Bezier with independently inclined base and bending tip.
    // The control polygon bounds the arc length to 0.57 m. Including the
    // embedded foot and maximum half-width the offset stays below 0.66 m.
    float3 foot=-.012f*up;
    float tilt=lean*.45f-.09f;
    float3 a=normalize(up+tilt*forward)*(lengthM/3.f);
    float3 b=normalize(up+(tilt+.45f*bend)*forward+.17f*twist*side)*(lengthM/3.f);
    float3 d=normalize((1.f-.91f*bend)*up+(.22f+tilt+bend)*forward+.4f*twist*side)*(lengthM/3.f);
    float3 tip=foot+a+b+d;
    float3 leaf=lerp(float3(.018f,.098f,.022f),float3(.073f,.187f,.031f),hue);
    leaf*=.78f+.36f*distributionRandom(seed,0x4fe50c29u);

    BladeVertex left=grassVertex(plant.quat,rootXZ,albedo,foot-side*halfWidth,leaf*.42f,0);
    BladeVertex right=grassVertex(plant.quat,rootXZ,albedo,foot+side*halfWidth,leaf*.42f,0);
    // Two, one or zero quads followed by one tapered tip: 15/9/3 vertices.
    [unroll] for(uint j=1;j<=2;++j) {
        if(j+lod<3u) {
            float t=float(j)/float(3u-lod);
            float u=1.f-t;
            float3 center=foot+a*(1.f-u*u*u)+b*(t*t*(3.f-2.f*t))+d*(t*t*t);
            float3 span=(side+forward*(twist*t))*(halfWidth*(1.f-.5f*t-.4f*t*t));
            float3 rgb=leaf*(.42f+.72f*t);
            BladeVertex nextLeft=grassVertex(plant.quat,rootXZ,albedo,center-span,rgb,t);
            BladeVertex nextRight=grassVertex(plant.quat,rootXZ,albedo,center+span,rgb,t);
            geometry[address]=left;
            geometry[address+1]=right;
            if(!indexedDraw) {
                geometry[address+2]=nextLeft;
                geometry[address+3]=nextLeft;
                geometry[address+4]=right;
                geometry[address+5]=nextRight;
            }
            address+=indexedDraw ? 2 : 6;
            left=nextLeft;
            right=nextRight;
        }
    }
    geometry[address]=left;
    geometry[address+1]=right;
    geometry[address+2]=grassVertex(plant.quat,rootXZ,albedo,tip,leaf*float3(1.34f,1.14f,1.f),1);
}

[numthreads(256,1,1)]
void Generate(uint3 groupId : SV_GroupID,uint lane : SV_GroupIndex) {
    Chunk chunk=chunks[groupId.x];
    if(!chunk.identity) return;
    // No ready slot means no candidate in this chunk can consume a sample.
    // Preserve visibility demand while bypassing every material lane.
    if(all(chunk.slot==~0u)) {
        if(lane<3) {
            uint demand=feedback[4*groupId.x+1+lane]&0x7fffffffu;
            if(demand) InterlockedAdd(stats[22],demand);
        }
        return;
    }
    if(lane<3) {
        uint visible=feedback[4*groupId.x+1+lane]&0x7fffffffu;
        if(visible) InterlockedAdd(stats[chunk.slot[lane]==0xffffffffu ? 22u : 23u],visible);
    }
    uint index=groupId.x*256u+lane;
    bool useMaterial=legacyTint==0 && displayMode>=3;
    // Cold geometry covers every candidate, but only visible roots need
    // material. Consume their existing visibility votes, not the mask store.
    uint draw=3;
    [branch] if(useMaterial) {
        [unroll] for(uint l=0;l<3;++l) {
            if(chunk.slot[l]!=~0u && (bits[l*bitWords+(index>>5)]&(1u<<(lane&31)))) draw=l;
        }
    }
    if(!(chunk.dirty&14u) && draw==3) return;
    Instance plant=instances[index];
    float2 shift=float2(distributionRandom(plant.id,0x4470ef69u),
                        distributionRandom(plant.id,0xe13114d9u));
    [loop] for(uint lod=0;lod<3;++lod) {
        uint slot=chunk.slot[lod];
        bool generate=(chunk.dirty&(2u<<lod))!=0;
        if(slot==~0u || (!generate && lod!=draw)) continue;

        // A separate stamp per patch/LOD reuses the old float3 tint field.
        // Retry incomplete footprints after publication. A zero stamp
        // means the color has not yet converged or has never been sampled.
        uint ready=0,waiting=0;
        uint previous=generate ? 0 : plant.stamps[lod];
        bool bake=(draw==lod);
        [branch] if(bake) {
            uint band=1;
            if(w6Grid.w>0 && materialRefinement>0) band+=uint(round(grassMaterialLevel(plant.pos)*4));
            ready=(((materialRevision+chunk.reserved)<<8)&0x00ffff00u) | band;
            waiting=ready | ((1u+materialPublication%255u)<<24);
            if(previous==ready || previous==waiting) {
                InterlockedAdd(stats[previous==ready ? 28 : 29],1);
                continue;
            }
        }
        uint address=vertexBase[lod]+(slot*256u+lane)*vertexCount[lod];
        uint perBlade=indexedDraw ? 7u-2u*lod : 15u-6u*lod;
        float widening=clamp(float(bladeCount.x)/float(max(1u,bladeCount[lod])),1.f,6.6f);
        uint3 samples=0;
        bool pending=false,blending=false;
        [loop] for(uint i=0;i<bladeCount[lod];++i) {
            uint a=address+i*perBlade;
            uint seed=distributionMix(plant.id+i*0x9e3779b9u);
            uint rootXZ=bladeHalf2(bladeFootprint(shift,i,seed));
            uint albedo=0;
            uint old=0;
            [branch] if(!generate) old=geometry[a].z&0xffff0000u;
            [branch] if(bake) albedo=bakeGrassRoot(plant,rootXZ,old,samples,pending,blending);
            [branch] if(generate) {
                emitGrassBlade(plant,a,lod,seed,rootXZ,albedo,widening);
            } else {
                // Keep blade shape, footprint and intrinsic color intact.
                if(old==albedo) continue;
                [loop] for(uint j=0;j<perBlade;++j)
                    geometry[a+j].z=(geometry[a+j].z&65535u)|albedo;
            }
        }
        if(generate && lane==0) {
            InterlockedAdd(stats[16+lod],1);
            InterlockedAdd(stats[19+lod],256u*vertexCount[lod]);
        }
        if(!legacyTint) {
            uint stamp=blending ? 0 : (pending ? waiting : ready);
            if(blending) InterlockedAdd(stats[34],1);
            if(lod==0) plant.stamps.x=stamp;
            else if(lod==1) plant.stamps.y=stamp;
            else plant.stamps.z=stamp;
            instances[index].stamps=plant.stamps;
        }
        if(bake) {
            // Refined, colormap-only, scene fallback blades; refresh-only
            // patches. Counters 28 and 29 count ready and pending reuses.
            InterlockedAdd(stats[24],samples.x);
            InterlockedAdd(stats[25],samples.y);
            InterlockedAdd(stats[26],samples.z);
            if(!generate) InterlockedAdd(stats[27],1);
        }
    }
}
