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
BladeVertex grassVertex(float4 orientation,uint rootXZ,float3 offset,float3 rgb,float height) {
    float3 v=rotateGrass(orientation,offset);
    uint4 rgba=uint4(saturate(float4(rgb,height))*255.f+.5f);
    BladeVertex result;
    result.xy=bladeHalf2(v.xy);
    result.z=f32tof16(v.z);
    result.rootXZ=rootXZ;
    result.color=rgba.r | (rgba.g<<8u) | (rgba.b<<16u) | (rgba.a<<24u);
    return result;
}

void emitGrassBlade(Instance plant,uint address,uint lod,uint ordinal,float2 shift,float widening) {
    // All shape attributes are functions of (patch ID, ordinal). LOD only
    // changes the number of segments, ribbon width and prefix length.
    uint seed=distributionMix(plant.id+ordinal*0x9e3779b9u);
    uint rootXZ=bladeHalf2(bladeFootprint(shift,ordinal,seed));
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

    BladeVertex left=grassVertex(plant.quat,rootXZ,foot-side*halfWidth,leaf*.42f,0);
    BladeVertex right=grassVertex(plant.quat,rootXZ,foot+side*halfWidth,leaf*.42f,0);
    // Two, one or zero quads followed by one tapered tip: 15/9/3 vertices.
    [unroll] for(uint j=1;j<=2;++j) {
        if(j+lod<3u) {
            float t=float(j)/float(3u-lod);
            float u=1.f-t;
            float3 center=foot+a*(1.f-u*u*u)+b*(t*t*(3.f-2.f*t))+d*(t*t*t);
            float3 span=(side+forward*(twist*t))*(halfWidth*(1.f-.5f*t-.4f*t*t));
            float3 rgb=leaf*(.42f+.72f*t);
            BladeVertex nextLeft=grassVertex(plant.quat,rootXZ,center-span,rgb,t);
            BladeVertex nextRight=grassVertex(plant.quat,rootXZ,center+span,rgb,t);
            geometry[address]=left;
            geometry[address+1]=right;
            geometry[address+2]=nextLeft;
            geometry[address+3]=nextLeft;
            geometry[address+4]=right;
            geometry[address+5]=nextRight;
            address+=6;
            left=nextLeft;
            right=nextRight;
        }
    }
    geometry[address]=left;
    geometry[address+1]=right;
    geometry[address+2]=grassVertex(plant.quat,rootXZ,tip,leaf*float3(1.34f,1.14f,1.f),1);
}

[numthreads(256,1,1)]
void Generate(uint3 groupId : SV_GroupID,uint lane : SV_GroupIndex) {
    Chunk chunk=chunks[groupId.x];
    if(!chunk.identity) return;
    if(lane<3) {
        uint visible=feedback[4*groupId.x+1+lane];
        if(visible) InterlockedAdd(stats[chunk.slot[lane]==0xffffffffu ? 22u : 23u],visible);
    }
    [branch] if(!(chunk.dirty&14u)) return;
    // Mask and surface updates may reactivate a currently invisible patch.
    Instance plant=instances[groupId.x*256u+lane];
    float2 shift=float2(distributionRandom(plant.id,0x4470ef69u),
                        distributionRandom(plant.id,0xe13114d9u));
    [unroll] for(uint lod=0;lod<3;++lod) {
        uint slot=chunk.slot[lod];
        [branch] if((chunk.dirty&(2u<<lod)) && slot!=0xffffffffu) {
            uint address=vertexBase[lod]+(slot*256u+lane)*vertexCount[lod];
            uint perBlade=15u-6u*lod;
            // Redistribute projected area over the smaller prefix, limiting
            // the maximum width of distant silhouettes.
            float widening=clamp(float(bladeCount.x)/float(max(1u,bladeCount[lod])),1.f,6.6f);
            [loop] for(uint i=0;i<bladeCount[lod];++i) {
                emitGrassBlade(plant,address+i*perBlade,lod,i,shift,widening);
            }
            if(lane==0) {
                InterlockedAdd(stats[16+lod],1);
                InterlockedAdd(stats[19+lod],256u*vertexCount[lod]);
            }
        }
    }
}
