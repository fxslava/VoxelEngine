// Descriptor indices and constants travel together. Only the final two
// selections dereference any PBR resources, even for a mixed wave.
struct ScanPreset {
    uint3 maps;
    float3 tint;
    float metres;
};

// @node id="Material.Preset" name="Scan Preset" category="Material" domain="Material"
// @input pigment editor="pbr.pigment"
// @input relief editor="pbr.relief"
// @input arm editor="pbr.arm"
// @input tint editor="color" default="1,1,1"
// @input metres editor="tileWidth" default=2 min=0.01 max=100
ScanPreset sgPreset(TextureIndex pigment,TextureIndex relief,TextureIndex arm,float3 tint,float metres) {
    ScanPreset item={uint3(pigment,relief,arm),tint,metres};
    return item;
}

// @node id="Terrain.SpatialPair" name="Spatial Material Pair" category="Terrain" domain="Material"
// @doc "Read the two strongest material IDs from the categorical XZ map. Paint channels bias the first and second choices."
// @input p semantic="WorldPosition"
// @input coverage semantic="VoxelMask"
// @input origin default="-1000,-1000"
// @input span default="2000,2000"
// @input paintBias default=0.3 min=0 max=1
void sgPair(Texture2D families,float3 p,float4 coverage,float2 origin,float2 span,float paintBias,
            ScanPreset a,ScanPreset b,ScanPreset c,ScanPreset d,ScanPreset e,ScanPreset f,ScanPreset g,ScanPreset h,
            out ScanPreset first,out ScanPreset second,out float4 weights) {
    uint w,hh;
    families.GetDimensions(w,hh);
    float2 q=saturate((p.xz-origin)/max(.001,span))*float2(w,hh)-.5;
    float2 t=frac(q);
    float score[8]={0,0,0,0,0,0,0,0};
    // Filter mass, never IDs. A discrete tie has a stable lower-ID winner.
    [unroll] for(int i=0;i<4;++i) {
        int2 delta=int2(i&1,i>>1);
        int2 cell=clamp(int2(floor(q))+delta,0,int2(w,hh)-1);
        float3 sampleValue=families.Load(int3(cell,0)).rgb;
        uint2 ids=min(7u,uint2(round(sampleValue.xy*255)));
        float2 xy=lerp(1-t,t,float2(delta));
        score[ids.x]+=xy.x*xy.y*(1.-sampleValue.z);
        score[ids.y]+=xy.x*xy.y*sampleValue.z;
    }
    uint i0=0,i1=1;
    [unroll] for(uint j=1;j<8;j++) if(score[j]>score[i0]) i0=j;
    i1=i0==0?1:0;
    [unroll] for(uint k=0;k<8;k++) if(k!=i0 && score[k]>score[i1]) i1=k;
    ScanPreset presets[8]={a,b,c,d,e,f,g,h};
    first=presets[i0];
    second=presets[i1];
    float2 mass=float2(score[i0],score[i1]);
    float2 preferred=mass/max(.00001,mass.x+mass.y);
    float2 painted=coverage.xy/max(.00001,coverage.x+coverage.y);
    // Explicit zero eligibility always wins over height or inferred color.
    weights=float4(lerp(preferred,painted,saturate(paintBias))*step(1.e-6,coverage.xy),0,0);
}

// @node id="Material.ResolvePreset" name="Resolve Scan" category="Material" domain="Material"
// @input factors default="0.29,1,3.41" min=0.001 max=20
void sgResolvePreset(ScanPreset item,float3 factors,
                     out Texture2D pigment,out Texture2D relief,out Texture2D arm,
                     out float3 tint,out float micro,out float medium,out float macro) {
    pigment=Textures[NonUniformResourceIndex(item.maps.x)];
    relief=Textures[NonUniformResourceIndex(item.maps.y)];
    arm=Textures[NonUniformResourceIndex(item.maps.z)];
    tint=item.tint;
    float3 sizes=item.metres*factors;
    micro=sizes.x; medium=sizes.y; macro=sizes.z;
}
