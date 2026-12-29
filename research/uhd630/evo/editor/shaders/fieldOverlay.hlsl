cbuffer FieldParams : register(b3) {
    float3 origin;
    float pitch;
    uint worldIndex, tableIndex, atlasIndex, tableMask;
    uint displayMode, interpolateCells, channels, columns;
    float opacity;
    uint sectionAxis;
    float plane;
    uint flags; // bit 0 isolate, bit 1 blend by coverage, bit 2 solid section, bit 3 scalar underlay
    float4 fallback;
    float4 eye, forward, right, up;
    float4 boxLo,boxHi;
};
Texture2D<float4> Images[] : register(t0, space0);
ByteAddressBuffer Tables[] : register(t0, space1);
struct PSInput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD;
};
PSInput VSMain(uint id : SV_VertexID) {
    PSInput output;
    output.uv=float2((id<<1)&2,id&2);
    output.position=float4(output.uv*float2(2,-2)+float2(-1,1),0,1);
    return output;
}

float4 cell(int3 coord) {
    // Arithmetic right shift floors signed coordinates across the origin.
    int3 key=coord>>2;
    uint h=asuint(key.x)*73856093u ^ asuint(key.y)*19349663u ^ asuint(key.z)*83492791u;
    h=(h^(h>>16))&tableMask;
    [loop] for(uint probe=0;probe<=tableMask;++probe) {
        uint4 row=Tables[tableIndex].Load4(32*h);
        if(row.w==0xffffffffu) break;
        if(all(asint(row.xyz)==key)) {
            if(row.w==0xfffffffeu) return asfloat(Tables[tableIndex].Load4(32*h+16));
            uint3 local=asuint(coord)&3;
            uint2 texel=uint2(4*(row.w%columns)+local.x,16*(row.w/columns)+4*local.y+local.z);
            float4 value=Images[atlasIndex].Load(int3(texel,0));
            if(channels==1) return float4(value.x,0,0,0);
            if(channels==2) return float4(value.xy,0,0);
            return value;
        }
        h=(h+1)&tableMask;
    }
    return fallback;
}

float4 sampleField(float3 grid) {
    if(!interpolateCells) return cell(int3(floor(grid)));
    // No hardware interpolation across atlas tiles. Fetch independently
    // even for the eight corner owners of a crossing of three boundaries.
    int3 base=int3(floor(grid-.5));
    float3 w=frac(grid-.5);
    float4 a=lerp(cell(base),cell(base+int3(1,0,0)),w.x);
    float4 b=lerp(cell(base+int3(0,0,1)),cell(base+int3(1,0,1)),w.x);
    float4 c=lerp(cell(base+int3(0,1,0)),cell(base+int3(1,1,0)),w.x);
    float4 d=lerp(cell(base+int3(0,1,1)),cell(base+int3(1,1,1)),w.x);
    return lerp(lerp(a,b,w.z),lerp(c,d,w.z),w.y);
}

float4 PSMain(PSInput input) : SV_Target0 {
    float3 world;
    if(sectionAxis<3 && !(flags&4u)) {
        float2 ndc=input.uv*float2(2,-2)+float2(-1,1);
        float3 ray=forward.xyz+ndc.x*right.xyz+ndc.y*up.xyz;
        if(abs(ray[sectionAxis])<1e-6) discard;
        float distanceToPlane=(plane-eye[sectionAxis])/ray[sectionAxis];
        if(distanceToPlane<=0) discard;
        world=eye.xyz+distanceToPlane*ray;
        // A raw slice bypasses the terrain GBuffer. Still honor isolation.
        if(boxLo.w!=0 && (all(world>=boxLo.xyz) && all(world<=boxHi.xyz))!=(boxLo.w>0)) discard;
    } else {
        uint2 size;
        Images[worldIndex].GetDimensions(size.x,size.y);
        float4 position=Images[worldIndex].Load(int3(input.uv*size,0));
        // Exact GBuffer marker preserves scene occlusion and excludes sky,
        // openings and exposed surfaces behind the plane.
        bool cap=position.w==1.25;
        if((flags&4u) ? !cap : (position.w<=1.5 && !((flags&16u) && cap))) discard;
        world=position.xyz;
    }
    float3 grid=(world-origin)/pitch;
    if(any(abs(grid)>2.0e9)) discard;
    float4 value=sampleField(grid);
    if(!(flags&1u) && all(abs(value-fallback)<1e-6)) discard;
    float3 color;
    if(displayMode==2 && channels>1) {
        float3 rgb=saturate(value.rgb);
        color=lerp(1.055*pow(rgb,1.0/2.4)-.055,12.92*rgb,rgb<=.0031308);
    } else {
        uint index=displayMode>=3 ? displayMode-3 : 0;
        color=value[index].xxx;
    }
    // Coverage is independent of RGB. Feather the diagnostic surface into
    // the lit terrain at partially painted boundary cells.
    float alpha=opacity;
    if((flags&2u) && channels==4 && displayMode==2) alpha*=value.a;
    // A weak secondary scalar sample must not mask the lit cap with opaque black.
    if(flags&8u) alpha*=abs(value.r-fallback.r);
    return float4(color,alpha);
}
