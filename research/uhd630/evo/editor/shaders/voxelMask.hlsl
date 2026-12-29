cbuffer MaskParams : register(b3) {
    float3 origin;
    float pitch;
    uint worldIndex, poolIndex, bucketCount, stride;
    uint mode, channel, surface;
    float tolerance;
    float3 colorFallback;
    uint atlasIndex;
};
Texture2D<float4> World[] : register(t0, space0);
ByteAddressBuffer Pool[] : register(t0, space1);
struct PSInput {
    float4 position : SV_POSITION;
    float2 uv : TEXCOORD;
};
PSInput VSMain(uint id : SV_VertexID) {
    PSInput output;
    output.uv = float2((id << 1) & 2, id & 2);
    output.position = float4(output.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return output;
}

#define COLOR_ATLAS World[atlasIndex]
#define MASK_BUFFER Pool[poolIndex]
#include "maskSample.hlsli"
#undef MASK_BUFFER
// Only one overlay is drawn. The selected dataset supplies the full
// transform and its own GPU pool, independent of the grass pass.
#define colorData Pool[poolIndex]
#define colorBuckets bucketCount
#define colorStride stride
#define colorOrigin origin
#define colorPitch pitch
#define colorTolerance tolerance
#include "colorSample.hlsli"
#undef colorData
#undef colorBuckets
#undef colorStride
#undef colorOrigin
#undef colorPitch
#undef colorTolerance
float4 PSMain(PSInput input) : SV_Target0 {
    uint2 size;
    World[worldIndex].GetDimensions(size.x,size.y);
    float4 position = World[worldIndex].Load(int3(input.uv*size,0));
    if (position.w<=1.5) discard;
    float3 grid = (position.xyz-origin)/pitch;
    if (mode>=7) {
        float coverage,dy; bool missing,attached;
        float3 albedo=colorSample(position.xyz,coverage,dy,missing,attached);
        if (mode==7) {
            float3 linearRGB=attached ? albedo : colorFallback.rgb;
            return float4(pow(saturate(linearRGB),1.0/2.2),1);
        }
        if (missing) return float4(1,.38,.04,1);
        if (mode==8) {
            if (coverage>0 && !attached) return float4(.15,.35,1,1);
            return float4(coverage.xxx,1);
        }
        // Residency describes the whole interpolated footprint, not just
        // the page containing the projection of the center.
        return coverage>0 ? float4(.03,.78,.62,1) : float4(.12,.12,.17,1);
    }
    if (mode==3 || mode==4) {
        uint slot = voxelLookup(Pool[poolIndex],bucketCount,int3(floor(grid*.25)));
        float3 color = slot==Pending ? float3(1,.38,.04) :
                       slot==Absent ? float3(.12,.12,.17) : float3(.03,.78,.62);
        if (mode==4) return float4(color,.75);
        float3 edge = abs(frac(grid*.25+.5)-.5);
        return min(edge.x,min(edge.y,edge.z)) < .012 ? float4(1,.85,.1,.95) : float4(color,.23);
    }
    float coverage,dy; bool missing,attached;
    float value=maskSample(grid,coverage,dy,missing,attached);
    if (mode==1) return float4(value,value,value,1);
    if (mode==2) return float4(.04,1,.13,.85*value);
    if (missing) return float4(1,.38,.04,.8);
    if (coverage<=0) return float4(.12,.12,.17,.75);
    if (mode==5) {
        float3 color = attached ? float3(.08,.9,.42) :
                       dy>0 ? float3(1,.1,.15) : float3(.12,.4,1);
        return float4(color,.78);
    }
    return float4(1-coverage,coverage,value,1);
}
