#include "common.hlsli"

struct PSInput {
    float4 position : SV_POSITION;
    float2 uv       : TEXCOORD;
};

PSInput VSMain(uint vertexID : SV_VertexID) {
    PSInput output;

    output.uv = float2((vertexID << 1) & 2, vertexID & 2);
    output.position = float4(output.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return output;
}

float4 PSMain(PSInput input) : SV_Target0 {
    float3 hdrColor = Textures[vbIdx].SampleLevel(texSampler, input.uv, 0).rgb * asfloat(chunkId);

    float a = 2.51f;
    float b = 0.03f;
    float c = 2.43f;
    float d = 0.59f;
    float e = 0.14f;

    float3 ldrColor = saturate((hdrColor * (a * hdrColor + b)) / (hdrColor * (c * hdrColor + d) + e));

    if(materialId==1) ldrColor=hdrColor/(1+hdrColor);
    if(materialId==2) ldrColor=saturate(hdrColor);
    ldrColor = pow(ldrColor, float3(1.0/2.2, 1.0/2.2, 1.0/2.2));

    return float4(ldrColor, 1.0f);
}
