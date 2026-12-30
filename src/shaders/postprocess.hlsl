#include "common.hlsli"
#include "solarFlare.hlsli"
#include "nightGrade.hlsli"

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
    float3 hdrColor=Textures[vbIdx].SampleLevel(texSampler,input.uv,0).rgb;
    if(cine[2].x!=0) return float4(saturate(hdrColor),1);
    int diag=int(cine[0].w);
    if(diag==2 || diag==3 || diag==4 || diag==5) return float4(saturate(hdrColor),1);
    if(cine[0].x>=0) {
        // The global sampler wraps. Do not mix opposite edges when the
        // bloom target is smaller than the output.
        uint bloom=uint(cine[0].x);
        uint2 dimensions;
        Textures[bloom].GetDimensions(dimensions.x,dimensions.y);
        float2 edge=.5/float2(dimensions);
        float3 glare=Textures[bloom].SampleLevel(texSampler,clamp(input.uv,edge,1-edge),0).rgb;
        if(diag==7) hdrColor=glare;
        else if(cine[0].z>0) hdrColor=lerp(hdrColor,glare,saturate(cine[0].y));
        else hdrColor+=glare*cine[0].y;
    }
    // The lens responds to the source once, outside bloom and auto EV history.
    [branch] if(cine[6].x>0.) hdrColor+=solarFlare(input.uv);
    float gain=asfloat(chunkId);
    if(cine[1].x>=0) {
        uint eye=uint(cine[1].x);
        float4 state=Textures[eye].Load(int3(0,0,0));
        if(cine[1].y>0) gain=exp2(state.x);
        float2 p=(input.uv-float2(.04,.65))/float2(.45,.30);
        if(diag==8 && all(p>=0) && all(p<1)) {
            float2 bin=Textures[eye].Load(int3(1+int(64*p.x),0,0)).rg;
            float3 bar=lerp(float3(.45,.49,.56),float3(.26,.84,.86),bin.y);
            float3 panel=p.y>1-bin.x ? bar : float3(.04,.06,.10);
            if(abs(p.x-(state.z+14)/20)<.003) panel=float3(1,.75,.22);
            return float4(panel,1);
        }
    }
    hdrColor=max(0,hdrColor)*gain;
    [branch] if(cine[8].x>0.) hdrColor=applyNightGrade(hdrColor);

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
