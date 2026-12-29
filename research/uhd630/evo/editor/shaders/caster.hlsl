#include "common.hlsli"
float4 VS(float3 p:POSITION):SV_Position { return mul(float4(p,1),mvp); }
void PS() {}
