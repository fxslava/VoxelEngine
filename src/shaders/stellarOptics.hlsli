#ifndef ISOLITH_STELLAR_OPTICS
#define ISOLITH_STELLAR_OPTICS
// exp2(-d^2 / (2 ln(2) sigma^2)). Core, halo, long and short spike axes.
// Match the discrete flux integral in Project to the sky pixel evaluation.
static const float4 stellarKernel=-.72134752/float4(.55*.55,1.7*1.7,2.2*2.2,.42*.42);
float3 stellarColor(float3 rgb,float saturation) {
    float l=dot(rgb,float3(.2126,.7152,.0722));
    return max(0,lerp(l.xxx,rgb,saturation));
}
float2 stellarScreen(float3 dir) {
    float3 r=cine[1].xyz,u=cine[2].xyz;
    float2 ndc=float2(dot(dir,r)/dot(r,r),dot(dir,u)/dot(u,u))/dot(dir,cine[0].xyz);
    return (ndc*float2(.5,-.5)+.5)*float2(astroView.zw);
}
#endif
