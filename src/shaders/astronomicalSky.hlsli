#include "stellarOptics.hlsli"

float3 catalogRadiance(float3 dir) {
    float2 pixel=clamp(floor(stellarScreen(dir)),0,float2(astroView.zw)-1)+.5;
    uint2 tile=uint2(pixel)/16;
    uint head=tile.x+tile.y*((astroView.z+15)/16);
    uint link=RawBuffers[astroView.x].Load(4*head);
    uint first=4*astroMeta.z;
    float3 sum=0;
    [loop] while(link!=0) {
        uint node=first+((link-first)&~63u);
        float4 a=asfloat(RawBuffers[astroView.x].Load4(node+16));
        float2 d=pixel-a.xy;
        if(all(abs(floor(pixel)-floor(a.xy))<=6)) {
            float3 rgb=float3(a.zw,asfloat(RawBuffers[astroView.x].Load(node+32)));
            float4 weight=asfloat(RawBuffers[astroView.x].Load4(node+36));
            float2 r2=d*d;
            float4 exponents=float4((r2.x+r2.y)*stellarKernel.xy,
                                    r2.x*stellarKernel.zw+r2.y*stellarKernel.wz);
            sum+=rgb*dot(weight,exp2(exponents));
        }
        link=RawBuffers[astroView.x].Load(link);
    }
    return sum;
}

float3 galaxyRadiance(float3 dir,float pixel) {
    // Invert the catalog transformation. RA increases to the left in the SVS map.
    float4 cs=astroAxis;
    float z=cs.w*dir.y+cs.z*dir.z;
    float3 eq=float3(cs.x*dir.x-cs.y*z,cs.z*dir.y-cs.w*dir.z,cs.y*dir.x+cs.x*z);
    float r=length(eq.xz);
    float u=.5-atan2(eq.z,r>0 ? eq.x : 1)/6.2831853;
    float v=.5-asin(clamp(eq.y,-1,1))/3.14159265;
    // Explicit angular footprint keeps LOD continuous across the RA seam.
    // Bound latitude at both trilinear taps (the shared sampler wraps).
    float lod=clamp(log2(max(1,pixel*astroMeta.x/(6.2831853*max(.02,r)))),0,float(astroMeta.w)-3);
    float pad=exp2(ceil(lod))/astroMeta.x;
    float2 uv=float2(u,clamp(v,pad,1-pad));
    float3 rgb=Textures[astroView.y].SampleLevel(linearSampler,uv,lod).rgb;
    [branch] if(r<.02) {
        // At the pole longitude is undefined. Merge four fixed meridians.
        float3 cap=0;
        [unroll] for(int i=0;i<4;++i)
            cap+=Textures[astroView.y].SampleLevel(linearSampler,float2(.125+.25*i,uv.y),lod).rgb;
        rgb=lerp(.25*cap,rgb,smoothstep(0,.02,r));
    }
    return stellarColor(rgb,astroGain.w)*astroGain.y;
}

float3 nightRadiance(float3 dir,float pixel) {
    float3 light=0;
    [branch] if(astroGain.x>0) light+=catalogRadiance(dir);
    [branch] if(astroGain.y>0) light+=galaxyRadiance(dir,pixel);
    float h2=dir.y*dir.y;
    float3 depth=cine[4].rgb*rsqrt(h2+.0008)+cine[5].w*rsqrt(h2+.00012)+cine[5].rgb*rsqrt(h2+.007);
    return light*smoothstep(0,.08,dir.y)*exp(-astroOptics.w*depth);
}
