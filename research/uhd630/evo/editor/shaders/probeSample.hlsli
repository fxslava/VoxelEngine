#include "probeGrid.hlsli"
float skyExposure(float3 p) {
    float3 q=(p-volume.xyz)/volume.w;
    float2 footprint=q.xz-.5;
    float2 f=frac(footprint);
    float result=0;
    [unroll] for(int i=0;i<4;i++) {
        int2 delta=int2(i&1,i>>1);
        int2 c=int2(floor(footprint))+delta;
        if(all(uint2(c)<captureGrid)) {
            uint top=RawBuffers[cells].Load(columnOffset(c));
            float2 weight=lerp(1-f,f,float2(delta));
            if(top) result+=weight.x*weight.y*smoothstep(-.2,.35,q.y-(float(top)-32768)/8);
        }
    }
    return result;
}
struct IndirectSample {
    float4 flux;
    float lod;
    float validity;
    float visibility;
    float age;
    float marker;
};
bool findProbe(int3 cell,uint lod,out uint address,out uint generation) {
    int3 page=cell>>2;
    uint3 w=asuint(page)&7;
    uint offset=(w.x+8*w.y+64*w.z+512*lod)*32;
#ifndef PROBE_LOOKUP
    uint4 record=RawBuffers[pages].Load4(offset);
#endif
    uint3 u=asuint(cell)&3;
    uint id=u.x+4*u.y+16*u.z;
    address=0;
    generation=0;
#ifdef PROBE_LOOKUP
    uint4 entry=RawBuffers[pages].Load4(8192+offset*32+id*16);
    address=entry.w-1;
    return entry.w!=0 && all(entry.xyz==asuint(page));
#else
    if(record.w==0 || any(record.xyz!=asuint(page)))return false;
    uint3 data=RawBuffers[pages].Load3(offset+16);
    if(!(data[id>>5]&(1u<<(id&31))))return false;
    generation=data.z;
    address=((record.w-1)*64+id)*256;
    return true;
#endif
}
float4 irradiance(uint address,float3 n) {
    float4 x=asfloat(RawBuffers[atlas].Load4(address+(n.x>=0?0:16)));
    float4 y=asfloat(RawBuffers[atlas].Load4(address+(n.y>=0?32:48)));
    float4 z=asfloat(RawBuffers[atlas].Load4(address+(n.z>=0?64:80)));
    return x*n.x*n.x+y*n.y*n.y+z*n.z*n.z;
}
float visibilityWeight(uint address,float3 ray,float distance,float step) {
    uint packed=RawBuffers[atlas].Load(address+96+4*visBin(ray));
    float mean=f16tof32(packed);
    float variance=max(.005,f16tof32(packed>>16)-mean*mean);
    float delta=max(0,distance/step-mean-.07);
    float v=variance/(variance+delta*delta);
    return v*v*v;
}
// Test the short receiver-to-probe segment against this frame's occluders.
// A moment alone can give too much weight to a probe behind a thin wall.
bool blocked(float3 from,float3 to) {
    float3 d=to-from;
    uint taps=min(48u,uint(ceil(length(d)*1.6/volume.w)));
    [loop] for(uint j=1;j<taps;j++) {
        int3 c=coord(from+d*(float(j)/taps));
        uint bits=surface(c);
        if(bits) {
            float3 n=cellNormal(bits);
            float3 hit=cellCenter(c)+volume.w*n*((float(bits>>24)-128)/127);
            if(dot(from-hit,n)*dot(to-hit,n)<0) return true;
        }
    }
    return false;
}
IndirectSample gatherLight(float3 p,float3 normal,float3 geo) {
    IndirectSample o=(IndirectSample)0;
    float range=length(p-cameraPos.xyz)/spacing;
    float covered=0;
    float3 samplePos=p+geo*volume.w*.30;
    [loop] for(uint lod=0;lod<4;lod++) {
        float step=spacing*float(1u<<lod);
        float fade=1-smoothstep(5.5,8,range/float(1u<<lod));
        if(fade<=0) continue;
        float3 grid=samplePos/step;
        float3 t=frac(grid);
        float4 flux=0;
        float sum=0,valid=0,vis=0,age=0;
        [loop] for(uint i=0;i<8;i++) {
            int3 idx=int3(i&1,(i>>1)&1,i>>2);
            uint address,generation;
            if(!findProbe(int3(floor(grid))+idx,lod,address,generation))continue;
#ifndef PROBE_LOOKUP
            uint4 state=RawBuffers[atlas].Load4(address+208);
            if(state.x!=generation || !state.y)continue;
#endif
            float3 q=asfloat(RawBuffers[atlas].Load3(address+192));
            float3 v=q-samplePos;
            float distance=max(length(v),1e-4);
            float3 dir=v/distance;
            float alignment=dot(geo,dir);
            float3 trilinear=lerp(1-t,t,float3(idx));
            float weight=trilinear.x*trilinear.y*trilinear.z;
            valid+=weight;
            if(alignment<-.18) continue;
            float sight=visibilityWeight(address,-dir,distance,step);
#ifdef PROBE_LOOKUP
            [branch] if(sight<.01) continue;
            if(blocked(samplePos,q)) continue;
#else
            if(sight<.01 || blocked(samplePos,q)) continue;
#endif
            weight*=sight*smoothstep(-.18,.52,alignment);
            flux+=weight*irradiance(address,normal);
            sum+=weight;
            vis+=weight*sight;
#ifdef PROBE_LOOKUP
            if(lightingView==12) age+=weight*(lightingFrame-RawBuffers[atlas].Load(address+216));
#else
            age+=weight*(lightingFrame-state.z);
#endif
            if(lightingView==7) {
                float3 eyeRay=normalize(cameraPos.xyz-p);
                float r=length(cross(q-p,eyeRay))/step;
                o.marker=max(o.marker,1-smoothstep(.04,.085,r));
            }
        }
        if(sum<.002)continue;
        float a=(1-covered)*fade*smoothstep(.002,.055,sum);
        o.flux+=flux*(a/sum);
        o.visibility+=vis*(a/sum);
        o.age+=age*(a/sum);
        o.lod+=lod*a;
        o.validity+=valid*a;
        covered+=a;
        if(covered>.99)break;
    }
    return o;
}
float3 probeDebug(IndirectSample s) {
    if(lightingView==7) return lerp(s.flux.rgb+.03,float3(1,.34,.025),s.marker);
    if(lightingView==8) return s.validity>0?float3(s.lod/3,1-s.lod/3,.35):0;
    if(lightingView==9) return float3(1-s.validity,s.validity,0);
    if(lightingView==10) return s.flux.rgb+s.flux.a*sky.rgb*sky.w;
    if(lightingView==11) return s.visibility.xxx;
    return float3(saturate(s.age/90),saturate(1-s.age/90),0)*s.validity;
}
