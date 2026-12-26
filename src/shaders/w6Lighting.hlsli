#ifndef W6_LIGHTING
#define W6_LIGHTING
#include "w6Address.hlsli"

struct W6Material {
    float4 color;    // linear base color, roughness
    float4 relief;   // encoded XYZ microgradient, height
    float4 masks;    // metal, AO, coat, coat roughness
    float4 light;    // linear emission, transmission
    uint slot;
};

float4 w6Bytes(uint packed) {
    return float4(uint4(packed,packed>>8,packed>>16,packed>>24)&255u)*(1.0/255.0);
}

uint w6Slot(int3 key,uint lod) {
    uint h=w6Hash(key,lod);
    [loop] for(uint n=0;n<128;++n) {
        uint4 entry=RawBuffers[w6Table].Load4(((h+n)&131071)*16);
        if(!entry.w) break;
        if((entry.w&15)==lod && all(entry.xyz==asuint(key))) return (entry.w>>4)-1;
    }
    return ~0u;
}

bool w6Filter(float3 world,uint lod,out W6Material result) {
    result=(W6Material)0;
    float3 q=(world-w6Grid.xyz)/(w6Grid.w*float(1u<<lod));
    int3 base=int3(floor(q));
    float3 t=frac(q);
    int3 lo=base>>2;
    result.slot=w6Slot(lo,lod);
    if(result.slot==~0u) return false;

    // Share an owner for taps in the same 4^3 payload. A boundary sample
    // fetches the neighbor's own payload, with no privately duplicated halo.
    [loop] for(uint i=0;i<8;i++) {
        int3 offset=int3(i&1,(i>>1)&1,i>>2);
        int3 tap=base+offset;
        int3 key=tap>>2;
        uint slot=result.slot;
        [branch] if(any(key!=lo)) {
            slot=w6Slot(key,lod);
            if(slot==~0u) return false;
        }
        uint3 local=asuint(tap)&3u;
        uint index=local.x+(local.y<<2)+(local.z<<4);
        uint4 bits=RawBuffers[w6Pool].Load4((slot<<10)+(index<<4));
        float3 w=lerp(1-t,t,float3(offset));
        float weight=w.x*w.y*w.z;
        float4 color=w6Bytes(bits.x);
        color.rgb=pow(color.rgb,2.2);
        result.color+=color*weight;
        result.relief+=w6Bytes(bits.y)*weight;
        result.masks+=w6Bytes(bits.z)*weight;
        result.light+=w6Bytes(bits.w)*weight;
    }
    return true;
}

W6Material w6Resolve(float3 world,out bool missing,out float level) {
    level=w6Level(world);
    uint lod=uint(level);
    W6Material a,b;
    bool valid=w6Filter(world,lod,a);
    missing=!valid;
    float f=frac(level);
    if(valid && f==0) return a;
    // A partial filter footprint never publishes a mixture of holes and
    // resident taps. Keep a complete neighbor level during turnover.
    [loop] for(uint coarse=lod+1;coarse<=7;coarse++) {
        if(w6Filter(world,coarse,b)) {
            if(!valid) { level=float(coarse); return b; }
            f=smoothstep(0,1,f);
            a.color=lerp(a.color,b.color,f);
            a.relief=lerp(a.relief,b.relief,f);
            a.masks=lerp(a.masks,b.masks,f);
            a.light=lerp(a.light,b.light,f);
            return a;
        }
        missing=true;
        if(valid) { level=float(lod); return a; }
    }
    a.color=float4(.115,.101,.078,.8);
    a.relief=.5;
    a.masks=float4(0,1,0,.4);
    a.light=0;
    a.slot=~0u;
    return a;
}

// The existing post pass applies an ACES approximation and gamma 2.2.
// Undo its rational curve so a channel can be inspected without exposure.
float4 w6Diagnostic(float3 linearValue) {
    float3 v=saturate(linearValue);
    float3 a=2.51-2.43*v, b=.03-.59*v;
    return float4((sqrt(b*b+.56*a*v)-b)/(2*a),1);
}
float4 w6Debug(W6Material m,float3 normal,float3 world,bool missing,float level) {
    if(w6View==13) return w6Diagnostic(missing?float3(1,.018,.002):float3(.025,.36,.19));
    if(m.slot==~0u) return w6Diagnostic(float3(.45,.01,.16));
    if(w6View==1) return w6Diagnostic(m.color.rgb);
    if(w6View==2) return w6Diagnostic(m.color.aaa);
    if(w6View==3) return w6Diagnostic(m.relief.xyz);
    if(w6View==4) return w6Diagnostic(m.relief.www);
    if(w6View==5) return w6Diagnostic(m.masks.xxx);
    if(w6View==6) return w6Diagnostic(m.masks.yyy);
    if(w6View==7) return w6Diagnostic(m.masks.zzz);
    if(w6View==8) return w6Diagnostic(m.masks.www);
    if(w6View==9) return w6Diagnostic(m.light.rgb);
    if(w6View==10) return w6Diagnostic(m.light.aaa);
    if(w6View==11) return w6Diagnostic(w6Bytes(RawBuffers[w6Table].Load(2097152+4*m.slot)).rgb);
    if(w6View==12) {
        uint lod=uint(level);
        int3 brick=int3(floor((world-w6Grid.xyz)/(w6Grid.w*float(4u<<lod))));
        return w6Diagnostic(.06+.7*w6Bytes(w6Hash(brick,lod)).rgb);
    }
    if(w6View==14) return w6Diagnostic(normal*.5+.5);
    level*=3./7.;
    float3 ramp=level<1 ? lerp(float3(.03,.24,.8),float3(.02,.7,.36),level) :
                level<2 ? lerp(float3(.02,.7,.36),float3(1,.62,.06),level-1) :
                          lerp(float3(1,.62,.06),float3(.75,.08,.04),level-2);
    return w6Diagnostic(ramp);
}

// Both extractors publish flat triangle normals. Fit small local planes to
// the visible world-position ring before applying any material gradient.
// Reject sky, depth gaps, steep creases and degenerate silhouette wedges.
// Position taps preserve sub-pixel changes as the footprint changes size.
float3 w6SurfaceNormal(float2 uv,float3 world,float3 center,out float visibility) {
    visibility=1;
    float range=max(distance(cameraPos.xyz,world),.01);
    float span=range/(16*w6Grid.w);
    float fade=1-smoothstep(1800,3000,span);
    [branch] if(fade==0 || (w6View!=0 && w6View!=14)) return center;
    uint width,height;
    Textures[ld_worldPosTexIdx].GetDimensions(width,height);
    float radius=clamp(.86*height/span,2.25,22.);
    float2 stepUV=radius/float2(width,height);
    float support=range*radius/height;
    static const float2 fan[8]={
        float2(1,0),float2(.707,.707),float2(0,1),float2(-.707,.707),
        float2(-1,0),float2(-.707,-.707),float2(0,-1),float2(.707,-.707)
    };
    float3 sum=0;
    float3 horizon=0;
    float3 prev=0,first=0;
    [unroll] for(uint i=0;i<8;i++) {
        float2 tap=uv+stepUV*fan[i];
        float4 p=Textures[ld_worldPosTexIdx].SampleLevel(linearSampler,tap,0);
        float3 delta=p.xyz-world;
        float len=max(length(delta),1e-5);
        float3 ray=delta/len;
        float weight=(p.w>1.999 && all(saturate(tap)==tap)) ?
            (1-smoothstep(2.4,4.0,len/support)) : 0;
        horizon+=ray*weight;
        float3 v=ray*weight*(1-smoothstep(.32,.68,abs(dot(ray,center))));
        sum+=cross(prev,v);
        if(i==0) first=v;
        prev=v;
    }
    sum+=cross(prev,first);
    if(dot(sum,center)<0) sum=-sum;
    float area=length(sum);
    float3 fitted=sum/max(area,1e-5);
    float valid=smoothstep(.5,2.1,area)*smoothstep(.76,.955,dot(center,fitted));
    float3 n=normalize(lerp(center,fitted,.94*valid*fade));
    visibility=1-.40*fade*saturate(.6*dot(horizon,n)-.06);
    return n;
}

float3 w6Sky(float2 uv) {
    float h=smoothstep(.0,.56,uv.y);
    return lerp(float3(.065,.17,.35),float3(.46,.57,.72),h);
}
#endif
