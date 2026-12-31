#ifndef W6_LIGHTING
#define W6_LIGHTING
#include "w6Address.hlsli"

#ifndef W6_POOL
#define W6_POOL RawBuffers[w6Pool]
#define W6_TABLE RawBuffers[w6Table]
#endif

struct W6Material {
    float4 color;    // linear base color, roughness
    float4 relief;   // encoded XYZ microgradient, height
    float4 masks;    // metal, AO, coat, coat roughness
    float4 light;    // linear emission, transmission
    uint slot;
#ifdef GRASS_AUDIT
    float coated;
#endif
#ifndef W6_RESOLVE_ONLY
    float rawHeight;
    uint palette;
    uint coarseSlot;
    float3 albedoDelta;
    float4 coating; // premultiplied normal delta and coverage
    float3 finish;  // premultiplied roughness, AO, metal
#endif
};

float4 w6Bytes(uint packed) {
    return float4(uint4(packed,packed>>8,packed>>16,packed>>24)&255u)*(1.0/255.0);
}

#include "w6Slots.hlsli"

bool w6Filter(float3 world,uint lod,out W6Material result) {
    result=(W6Material)0;
    float3 q=(world-w6Grid.xyz)/(w6Grid.w*float(1u<<lod));
    int3 base=int3(floor(q));
    float3 t=frac(q);
    int3 lo=base>>2;
    result.slot=w6Slot(lo,lod);
    if(result.slot==~0u) return false;

#ifdef W6_FILTER
    // Each axis can cross one brick face. The opposite corner shares its
    // owner with four taps on a single-face crossing, two at an edge.
    int3 hi=(base+1)>>2;
    uint3 axes=uint3(hi-lo);
    uint crossing=axes.x|(axes.y<<1)|(axes.z<<2);
    uint opposite=result.slot;
    [branch] if(crossing!=0) {
        opposite=w6Slot(hi,lod);
        if(opposite==~0u)return false;
    }
#endif
#ifdef W6_RESOLVE_ONLY
#ifdef W6_COAT_BUFFER
#define W6_SHEET_FILTER
#endif
#else
#define W6_SHEET_FILTER
#endif
#ifdef W6_SHEET_FILTER
    float sheetMass=0;
    float4 band=0;
    float3 sheetDelta=0;
#endif
    // Share an owner for taps in the same 4^3 payload. A boundary sample
    // fetches the neighbor's own payload, with no privately duplicated halo.
    [loop] for(uint i=0;i<8;i++) {
        int3 offset=int3(i&1,(i>>1)&1,i>>2);
        int3 tap=base+offset;
#ifdef W6_FILTER
        uint owner=i&crossing;
        uint slot=owner==0 ? result.slot : opposite;
        // Only edge and corner footprints can require additional owners.
        [branch] if(owner!=0 && owner!=crossing) {
            slot=w6Slot(tap>>2,lod);
            if(slot==~0u)return false;
        }
#else
        int3 key=tap>>2;
        uint slot=result.slot;
        [branch] if(any(key!=lo)) {
            slot=w6Slot(key,lod);
            if(slot==~0u) return false;
        }
#endif
        uint3 local=asuint(tap)&3u;
        uint index=local.x+(local.y<<2)+(local.z<<4);
        uint4 bits=W6_POOL.Load4((slot<<10)+(index<<4));
        float3 w=lerp(1-t,t,float3(offset));
        float weight=w.x*w.y*w.z;
        float4 color=w6Bytes(bits.x);
        color.rgb=pow(color.rgb,2.2);
#ifndef W6_RESOLVE_ONLY
        float substance=1.;
#define W6_COAT_BUFFER RawBuffers[graphViews.y]
#define W6_COAT_OFFSET (w6Enabled==2 ? graphViews.w : 0u)
#endif
#ifdef W6_COAT_BUFFER
        // Grass and lighting read identical pre-Vista color per resident tap.
        uint storage=0;
        [branch] if(W6_COAT_OFFSET) storage=W6_COAT_BUFFER.Load(4*slot);
        [branch] if(storage) {
            uint tapIndex=storage>=4u ? local.x+4*local.z : index;
            uint2 packed=W6_COAT_BUFFER.Load2(W6_COAT_OFFSET+(slot*64+tapIndex)*8);
            float4 coat=w6Bytes(packed.x);
            if(storage==6u) {
                // Interpolate the original altitude before the depth test,
                // independent of the Y spacing of the resident 3D atlas.
                band+=weight*asfloat(W6_COAT_BUFFER.Load4(W6_COAT_OFFSET+slot*512+128+16*tapIndex));
                sheetMass+=weight;
                sheetDelta+=weight*(pow(coat.rgb,2.2)-color.rgb);
            } else if(coat.a>0) color.rgb=pow(coat.rgb,2.2);
#ifdef GRASS_AUDIT
            result.coated+=weight*coat.a;
#endif
#ifndef W6_RESOLVE_ONLY
            substance=1.-coat.a;
            uint b=packed.y;
            float3 perturbation=(float3(uint3(b,b>>5,b>>10)&31u)-16.)/15.;
            result.coating+=float4(perturbation,1)*(weight*coat.a);
            result.finish+=float3((b>>15)&31,(b>>20)&15,(b>>24)&7)/float3(31,15,7)*(weight*coat.a);
            if(w6View==4) result.rawHeight+=(b>>27)*(weight*coat.a/31.);
#endif
        }
#endif
        result.color+=color*weight;
        result.relief+=w6Bytes(bits.y)*weight;
        result.masks+=w6Bytes(bits.z)*weight;
#ifndef W6_RESOLVE_ONLY
        if(w6Enabled==2) {
            // Diagnostics use nearest identity, never an interpolation of IDs.
            if(all(offset==int3(step(.5,t))))
                result.light=w6Bytes(bits.w);
            if(all(offset==int3(step(.5,t)))) result.palette=bits.x>>24;
            [branch] if(w6View==4)
                result.rawHeight+=asfloat(RawBuffers[geoHeight].Load((slot*64+index)*4))*weight*substance;
        } else
#endif
        result.light+=w6Bytes(bits.w)*weight;
    }
#ifdef W6_SHEET_FILTER
    if(sheetMass>0) {
        band/=sheetMass;
        float delta=world.y-band.x;
        // The visible mesh and the material cache filter independently.
        // Allow for the coarse horizontal footprint at distance. No change
        // to authored thickness, fine sampling or the geological payload.
        float uncertainty=min(6.,max(0.,w6Grid.w*float(1u<<lod)-.5));
        float coverage=saturate((min(delta+band.y,band.z-delta)+uncertainty)/
                                max(band.w+.35*uncertainty,.0001));
        result.color.rgb+=sheetDelta*coverage;
#ifdef GRASS_AUDIT
        result.coated-=sheetMass*(1-coverage);
#endif
#ifndef W6_RESOLVE_ONLY
        float scale=saturate(1-sheetMass*(1-coverage)/max(result.coating.a,1e-6));
        result.coating*=scale;
        result.finish*=scale;
#endif
    }
#undef W6_SHEET_FILTER
#endif
    return true;
}

W6Material w6ResolveLevel(float3 world,float request,out bool missing,out float level) {
    level=request;
    uint lod=uint(level);
    W6Material a,b;
    bool valid=w6Filter(world,lod,a);
    missing=!valid;
    float f=frac(level);
    if(valid && f==0) return a;
    // A partial filter footprint never publishes a mixture of holes and
    // resident taps. Keep a complete neighbor level during turnover.
    [loop] for(uint coarse=lod+1;coarse<=w6MaxLevel();coarse++) {
        if(w6Filter(world,coarse,b)) {
            if(!valid) { level=float(coarse); return b; }
            f=smoothstep(0,1,f);
#ifndef W6_RESOLVE_ONLY
            // Both owners are known complete. Retain them so each level
            // composes vegetation with its own underlying material.
            a.coarseSlot=b.slot;
            a.albedoDelta=b.color.rgb-a.color.rgb;
#endif
            a.color=lerp(a.color,b.color,f);
            a.relief=lerp(a.relief,b.relief,f);
            a.masks=lerp(a.masks,b.masks,f);
#ifndef W6_RESOLVE_ONLY
            a.coating=lerp(a.coating,b.coating,f);
            a.finish=lerp(a.finish,b.finish,f);
            a.rawHeight=lerp(a.rawHeight,b.rawHeight,f);
            if(w6Enabled==2) {
                if(f>.5) { a.light=b.light; a.palette=b.palette; }
            } else
#endif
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

// Secondary rays and vegetation lack screen-space G-buffer footprints.
W6Material w6Resolve(float3 world,out bool missing,out float level) {
    return w6ResolveLevel(world,w6Level(world),missing,level);
}

#ifndef W6_RESOLVE_ONLY
// The existing post pass applies an ACES approximation and gamma 2.2.
// Undo its rational curve so a channel can be inspected without exposure.
float4 w6Diagnostic(float3 linearValue) {
    float3 v=saturate(linearValue);
    float3 a=2.51-2.43*v, b=.03-.59*v;
    return float4((sqrt(b*b+.56*a*v)-b)/(2*a),1);
}
// Diagnose every requested owner, including support pages at adjacent LOD.
// 0 = directory miss, 1 = chunk present but page absent, 2 = complete.
uint w6Indirection(float3 world,float request) {
    uint state=2;
    [loop] for(uint lod=uint(request);lod<=uint(ceil(request));++lod) {
        int3 q=int3(floor((world-w6Grid.xyz)/(w6Grid.w*float(1u<<lod))));
        int3 lo=q>>2,hi=(q+1)>>2;
        [loop] for(int z=lo.z;z<=hi.z;++z)
        [loop] for(int y=lo.y;y<=hi.y;++y)
        [loop] for(int x=lo.x;x<=hi.x;++x) {
            int3 key=int3(x,y,z);
            if(!w6ChunkResident(key,lod)) return 0;
            if(w6Slot(key,lod)==~0u) state=1;
        }
    }
    return state;
}

// 24/25 R decodes as 12R-5 signed LOD. View 26 encodes resolved/requested
// texels per pixel as 2^(16*channel-8) in R/G. Blue marks a valid resolve.
float4 w6FootprintDebug(float3 world,float request,float level,float rho,bool resident,bool missing) {
    float3 encoded;
    if(w6View==24 || w6View==25) {
        if(w6View==25 && !resident) return float4(0,0,0,1);
        float r=((w6View==24?request:level)-geoFootprint.z+5.)/12.;
        encoded=float3(r,1-abs(2*r-1),1-r);
    } else if(w6View==26) {
        float v=log2(max(rho/w6Grid.w,1e-10))+8;
        encoded=float3(resident?(v-level)/16.:0,(v-request)/16.,resident?1:0);
    } else {
        uint state=resident?(missing?1u:2u):0u;
        [branch] if(w6View==27) state=w6Indirection(world,request);
        encoded=state==0?float3(1,0,0):state==1?float3(1,.65,0):float3(0,1,0);
    }
    return w6Diagnostic(pow(saturate(encoded),2.2));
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
    if(w6View==11) return w6Diagnostic(w6Bytes(RawBuffers[w6Table].Load(RawBuffers[w6Table].Load(4)+4*m.slot)).rgb);
    if(w6View==12) {
        uint lod=uint(level);
        int3 brick=int3(floor((world-w6Grid.xyz)/(w6Grid.w*float(4u<<lod))));
        return w6Diagnostic(.06+.7*w6Bytes(w6Hash(brick,lod)).rgb);
    }
    if(w6View==14) return w6Diagnostic(normal*.5+.5);
    level*=3./float(w6MaxLevel());
    float3 ramp=level<1 ? lerp(float3(.03,.24,.8),float3(.02,.7,.36),level) :
                level<2 ? lerp(float3(.02,.7,.36),float3(1,.62,.06),level-1) :
                          lerp(float3(1,.62,.06),float3(.75,.08,.04),level-2);
    return w6Diagnostic(ramp);
}

// Reconstruct unresolved microfacet slopes from the resident roughness
// and relief. This only broadens the BRDF, with no projected color map.
// Fixed world frequencies, blended across the screen-space Nyquist limit.
float3 w6Facet(int3 p) {
    uint v=w6Hash(p,13u);
    return float3(v&1023u,(v>>10)&1023u,(v>>20)&1023u)/511.5-1;
}
float3 w6SlopeNoise(float3 p) {
    int3 i=int3(floor(p));
    float3 t=frac(p);
    t=t*t*(3-2*t);
    float3 a=lerp(w6Facet(i),w6Facet(i+int3(1,0,0)),t.x);
    float3 b=lerp(w6Facet(i+int3(0,1,0)),w6Facet(i+int3(1,1,0)),t.x);
    float3 c=lerp(w6Facet(i+int3(0,0,1)),w6Facet(i+int3(1,0,1)),t.x);
    float3 d=lerp(w6Facet(i+int3(0,1,1)),w6Facet(i+int3(1,1,1)),t.x);
    return lerp(lerp(a,b,t.y),lerp(c,d,t.y),t.z);
}
float3 w6Microfacet(float3 p,W6Material m,float3 geo) {
    if(m.slot==~0u)return 0;
    uint width,height;
    Textures[ld_worldPosTexIdx].GetDimensions(width,height);
    float3 ray=cameraPos.xyz-p;
    float pitch=length(ray)/(height*sqrt(max(.15,abs(dot(geo,normalize(ray))))));
    float band=clamp(log2(max(.02,1.9*pitch)), -6, 3);
    float3 q=float3(.83*p.x+.54*p.z,p.y+.13*p.x,.83*p.z-.54*p.x)*exp2(-floor(band));
    float3 detail=lerp(w6SlopeNoise(q),w6SlopeNoise(.5*q),smoothstep(0,1,frac(band)));
    float amplitude=m.color.a*(.37+.30*abs(m.relief.w-.5)+.2*m.masks.x);
    return amplitude*(.82-.36*smoothstep(35,230,length(ray)))*(detail+.45*w6SlopeNoise(q*.25)*sin(3.14159265*frac(band)));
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
#endif // W6_RESOLVE_ONLY
#endif
