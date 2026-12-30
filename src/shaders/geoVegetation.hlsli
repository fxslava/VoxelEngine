#ifndef GEO_VEGETATION
#define GEO_VEGETATION
#include "geoMeadow.hlsli"
#define VegInput RawBuffers[vegViews.z]

// The same signed, independently filtered 4^3 fields as GrassFields. RGB is
// premultiplied only during filtering. R,G in an override are already a
// premultiplied density and an edit coverage, never gamma-encoded.
uint vegLookup(uint directory,uint mask,uint3 k) {
    uint hash=(k.x*73856093u ^ k.y*19349663u ^ k.z*83492791u)&mask;
    [loop] for(uint n=0;n<=mask;++n) {
        uint4 entry=VegInput.Load4(directory+16*((hash+n)&mask));
        if(!entry.w || all(entry.xyz==k)) return entry.w;
    }
    return 0;
}
float4 vegField(uint address,float3 p,bool color,float3 geom,float pitch) {
    uint h=4*address;
    uint4 config=VegInput.Load4(h+16);
    uint bounds=4*config.z;
    float4 base=asfloat(VegInput.Load4(h+32));
    float4 grid=asfloat(VegInput.Load4(h));
    float radius=config.w && pitch>grid.w ? 6.*pitch : 0.;
    if(any(p+radius<asfloat(VegInput.Load3(bounds))) || any(p-radius>asfloat(VegInput.Load3(bounds+12)))) return base;
    float3 cell=(p-grid.xyz)/grid.w;
    float3 a=abs(geom);
    uint axis=a.y>=max(a.x,a.z)?1:a.x>=a.z?0:2;
    uint levels=0;
    float lod=0.;
    [branch] if(radius>0.) {
        levels=VegInput.Load(4*config.w);
        // Bound tangent filtering on slanted sheets. A box which leaves
        // the receiver's depth slice must revert to the precise 3D mask.
        float slope=sqrt(saturate(1.-a[axis]*a[axis]));
        float width=min(pitch/grid.w,1./max(.00001,slope));
        lod=min(float(levels),.5*log2(max(1.,width)));
    }
    float4 value=0.;
    [loop] for(uint m=uint(lod);m<=uint(ceil(lod));m++) {
        float3 q=cell;
        uint2 table=uint2(h+48,config.x);
        float4 fallback=base;
        if(color) fallback.rgb*=fallback.a;
        if(m) {
            // The CPU reduced *all* tangent texels including missing
            // children, with independent 4-cell depth ownership.
            table=VegInput.Load2(4*(config.w+1)+8*(axis*levels+m-1));
            table.x*=4;
            q=axis==0?cell.yzx:axis==1?cell.zxy:cell;
            q.xy/=float(1u<<(2*m));
        }
        q-=config.y?.5:0.;
        float3 f=frac(q);
        float4 filtered=0.;
        [loop] for(uint j=0;j<(config.y?8u:1u);++j) {
            int3 d=int3(j&1,(j>>1)&1,j>>2);
            int3 t=int3(floor(q))+d;
            uint3 k=asuint(m?int3(t.xy,t.z>>2):t>>2);
            uint block=vegLookup(table.x,table.y,k);
            float4 v=fallback;
            if(block) {
                if(m) v=asfloat(VegInput.Load4(4*block+16*(asuint(t.z)&3)));
                else {
                    uint3 local=asuint(t)&3;
                    v=w6Bytes(VegInput.Load(4*(block+local.x+4*local.z+16*local.y)));
                    if(color) v.rgb*=v.a;
                }
            }
            float3 w=lerp(1.-f,f,float3(d));
            filtered+=v*(config.y?w.x*w.y*w.z:1.);
        }
        value+=filtered*(1.-abs(lod-float(m)));
    }
    if(color) value.rgb/=max(value.a,1e-12);
    return saturate(value);
}
float vegSuitability(uint address,float3 world) {
    float4 grid=asfloat(VegInput.Load4(address));
    uint2 dims=VegInput.Load2(address+16);
    float2 cell=(world.xz-grid.xy)/grid.z-.5;
    float2 f=frac(cell);
    float3 sum=0;
    [unroll] for(int i=0;i<4;++i) {
        int2 d=int2(i&1,i>>1);
        int2 c=int2(floor(cell))+d;
        if(any(uint2(c)>=dims)) continue;
        uint2 tap=VegInput.Load2(address+24+8*(c.x+c.y*dims.x));
        float2 w=lerp(1.-f,f,float2(d));
        if(tap.x) sum+=w.x*w.y*float3((tap.x&255)/255.,asfloat(tap.y),1.);
    }
    return abs(world.y-sum.y/max(1.e-6,sum.z))<=grid.w ? sum.x : 0.;
}
uint vegMix(uint x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu;
    return x^(x>>16);
}
float vegRand(uint id,uint salt) { return float(vegMix(id^salt)>>8)*(1./16777216.); }

// Reconstruct the dominant-axis tangent sweep at the actual signed terrain
// receiver. The planar solve approximates the density crossing locally. Its
// XZ, YZ or XY jitter and layer salts match the native placement lattice.
float3 vegRoot(float3 p,float3 n,float spacingM,uint ruleSeed,bool voxel,out uint seed,out float confidence) {
    float3 a=abs(n);
    uint axis=!voxel || a.y>=max(a.x,a.z)?0:a.x>=a.z?1:2;
    float3 local=p-(voxel?w6Grid.xyz:0.);
    float3 q=axis==0?local.xzy:axis==1?local.yzx:local.xyz;
    float3 g=axis==0?n.xzy:axis==1?n.yzx:n.xyz;
    // Taper the resolved term to the continuous integral where the
    // representative cell, axial owner or density interval changes.
    float2 edge=abs(frac(q.xy/spacingM)-.5);
    confidence=1.-smoothstep(.32,.5,max(edge.x,edge.y));
    if(voxel) {
        float3 sorted=abs(g);
        confidence*=smoothstep(0.,.15,sorted.z-max(sorted.x,sorted.y));
    }
    uint2 cell=asuint(int2(floor(q.xy/spacingM)));
    uint k=voxel ? vegMix(vegMix(cell.x)^vegMix(cell.y+0x171295edu)^vegMix(axis+0x56a49c5du)) :
        vegMix(((cell.x&65535u)|(cell.y<<16))^ruleSeed);
    float2 offset=(.06+.88*float2(vegRand(k,0x134ab36fu),vegRand(k,0x91c76083u))-frac(q.xy/spacingM))*spacingM;
    float dz=abs(g.z)>.35 ? -dot(offset,g.xy)/g.z : 0;
    float voxelPitch=w6Grid.w*16.*exp2(geoFootprint.z);
    uint slice=asuint(int(floor((q.z+dz)/voxelPitch)));
    if(voxel) confidence*=1.-smoothstep(.42,.5,abs(frac((q.z+dz)/voxelPitch)-.5));
    seed=voxel ? vegMix(vegMix(k^vegMix(slice+0x9e3779b9u))^ruleSeed) : k;
    float3 delta=float3(offset,dz);
    return p+(axis==0?delta.xzy:axis==1?delta.zxy:delta.xyz);
}

// Reject the structured detail term across a visible occluder, opposite
// slope or depth discontinuity. The receiver's own analytic density remains
// valid if the neighboring root is not currently visible.
bool vegSameSurface(float3 root,float3 n,float pitch) {
    float3 v=root-cameraPos.xyz;
    float z=dot(v,cine[0].xyz);
    if(z<=0.) return false;
    float2 ndc=float2(dot(v,cine[1].xyz)/max(1e-8,dot(cine[1].xyz,cine[1].xyz)),
                      dot(v,cine[2].xyz)/max(1e-8,dot(cine[2].xyz,cine[2].xyz)))/z;
    if(any(abs(ndc)>=1.)) return false;
    uint w,h;
    Textures[ld_worldPosTexIdx].GetDimensions(w,h);
    int3 pixel=int3((.5+ndc*float2(.5,-.5))*float2(w,h),0);
    float4 hit=Textures[ld_worldPosTexIdx].Load(pixel);
    float3 gn=Textures[ld_normalTexIdx].Load(pixel).xyz*2-1;
    float3 gap=root-hit.xyz;
    return hit.w>1.5 && dot(gn,n)>.75 && abs(dot(gap,n))<=.085 &&
           length(gap)<clamp(2.*pitch,.18,.45);
}

struct VegTap { float4 rgba; float3 normal; };
VegTap vegMip(uint descriptor,float2 uv) {
    uint3 m=VegInput.Load3(descriptor);
    float2 q=uv*float2(m.yz)-.5;
    float2 f=frac(q);
    VegTap t=(VegTap)0;
    [unroll] for(int i=0;i<4;i++) {
        int2 d=int2(i&1,i>>1);
        uint2 c=uint2(clamp(int2(floor(q))+d,0,int2(m.yz)-1));
        uint2 pair=VegInput.Load2(4*m.x+8*(c.x+c.y*m.y));
        float4 a=w6Bytes(pair.x);
        float2 weight=lerp(1.-f,f,float2(d));
        float alpha=a.a*weight.x*weight.y;
        t.rgba+=float4(a.rgb,1.)*alpha;
        t.normal+=(2*w6Bytes(pair.y).xyz-1)*alpha;
    }
    return t;
}
float3 vegRotate(float4 q,float3 v) {
    return v+2*cross(q.xyz,cross(q.xyz,v)+q.w*v);
}
// One resolved decal per pixel plus the optical integral of all overlaps.
// This keeps footprint texture cost independent of the distribution count.
void vegProject(uint row,float3 p,float3 geom,float pitch,float spacingM,float influence,
                inout float3 rgb,inout float amount,inout float3 detail,out float alpha) {
    uint2 flags=VegInput.Load2(row+8);
    uint seed;
    float confidence;
    float3 root=vegRoot(p,geom,spacingM,flags.y,(flags.x&64u)!=0,seed,confidence);
    float4 bounds=asfloat(VegInput.Load4(row+48));
    float4 variation=asfloat(VegInput.Load4(row+64));
    float2 scales=asfloat(VegInput.Load2(row+40));
    float2 angles=asfloat(VegInput.Load2(row+96));
    uint4 mips=VegInput.Load4(row+80);
    float size=lerp(scales.x,scales.y,vegRand(seed,0x5ba38aafu))*
               lerp(variation.z,variation.w,vegRand(seed,0x5599d5a5u));
    float2 dimensions=bounds.xy*size;
    float alignment=asfloat(VegInput.Load(row+28));
    float2 dir=dot(geom.xz,geom.xz)<1e-10 ? float2(0,1) : normalize(geom.xz);
    float sn,cs;
    sincos(alignment*acos(clamp(geom.y,-1.,1.)),sn,cs);
    float3 up=float3(dir.x*sn,cs,dir.y*sn);
    float4 tilt=up.y<-.999999 ? float4(1,0,0,0) : normalize(float4(up.z,0,-up.x,1+up.y));
    sincos(lerp(angles.x,angles.y,vegRand(seed,0x38caf21bu))+
           lerp(variation.x,variation.y,vegRand(seed,0x142faa15u)),sn,cs);
    float3 right=vegRotate(tilt,float3(cs,0,-sn));
    float3 forward=vegRotate(tilt,float3(sn,0,cs));
    float3 delta=p-root;
    float2 uv=.5+(float2(dot(delta,right),dot(delta,forward))-bounds.zw*size)/dimensions;
    float4 mean=w6Bytes(mips.z);
    mean.a=asfloat(VegInput.Load(row+104));
    alpha=mean.a;
    float span=max(dimensions.x,dimensions.y);
    float factor=confidence*influence*(1.-smoothstep(.35,1.,pitch/max(.0001,span)));
    [branch] if(factor<=0 || abs(dot(delta,up))>.16 || !vegSameSurface(root,geom,pitch)) return;
    VegTap t=(VegTap)0;
    if(all(uv>=0) && all(uv<1)) {
        uint start=4*mips.x;
        float lod=clamp(log2(max(1.,pitch*VegInput.Load(start+4)/max(.0001,min(dimensions.x,dimensions.y)))),0.,float(mips.y-1));
        VegTap a=vegMip(start+16*uint(lod),uv);
        VegTap b=vegMip(start+16*min(uint(lod)+1,mips.y-1),uv);
        t.rgba=lerp(a.rgba,b.rgba,frac(lod));
        t.normal=lerp(a.normal,b.normal,frac(lod));
    }
    alpha=t.rgba.a;
    float3 local=t.normal/max(alpha,1e-5);
    float3 leaf=right*local.x+up*local.y+forward*local.z;
    detail+=factor*(leaf-geom*dot(geom,leaf))*alpha;
    rgb+=factor*(t.rgba.rgb-mean.rgb*alpha);
    // Preserve the mean outside the representative root's footprint.
    // Dense overlapping stands converge to the calibrated optical integral.
    float contrast=clamp((alpha-mean.a)/max(.1,mean.a),-1.,2.);
    amount*=1.+factor*contrast/(1.+amount);
}

float3 vegResolve(float3 world,float3 geom,uint slot,float level,inout float3 albedo,
                  inout float3 normal,inout float rough,out float projected) {
    projected=0;
    uint view=vegViews.w-1;
    float strength=vegDistance.w;
    float distanceWeight=smoothstep(vegDistance.x,vegDistance.y,distance(world,cameraPos.xyz));
    float firstLevel=min(vegDistance.z,float(w6MaxLevel()));
    float lodWeight=firstLevel>0?smoothstep(firstLevel-1.,firstLevel,level):1.;
    // Fade the projected area before overlap. At a grazing angle the near
    // silhouette stays closed longer. Delay its material replacement so
    // sparse, independently thinned tufts do not fill the same gaps twice.
    float3 viewRay=cameraPos.xyz-world;
    float grazing=1.-saturate(abs(dot(geom,viewRay))/max(1.e-6,length(viewRay)));
    float weight=distanceWeight*distanceWeight*(1.+(1.-grazing)*(1.-distanceWeight))*lodWeight;
    if(view==2) return albedo;
    if(view==4) return float3(1.-weight,weight,0);
    [branch] if(weight<=0. && view==0) return 0;
    uint band=min(31u,uint(saturate(geom.y*.5+.5)*32.));
    uint remaining=VegInput.Load(16+4*band);
    bool currentProof=RawBuffers[vegViews.x].Load(slot*148+128)==VegInput.Load(4240);
    float pitch=w6Grid.w*exp2(level);
    float spacingM=asfloat(VegInput.Load(4));
    uint source=4*VegInput.Load(12);
    float base=1.;
    [branch] if(source) base=vegSuitability(source,world);
    float eligible=0.,density=0.,optical=0.,grassMass=0.;
    float3 pigment=0,bladeSide=0;
    float bladeArea=0;
    float strongest=0.,painted=0.;
    uint choice=0;
    [loop] while(remaining) {
        uint i=firstbitlow(remaining);
        remaining&=remaining-1;
        uint packed=RawBuffers[vegViews.x].Load(slot*148+4*i);
        if(currentProof && (packed&0x80000000u) && view!=5) continue;
        float moment=asfloat(packed&0x7fffffffu);
        if(moment<=0.) continue;
        uint row=144+128*i;
        float4 gate=asfloat(VegInput.Load4(row+16));
        float2 heightRange=asfloat(VegInput.Load2(row+32));
        if(geom.y<gate.y || geom.y>gate.z || world.y<heightRange.x || world.y>heightRange.y) continue;
        uint3 masks=VegInput.Load3(row);
        if(masks.z&32u) continue;
        eligible=1.;
        float admission=(masks.z&64)?((masks.z&128)?(source?base:0.):1.):base;
        [branch] if(masks.x) {
            float4 v=vegField(masks.x,world,false,geom,pitch);
            admission=(masks.z&8) ? v.r+admission*(1.-v.g) : v[masks.z&3u];
            if(masks.z&4) admission=1.-admission;
        }
        admission=saturate(admission*gate.x);
        bool blade=(masks.z&16u)!=0;
        if(blade) { admission=min(admission,1.-grassMass); grassMass+=admission; }
        if(admission<=0.) continue;
        density+=admission;
        float3 color=w6Bytes(VegInput.Load(blade?8:row+88)).rgb;
        if(!blade && vegTexture.w>=5u)
            color=asfloat(VegInput.Load3(row+116));
        float paint=0.;
        [branch] if(masks.y) {
            float4 tint=vegField(masks.y,world,true,geom,pitch);
            paint=tint.a*(blade?1.:w6Bytes(VegInput.Load(row+92)).a);
            color=lerp(color,tint.rgb,paint);
        }
        float amount=moment*admission;
        if(!blade && amount>strongest) {
            strongest=amount;
            choice=row;
            painted=paint;
        }
        if(blade) {
            // The side of a tapered procedural blade has two occluded base
            // vertices and one tip (grassGeometry + GrassVS). Only the added
            // side projection uses their mean. Asset pigments stay untinted.
            const float3 profile=(2.*.42*.42+float3(1.34,1.14,1.))/3.;
            bladeArea+=amount;
            bladeSide+=amount*color*lerp(profile,1.,paint);
        }
        pigment+=amount*color;
        optical+=amount;
    }
    if(view==5) return eligible*float3(saturate(geom.y),1.-abs(geom.y),saturate(-geom.y));
    if(view==7) return saturate(density).xxx;
    if(optical<=0.) return view==3?albedo:0.;
    float3 leaf=pigment/optical;
    float3 detail=0;
    float alpha=0;
#ifndef CACHED_COVERAGE
    // The automatic and timing modes use actual page data only.
    float projection=vegTexture.w<5u ? 1. : 0.;
    [branch] if(choice && (projection>0. || view==8)) {
        float variation=(view==8?1.:vegControls.x*projection)*(1.-painted)*strongest/optical;
        vegProject(choice,world,geom,pitch,spacingM,variation,leaf,optical,detail,alpha);
    }
#endif
    // Camera and artist controls never enter resident moments. Keep tiny
    // clusters linear where 1-exp(-x) would round to zero in float.
    float coarse=smoothstep(vegBoost.x,vegBoost.y,level);
    float extra=vegBoost.w*grazing*(.5+.5*grazing);
    leaf+=(bladeSide-leaf*bladeArea)*(extra/((1.+extra)*max(optical,1.e-8)));
    float tau=optical*strength*lerp(1.,vegBoost.z,coarse)*(1.+extra)*weight;
    float coverage=tau<.001 ? tau*(1.-.5*tau) : 1.-exp(-tau);
    detail*=vegControls.y;
    [branch] if(vegTexture.w && coverage>0.) {
        // The built-in blade color is a uniform interpolation of two endpoints.
        float3 spread=float3(.055,.089,.009)*.288675;
        if(choice) spread=lerp(w6Bytes(VegInput.Load(choice+112)).rgb,spread,saturate(bladeArea/optical));
        meadowSurface(slot,world,geom,level,pitch,1.-painted,spread,coverage,leaf,detail);
    }
    projected=coverage;
    if(view==9 || view==12) return coverage.xxx;
    if(view==10) return saturate(leaf)*coverage;
    // Optional, luminance-matched color spill only on exposed soil. Leave
    // unlit probes, the asset, GI and the actual coverage term untouched.
    if(vegStatsParams.z>0 && (view==0 || view==14)) {
        const float3 lum=float3(.2126,.7152,.0722);
        float3 soil=saturate(leaf*(dot(albedo,lum)/max(.02,dot(leaf,lum))));
        albedo=lerp(albedo,soil,vegStatsParams.z*coverage);
    }
    albedo=lerp(albedo,saturate(leaf),coverage);
    // Filter the covered rock relief out even after footprint detail
    // has reached its mean. Leave the exposed part and macro slope intact.
    float eraseRelief=vegTexture.w>=3 && vegTexture.w<=7 ? max(vegControls.y,vegMorph.y) : vegControls.y;
    normal=normalize(lerp(normal,geom,coverage*eraseRelief)+coverage*detail);
    rough=lerp(rough,.55,coverage*vegControls.z);
    if(view==1) return coverage.xxx;
    if(view==8) return alpha.xxx;
    return albedo;
}
// Exactly the material resolver's trilinear weight. On a missing fine
// footprint w6ResolveLevel returns a complete integral parent level. On a
// missing blend neighbor it returns the fine level, also integral.
float3 vegBlend(float3 world,float3 geom,inout W6Material m,float level,inout float3 normal,inout float occlusion) {
    if(vegViews.w==7) return float3(level/12.,frac(level),1.-level/12.);
    float f=smoothstep(0.,1.,frac(level));
    float3 result=0,shaded=0;
    float4 mixed=0;
    float projected=0;
    [loop] for(uint i=0;i<(f>0.?2u:1u);++i) {
        uint slot=i?m.coarseSlot:m.slot;
        float3 n=normal;
        float4 color=m.color;
        color.rgb+=(float(i)-f)*m.albedoDelta;
        float weight=i?f:1.-f;
        float amount;
        result+=weight*vegResolve(world,geom,slot,floor(level)+i,color.rgb,n,color.a,amount);
        projected+=weight*amount;
        mixed+=weight*color;
        shaded+=weight*n;
    }
    if(vegTexture.w>=4 && vegTexture.w<=7) {
        float canopy=projected*vegMorph.y;
        // Suppress fine-scale rock occlusion only under leaves. Keep the
        // broad slope, shadows and visibility in the normal lighting pass.
        occlusion=lerp(occlusion,1.,canopy);
        // Downweight fine contrast using the resident parent only within
        // the actual blend. Both endpoints remain exact and independent.
        if(f>0.) mixed.rgb+=m.albedoDelta*(f*(1.-f)*canopy*(1.-projected));
    }
    m.color=mixed;
    normal=normalize(shaded);
    return result;
}
#undef VegInput
#endif
