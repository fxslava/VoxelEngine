#ifndef VISTA_MATERIAL
#define VISTA_MATERIAL
#include "vistaOptics.hlsli"
#define VistaIn RawBuffers[vegViews.z]
// VistaMix, RGB10 equiprobable bins sorted by luminance. Integrate once
// per region. Field edits switch immediately to the signed mask variant.
struct VistaLocal {
    float4 pigment,side,response,surface;
    uint row;
    float3 palette;
};
float3 vistaColor(uint code) { return float3(uint3(code,code>>10,code>>20)&1023)/1023.; }
float3 vistaPalette(uint addr,float grain) {
    // Smooth across adjacent quantiles. Cubic grain is concentrated about
    // zero, a soft CDF stretches the tails without a hashed pixel choice.
    float x=31.*smoothstep(-.78,.78,grain);
    uint2 pair=VistaIn.Load2(addr+80+4*min(uint(x),30u));
    return lerp(vistaColor(pair.x),vistaColor(pair.y),x-min(floor(x),30.));
}
VistaLocal vistaMixture(float3 p,float3 n,float pitch,float grain) {
    VistaLocal m=(VistaLocal)0;
#ifndef VISTA_FIELDS
    uint2 table=VistaIn.Load2(4248);
    float2 y=asfloat(VistaIn.Load2(4256));
    if(p.y<y.x || p.y>y.y) return m;
    uint addr=0;
    [loop] for(uint i=0;i<table.y;i++) {
        uint next=table.x+i*208;
        if(n.y<asfloat(VistaIn.Load(next+68))) break;
        addr=next;
    }
    if(!addr) return m;
    m.pigment=asfloat(VistaIn.Load4(addr));
    if(VistaIn.Load(4264)) {
        uint map=4*VistaIn.Load(12);
        m.pigment.w*=map?vegSuitability(map,p):0.;
    }
    m.side=asfloat(VistaIn.Load4(addr+16));
    m.response=asfloat(VistaIn.Load4(addr+32));
    m.surface=asfloat(VistaIn.Load4(addr+48));
    m.row=VistaIn.Load(addr+64);
    m.palette=vistaPalette(addr,grain);
#else
    uint left=VistaIn.Load(16+4*min(31u,uint(saturate(.5+.5*n.y)*32.)));
    uint source=4*VistaIn.Load(12);
    float base=1,grass=0,best=0;
    if(source) base=vegSuitability(source,p);
    [loop] while(left) {
        uint i=firstbitlow(left);
        left&=left-1;
        uint row=144+128*i;
        float3 gate=asfloat(VistaIn.Load3(row+16));
        float2 height=asfloat(VistaIn.Load2(row+32));
        uint3 masks=VistaIn.Load3(row);
        if((masks.z&32) || n.y<gate.y || n.y>gate.z || p.y<height.x || p.y>height.y) continue;
        float w=(masks.z&64)?((masks.z&128)?(source?base:0.):1.):base;
        if(masks.x) {
            float4 v=vegField(masks.x,p,false,n,pitch);
            w=(masks.z&8)?v.x+w*(1-v.y):v[masks.z&3];
            if(masks.z&4) w=1-w;
        }
        w=saturate(w*gate.x);
        bool blade=(masks.z&16)!=0;
        if(blade) { w=min(w,1-grass); grass+=w; }
        if(w<=0) continue;
        uint a=VistaIn.Load(4244)+208*i;
        float4 pigment=asfloat(VistaIn.Load4(a));
        float mass=w*pigment.w;
        float3 tint=vistaPalette(a,grain);
        float4 side=asfloat(VistaIn.Load4(a+16));
        if(masks.y) {
            float4 paint=vegField(masks.y,p,true,n,pitch);
            paint.a*=blade?1.:w6Bytes(VistaIn.Load(row+92)).a;
            pigment.rgb=lerp(pigment.rgb,paint.rgb,paint.a);
            tint=lerp(tint,paint.rgb,paint.a);
            if(blade) side.rgb=lerp(side.rgb,paint.rgb,paint.a);
        }
        m.pigment+=mass*float4(pigment.rgb,1);
        m.palette+=mass*tint;
        m.response+=mass*asfloat(VistaIn.Load4(a+32));
        m.surface+=mass*asfloat(VistaIn.Load4(a+48));
        m.side+=mass*side;
        if(!blade && mass>best) { best=mass; m.row=row; }
    }
    float inv=rcp(max(1e-8,m.pigment.w));
    m.pigment.rgb*=inv;
    m.palette*=inv;
    m.response*=inv;
    m.surface*=inv;
    m.side*=inv;
#endif
    return m;
}

// Signed world-space sediment with a shared frequency band across pages.
// The cached projected tile is a residual only. Eligibility and dominant
// cluster material always come from the current receiver's distribution.
float4 vistaGrain(uint slot,float3 p,float3 n,float level) {
    float4 g=vegGrain(slot,p,level,vegGrainParams.x);
    g*=1.-.44*smoothstep(vegStatsParams.y-2.,vegStatsParams.y,vegPhysicalLevel(level));
    if(vegBakedMeadow(level)) {
        float4 d=meadowCached(slot,p,w6Grid.w*exp2(level));
        g+=vegGrainParams.z*smoothstep(.35,.8,n.y)*float4(d.x+d.y,d.z,0,d.w);
    }
    return g;
}

struct VistaPatch { float4 pigment,surface; float3 tangent; };
VistaPatch vistaTap(uint addr,float2 uv) {
    uint4 dir=VistaIn.Load4(addr);
    float2 q=uv*dir.yz-.5,f=frac(q);
    VistaPatch t=(VistaPatch)0;
    [unroll] for(int i=0;i<4;i++) {
        int2 d=int2(i&1,i>>1);
        uint2 c=uint2(clamp(int2(floor(q))+d,0,int2(dir.yz)-1));
        uint pixel=c.x+c.y*dir.y;
        uint2 pair=VistaIn.Load2(4*dir.x+8*pixel);
        float4 rgb=w6Bytes(pair.x);
        float2 w=lerp(1.-f,f,float2(d));
        float area=w.x*w.y,alpha=rgb.w*area;
        t.pigment+=float4(rgb.rgb,1)*alpha;
        t.tangent+=(2*w6Bytes(pair.y).xyz-1)*alpha;
        float4 m=dir.w?w6Bytes(VistaIn.Load(4*(dir.w+pixel))):float4(1.-.35*rgb.a,.85,.68,.2);
        t.surface+=float4(1.-m.x,m.yzw)*float4(area,alpha,alpha,alpha);
    }
    return t;
}

// Use the local tangent sweep and a bounded slab. Ground loss is sampled
// by area. Leaf channels are premultiplied until both mips are combined.
VistaPatch vistaProject(uint row,float3 p,float3 n,float pitch,float gain) {
    VistaPatch t=(VistaPatch)0;
    uint seed;
    float confidence;
    uint2 flags=VistaIn.Load2(row+8);
    float4 bounds=asfloat(VistaIn.Load4(row+48));
    float4 var=asfloat(VistaIn.Load4(row+64));
    float2 scale=asfloat(VistaIn.Load2(row+40));
    float2 yaw=asfloat(VistaIn.Load2(row+96));
    // A cluster occupies several planting cells. Sampling its center at every
    // blade pitch prints a regular lattice into otherwise dense foliage.
    float span=.65*min(bounds.x,bounds.y)*.25*(scale.x+scale.y)*(var.z+var.w);
    float cell=max(asfloat(VistaIn.Load(4)),span);
    // Offset the representative domain continuously. Keep the patch itself
    // rigid in its local tangent frame and evaluate eligibility at p.
    float3 warp=.41*cell*sin((p.yzx+.37*p.zxy)*(1.27/cell));
    float3 root=vegRoot(p+warp,n,cell,flags.y,(flags.x&64)!=0,seed,confidence)-warp;
    float size=lerp(scale.x,scale.y,vegRand(seed,0x5ba38aafu))*lerp(var.z,var.w,vegRand(seed,0x5599d5a5u));
    float s,c;
    sincos(lerp(yaw.x,yaw.y,vegRand(seed,0x38caf21bu))+lerp(var.x,var.y,vegRand(seed,0x142faa15u)),s,c);
    float4 rotation=n.y<-.999999?float4(1,0,0,0):normalize(float4(n.z,0,-n.x,1+n.y));
    float3 right=vegRotate(rotation,float3(c,0,-s)),front=vegRotate(rotation,float3(s,0,c));
    float3 delta=p-root;
    float2 uv=.5+(float2(dot(delta,right),dot(delta,front))/max(size,.0001)-bounds.zw)/max(bounds.xy,.0001);
    if(any(uv<0) || any(uv>=1) || abs(dot(delta,n))>.16 || confidence<=0) return t;
    uint2 levels=VistaIn.Load2(row+80);
    uint addr=4*levels.x;
    float lod=clamp(log2(max(1.,pitch*VistaIn.Load(addr+4)/max(.0001,size*min(bounds.x,bounds.y)))),0.,float(levels.y-1));
    VistaPatch a=vistaTap(addr+16*uint(lod),uv);
    VistaPatch b=vistaTap(addr+16*min(uint(lod)+1,levels.y-1),uv);
    float f=frac(lod);
    float3 normal=lerp(a.tangent,b.tangent,f);
    t.tangent=(right*normal.x+front*normal.z)*confidence*gain;
    t.pigment=lerp(a.pigment,b.pigment,f)*confidence*gain;
    t.surface=lerp(a.surface,b.surface,f)*confidence*gain;
    return t;
}

struct VistaLight { float4 response; float cover,visibility; };
float3 vistaBlend(float3 p,float3 n,inout W6Material m,float level,inout float3 N,
                  inout float geoAOValue,out VistaLight light) {
    light=(VistaLight)0;
    light.visibility=1;
    float3 sight=cameraPos.xyz-p;
    float range=length(sight);
    float grazing=1.-saturate(abs(dot(n,sight))/max(1e-6,range));
    float d=smoothstep(vegDistance.x,vegDistance.y,range);
    float fade=d*d*(1.+(1.-grazing)*(1.-d));
    float pitch=w6Grid.w*exp2(level);
    float f=smoothstep(0.,1.,frac(level));
    float l=floor(level);
    float4 g=vistaGrain(m.slot,p,n,l);
    [branch] if(f>0) g=lerp(g,vistaGrain(m.coarseSlot,p,n,l+1),f);
    VistaLocal mix=vistaMixture(p,n,pitch,g.x);
    float mass=mix.pigment.w;
    if(mass<=0.) return 0;
    float extra=vegBoost.w*grazing*(.5+.5*grazing);
    float3 leaf=mix.pigment.rgb;
    leaf+=(mix.side.rgb-leaf*mix.side.w)*(extra/(1.+extra));
    float start=min(vegDistance.z,float(w6MaxLevel()));
    float2 levels=float2(l,l+1);
    float2 gate=start>0?smoothstep(start-1.,start,levels):1.;
    float2 tau=mass*vegDistance.w*(1.+extra)*fade*gate*lerp(1.,vegBoost.z,smoothstep(vegBoost.x,vegBoost.y,levels));
    float2 cov=1.-exp(-tau);
    float amount=lerp(cov.x,cov.y,f);
    float projected=abs(vegControls.w)==1?1.:1.-smoothstep(vegStatsParams.x-1.,vegStatsParams.x+1.,vegPhysicalLevel(level));
    VistaPatch patch=(VistaPatch)0;
    [branch] if(projected>0 && mix.row && vistaSurface.x>0)
        patch=vistaProject(mix.row,p,n,pitch,projected*vistaSurface.x);

    float nearWeight=1.-smoothstep(.025,.12,pitch);
    float rootShape=.45;
    [branch] if(nearWeight>0 && vistaContact.x>0) {
        uint seed;
        float confidence;
        float3 delta=p-vegRoot(p,n,asfloat(VistaIn.Load(4)),0,(VistaIn.Load(152)&64)!=0,seed,confidence);
        float stretch=1.+.6*vegRand(seed,0x1a356c1u);
        delta.xz*=float2(stretch,rcp(stretch));
        float r=length(delta)/vistaContact.y;
        rootShape=lerp(rootShape,pow(saturate(1.-r*r),vistaContact.z),confidence*nearWeight);
    }
    float grain=clamp(g.x,-1.,1.);
    float variation=vegGrainParams.y*grain;
    float contactMass=mass*vistaContact.w*(.26+.77*rootShape+.55*(1.-mix.surface.x)+.34*variation+1.7*patch.surface.x);
    float ground=1.-vistaContact.x*(1.-exp(-max(0.,contactMass)));
    float a=patch.pigment.a;
    float3 surface=mix.surface.yzw*(1.-a)+patch.surface.yzw;
    float self=1.-vistaSurface.z*saturate(1.-surface.x-.27*variation+.07*surface.z);
    amount+=.9*min(amount,1.-amount)*clamp(variation+.5*(a-projected*mix.pigment.a*0.015),-1.,1.);
    light.visibility=max(vistaSurface.y,lerp(ground,self,amount));
    light.cover=amount;
    light.response=mix.response;
    float3 bend=g.yzw-n*dot(g.yzw,n);
    float3 detail=vegMorph.x*(patch.tangent-vegGrainParams.y*(.65+surface.z)*bend);
    N=normalize(lerp(N,n,amount*max(vegControls.y,vegMorph.y))+amount*detail);
    geoAOValue=lerp(geoAOValue,1.,amount*vegMorph.y);
    float rough=saturate(surface.y-vistaSurface.w*variation*.45);
    m.color.a=lerp(m.color.a,rough,amount*vegControls.z);
    // The last quantile may contain a very bright flower or a stone. Avoid
    // turning its entire coarse sediment lobe into a highlight.
    float3 chroma=mix.palette-mix.pigment.rgb;
    float knee=.06+2.*dot(mix.pigment.rgb,float3(.2126,.7152,.0722));
    float peak=max(abs(chroma.x),max(abs(chroma.y),abs(chroma.z)));
    leaf+=vegGrainParams.w*variation*leaf+vegStatsParams.w*chroma*(knee/(knee+peak));
    leaf+=vegControls.x*(patch.pigment.rgb-a*leaf);
    float3 soil=m.color.rgb;
    if(vegStatsParams.z>0) {
        const float3 lum=float3(.2126,.7152,.0722);
        soil=lerp(soil,saturate(leaf*(dot(soil,lum)/max(.02,dot(leaf,lum)))),vegStatsParams.z*amount);
    }
    m.color.rgb=lerp(soil,saturate(leaf),amount);
    return amount.xxx;
}
#undef VistaIn
#endif
