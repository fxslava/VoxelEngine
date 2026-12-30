#ifndef ISOLITH_GEO_GENERATOR
#define ISOLITH_GEO_GENERATOR
// Bed-Cracks / Math volume adaptation. A study unit spans 128 world metres.
// The caller supplies geoWeights at arbitrary world anchors and geoPalette.
// The fused result is independent of brick, LOD, view and dispatch order.
#include "geoTuning.hlsli"
struct GeoSample {
    float3 albedo;
    float height; // 0.5 is zero relief. One normalized unit spans 32 metres.
    uint cellID;
    uint paletteID;
};

uint geoAvalanche(uint a) {
    a ^= a >> 16;
    a *= 0x7feb352du;
    a ^= a >> 15;
    a *= 0x846ca68bu;
    return a ^ (a >> 16);
}
// Distribute the unsigned multiply over a lattice origin and its offset.
// The origin product is common to all taps and fixed offsets fold to uint
// constants. Keep the octant salt tied to the final signed site, including
// offsets that cross zero. The signed shift produces an all-bits sign mask.
uint3 geoAxisKeys(int3 origin,int3 offset) {
    const uint3 prime=uint3(0x9e3779b9u,0x85ebca77u,0xc2b2ae3du);
    const uint3 salt=uint3(0x4275aad3u,0xc147a175u,0x153fa881u);
    uint3 site=asuint(origin)+asuint(offset);
    uint3 product=asuint(origin)*prime+asuint(offset)*prime;
    return product^(asuint(asint(site)>>31)&salt);
}
uint geoOffsetKey(int3 origin,int3 offset,uint stream) {
    uint3 v=geoAxisKeys(origin,offset);
    return geoAvalanche(v.x^v.y^v.z^stream);
}
uint geoKey(int3 p,uint stream) {
    return geoOffsetKey(p,0,stream);
}
float3 geoRandom(uint h) {
    return float3(uint3(h,h>>10,h>>20)&1023u)*(1./1024.);
}
float geoUnit(uint h) { return float(h>>8)*(1./16777216.); }
// APPROXIMATE. The final XOR only changes the low 16 bits. Use the
// unsigned product directly as a fixed-point noise value, retaining
// the high bits and all signed lattice keys. Never use for site IDs.
float4 geoNoiseCorners(uint4 v) {
    v^=v>>16;
    v*=0x7feb352du;
    v^=v>>15;
    v*=0x846ca68bu;
    return float4(v)*(1./4294967296.);
}
float geoNoise(float3 q,uint stream) {
    int3 i=int3(floor(q));
    float3 f=frac(q);
    float3 s=f*f*(3.-2.*f);
    // Six signed axis keys and four shared XY combinations give all
    // eight corner hashes. Preserve the interpolation order.
    uint3 lo=geoAxisKeys(i,0),hi=geoAxisKeys(i,1);
    uint4 xy=uint4(lo.x,hi.x,lo.x,hi.x)^uint4(lo.yy,hi.yy);
    uint4 bottom=xy^(lo.z^stream),top=xy^(hi.z^stream);
    float4 a=geoNoiseCorners(bottom);
    float4 b=geoNoiseCorners(top);
    a=lerp(a,b,s.z);
    float2 c=lerp(a.xy,a.zw,s.y);
    return lerp(c.x,c.y,s.x);
}

// APPROXIMATE P14. Interpolate the four vertices of the containing
// tetrahedron for high-frequency noise. The endpoints and shared faces
// keep the lattice hash, smoothstep and world pitch. Ties give zero
// weight to the ambiguous vertex. Keep the bed and rock warp trilinear.
float geoFineNoise(float3 q,uint stream) {
    int3 i=int3(floor(q));
    float3 f=frac(q);
    float3 s=f*f*(3.-2.*f);
    float lower=min(s.x,s.y),upper=max(s.x,s.y);
    float lo=min(lower,s.z),mid=max(lower,min(upper,s.z)),hi=max(upper,s.z);
    uint3 a=geoAxisKeys(i,0),b=geoAxisKeys(i,1);
    uint3 first=(a^b)&(0u-uint3(s==hi));
    uint3 last=(a^b)&(0u-uint3(s==lo));
    uint x=a.x^a.y^a.z^stream;
    uint y=b.x^b.y^b.z^stream;
    float4 values=geoNoiseCorners(uint4(x,x^first.x^first.y^first.z,y^last.x^last.y^last.z,y));
    return dot(values,float4(1.-hi,hi-mid,mid-lo,lo));
}

// Wave kernel adapted from afl_ext 2017-2024 (MIT), as in Rock 07.
// xy is the study direction, z frequency and w amplitude. Constant table
// shared by both layers. The Y direction of the 3D wave changes by octave.
static const float4 geoWaves[20]={
    float4(0,1,1,1),
    float4(0.780610999,0.6250171744,1.18,0.8),
    float4(0.9757905618,-0.2187070634,1.3924,0.64),
    float4(0.4391607205,-0.898408516,1.643032,0.512),
    float4(-0.4268245764,-0.9043344409,1.93877776,0.4096),
    float4(-0.972706102,-0.232040598,2.287757757,0.32768),
    float4(-0.7890914624,0.6142757231,2.699554153,0.262144),
    float4(-0.01368533035,0.9999063515,3.185473901,0.2097152),
    float4(0.7719843294,0.6356415619,3.758859203,0.16777216),
    float4(0.9786922588,-0.2053325656,4.435453859,0.134217728),
    float4(0.4514146111,-0.8923143218,5.233835554,0.1073741824),
    float4(-0.4144084894,-0.9100909866,6.175925953,0.08589934592),
    float4(-0.9694394573,-0.245330672,7.287592625,0.06871947674),
    float4(-0.7974241313,0.6034192197,8.599359298,0.05497558139),
    float4(-0.02736809748,0.9996254235,10.14724397,0.04398046511),
    float4(0.7632130694,0.6461468956,11.97374789,0.03518437209),
    float4(0.9814106498,-0.1919196096,14.12902251,0.02814749767),
    float4(0.4635839531,-0.8860529998,16.67224656,0.02251799814),
    float4(-0.4019147848,-0.915677075,19.67325094,0.01801439851),
    float4(-0.9659912394,-0.2585747964,23.21443611,0.01441151881)
};
float geoWavesAt(float3 q,uint octaves) {
#ifdef GEO_AUTHORED
    q/=geoTuning.detail.y;
    float amplitude=1.;
#endif
    float h=0.,norm=0.;
#if (!defined(GEO_UNPRUNED) || defined(GEO_MATCH_LOOPS)) && !defined(GEO_LOOP_WAVES)
    [unroll(20)]
#else
    [loop]
#endif
    for(uint j=0;j<octaves;++j) {
        float4 w=geoWaves[j];
#ifdef GEO_AUTHORED
        w.w*=amplitude;
        amplitude*=.85+.15*geoTuning.detail.z;
#endif
        float3 axis=float3(w.x,.45*w.x-.38*w.y,w.y);
        float s,c;
        sincos(dot(axis,q)*w.z,s,c);
        float wave=exp(s-1.)*w.w;
        h+=wave;
        norm+=w.w;
        q-=axis*(wave*c*.38);
    }
    return h/norm-.5;
}

struct GeoSite {
    float score;
    float3 d; // signed site position relative to query, in lattice units
    uint key;
};
struct GeoPair {
    GeoSite a,b;
    float third;
};
void geoConsider(inout GeoPair pair,GeoSite c) {
    bool first=c.score<pair.a.score;
    bool second=c.score<pair.b.score;
    pair.third=min(pair.third,max(pair.b.score,c.score));
    pair.b.d=first?pair.a.d:(second?c.d:pair.b.d);
    pair.b.key=first?pair.a.key:(second?c.key:pair.b.key);
    pair.b.score=min(pair.b.score,max(pair.a.score,c.score));
    pair.a.d=first?c.d:pair.a.d;
    pair.a.key=first?c.key:pair.a.key;
    pair.a.score=min(pair.a.score,c.score);
}

// APPROXIMATE P14. A site entering/leaving the eight surrounding
// centers must not win solely because the stencil changed. Raise the
// scores over the last 1/12 of the support. At the endpoint the slab
// lower bound is 6.25*.79^2 - 6 + 5 = 2.90, beyond even the largest
// dense center score plus the fissure and third-face support (2.20).
float3 geoBorder(float3 local) {
    float3 f=saturate(1.-12.*abs(local));
    return f*f;
}
int3 geoOctant(float3 p) {
    return int3(p.x<0.?-1:1,p.y<0.?-1:1,p.z<0.?-1:1);
}
int3 geoCorner(int i) {
    return int3(i&1,(i>>1)&1,(i>>2)&1);
}
void geoBlocks(inout GeoPair pair,float3 q,uint seed,bool slab) {
    float stride=slab?2.5:1.;
    float3 grid=q/stride;
    int3 origin=int3(floor(grid));
    float3 local=frac(grid)-.5;
    int3 side=geoOctant(local);
    float3 penalty=5.*geoBorder(local);
    [loop] for(int z=0;z<2;++z)
    [unroll] for(int j=0;j<4;++j) {
        int3 corner=int3(j&1,j>>1,z);
        int3 offset=side*corner;
        GeoSite c;
        c.key=geoOffsetKey(origin,offset,seed);
        c.d=(float3(offset)-local+(geoRandom(c.key)-.5)*(slab?.42:.24)*GEO_FACTOR(morph.y))*stride;
        c.score=dot(c.d,c.d)+dot(float3(corner),penalty);
        if(slab) c.score-=6.*GEO_FACTOR(morph.x)*pow(geoUnit(geoAvalanche(c.key^0x79aaf893u)),23./15.625);
        geoConsider(pair,c);
    }
}
float geoBlockHeight(GeoSite c,float3 warp,uint octaves) {
    float3 local=(warp-c.d)*.1;
    float3 slope=geoRandom(geoAvalanche(c.key^0xe2c43aebu))*2.-1.;
    float elevation=(geoUnit(geoAvalanche(c.key^0x34cf751du))-.5)*.024;
    float3 q=local*18.+geoRandom(geoAvalanche(c.key^0xb2ee967fu))*50.;
    return dot(local,slope)*.34*GEO_FACTOR(morph.w)+elevation+.12*geoWavesAt(q,octaves);
}
struct GeoObject {
    float h;
    uint key;
    float3 anchor;
    uint component;
};

// Blend controls before traversing either block lattice or the deposit
// bands. The endpoints retain the Wave 12 presets. A contact between
// talus and intact rock has extra exposed faces, without moving the sites.
struct GeoControls {
    float loose, rounding, sand, deposit;
    float warp, bedding, foliation, infill;
    float fractureDepth, fractureChance, overlap;
};
GeoControls geoControls(float4 w,float4 params) {
    GeoControls c;
#ifdef GEO_AUTHORED
    float granite=min(w.x,geoTuning.granite);
    params.z*=geoTuning.deposits.y;
    params.w*=geoTuning.deposits.w;
#else
    float granite=geoGranite()?w.x:0.;
#endif
    float sandstone=w.x-granite;
#ifdef GEO_AUTHORED
    c.sand=saturate(w.z*geoTuning.gravel.w);
    c.rounding=saturate((c.sand+w.w)*geoTuning.gravel.z);
    c.loose=saturate(w.y*geoTuning.deposits.z+c.sand+w.w);
#else
    c.sand=w.z;
    c.rounding=w.z+w.w;
    c.loose=w.y+c.rounding;
#endif
    c.deposit=saturate(sandstone+c.loose);
    c.warp=clamp(params.y,0.,1.5);
    c.bedding=sandstone*max(0.,params.z);
    c.foliation=granite*max(0.,params.z);
    c.infill=max(0.,params.w);
    float contact=4.*w.y*saturate(1.-c.loose);
    c.fractureDepth=(1.+2.*granite+contact)*GEO_FACTOR(deposits.x);
    c.fractureChance=lerp(.76,1.,contact);
    c.overlap=1.55*(1.32-1.)*(1.-.5*contact);
    return c;
}

float geoFissure(GeoPair p,float3 q,uint seed,float chance) {
    // A cut belongs to an unordered pair of cells. Resolve its orientation
    // canonically, then taper both at the centre guard and the third face.
    uint key=geoAvalanche(p.a.key^p.b.key^seed);
    float3 dice=geoRandom(key);
    float gap=p.b.score-p.a.score;
    if(dice.x>=chance || gap>.9) return 0.;
    float3 normal=(p.b.d-p.a.d)*(p.a.key<p.b.key?1.:-1.);
    float inverseSpan=rsqrt(max(1.e-10,dot(normal,normal)));
    normal*=inverseSpan;
    float3 t=normalize(cross(normal,abs(normal.y)<.8?float3(0,1,0):float3(1,0,0)));
    float s=gap*(.5*inverseSpan)*(p.a.key<p.b.key?-1.:1.);
    float offset=dot(.5*(p.a.d+p.b.d),t)+.42*(dice.y-.5);
    float age=abs(s)/(.79*(.48+.52*dice.z));
    // Bound the two value noises by .0365 together, and width by
    // .019. Only samples inside this tube need the noise or guard.
    float lineDistance=offset-s*(dice.y-.5)*.84;
    [branch] if(abs(lineDistance)>.056 || age>1.001 || s>.116) return 0.;
    float kink=.054*(geoFineNoise(q*7.5,key)-.5)+.019*(geoFineNoise(q*23.,key)-.5);
    float width=.019*max(.16,1.-.84*age);
    float cut=saturate(1.-abs(lineDistance-kink)/width);
    float guard=smoothstep(.245,.395,sqrt(min(dot(p.a.d,p.a.d),dot(p.b.d,p.b.d))));
    return cut*(1.-smoothstep(.028,.115,s))*(1.-smoothstep(.42,1.,age))*
        guard*smoothstep(0.,.14,p.third-p.b.score);
}
GeoObject geoLayer(float3 world,uint seed,uint octaves,GeoControls controls) {
    float3 p=world*(10./128.)/GEO_FACTOR(morph.z);
    float3 warp=(float3(geoNoise(p*1.2,seed+7),geoNoise(p*1.2,seed+19),
                        geoNoise(p*1.2,seed+47))-.5)*(.39*controls.warp);
    float3 q=p+warp;
    GeoPair pair=(GeoPair)0;
    pair.a.score=pair.b.score=pair.third=1.e5;
    geoBlocks(pair,q,seed,false);
    geoBlocks(pair,q,seed^0x9fe5a9c7u,true);
    GeoObject rock;
    rock.h=geoBlockHeight(pair.a,warp,octaves);
    rock.key=pair.a.key;
    rock.anchor=world+(pair.a.d+warp)*(128./10.)*GEO_FACTOR(morph.z);
    rock.component=0;
    float gap=pair.b.score-pair.a.score;
    float overlap=saturate(1.-gap/controls.overlap);
#ifndef GEO_UNPRUNED
    [branch] if(overlap>0.)
#endif
    {
        float bh=geoBlockHeight(pair.b,warp,octaves)-.055*pow(1.-overlap,1.5);
        float bWeight=overlap*exp2(clamp((bh-rock.h)/.012,-48.,48.));
        rock.h=lerp(rock.h,bh,bWeight/(1.+bWeight));
    }
    rock.h-=controls.fractureDepth*.0045*geoFissure(pair,q,seed,controls.fractureChance);
    return rock;
}
// STRATA 2. Dip on the horizontal reference plane, with genuine vertical
// dependence and common contacts approached from either side.
float2 geoBedding(float3 p,float h,uint seed) {
    float along=dot(p.xz,float2(.93358,.35837));
    float dip=dot(p.xz,float2(-.35837,.93358))+.72*p.y;
    float bend=.024*(geoNoise(p*3.3,seed)-.5);
    float u=(dip+.49*h+bend)/.086+19.36;
    u+=.26*(geoNoise(float3(5.*along,p.y,u*.71),seed+1)-.5)
      +.091*(geoNoise(p*32.1,seed+2)-.5)+.028*(geoNoise(p*93.7,seed+3)-.5);
    int i=int(floor(u));
    float contact=i+.44*(geoUnit(geoAvalanche(seed+uint(i)))-.5);
    if(u<contact) --i;
    float left=i+.44*(geoUnit(geoAvalanche(seed+uint(i)))-.5);
    float right=i+1.+.44*(geoUnit(geoAvalanche(seed+uint(i+1)))-.5);
    float f=(u-left)/(right-left);
    float3 r=geoRandom(geoAvalanche(seed+uint(i)+173));
    float core=geoNoise(float3(along*7.2,p.y*5.,i),seed+4);
    float hardness=clamp(.17+.71*r.x+.19*(core-.5),.08,.97);
    float width=lerp(.11,.35,r.y)*(.74+.52*core);
    float seam=1.-smoothstep(width*.32,width,abs(f-(.38+.23*r.x)));
    float ledge=smoothstep(.0,.18,f)*(1.-smoothstep(.76,1.,f));
    float weak=(1.-hardness)*(.37*ledge+.78*seam);
    weak=saturate(weak+.21*seam*(1.-weak)+.135*r.x*(1.-smoothstep(.018,.089,abs(f-.83))));
    float exposure=.68+.48*core+.16*geoNoise(p*48.3,seed+5);
    float cut=.017*exposure*weak*weak;
    float d=min(u-left,right-u)*.086;
    float segment=along/.245;
    uint id=geoKey(int3(floor(segment),i+int(f>.5),0),seed+6);
    if(geoUnit(id)<.21 && d<.00184) {
        float breadth=.00092*(.72+.50*geoNoise(p*93.,seed+7));
        float taper=1.-smoothstep(.1,.36,abs(frac(segment)-.5));
        cut+=.0016*taper*saturate(1.-d/breadth);
    }
    return float2(weak,cut);
}

// The restricted search can miss a jittered site on the opposite
// side. Keep the original site hash, displacement and anchor algebra.
GeoSite geoNearest(float3 q,uint stream,out int3 owner) {
    int3 base=int3(floor(q));
    float3 local=frac(q)-.5;
    GeoSite hit;
    hit.score=100.;
    hit.key=0;
    int winner=0;
    int3 side=geoOctant(local);
    uint3 a=geoAxisKeys(base,0),b=geoAxisKeys(base,side);
    uint4 xy=uint4(a.x,b.x,a.x,b.x)^uint4(a.yy,b.yy);
    float3 penalty=2.*geoBorder(local);
    [unroll] for(int i=0;i<8;++i) {
        int3 corner=geoCorner(i);
        int3 offset=side*corner;
        uint key=geoAvalanche(xy[i&3]^(i<4?a.z:b.z)^stream);
        float3 delta=float3(offset)-local+.43*(geoRandom(key)-.5);
        float score=dot(delta,delta)+dot(float3(corner),penalty);
        bool best=score<hit.score;
        hit.key=best?key:hit.key;
        winner=best?i:winner;
        hit.score=min(hit.score,score);
    }
    int3 d=side*geoCorner(winner);
    owner=base+d;
    hit.d=float3(d)-local+.43*(geoRandom(hit.key)-.5);
    return hit;
}

static const float2 geoRotation[5]={
    float2(.978148,.207912),float2(.656059,.754710),float2(.951057,-.309017),
    float2(.325568,.945519),float2(.87462,.48481)
};
float3 geoRotate(float3 v,float2 a) {
    return float3(v.x*a.x-v.z*a.y,v.y,v.z*a.x+v.x*a.y);
}
// A fixed oblique frame avoids grazing an entire row of cell corners
// on a horizontal study cut. The inverse also maps mineral anchors.
static const float3x3 geoFrame=float3x3(
    .8, -.48, .36,
    .6, .64, -.48,
    0., .6, .8);
GeoObject geoStone(float3 p,uint stream,uint band,float rate,float rounded,float warp,float gaps) {
    float2 axis=geoRotation[band];
    float3 q=geoRotate(mul(geoFrame,p)*rate,axis)+float3(15.17,7.53,29.89);
    float n=geoFineNoise(q*1.15,stream+1)-.5;
    float m=geoFineNoise(q*2.31,stream+2)-.5;
    q+=.16*warp*float3(n,m,-n+.26*m);
    int3 owner;
    GeoSite site=geoNearest(q,stream,owner);
    GeoObject result=(GeoObject)0;
    float3 dice=geoRandom(geoAvalanche(site.key+3));
    result.key=site.key;
    result.component=band==0?1:2;
    float3 jitter=.43*(geoRandom(site.key)-.5);
    result.anchor=mul(geoRotate((float3(owner)+.5+jitter-float3(15.17,7.53,29.89))*(128./rate),axis*float2(1.,-1.)),geoFrame);
    if(dice.x<gaps) return result;
    float3 r=-site.d;
    // Use each axial neighbor's expected center. Keep the actual
    // jitter of the winning stone. The mean extra squared distance
    // from neighbor jitter is 3*(.43^2/12) = .046225.
    float common=1.046225+dot(jitter,jitter);
    float projection=dot(jitter,r);
    // Blend across the center so a face swap introduces no step.
    float3 side=clamp(16.*r,-1.,1.);
    float3 face=2.*max(0.,abs(r)-projection)/(common-2.*side*jitter);
    float peak=max(face.x,max(face.y,face.z));
    float3 edge=.5*(face+face.yzx);
    float corner=(face.x+face.y+face.z)/3.;
    float3 a3=face*face*face;
    float3 e3=edge*edge*edge;
    float c3=corner*corner*corner;
    float total=dot(a3,a3)+dot(e3,e3)+c3*c3;
    float rho=peak/(.89*(.78+.29*dice.y));
    float facet=min(1.-.24*rho,(1.-rho)*(2.15+.65*dice.z));
    float3 shape=geoRandom(geoAvalanche(site.key+16));
    float chip=(.16+.34*shape.x)*facet+.25*dot(shape-.5,r)*max(0.,1.-rho);
    float radius=.31+.29*shape.y;
    float stretch=1.03+.35*shape.z*GEO_FACTOR(gravel.y);
    float3 v=r*float3(1./stretch,1.,stretch)/radius;
    float power6=pow(max(0.,total),1./3.)/(.89*.89);
    float t=1.+.095*n+.036*m-.77*power6-.23*dot(v,v);
    float cap=radius*((.47+.31*shape.x)*sqrt(saturate(t))+.10*v.x*(2.*dice.z-1.)+.07*v.z+.032*m);
    float roundHeight=max(0.,cap)*smoothstep(0.,.04,t);
    result.h=saturate(lerp(chip,roundHeight,rounded))/rate;
    return result;
}
GeoObject geoGrain(float3 p,uint stream,float rate) {
    int3 owner;
    float3 q=mul(geoFrame,p)*rate+.5;
    GeoSite site=geoNearest(q,stream,owner);
    GeoObject result;
    result.key=site.key;
    result.anchor=mul(float3(owner)+.43*(geoRandom(site.key)-.5),geoFrame)*(128./rate);
    result.component=3;
    result.h=max(0.,1.-2.4*site.score)-.5;
    return result;
}

GeoObject geoDeposit(float3 p,GeoObject rock,float loose,float rounding,float sand,
                     float infill,float warpAmount,uint seed) {
    const float rate=.86*6.*18./GEO_FACTOR(gravel.x);
    const float grainSize=1./(rate*32.);
    float pockets=geoNoise(p*3.3,seed+291);
    float flow=geoNoise(p*float3(9.,6.,4.),seed+315);
    float bed=-.023+.047*(pockets-.5)+.020*(flow-.5);
    float dust=.0007*(geoFineNoise(p*207.,seed+2)-.5)+.0003*(geoFineNoise(p*440.,seed+83)-.5);
    float substrate=bed+dust/.86*GEO_FACTOR(detail.x);
    float level=lerp(.103,-.041,loose)+.166*sand;
    level*=infill;
    // Including the containing cell gives |r| <= sqrt(3)*.715.
    // Thus chip <= .5 + .25*sqrt(3)*.5*|r| < .77. For t>0 the
    // cap uses |v| < sqrt(1.066/.23), giving height < .66.
    const float maxStone=.78;
    float topBound=bed+(level+.136)/rate;
    float maxBand=max(1.,max(1.94*loose,1.94*1.94*saturate(loose-sand)));
    float ceiling=max(substrate+maxStone*maxBand/rate,topBound)+.85*grainSize;
#ifndef GEO_UNPRUNED
    [branch] if(rock.h>ceiling+1.e-6) return rock;
#endif
    float gaps=.41*(1.-rounding);
    GeoObject best=(GeoObject)0;
    // All frequencies are world constants. Crossfade the maximum envelope
    // of two additional coarse bands into the same lattice for scree.
    float frequency=rate/(1.94*1.94);
    [loop] for(uint j=0;j<7;++j) {
#ifndef GEO_UNPRUNED
        if(best.h>(best.key==0?1.:maxStone)/frequency+1.e-7) break;
#endif
        float gain=j==0?saturate(loose-sand):(j==1?loose:1.);
#ifdef GEO_AUTHORED
        if((j%5==0 ? geoTuning.enabled.x : geoTuning.enabled.y)<=0.) {
            frequency*=1.94;
            if(j>=2) gaps*=.48;
            continue;
        }
#endif
#ifndef GEO_UNPRUNED
        if(gain>0.)
#endif
        {
            GeoObject stone=geoStone(p,seed+0xaed3cb29u*j,j%5,frequency,rounding,warpAmount,gaps);
            stone.h*=gain;
            if(stone.h>best.h || (best.key==0 && gain>0.)) best=stone;
        }
        frequency*=1.94;
        if(j>=2) gaps*=.48;
    }
    best.h+=substrate;
    float3 q=p*rate;
    float bank=.153*(geoNoise(q*.225,seed+5)-.5)+.085*(geoFineNoise(q*.79,seed+14)-.5)
              +.032*(geoFineNoise(q*2.7,seed+31)-.5);
    float depth=max(0.,level+bank)/rate;
    float top=bed+depth;
    float exposed=max(0.,best.h-top);
    if(depth>0. && exposed<1.9*grainSize && GEO_FACTOR(enabled.z)>0. && GEO_FACTOR(gravel.w)>0.) {
        float fill=smoothstep(-.4,.4,(top-best.h)/grainSize);
        float retention=1.-smoothstep(.0,1.9,exposed/grainSize);
        float rise=0.;
        float3 z=p/grainSize;
        [loop] for(uint k=0;k<3;++k) {
            float size=2.5/float(1u<<k);
            float3 uv=z/size;
            float threshold=geoFineNoise(uv,seed+38*k)-.5-.32*(geoFineNoise(uv*.61,seed+55)-.5);
            float keep=smoothstep(.04,.31,threshold+.12*fill-.19*(1.-retention));
            rise+=size*.155*keep;
        }
        GeoObject grain=geoGrain(p,seed^0xe4904bfdu,rate*32.);
        float added=grainSize*max(.0,rise+.32*grain.h)*retention;
        float available=smoothstep(0.,.045/rate,depth);
        float mask=available*max(fill,smoothstep(.035,.38,added/grainSize)*retention);
        float h=best.h+available*(max(0.,top-best.h)+added);
        if(mask>.5) best=grain;
        best.h=h;
    }
    if(rock.h>=best.h) return rock;

    return best;
}


// Granite foliation. The paired studies share jittered contacts, soft
// interbeds, shoulders and contact cracks. Reuse that construction at three
// fixed spacings in a single folded coordinate, independent of wave octaves.
// x is signed pigment modulation, y is removal in study height units,
// z a light quartz vein, w a dark mineral seam. A shared, stable bedrock
// palette selection stays intact underneath these variations.
float4 geoLamina(float u,float core,float rough,uint seed) {
    int i=int(floor(u));
    float contact=i+.44*(geoUnit(geoAvalanche(seed+uint(i)))-.5);
    if(u<contact) --i;
    float left=i+.44*(geoUnit(geoAvalanche(seed+uint(i)))-.5);
    float right=i+1.+.44*(geoUnit(geoAvalanche(seed+uint(i+1)))-.5);
    float f=(u-left)/(right-left);
    float3 dice=geoRandom(geoAvalanche(seed+uint(i)+173));
    float hardness=clamp(.17+.71*dice.x+.19*(core-.5),.08,.97);
    float width=lerp(.11,.35,dice.y)*(.74+.52*core);
    float distance=abs(f-(.38+.23*dice.x));
    float interbed=1.-smoothstep(width*.32,width,distance);
    float ledge=smoothstep(.0,.18,f)*(1.-smoothstep(.76,1.,f));
    float weak=(1.-hardness)*(.37*ledge+.78*interbed);
    weak+=.21*interbed*(1.-weak);
    float thread=1.-smoothstep(.01,.08,abs(f-.83));
    float vein=1.-smoothstep(.008,.027+.04*rough,distance);
    float light=vein*smoothstep(.74,.9,dice.z)*smoothstep(.12,.6,rough);
    float dark=thread*(1.-smoothstep(.13,.25,dice.z))*smoothstep(.18,.62,core);
    float removal=weak*weak+.18*thread*dice.x+.16*dark-.1*light;
    float tone=(hardness-.5)*ledge-.56*weak+.08*thread;
    return float4(tone,removal,light,dark);
}

float4 geoFoliation(float3 p,float h,uint key,uint seed,uint mode) {
    // Beds dip through the volume. Strike, folds and relief coupling remain
    // continuous across block seams apart from a small slip at fractures.
    float strike=dot(p.xz,float2(.93358,.35837));
    float dip=dot(p.xz,float2(-.35837,.93358))+.72*p.y;
    float coarse=geoNoise(p*3.3,seed)-.5;
    float core=geoNoise(p*float3(6.,4.7,5.),seed+1);
    float rough=geoNoise(p*32.1,seed+2);
    float vein=geoNoise(p*93.7,seed+3);
    float slip=.0024*(geoUnit(geoAvalanche(key+151))-.5);
    float bend=.024*coarse+.032*sin(8.5*strike+1.5*dip+coarse)
              +.006*sin(17.6*strike-2.2*dip+.7);
    float u=(dip+.36*h+bend+slip)/.086+19.36;
    u+=.26*(core-.5)+.055*(rough-.5)+.014*(vein-.5);
    float middle=u*2.+.14*(core-.5)+.096*(rough-.5);
    float fine=middle*2.+.083*(rough-.5)+.045*(vein-.5);
    float4 a=geoLamina(u,core,rough,seed);
    float4 b=geoLamina(middle,rough,core,seed+109);
    float4 c=geoLamina(fine,rough,vein,seed+313);
    if(mode==3) return b*float4(.62,.0038,.8,.65);
    if(mode==4) return c*float4(.54,.002,.70,.58);
    return a*float4(.44,.0046,.32,.38)
          +b*float4(.35,.0021,.56,.45)
          +c*float4(.28,.00094,.70,.48);
}

GeoSample geoGenerate(float3 world,float4 weights,uint seed,uint octaves,float4 params) {
    float4 w=max(0.,weights);
    w/=max(1.,dot(w,1.));
    GeoControls controls=geoControls(w,params);
    float bedding=controls.bedding;
    float3 p=world/128.;
    octaves=clamp(octaves,1u,20u);
    GeoObject a=geoLayer(world,seed,octaves,controls);
    GeoObject b=geoLayer(world,seed^0x7552649du,octaves,controls);
    b.h-=.015;
    GeoObject rock=a;
    if(b.h>rock.h) rock=b;
    float t=saturate(1.-abs(a.h-b.h)/.006);
    rock.h+=.001*t*t*t;
    float weak=0.;
    if(bedding>0.) {
        float2 beds=geoBedding(p,rock.h,seed);
        rock.h-=bedding*beds.y;
        weak=bedding*beds.x;
    }
    float pigment=1.;
    float4 bands=0.;
#ifdef GEO_TEST_BANDS
    uint mode=GEO_TEST_BANDS;
#else
    const uint mode=0;
#endif
    float strength=controls.foliation;
#ifdef GEO_TEST_BANDS
    float granite=geoGranite()?w.x:0.;
    // Rejected pattern retained exclusively in the isolated comparison PSO.
    if(granite>0. && mode==5) {
        GeoObject crystal=geoGrain(p,seed^0x35781afbu,382.);
        float fleck=geoUnit(geoAvalanche(crystal.key+13));
        if(fleck<granite*.23) {
            rock.key=crystal.key;
            rock.anchor=crystal.anchor;
            rock.component=3;
        }
        rock.h+=.00065*granite*crystal.h;
        pigment+=.28*granite*(fleck-.5);
    } else
#endif
    if(strength>0. && mode!=1) {
        if(mode==2) {
            float2 beds=geoBedding(p,rock.h,seed);
            bands=float4(-.44*beds.x,.55*beds.y,0.,0.);
        } else {
            bands=geoFoliation(p,rock.h,rock.key,seed,mode);
        }
        bands*=strength;
        rock.h-=bands.y;
    }
    GeoObject winner=rock;
    if(controls.deposit>0. && GEO_FACTOR(deposits.w)>0.
#ifdef GEO_AUTHORED
       && any(geoTuning.enabled>0.)
#endif
    ) {
        // Previously a partial loose weight L lifted the rock by
        // .17*(1-L-L*L), suppressing most mixed scree and sand. Interpolate
        // erosion directly. Fade the winning relief from the intact rock
        // as support tends to zero, retaining discrete material identities.
        GeoObject eroded=rock;
        eroded.h-=.17*controls.loose;
        winner=geoDeposit(p,eroded,controls.loose,controls.rounding,controls.sand,
                          controls.infill,controls.warp,seed+37);
        winner.h=lerp(rock.h,winner.h,controls.deposit)+.017*controls.loose;
    }
    GeoSample result;
    result.cellID=winner.key;
    result.height=saturate(.5+4.*winner.h*params.x*GEO_FACTOR(detail.w));
    // A cut with zero authored support must not inherit a distant ridge.
    // Where support exists the entire cell still uses one anchor decision.
#ifdef GEO_AUTHORED
    result.albedo=geoAssetPalette(winner.anchor,winner.component,winner.key,result.paletteID);
#else
    float4 localWeights=0.;
    [branch] if(any(w>0.)) localWeights=geoWeights(winner.anchor);
    result.albedo=geoPalette(localWeights,winner.component,winner.key,result.paletteID);
#endif
    if(winner.component==0) {
        float weather=geoNoise(p*4.8,seed+821);
        float bleach=geoFineNoise(p*21.6,seed+157);
        float fleck=geoFineNoise(p*95.7,seed+199);
        pigment+=.36*(weather-.5)+.22*(bleach-.5)+.17*(fleck-.5)*GEO_FACTOR(detail.x);
        result.albedo*=clamp(pigment+bands.x,.32,1.8)*lerp(1.,float3(.75,.595,.445),saturate(weak));
        result.albedo*=1.+float3(1.,1.4,1.62)*saturate(bands.z);
        result.albedo*=1.-.84*saturate(bands.w);
    }
    return result;
}
#endif
