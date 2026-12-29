#ifndef W6_GEOLOGY_HLSLI
#define W6_GEOLOGY_HLSLI
// Shared scalar material model. The adapter supplies the math intrinsics,
// linkage, and interpolated features. Coordinates and filter pitch are metres.
struct W6In {
    float x,y,z,spacing;
    float r,g,b,rough,metal,vein,relief,phase;
    float sr,sg,sb,srough,smetal,svein,srelief,height,nx,ny,nz,grass,snow,surface,gain;
    uint seed,layer;
};
struct W6Out { uint color,relief,masks,emission; };

W6_FN float w6Sat(float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }
W6_FN float w6Mix(float a, float b, float t) { return a+(b-a)*t; }
W6_FN float w6Ease(float x) { float t=w6Sat(x); return t*t*(3.f-2.f*t); }
W6_FN uint w6Byte(float v) { return uint(w6Sat(v)*255.f+.5f); }
W6_FN uint w6Pack(float r, float g, float b, float a) {
    return w6Byte(r)|(w6Byte(g)<<8)|(w6Byte(b)<<16)|(w6Byte(a)<<24);
}
W6_FN float w6Gamma(float v) { return W6_POW(w6Sat(v),1.f/2.2f); }

W6_FN uint w6Scramble(uint n) {
    n ^= n >> 16; n *= 0x7feb352du;
    n ^= n >> 15; n *= 0x846ca68bu;
    return n ^ (n >> 16);
}
W6_FN uint w6CellID(int x,int y,int z,uint seed) {
    // Multiplication wraps modulo 2^32 in all three languages.
    return w6Scramble(seed ^ uint(x)*0xd1b54a35u ^ uint(y)*0x9e3779b9u ^ uint(z)*0x94d049bbu);
}
W6_FN int w6Jitter(uint bits) { return 1152+int(((bits&1023u)*7u)>>2); }
W6_FN int w6CellFloor(int u) { return u/4096 - ((u%4096)<0 ? 1 : 0); }

struct W6Nearest {
    uint id;
    int first,second,dx,dy,dz,ex,ey,ez;
};
W6_FN W6Nearest w6Nearest(int u,int v,int w,uint seed) {
    // Fixed-point ordering avoids fast-math changing winners at bisectors.
    // Jitter in [9/32,23/32] proves a 3^3 stencil sufficient for F1 AND F2.
    int ix=w6CellFloor(u), iy=w6CellFloor(v), iz=w6CellFloor(w);
    int rx=u-ix*4096, ry=v-iy*4096, rz=w-iz*4096;
    W6Nearest h;
    h.id=0u; h.first=200000000; h.second=200000000;
    h.dx=0; h.dy=0; h.dz=0; h.ex=0; h.ey=0; h.ez=0;
    for (int z=-1;z<=1;++z) {
        for (int y=-1;y<=1;++y) {
            for (int x=-1;x<=1;++x) {
                uint id=w6CellID(ix+x,iy+y,iz+z,seed);
                int dx=rx-x*4096-w6Jitter(id);
                int dy=ry-y*4096-w6Jitter(id>>10);
                int dz=rz-z*4096-w6Jitter(id>>20);
                int d=dx*dx+dy*dy+dz*dz;
                // Strict comparison retains lexicographically first (z,y,x).
                if (d<h.first) {
                    h.second=h.first; h.ex=h.dx; h.ey=h.dy; h.ez=h.dz;
                    h.first=d; h.dx=dx; h.dy=dy; h.dz=dz; h.id=id;
                } else if (d<h.second) {
                    h.second=d; h.ex=dx; h.ey=dy; h.ez=dz;
                }
            }
        }
    }
    return h;
}

// Smooth, exactly periodic integer displacement over four cell lengths.
// Triangle wave through a cubic smoothstep, range -1024..1024.
W6_FN int w6Fold(int distanceQ,uint shift) {
    int t=int(((uint(distanceQ)+shift)&16383u)>>3);
    int s=t>1024 ? 2048-t : t;
    return ((s*s*(1536-s))>>18)-1024;
}

// Band-limited volumetric grain. Signed world cells remain fixed during
// refinement. Each octave fades before its cell becomes sub-sample.
W6_FN float w6Value(int x,int y,int z,uint seed) {
    return float(w6CellID(x,y,z,seed)&65535u)*(2.f/65535.f)-1.f;
}
W6_FN float w6Grain(float x,float y,float z,uint seed) {
    int i=int(W6_FLOOR(x)), j=int(W6_FLOOR(y)), k=int(W6_FLOOR(z));
    float u=w6Ease(x-float(i)),v=w6Ease(y-float(j)),w=w6Ease(z-float(k));
    float a=w6Mix(w6Value(i,j,k,seed),w6Value(i+1,j,k,seed),u);
    float b=w6Mix(w6Value(i,j+1,k,seed),w6Value(i+1,j+1,k,seed),u);
    float c=w6Mix(w6Value(i,j,k+1,seed),w6Value(i+1,j,k+1,seed),u);
    float d=w6Mix(w6Value(i,j+1,k+1,seed),w6Value(i+1,j+1,k+1,seed),u);
    return w6Mix(w6Mix(a,b,v),w6Mix(c,d,v),w);
}
W6_FN W6Out w6Decode(W6In a) {
    // Tilt and compress the cells along the bedding plane normal. Each term
    // has a dyadic scale and is quantized independently, before the shear.
    int u=int(W6_FLOOR(a.x*512.f))+int(W6_FLOOR(a.z*128.f));
    int v=int(W6_FLOOR(a.y*768.f))+int(W6_FLOOR(a.x*64.f))-int(W6_FLOOR(a.z*64.f));
    int w=int(W6_FLOOR(a.z*512.f))-int(W6_FLOOR(a.x*128.f));
    uint salt=w6Scramble(a.seed+0x9e3779b9u*a.layer);
    int du=w6Fold(v+w,salt)+w6Fold(2*w-v,salt>>3)/3;
    int dv=w6Fold(u+w,salt>>8)+w6Fold(u-2*w,salt>>5)/3;
    int dw=w6Fold(v-u,salt>>11)+w6Fold(2*u+v,salt>>2)/3;
    W6Nearest hit=w6Nearest(u+du,v+dv,w+dw,salt);
    float d1=W6_SQRT(float(hit.first)), d2=W6_SQRT(float(hit.second));
    float gap=(d2-d1)*(1.f/4096.f);
    uint mineral=w6Scramble(hit.id+0xa93b1f53u);
    float value=float(mineral&255u)*(1.f/255.f)-.5f;
    float hue=float((mineral>>8)&255u)*(1.f/255.f)-.5f;

    // Filter the surficial skin in world units. Its support is finite and
    // does not change with decoder LOD. Deep cuts read only intrinsic rock.
    float depth=W6_ABS(a.y-a.height)*(.45f+.55f*w6Sat(a.ny));
    float skin=w6Sat(a.surface)*w6Ease((9.f-depth)/7.5f);
    float upright=w6Ease((a.ny-.52f)*2.5f);
    float foliage=skin*upright*w6Sat(a.grass);
    float frost=skin*upright*w6Sat(a.snow);
    float vein=w6Mix(a.vein,a.svein,skin);
    float relief=w6Mix(a.relief,a.srelief,skin);
    float detail=1.f/(1.f+.26f*a.spacing*a.spacing);

    // Gently plunging beds with two scales of folding and a wider ferric bed.
    // Only the high harmonic fades as the requested footprint grows.
    float phi=float(salt&1023u)*.00613592315f;
    float fold=W6_SIN(.056f*a.x+.037f*a.z+phi);
    float bend=W6_SIN(.019f*a.z-.008f*a.x+phi);
    float bed=.77f*a.y+.082f*a.x-.049f*a.z+1.4f*fold+3.1f*bend+3.f*a.phase;
    float lamina=W6_SIN(bed);
    float ribbon=W6_SIN(.3125f*bed+phi);
    float thin=W6_SIN(2.72f*bed+.7f*lamina);
    float grain=W6_SIN(3.43f*a.x+5.25f*a.y+2.42f*a.z+3.1f*thin)
               *W6_SIN(3.05f*a.z-1.6f*a.x+.5f*bed+lamina);
    float large=w6Grain(.25f*a.x,.375f*a.y,.25f*a.z,salt);
    float small=w6Grain(a.x,1.5f*a.y,a.z,salt+7u)*w6Sat(1.35f-a.spacing);
    float chips=0.f, grit=0.f;
    if(a.spacing<.45f) {
        chips=w6Grain(3.f*a.x,5.f*a.y,3.f*a.z,salt+17u)*w6Sat(1.35f-3.f*a.spacing);
        grit=w6Grain(11.f*a.z,13.f*a.x,10.f*a.y,salt+37u)*w6Sat(1.35f-9.f*a.spacing);
    }
    float fracture=w6Sat(1.f-W6_ABS(large+.25f*small+.10f*chips)/(.035f+.15f*a.spacing));
    fracture=fracture*fracture*w6Sat(1.1f-a.spacing);
    float bands=.23f*ribbon+detail*(.24f*lamina+.15f*thin+.14f*grain);
    float flake=.28f*large+.36f*small+.40f*chips+.48f*grit;
    float fleck=w6Sat(.5f+chips+grit);
    float oxide=w6Ease((ribbon-.42f)*2.f)*(.73f+.27f*lamina);

    // Mineralized seams at Voronoi bisectors and dark fissures in the rind.
    // Widen the smooth edge by sample pitch, conserving its peak-area product.
    float intrusion=w6Ease(.49f+.50f*lamina+.45f*bend+.32f*fold+.18f*thin);
    float width=(.021f+.086f*vein)*(.55f+.76f*intrusion);
    float span=width+.105f*a.spacing;
    float t=w6Sat(1.f-gap/span);
    float edge=w6Ease(t)*(width/span);
    float active=vein*(1.f-.72f*skin)*(1.f-.84f*foliage);
    float seam=edge*active*(.53f+.47f*ribbon)*(.32f+.68f*intrusion);
    float crack=edge*(.48f-.39f*ribbon)*(.46f+.54f*relief);
    float soil=foliage*(.57f+.43f*fold);
    float patina=skin*(.5f+.5f*bend)*(.5f+.5f*lamina);
    float strength=1.f-.55f*skin;
    float tone=w6Sat(.45f+strength*(.5f*bands+.36f*value*detail)+.42f*flake-.54f*crack-.35f*fracture-.04f*patina)*2.f;
    float tint=strength*(.54f*hue*detail+.24f*oxide);
    float red=w6Mix(a.r,a.sr,skin)*tone*(1.f+tint-.12f*soil);
    float green=w6Mix(a.g,a.sg,skin)*tone*(1.f+.16f*soil);
    float blue=w6Mix(a.b,a.sb,skin)*tone*(1.f-.86f*tint-.10f*soil);
    // Warm calcite and pale silica contrast with the surrounding minerals.
    seam=seam*(1.2f+.8f*fleck)+.16f*fracture*w6Ease(.4f+small+value);
    red+=seam*1.12f+.10f*frost;
    green+=seam*(.83f+.18f*lamina)+.11f*frost;
    blue+=seam*(.55f+.32f*lamina)+.13f*frost;

    // Approximate derivative of the seam profile plus bedding relief.
    // Project into the actual tangent plane in deferred shading.
    float reciprocal1=1.f/(d1+.001f), reciprocal2=1.f/(d2+.001f);
    float gx=float(hit.ex)*reciprocal2-float(hit.dx)*reciprocal1;
    float gy=float(hit.ey)*reciprocal2-float(hit.dy)*reciprocal1;
    float gz=float(hit.ez)*reciprocal2-float(hit.dz)*reciprocal1;
    float ridge=-t*(1.f-t)*detail*relief*(.75f+active);
    float bedding=detail*relief*(.2f*W6_SIN(bed+1.57079633f)+.10f*thin+.26f*grain);
    float nx=ridge*(gx+.125f*gy-.25f*gz)+.11f*bedding;
    float ny=ridge*(1.5f*gy)+bedding;
    float nz=ridge*(gz-.125f*gy+.25f*gx)-.06f*bedding;
    float chipSlope=.24f+.4f*relief;
    nx+=chipSlope*(.48f*chips+.52f*grit+.18f*small);
    ny+=chipSlope*(.51f*small-.46f*grit+.39f*chips-.32f*fracture);
    nz+=chipSlope*(.27f*small-.6f*chips+.37f*grit);
    float height=.5f+.25f*flake+relief*(bands+.45f*seam-.75f*crack+.24f*value*detail);
    float rough=w6Mix(a.rough,a.srough,skin)+.065f*patina+.15f*crack-.35f*seam+.10f*value*detail;
    float metal=w6Mix(a.metal,a.smetal,skin)+.18f*seam;
    float ao=1.f-.56f*crack-.05f*patina-.6f*fracture;
    W6Out o;
    o.color=w6Pack(w6Gamma(red*a.gain),w6Gamma(green*a.gain),w6Gamma(blue*a.gain),rough);
    o.relief=w6Pack(.5f*nx+.5f,.5f*ny+.5f,.5f*nz+.5f,height);
    o.masks=w6Pack(metal,ao,.28f*seam,.36f);
    o.emission=0u;
    return o;
}
#endif
