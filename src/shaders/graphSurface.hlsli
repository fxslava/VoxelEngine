// Shared grid semantics with core::fields::Library::sample. The sparse
// override owns a complete 4^3 brick, even when its value is the default.
// An absent brick consults the frozen 16x16 XZ tile before falling back.
float4 graphUnpackField(uint packed) {
    return float4(uint4(packed,packed>>8,packed>>16,packed>>24)&255u)/255.;
}
float graphMaskSample(uint tail, uint4 row, float3 world, out float3 normal) {
    uint header=tail+4*row.x;
    float4 grid=asfloat(Fields.Load4(header));
    uint4 info=Fields.Load4(header+16); // override hash mask, filter, tile offset, tile hash mask
    float4 fallback=asfloat(Fields.Load4(header+32));
    bool linearFilter=info.y!=0;
    float3 p=(world-grid.xyz)/grid.w-(linearFilter?.5:0.);
    normal=0;
    if(any(abs(p)>=2147483648.)) {
        float v=fallback[row.y];
        return saturate(((row.w&256)?1.-v:v)*asfloat(row.z));
    }
    int3 base=int3(floor(p));
    float3 f=frac(p),gradient=0;
    float value=0;
    uint first=0;
    [branch] if(info.x) first=geoFind(base>>2,info.x,header+48);
    uint tiles=tail+4*info.z;
    int3 firstKey=int3(base.x>>4,0,base.z>>4);
    uint firstTile=0;
    float3 band=0;
    [branch] if(info.z) {
        band=asfloat(Fields.Load3(tiles));
        firstTile=geoFind(firstKey,info.w,tiles+16);
    }
    // Both Y taps use a single height and value. Override ownership can
    // differ across Y or XZ page seams, so resolve before interpolation.
    [branch] if(!info.z && !first && all((base>>2)==((base+1)>>2))) value=fallback[row.y];
    else [loop] for(uint i=0;i<(linearFilter?4u:1u);++i) {
        int3 d=int3(i&1,0,i>>1);
        int3 q=base+d;
        uint page=first;
        [branch] if(info.x && any((q>>2)!=(base>>2))) page=geoFind(q>>2,info.x,header+48);
        uint nextPage=page;
        [branch] if(info.x && linearFilter && (q.y&3)==3)
            nextPage=geoFind((q+int3(0,1,0))>>2,info.x,header+48);
        float4 stored=fallback;
        float height=0;
        [branch] if(info.z && (!page || !nextPage)) {
            int3 key=int3(q.x>>4,0,q.z>>4);
            uint tile=firstTile;
            [branch] if(any(key!=firstKey)) tile=geoFind(key,info.w,tiles+16);
            [branch] if(tile) {
                uint2 column=Fields.Load2(tail+4*tile+8*((q.x&15)+16*(q.z&15)));
                if(column.x!=0xff7fffffu) { // HeightTile::hole
                    height=asfloat(column.x);
                    stored=graphUnpackField(column.y);
                }
            }
        }
        [unroll] for(int dy=0;dy<2;++dy) {
            if(!linearFilter && dy) continue;
            uint owner=dy ? nextPage : page;
            float4 cell=fallback;
            [branch] if(owner) {
                uint3 t=asuint(q+int3(0,dy,0))&3;
                cell=graphUnpackField(Fields.Load(tail+4*(owner+t.x+4*t.z+16*t.y)));
            } else if(info.z) {
                float delta=(grid.y-height)+grid.w*(q.y+dy+.5);
                float coverage=saturate(min(delta+band.x,band.y-delta)/band.z);
                cell=lerp(fallback,stored,coverage);
            }
            d.y=dy;
            float3 w=lerp(1.-f,f,float3(d));
            float a=cell[row.y]*(linearFilter?w.x*w.y*w.z:1.);
            value+=a;
            if((row.w&512)!=0) normal+=a*(2*cell.yzw-1);
            if(linearFilter) gradient+=cell[row.y]*(1.-2.*float3(d))*w.yzx*w.zxy;
        }
    }
    if((row.w&512)==0) normal=gradient;
    if(dot(normal,normal)>1.e-6) normal=normalize(normal);
    else normal=0;
    return saturate(((row.w&256)?1.-value:value)*asfloat(row.z));
}

groupshared uint graphCovered;
groupshared uint graphOpaque;
// The separate plane shares exactly the 3D slot lifetime and key. Header
// words classify the resident brick, never its projected screen footprint.
void graphBake(uint slot,uint lane,float3 corner,float3 world,int lod,float pitch,uint seed,int3 site,float3 origin) {
    uint tail=4*Fields.Load(68);
    if(!graphViews.w || !tail) return;
    uint4 box=Fields.Load4(tail);
    float3 lo=asfloat(box.xyz),hi=asfloat(Fields.Load3(tail+16));
    if(any(corner>hi) || any(corner+3*pitch<lo)) {
        if(!lane) RWRawBuffers[graphViews.z].Store(4*slot,0);
        return;
    }
    if(!lane) {graphCovered=0;graphOpaque=0;}
    GroupMemoryBarrierWithGroupSync();
    MaterialContext ctx=(MaterialContext)0;
    ctx.position=world;
    ctx.lod=lod;
    ctx.footprint=pitch;
    ctx.seed=seed;
    ctx.site=site;
    ctx.origin=origin;
    ctx.spacing=pitch;
    float3 axis=0;
    [loop] for(uint i=0;i<min(box.w,8u);++i) {
        uint4 row=Fields.Load4(tail+32+16*i);
        float3 n;
        float weight=graphMaskSample(tail,row,world,n);
        ctx.mask[row.w&1]+=weight;
        axis+=weight*n;
    }
    float coverage=saturate(ctx.mask.x+ctx.mask.y);
    uint2 fragment=0;
    [branch] if(coverage>0) {
        InterlockedAdd(graphCovered,1);
        if(coverage>=1.) InterlockedAdd(graphOpaque,1);
        ctx.normal=dot(axis,axis)>1.e-6 ? normalize(axis) : float3(0,1,0);
        SurfaceMaterial coat=EvaluateMaterial(ctx);
        fragment.x=geoPack(float4(pow(saturate(coat.albedo),1./2.2),coverage));
        // Tangent perturbation, reprojected at the actual visible surface so a
        // flat map remains flat on an overhang or a freshly exposed cut.
        float3 tangent=coat.normal-ctx.normal*dot(ctx.normal,coat.normal);
        uint3 t=uint3(16+round(15*clamp(tangent,-1.,1.)));
        fragment.y=t.x|(t.y<<5)|(t.z<<10)|(uint(round(31*saturate(coat.roughness)))<<15)
                  |(uint(round(15*saturate(coat.ao)))<<20)|(uint(round(7*saturate(coat.metallic)))<<24)
                  |(uint(round(31*saturate(coat.height)))<<27);
    }
    GroupMemoryBarrierWithGroupSync();
    if(!lane) RWRawBuffers[graphViews.z].Store(4*slot,graphOpaque==64 ? 2u : (graphCovered ? 1u : 0u));
    if(graphCovered) RWRawBuffers[graphViews.z].Store2(graphViews.w+(slot*64+lane)*8,fragment);
}
