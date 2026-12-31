#include "voxelFieldSample.hlsli"

float graphMaskSample(uint tail, uint4 row, float3 world, out float3 normal) {
    float value=sampleVoxelField(tail,row.x,world,row.y,(row.w&512)!=0,false,normal)[row.y];
    return saturate(((row.w&256)?1.-value:value)*asfloat(row.z));
}

// One physical allocation owns the old or the new record, including the
// storage mode. A pending BrushFirst edit never consults a newer field to
// interpret the previous resident record.
struct GraphSite {
    float4 mask;
    float3 normal;
    float coverage,height;
    uint covered,mode;
    bool skip,projected;
};
groupshared uint graphCovered,graphOpaque,graphAllowed;

// Prove a full vertical interval by checking the support of every XZ tap.
// All contributing masks must be independent of Y over the whole interval.
// Reject holes, side walls, inversions and crossing sparse override pages.
// Use the frozen interpolated height as the world-space projection anchor.
bool graphColumn(uint tail,uint count,float2 xz,float2 range,out float anchor) {
    anchor=0;
    float weight=0;
    [loop] for(uint j=0;j<count;j++) {
        uint4 row=Fields.Load4(tail+32+16*j);
        if((row.w&768u)!=512u || row.y!=0) return false;
        uint header=tail+4*row.x;
        uint4 info=Fields.Load4(header+16);
        if(!info.z || !info.y) return false;
        float4 grid=asfloat(Fields.Load4(header));
        float2 uv=(xz-grid.xz)/grid.w-.5;
        int2 q=int2(floor(uv));
        float2 fracXZ=frac(uv);
        uint base=tail+4*info.z;
        float3 profile=asfloat(Fields.Load3(base));
        int2 ys=int2(floor((range-grid.y)/grid.w-.5))+int2(0,1);
        float2 interval=(float2(ys)+.5)*grid.w;
        float h=0,v=0;
        int3 key=int3(q.x>>4,0,q.y>>4);
        uint first=vfFindTile(key,info.w,base);
        [loop] for(int i=0;i<4;++i) {
            int2 d=int2(i&1,i>>1),t=q+d;
            int3 k=int3(t.x>>4,0,t.y>>4);
            uint tile=first;
            [branch] if(any(k!=key)) tile=vfFindTile(k,info.w,base);
            uint2 sampleData=vfReadColumn(tail,base,info.w,t,grid.w,tile);
            if(sampleData.x==0xff7fffffu || ((sampleData.y>>16)&255u)<192u) return false;
            float height=asfloat(sampleData.x);
            float2 dy=(grid.y-height)+interval;
            if(min(dy.x+profile.x,profile.y-dy.y)<profile.z) return false;
            [branch] if(info.x) {
                int2 pages=ys>>2;
                if(pages.y-pages.x>8) return false;
                [loop] for(int y=pages.x;y<=pages.y;y++)
                    if(geoFind(int3(t.x>>2,y,t.y>>2),info.x,header+48)) return false;
            }
            float2 w=lerp(1.-fracXZ,fracXZ,float2(d));
            h+=height*w.x*w.y;
            v+=float(sampleData.y&255u)*w.x*w.y;
        }
        if(j && abs(anchor-h)>.001*grid.w) return false;
        anchor=h;
        weight+=min(255.,v*asfloat(row.z));
    }
    // Account only for FP32 roundoff in a sum of packed unit weights.
    return weight>=254.9999;
}

// Certify the whole halo in field space, once per distinct XZ tap.
// Each row is saturate(nonnegative weight * sample), concave on [0,1].
// For aligned trilinear grids the sum after filtering is therefore at
// least the filtered sum. If every tap is opaque, the whole footprint is.
// Reject unsupported grids, holes and edits instead of guessing at support.
bool graphOpaqueColumn(uint tail,uint count,float4 grid,int2 cell,int2 ys) {
    float weight=0;
    [loop] for(uint i=0;i<count;i++) {
        uint4 row=Fields.Load4(tail+32+16*i);
        if(row.y || (row.w&256u)) return false;
        uint header=tail+4*row.x;
        uint4 info=Fields.Load4(header+16);
        if(!info.z || !info.y || any(asfloat(Fields.Load4(header))!=grid)) return false;
        uint base=tail+4*info.z;
        uint tile=vfFindTile(int3(cell.x>>4,0,cell.y>>4),info.w,base);
        uint2 data=vfReadColumn(tail,base,info.w,cell,grid.w,tile);
        if(data.x==0xff7fffffu) return false;
        float3 band=asfloat(Fields.Load3(base));
        float2 dy=(grid.y-asfloat(data.x))+(float2(ys)+.5)*grid.w;
        if(min(dy.x+band.x,band.y-dy.y)<band.z) return false;
        [branch] if(info.x) {
            [loop] for(int y=ys.x>>2;y<=(ys.y>>2);y++)
                if(geoFind(int3(cell.x>>2,y,cell.y>>2),info.x,header+48)) return false;
        }
        weight+=min(255.,float(data.y&255u)*asfloat(row.z));
    }
    return weight>=255.;
}

bool graphOpaqueHalo(uint tail,uint count,uint lane,float3 corner,float pitch) {
    float4 grid=asfloat(Fields.Load4(tail+4*Fields.Load(tail+32)));
    float3 low=(corner-5.*pitch-grid.xyz)/grid.w-.5;
    float3 high=(corner+8.*pitch-grid.xyz)/grid.w-.5;
    // Keep the signed ranges narrow and bound work for coarse requests.
    if(any(abs(low)>16777216.) || any(abs(high)>16777216.)) return false;
    int3 first=int3(floor(low)),last=int3(floor(high))+1;
    int3 extent=last-first+1;
    if(any(extent>16)) return false;
    uint width=uint(extent.x);
    [loop] for(uint i=lane;i<width*uint(extent.z);i+=64u) {
        int2 cell=first.xz+int2(i%width,i/width);
        if(!graphOpaqueColumn(tail,count,grid,cell,int2(first.y,last.y))) return false;
    }
    return true;
}

// At distant LODs an XYZ tap can miss the entire finite coating. Keep
// geology in the slot and evaluate the coating at its captured height.
// w6Filter tests the vertical interval at the receiver after interpolation.
bool graphDistant(uint tail,float3 corner,float pitch) {
    uint occupancy=Fields.Load(tail+28);
    if(!occupancy || pitch<.22) return false;
#ifdef GEO_AUTHORED
    if(Fields.Load(4*Fields.Load(64)+12)) return false;
#endif
    uint header=tail+4*Fields.Load(tail+32);
    float4 grid=asfloat(Fields.Load4(header));
    uint tiles=tail+4*Fields.Load(header+24);
    int side=int(Fields.Load(tiles+12))/32;
    float2 q=(corner.xz-grid.xz)/(128*grid.w);
    int2 lo=clamp(int2(floor(q-pitch/(128*grid.w))),0,side-1);
    int2 hi=clamp(int2(floor(q+4*pitch/(128*grid.w))),0,side-1);
    [loop] for(int z=lo.y;z<=hi.y;z++) [loop] for(int x=lo.x;x<=hi.x;x++)
        if(Fields.Load(tail+4*(occupancy+x+side*z))) return false;
    return true;
}

GraphSite graphClassify(uint lane,uint3 local,float3 world,float3 corner,float pitch) {
    GraphSite site=(GraphSite)0;
    uint tail=4*Fields.Load(68);
    if(!tail) return site;
    uint4 box=Fields.Load4(tail);
    float3 lo=asfloat(box.xyz),hi=asfloat(Fields.Load3(tail+16));
    if(any(corner>hi+pitch) || any(corner+4*pitch<lo)) return site;
    [branch] if(graphDistant(tail,corner,pitch)) {
        if(!lane) graphCovered=0;
        GroupMemoryBarrierWithGroupSync();
        if(local.y==0) {
            uint header=tail+4*Fields.Load(tail+32);
            float4 grid=asfloat(Fields.Load4(header));
            uint tiles=tail+4*Fields.Load(header+24);
            int2 q=int2(floor((world.xz-grid.xz)/grid.w));
            int extent=4*int(Fields.Load(tiles+12));
            uint2 sampleData=vfGridColumn(tiles,0,clamp(q,0,extent-1),grid.w);
            site.height=asfloat(sampleData.x);
            float4 packed=vfUnpack(sampleData.y);
            site.normal=normalize(2*packed.yzw-1);
            site.mask.xy=float2(packed.x,1-packed.x);
            site.coverage=1;
            float reach=2*pitch+max(asfloat(Fields.Load(tiles)),asfloat(Fields.Load(tiles+4)));
            if(site.height>=corner.y-reach && site.height<=corner.y+3*pitch+reach)
                InterlockedAdd(graphCovered,1);
        }
        GroupMemoryBarrierWithGroupSync();
        site.projected=graphCovered>0;
        site.covered=site.projected?16u:0u;
        site.mode=site.projected?6u:0u;
        return site;
    }
    if(any(corner>hi) || any(corner+3*pitch<lo)) return site;
    uint flags=Fields.Load(72);
    if(!lane) {
        graphCovered=0;
        graphOpaque=0;
        graphAllowed=flags&3u;
#ifdef GEO_AUTHORED
        // An authored color operation can vary through the vertical span.
        if(Fields.Load(4*Fields.Load(64)+12)) graphAllowed&=1u;
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    uint count=min(box.w,8u);
    [loop] for(uint i=0;i<count;++i) {
        uint4 row=Fields.Load4(tail+32+16*i);
        float3 n;
        float weight=graphMaskSample(tail,row,world,n);
        site.mask[row.w&1]+=weight;
        site.normal+=weight*n;
    }
    site.coverage=saturate(site.mask.x+site.mask.y);
    if(site.coverage>0) InterlockedAdd(graphCovered,1);
    if(site.coverage>=.9999996) InterlockedAdd(graphOpaque,1);
    GroupMemoryBarrierWithGroupSync();
    site.covered=graphCovered;
    bool full=graphOpaque==64;
    site.mode=full ? 2u : (site.covered ? 1u : 0u);
    [branch] if(full && (flags&3u)) {
        // Projection and geological rejection are independent. No lane
        // branches on graphAllowed while other lanes can still modify it.
        [branch] if((flags&2u) && local.y==0) {
            if(!graphColumn(tail,count,world.xz,corner.y+float2(0,3)*pitch,site.height))
                InterlockedAnd(graphAllowed,~2u);
        }
        [branch] if(flags&1u) {
            if(!graphOpaqueHalo(tail,count,lane,corner,pitch))
                InterlockedAnd(graphAllowed,~1u);
        }
        GroupMemoryBarrierWithGroupSync();
        site.skip=(graphAllowed&1u)!=0;
        site.projected=(graphAllowed&2u)!=0;
        site.mode+=uint(site.skip)+2u*uint(site.projected);
    }
    return site;
}

// 0 empty, 1 partial, 2 full 3D, 3 full 3D without geology,
// 4 full XZ, 5 full XZ without geology. All modes share one slot key.
void graphBake(uint slot,uint lane,float3 world,int lod,float pitch,uint seed,int3 coord,float3 origin,
               float3 geology,GraphSite site) {
    if(!lane) RWRawBuffers[graphViews.z].Store(4*slot,site.mode);
    if(!site.covered) return;
    if(site.projected) {
        if(lane&12u) return;
        world.y=site.height;
        origin.y=site.height;
        coord.y=0;
        lane=(lane&3u)+4*(lane>>4);
        if(site.mode==6u) {
            uint tail=4*Fields.Load(68);
            uint tiles=tail+4*Fields.Load(tail+4*Fields.Load(tail+32)+24);
            uint address=graphViews.w+slot*512+128+16*lane;
            RWRawBuffers[graphViews.z].Store4(address,uint4(asuint(site.height),Fields.Load3(tiles)));
        }
    }
    float coverage=site.coverage;
    uint2 fragment=0;
    [branch] if(coverage>0) {
        MaterialContext ctx=(MaterialContext)0;
        ctx.position=world;
        ctx.lod=lod;
        ctx.footprint=pitch;
        ctx.seed=seed;
        ctx.site=coord;
        ctx.origin=origin;
        ctx.spacing=pitch;
        ctx.mask=site.mask;
        ctx.normal=dot(site.normal,site.normal)>1.e-6 ? normalize(site.normal) : float3(0,1,0);
        SurfaceMaterial coat=EvaluateMaterial(ctx);
        // Color operations such as overlay are nonlinear. Apply them once to
        // the mixture, keeping the independent geology plane for fallback.
        float3 composed=lerp(geology,coat.albedo,coverage);
#ifdef GEO_AUTHORED
        composed=terrainColor(composed,world);
#endif
        fragment.x=geoPack(float4(pow(saturate(composed),1./2.2),coverage));
        // Tangent perturbation, reprojected at the actual visible surface so a
        // flat map remains flat on an overhang or a freshly exposed cut.
        float3 tangent=coat.normal-ctx.normal*dot(ctx.normal,coat.normal);
        uint3 t=uint3(16+round(15*clamp(tangent,-1.,1.)));
        fragment.y=t.x|(t.y<<5)|(t.z<<10)|(uint(round(31*saturate(coat.roughness)))<<15)
                  |(uint(round(15*saturate(coat.ao)))<<20)|(uint(round(7*saturate(coat.metallic)))<<24)
                  |(uint(round(31*saturate(coat.height)))<<27);
    }
    RWRawBuffers[graphViews.z].Store2(graphViews.w+(slot*64+lane)*8,fragment);
}
