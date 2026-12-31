#ifndef ISOLITH_VOXEL_FIELD_SAMPLE
#define ISOLITH_VOXEL_FIELD_SAMPLE
// Shared grid semantics with core::fields::Library::sample. The sparse
// override owns a complete 4^3 brick, even when its value is the default.
// An absent brick consults the frozen 16x16 XZ tile before falling back.
float4 vfUnpack(uint packed) {
    return float4(uint4(packed,packed>>8,packed>>16,packed>>24)&255u)/255.;
}
// Decode a 32-cell tiled vertex grid. The directory holds relative word
// offsets. High relief leaves retain full precision outside the near window.
uint2 vfGridColumn(uint tiles,uint mask,int2 cell,float pitch) {
    int extent=int(Fields.Load(tiles+12))*4;
    if(any(cell < -1) || any(cell > extent)) return uint2(0xff7fffffu,0);
    int2 coord=clamp(cell,0,extent-1);
    uint4 geom=Fields.Load4(tiles+16);
    uint4 window=Fields.Load4(tiles+32);
    int2 delta=(coord>>2)-int2(window.xy);
    uint stride,offset;
    float2 t=((coord&3)+.5)*.25;
    float edge=pitch*4;
    [branch] if(all(delta>=0) && all(delta<int(window.z))) {
        stride=window.z+1;
        offset=window.w+delta.x+delta.y*stride;
    } else {
        uint2 block=uint2(coord)>>4;
        uint leaf=Fields.Load(tiles+4*(geom.w+block.x+block.y*(geom.z-1)));
        [branch] if(leaf) {
            uint2 local=(uint2(coord)>>2)&3;
            stride=5;
            offset=leaf+local.x+local.y*5;
        } else {
            stride=geom.z;
            offset=12+block.x+stride*block.y;
            edge*=4;
            t=((coord&15)+.5)/16.;
        }
    }
    uint4 taps=uint4(Fields.Load2(tiles+4*offset),Fields.Load2(tiles+4*(offset+stride)));
    float4 h=float4(taps&65535u)*asfloat(geom.y);
    float dx=lerp(h.y-h.x,h.w-h.z,t.y);
    float dz=lerp(h.z-h.x,h.w-h.y,t.x);
    float y=asfloat(geom.x)+lerp(h.x,h.z,t.y)+dx*t.x;
    uint3 n=uint3(255.*saturate(.5+.5*normalize(float3(-dx,edge,-dz)))+.5);
    uint w=taps.x>>16;
    return uint2(asuint(y),((mask&1)?w:255u-w)|(n.x<<8)|(n.y<<16)|(n.z<<24));
}
uint vfFindTile(int3 key,uint mask,uint tiles) {
    [branch] if(mask&0x80000000u) return 0;
    return geoFind(key,mask,tiles+16);
}
uint2 vfReadColumn(uint tail,uint tiles,uint mask,int2 cell,float pitch,uint tile) {
    [branch] if(mask&0x80000000u) return vfGridColumn(tiles,mask,cell,pitch);
    if(!tile) return uint2(0xff7fffffu,0);
    return Fields.Load2(tail+4*tile+8*((cell.x&15)+16*(cell.y&15)));
}
float4 sampleVoxelField(uint tail,uint offset,float3 world,uint channel,bool storedNormal,
                        bool premultiply,out float3 normal) {
    uint header=tail+4*offset;
    float4 grid=asfloat(Fields.Load4(header));
    uint4 info=Fields.Load4(header+16); // override hash mask, filter, tile offset, tile hash mask
    float4 fallback=asfloat(Fields.Load4(header+32));
    bool linearFilter=info.y!=0;
    float3 p=(world-grid.xyz)/grid.w-(linearFilter?.5:0.);
    normal=0;
    if(any(abs(p)>=2147483648.)) {
        return premultiply?float4(fallback.rgb*fallback.a,fallback.a):fallback;
    }
    int3 base=int3(floor(p));
    float3 f=frac(p),gradient=0;
    float4 value=0;
    uint first=0;
    [branch] if(info.x) first=geoFind(base>>2,info.x,header+48);
    uint tiles=tail+4*info.z;
    int3 firstKey=int3(base.x>>4,0,base.z>>4);
    uint firstTile=0;
    float3 band=0;
    [branch] if(info.z) {
        band=asfloat(Fields.Load3(tiles));
        firstTile=vfFindTile(firstKey,info.w,tiles);
    }
    // Both Y taps use a single height and value. Override ownership can
    // differ across Y or XZ page seams, so resolve before interpolation.
    [branch] if(!info.z && !first && all((base>>2)==((base+1)>>2))) value=premultiply?float4(fallback.rgb*fallback.a,fallback.a):fallback;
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
            [branch] if(any(key!=firstKey)) tile=vfFindTile(key,info.w,tiles);
            [branch] if(tile || (info.w&0x80000000u)) {
                uint2 column=vfReadColumn(tail,tiles,info.w,q.xz,grid.w,tile);
                if(column.x!=0xff7fffffu) { // HeightTile::hole
                    height=asfloat(column.x);
                    stored=vfUnpack(column.y);
                }
            }
        }
        [unroll] for(int dy=0;dy<2;++dy) {
            if(!linearFilter && dy) continue;
            uint owner=dy ? nextPage : page;
            float4 cell=fallback;
            [branch] if(owner) {
                uint3 t=asuint(q+int3(0,dy,0))&3;
                cell=vfUnpack(Fields.Load(tail+4*(owner+t.x+4*t.z+16*t.y)));
            } else if(info.z) {
                float delta=(grid.y-height)+grid.w*(q.y+dy+.5);
                float coverage=saturate(min(delta+band.x,band.y-delta)/band.z);
                cell=lerp(fallback,stored,coverage);
            }
            d.y=dy;
            float3 w=lerp(1.-f,f,float3(d));
            float weight=linearFilter?w.x*w.y*w.z:1.;
            value+=weight*(premultiply?float4(cell.rgb*cell.a,cell.a):cell);
            if(storedNormal) normal+=weight*cell[channel]*(2*cell.yzw-1);
            if(linearFilter) gradient+=cell[channel]*(1.-2.*float3(d))*w.yzx*w.zxy;
        }
    }
    if(!storedNormal) normal=gradient;
    if(dot(normal,normal)>1.e-6) normal=normalize(normal);
    else normal=0;
    return value;
}
#endif
