// VVM1 masks and VVC1 colors share their sparse page layout. Pass the pool
// explicitly so a grass dispatch can sample both without sharing a grid,
// residency state or the meaning of the alpha channel.
static const uint Absent = 0xffffffffu;
static const uint Pending = 0xfffffffeu;
uint voxelLookup(ByteAddressBuffer pages, uint bucketTotal, int3 key) {
    if (!bucketTotal) return Absent;
    uint h = asuint(key.x)*73856093u ^ asuint(key.y)*19349663u ^ asuint(key.z)*83492791u;
    h = (h ^ (h >> 16)) & (bucketTotal-1);
    [loop] for (uint probe=0; probe<bucketTotal; ++probe) {
        uint4 row = pages.Load4(h*16);
        if (row.w == Absent || all(asint(row.xyz) == key)) return row.w;
        h = (h+1) & (bucketTotal-1);
    }
    return Absent;
}

// BC7 mode 6. The endpoints have seven bits per channel and one shared
// p-bit per endpoint. The anchor omits the top bit of the first index.
uint endpoint(uint2 lo, uint bit) {
    if (bit>=32) return (lo.y >> (bit-32)) & 127;
    return ((lo.x >> bit) | (lo.y << (32-bit))) & 127;
}
float voxelComponent(uint4 block, uint component, uint t) {
    uint a = 2*endpoint(block.xy, 7+14*component) + (block.y>>31);
    uint c = 2*endpoint(block.xy,14+14*component) + (block.z&1);
    return float((a*(64-t)+c*t+32)>>6) / 255;
}
float4 voxelDecode(ByteAddressBuffer pages,uint pageStride,uint base,uint cell,
                   uint component,bool rgb) {
    if (pageStride==296) {
        uint packed = pages.Load(base+40+4*cell);
        if (rgb) return float4((packed >> uint4(0,8,16,24)) & 255) / 255;
        return float4(float((packed >> (8*component)) & 255) / 255,0,0,1);
    }
    uint4 b = pages.Load4(base+40+16*(cell>>4));
    uint pixel = cell&15;
    uint index = pixel ? (((pixel>=8 ? b.w : b.z) >> (4*(pixel&7))) & 15) : ((b.z>>1)&7);
    static const uint weights[16] = {0,4,9,13,17,21,26,30,34,38,43,47,51,55,60,64};
    uint t = weights[index];
    if (!rgb) return float4(voxelComponent(b,component,t),0,0,1);
    return float4(voxelComponent(b,0,t),voxelComponent(b,1,t),
                  voxelComponent(b,2,t),voxelComponent(b,3,t));
}

struct VoxelTap { float4 rgba; float height, support; };
VoxelTap voxelFetch(ByteAddressBuffer pages,uint bucketTotal,uint pageStride,
                    int3 cell,uint component,bool rgb,inout bool missing) {
    VoxelTap tap = (VoxelTap)0;
    int3 key = cell >> 2;
    uint slot = voxelLookup(pages,bucketTotal,key);
    if (slot>=Pending) {
        missing = missing || slot==Pending;
        return tap;
    }
    uint base = bucketTotal*16+slot*pageStride;
    uint3 local = asuint(cell)&3;
    uint xz = local.x + 4*local.z;
    uint bit = xz + 16*local.y;
    uint support = pages.Load(base+4*(bit>>5));
    if ((support & (1u << (bit&31)))==0) return tap;
    uint packedHeight = pages.Load(base+8+4*(xz>>1));
    int offset = asint(packedHeight << ((xz&1) ? 0 : 16)) >> 16;
    tap.height = 4*key.y + float(offset)/1024;
    // Hardware BC7 pages keep only support and height in the raw buffer.
    // The four XZ planes occupy adjacent 4x4 blocks, in increasing Y.
    [branch] if (rgb && pageStride==40) {
        uint2 xy = uint2((slot&1023)*16 + local.y*4 + local.x, (slot>>10)*4 + local.z);
        tap.rgba = COLOR_ATLAS.Load(int3(xy,0));
    } else {
        tap.rgba = voxelDecode(pages,pageStride,base,bit,component,rgb);
    }
    tap.support = 1;
    return tap;
}

// Each tap resolves its own signed chunk, including vertical neighbours
// across a page boundary. An outstanding request invalidates the sample.
float3 voxelFilter(ByteAddressBuffer pages,uint bucketTotal,uint pageStride,
                   float3 grid,float cellSize,float maxDelta,uint component,
                   bool heightAttached,bool rgb,out float coverage,out float dy,
                   out bool missing,out bool attached) {
    int3 first = int3(floor(grid-.5));
    float3 f = frac(grid-.5);
    missing = false;
    coverage = 0;
    float height = 0, support = 0;
    float3 value = 0;
    [loop] for (uint i=0; i<(heightAttached ? 4u : 8u); ++i) {
        int3 d = int3(i&1,i>>2,(i>>1)&1);
        int3 cell = first+d;
        float3 w = lerp(1-f,f,float3(d));
        float factor = w.x*w.z*(heightAttached ? 1 : w.y);
        if (factor<=0) continue;
        if (heightAttached) cell.y = int(floor(grid.y));
        VoxelTap tap = voxelFetch(pages,bucketTotal,pageStride,cell,component,rgb,missing);
        if (heightAttached && !tap.support)
            tap = voxelFetch(pages,bucketTotal,pageStride,cell-int3(0,1,0),component,rgb,missing);
        if (heightAttached && !tap.support)
            tap = voxelFetch(pages,bucketTotal,pageStride,cell+int3(0,1,0),component,rgb,missing);
        support += factor*tap.support;
        height += factor*tap.height;
        coverage += factor*tap.rgba.a;
        value += (factor*tap.rgba.a)*tap.rgba.rgb;
    }
    dy = cellSize*(grid.y-height/max(support,1e-8));
    attached = !missing && coverage>0 && (!heightAttached || abs(dy)<=maxDelta);
    if (!attached) return 0;
    // Mask support is binary. Empty slots contribute zero to distribution
    // weight. Colors carry straight, linear RGB and require normalization.
    return rgb ? value/coverage : value;
}

float maskSample(float3 grid,out float coverage,out float dy,out bool missing,out bool attached) {
    return voxelFilter(MASK_BUFFER,bucketCount,stride,grid,pitch,tolerance,channel,
                       surface!=0,false,coverage,dy,missing,attached).x;
}
