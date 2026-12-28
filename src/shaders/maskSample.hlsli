static const uint Absent = 0xffffffffu;
static const uint Pending = 0xfffffffeu;
uint lookup(int3 key) {
    if (!bucketCount) return Absent;
    uint h = asuint(key.x)*73856093u ^ asuint(key.y)*19349663u ^ asuint(key.z)*83492791u;
    h = (h ^ (h >> 16)) & (bucketCount-1);
    [loop] for (uint probe=0; probe<bucketCount; ++probe) {
        uint4 row = MASK_BUFFER.Load4(h*16);
        if (row.w == Absent || all(asint(row.xyz) == key)) return row.w;
        h = (h+1) & (bucketCount-1);
    }
    return Absent;
}

// BC7 mode 6. The endpoints have seven bits per channel and one shared
// p-bit per endpoint. The anchor omits the top bit of the first index.
uint endpoint(uint2 lo, uint bit) {
    if (bit>=32) return (lo.y >> (bit-32)) & 127;
    return ((lo.x >> bit) | (lo.y << (32-bit))) & 127;
}
float decode(uint base, uint cell) {
    if (stride==296)
        return float((MASK_BUFFER.Load(base+40+4*cell) >> (8*channel)) & 255) / 255;
    uint4 b = MASK_BUFFER.Load4(base+40+16*(cell>>4));
    uint a = 2*endpoint(b.xy, 7+14*channel) + (b.y>>31);
    uint c = 2*endpoint(b.xy,14+14*channel) + (b.z&1);
    uint pixel = cell&15;
    uint index = pixel ? (((pixel>=8 ? b.w : b.z) >> (4*(pixel&7))) & 15) : ((b.z>>1)&7);
    static const uint weights[16] = {0,4,9,13,17,21,26,30,34,38,43,47,51,55,60,64};
    uint t = weights[index];
    return float((a*(64-t)+c*t+32)>>6) / 255;
}

struct Tap { float value, height, support; };
Tap fetchCell(int3 cell, inout bool missing) {
    Tap tap = (Tap)0;
    int3 key = cell >> 2;
    uint slot = lookup(key);
    if (slot>=Pending) {
        missing = missing || slot==Pending;
        return tap;
    }
    uint base = bucketCount*16+slot*stride;
    uint3 local = asuint(cell)&3;
    uint xz = local.x + 4*local.z;
    uint bit = xz + 16*local.y;
    uint support = MASK_BUFFER.Load(base+4*(bit>>5));
    if ((support & (1u << (bit&31)))==0) return tap;
    uint packedHeight = MASK_BUFFER.Load(base+8+4*(xz>>1));
    int offset = asint(packedHeight << ((xz&1) ? 0 : 16)) >> 16;
    tap.height = 4*key.y + float(offset)/1024;
    tap.value = decode(base, bit);
    tap.support = 1;
    return tap;
}
Tap surfaceTap(int3 cell, inout bool missing) {
    Tap tap = fetchCell(cell,missing);
    if (!tap.support) tap = fetchCell(cell-int3(0,1,0),missing);
    if (!tap.support) tap = fetchCell(cell+int3(0,1,0),missing);
    return tap;
}

float maskSample(float3 grid,out float coverage,out float dy,out bool missing,out bool attached) {
    int3 first = int3(floor(grid-.5));
    float3 f = frac(grid-.5);
    missing = false;
    coverage = 0; float height = 0, value = 0;
    [loop] for (uint i=0; i<(surface ? 4u : 8u); ++i) {
        int3 d = int3(i&1,i>>2,(i>>1)&1);
        int3 cell = first+d;
        float3 w = lerp(1-f,f,float3(d));
        float factor = w.x*w.z*(surface ? 1 : w.y);
        if (factor<=0) continue;
        Tap tap;
        if (surface) tap = surfaceTap(int3(cell.x,int(floor(grid.y)),cell.z),missing);
        else tap = fetchCell(cell,missing);
        coverage += factor*tap.support;
        value += factor*tap.value;
        height += factor*tap.height;
    }
    dy = pitch*(grid.y-height/max(coverage,1e-8));
    attached = !missing && coverage>0 && (!surface || abs(dy)<=tolerance);
    if (!attached) value = 0;
    return value;
}
