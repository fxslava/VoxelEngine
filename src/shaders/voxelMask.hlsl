cbuffer MaskParams : register(b3) {
    float3 origin;
    float pitch;
    uint worldIndex, poolIndex, bucketCount, stride;
    uint mode, channel, surface;
    float tolerance;
};
Texture2D<float4> World[] : register(t0, space0);
ByteAddressBuffer Pool[] : register(t0, space1);
struct PSInput {
    float4 position : SV_POSITION;
    float2 uv : TEXCOORD;
};
PSInput VSMain(uint id : SV_VertexID) {
    PSInput output;
    output.uv = float2((id << 1) & 2, id & 2);
    output.position = float4(output.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return output;
}

static const uint Absent = 0xffffffffu;
static const uint Pending = 0xfffffffeu;
uint lookup(int3 key) {
    if (!bucketCount) return Absent;
    uint h = asuint(key.x)*73856093u ^ asuint(key.y)*19349663u ^ asuint(key.z)*83492791u;
    h = (h ^ (h >> 16)) & (bucketCount-1);
    [loop] for (uint probe=0; probe<bucketCount; ++probe) {
        uint4 row = Pool[poolIndex].Load4(h*16);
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
        return float((Pool[poolIndex].Load(base+40+4*cell) >> (8*channel)) & 255) / 255;
    uint4 b = Pool[poolIndex].Load4(base+40+16*(cell>>4));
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
    uint support = Pool[poolIndex].Load(base+4*(bit>>5));
    if ((support & (1u << (bit&31)))==0) return tap;
    uint heights = Pool[poolIndex].Load(base+8+4*(xz>>1));
    int offset = asint(heights << ((xz&1) ? 0 : 16)) >> 16;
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

float4 PSMain(PSInput input) : SV_Target0 {
    uint2 size;
    World[worldIndex].GetDimensions(size.x,size.y);
    float4 position = World[worldIndex].Load(int3(input.uv*size,0));
    if (position.w<=1.5) discard;
    float3 grid = (position.xyz-origin)/pitch;
    if (mode==3 || mode==4) {
        uint slot = lookup(int3(floor(grid*.25)));
        float3 color = slot==Pending ? float3(1,.38,.04) :
                       slot==Absent ? float3(.12,.12,.17) : float3(.03,.78,.62);
        if (mode==4) return float4(color,.75);
        float3 edge = abs(frac(grid*.25+.5)-.5);
        return min(edge.x,min(edge.y,edge.z)) < .012 ? float4(1,.85,.1,.95) : float4(color,.23);
    }
    int3 first = int3(floor(grid-.5));
    float3 f = frac(grid-.5);
    bool missing = false;
    float coverage = 0, height = 0, value = 0;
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
    float dy = pitch*(grid.y-height/max(coverage,1e-8));
    bool attached = !missing && coverage>0 && (!surface || abs(dy)<=tolerance);
    if (!attached) value = 0;
    if (mode==1) return float4(value,value,value,1);
    if (mode==2) return float4(.04,1,.13,.85*value);
    if (missing) return float4(1,.38,.04,.8);
    if (coverage<=0) return float4(.12,.12,.17,.75);
    if (mode==5) {
        float3 color = attached ? float3(.08,.9,.42) :
                       dy>0 ? float3(1,.1,.15) : float3(.12,.4,1);
        return float4(color,.78);
    }
    return float4(1-coverage,coverage,value,1);
}
