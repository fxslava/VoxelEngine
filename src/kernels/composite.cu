#include "density_csg.cuh"

#include <cstdint>

extern "C" __global__ void composite_layer_kernel(
    uint8_t*       dstPool,
    uint32_t       dstPageIndex,
    const uint8_t* srcPage,
    uint32_t       dim,
    uint32_t       blendMode,
    float          blendRadius,
    float          band)
{
    const uint32_t lx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lz = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= dim || lz >= dim) return;

    const size_t pageVoxels = (size_t)dim * dim * dim;
    uint8_t* dst = dstPool + (size_t)dstPageIndex * pageVoxels;

    for (uint32_t ly = 0; ly < dim; ++ly) {
        const size_t idx = (size_t)ly * dim * dim + (size_t)lz * dim + lx;

        const uint8_t layerDensity = srcPage[idx];

        const float dWorld = densityDequantise(layerDensity, band);

        dst[idx] = densityCsgCombine(dst[idx], dWorld, blendMode, blendRadius, band);
    }
}

// Density is XZY. The sampler uses the exact owned lattice at this LOD.
// The neighboring page owns its low face, including when a tile spans many
// vertical cells. Only the authored bottom clips the tile.
extern "C" __global__ void terrain_layer_kernel(
    uint8_t* dst, const uint8_t* src, uint32_t kind, uint32_t op,
    float bottom, int32_t cy, float originY, float step)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32768u) return;
    uint8_t b;
    if (kind == 0) {
        const float h = reinterpret_cast<const float*>(src)[i & 1023u];
        const float y = originY + float(cy * 32 + int(i >> 10)) * step;
        if (__float_as_uint(h) == 0xff7fffffu || y < bottom) return;
        b = densityQuantise(y - h, 2.f * step);
    } else {
        if (!src[i + 32768u]) return;
        b = src[i];
    }
    const uint8_t a = dst[i];
    if (op == 0) dst[i] = a > b ? a : b;
    else if (op == 1) {
        const uint8_t cut = b >= 254 ? 0 : 254 - b;
        dst[i] = a < cut ? a : cut;
    } else if (op == 2) dst[i] = a < b ? a : b;
    else dst[i] = b;
}

struct TerrainBrushParams {
    float ox,oy,oz,pitch,cx,cy,cz,radius,strength,hardness,falloff,reference,frequency,polarity;
    uint32_t tool,square,neighbors;
    float bottom;
};
static_assert(sizeof(TerrainBrushParams)==72);

extern "C" __global__ void terrain_voxel_brush(
    const uint8_t* src,uint8_t* dst,TerrainBrushParams p)
{
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=32768) return;
    int x=i%32,y=i/1024,z=i/32%32;
    float wx=p.ox+p.pitch*x, wy=p.oy+p.pitch*y, wz=p.oz+p.pitch*z;
    float dx=wx-p.cx,dy=wy-p.cy,dz=wz-p.cz;
    float t=(p.square?fmaxf(fabsf(dx),fmaxf(fabsf(dy),fabsf(dz))):sqrtf(dx*dx+dy*dy+dz*dz))/p.radius;
    int before=src[i];
    bool hard=p.hardness==1 && p.tool>=7 && p.tool<=9;
    if(t>1 && (!hard || (t-1)*p.radius>=2*p.pitch)) { dst[i]=before; return; }
    float w=p.strength;
    if(!hard && t>p.hardness) w*=powf((1-t)/(1-p.hardness),fminf(16.f,fmaxf(.01f,p.falloff)));
    float result=before;
    if(p.tool==2) {
        int sum=2*before;
        #pragma unroll
        for(int f=0;f<6;++f) {
            int axis=f/2, step=(f&1)?1:-1;
            int coord=axis==0?x:axis==1?y:z;
            int stride=axis==0?1:axis==1?1024:32;
            if(coord+step>=0 && coord+step<32) sum+=src[i+step*stride];
            else if(p.neighbors&(1u<<f)) sum+=src[32768*(f+1)+i-31*step*stride];
            else sum+=before;
        }
        result+=p.polarity*((sum+4)/8-before);
    } else if(p.tool==3) {
        result+=p.polarity*(floorf(fminf(255.f,fmaxf(0.f,127.5f-(wy-p.reference)/(2*p.pitch)*127.f)))-before);
    } else if(p.tool==10 || p.tool==11) {
        if(before>0 && before<254) result+=p.polarity*(p.tool==10?64.f:-64.f);
    } else if(p.tool==5) {
        result+=p.polarity*96*sinf(wx*p.frequency+sinf(wz*p.frequency))*cosf(wy*p.frequency-.37f*wz*p.frequency);
    } else if(p.tool>=7 && p.tool<=9) {
        float d=(t-1)*p.radius;
        if(p.tool==7)
            d+=p.radius*.24f*(1-cosf(6*dx/p.radius)*cosf(6*dy/p.radius)*cosf(6*dz/p.radius));
        float b=fminf(254.f,fmaxf(0.f,127.f-d*63.5f/p.pitch));
        result=((p.tool==9)!=(p.polarity<0))?fminf(result,254.f-b):fmaxf(result,b);
    }
    dst[i]=uint8_t(fminf(255.f,fmaxf(0.f,before+(result-before)*w+.5f)));
}

#include "terrainHeightBrush.cuh"
