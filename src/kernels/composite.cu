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

#include "terrainBrushParams.cuh"

// Point texture reads convert UNORM16 to float. Interpolate here to match
// terrainProjection.hlsli without hardware's reduced precision filter weights.
__device__ inline float terrainAlpha(const TerrainBrushParams& p,cudaTextureObject_t mask,
                                     float dx,float dy,float dz) {
    float x=dx*p.tx+dy*p.ty+dz*p.tz-p.offsetU;
    float y=dx*p.bx+dy*p.by+dz*p.bz-p.offsetV;
    float u=.5f+(x*p.cosScale+y*p.sinScale);
    float v=.5f+(y*p.cosScale-x*p.sinScale);
    if(p.worldMapping) { u-=floorf(u); v-=floorf(v); }
    if(u<0 || v<0 || u>1 || v>1) return 0;
    u*=p.width-1;
    v*=p.height-1;
    float ix=floorf(u),iy=floorf(v),fx=u-ix,fy=v-iy;
    float a=tex2D<float>(mask,ix+.5f,iy+.5f);
    float b=tex2D<float>(mask,ix+1.5f,iy+.5f);
    float c=tex2D<float>(mask,ix+.5f,iy+1.5f);
    float d=tex2D<float>(mask,ix+1.5f,iy+1.5f);
    float lo=a+(b-a)*fx,hi=c+(d-c)*fx;
    return p.bias+p.gain*(lo+(hi-lo)*fy);
}

// The stencil always reads pre-dab authored bytes. Carry the rounding
// remainder with the edited voxel, never into its neighbors' inputs.
__device__ inline void terrainAccumulate(const uint8_t* src,uint8_t* dst,int i,float amount) {
    float old=reinterpret_cast<const float*>(src+32768)[i];
    float before=src[i];
    float change=fminf(255.f-before,fmaxf(-before,old+amount));
    float shift=floorf(change+.5f);
    reinterpret_cast<float*>(dst+32768)[i]=change-shift;
    dst[i]=uint8_t(before+shift);
}

__device__ inline int terrainNeighbor(const uint8_t* src,uint32_t neighbors,int x,int y,int z,int i,int f) {
    int axis=f/2, step=(f&1)?1:-1;
    int coord=axis==0?x:axis==1?y:z;
    int stride=axis==0?1:axis==1?1024:32;
    if(coord+step>=0 && coord+step<32) return src[i+step*stride];
    if(!(neighbors&(1u<<f))) return src[i];
    int j=axis==0?z+32*y:axis==1?x+32*z:x+32*y;
    return src[5*32768+1024*f+j];
}

extern "C" __global__ void terrain_voxel_brush(
    const uint8_t* src,uint8_t* dst,TerrainBrushParams p,cudaTextureObject_t mask)
{
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=32768) return;
    int x=i%32,y=i/1024,z=i/32%32;
    float wx=p.ox+p.pitch*x, wy=p.oy+p.pitch*y, wz=p.oz+p.pitch*z;
    float dx=wx-p.cx,dy=wy-p.cy,dz=wz-p.cz;
    int before=src[i];
    float d2=dx*dx+dy*dy+dz*dz;
    float alpha=1;
    if(p.width || p.axialWarp!=0) {
        float h=dx*p.nx+dy*p.ny+dz*p.nz;
        d2=fmaxf(0.f,d2+h*h*p.axialWarp);
        if(p.width) alpha=fabsf(h)>p.depth ? 0.f : terrainAlpha(p,mask,p.worldMapping?wx:dx,p.worldMapping?wy:dy,p.worldMapping?wz:dz);
    }
    if(p.tool==12 || p.tool==13) {
        float t2=__saturatef((1.f-d2*p.invRadiusSq)/fmaxf(1.f-p.hardness*p.hardness,1e-6f));
        float radial=p.falloff==3 ? t2*t2*t2 : powf(t2,fminf(16.f,fmaxf(.01f,p.falloff)));
        float rate=127.f;
        if(p.tool==13 && radial*alpha>0.f) {
            float slope[3]={};
            #pragma unroll
            for(int f=0;f<6;++f) {
                float step=p.polarity*(terrainNeighbor(src,p.neighbors,x,y,z,i,f)-before);
                slope[f/2]=fmaxf(slope[f/2],step);
            }
            rate=2.f*sqrtf(slope[0]*slope[0]+slope[1]*slope[1]+slope[2]*slope[2]);
        }
        terrainAccumulate(src,dst,i,p.polarity*rate*p.strength*radial*alpha);
        return;
    }
    float t=(p.square?fmaxf(fabsf(dx),fmaxf(fabsf(dy),fabsf(dz))):sqrtf(d2))/p.radius;
    bool hard=p.hardness==1 && p.tool>=7 && p.tool<=9;
    if(t>1 && (!hard || (t-1)*p.radius>=2*p.pitch)) {
        dst[i]=before;
        if(p.tool==2) reinterpret_cast<float*>(dst+32768)[i]=reinterpret_cast<const float*>(src+32768)[i];
        return;
    }
    float w=p.strength*alpha;
    if(!hard && t>p.hardness) w*=powf((1-t)/(1-p.hardness),fminf(16.f,fmaxf(.01f,p.falloff)));
    float result=before;
    if(p.tool==2) {
        int sum=2*before;
        #pragma unroll
        for(int f=0;f<6;++f) sum+=terrainNeighbor(src,p.neighbors,x,y,z,i,f);
        terrainAccumulate(src,dst,i,p.polarity*(sum*.125f-before)*w);
        return;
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
