#include <cuda_fp16.h>
#include <cuda_runtime.h>
using uint = unsigned int;
#define W6_FN __device__ __forceinline__
#define W6_SQRT sqrtf
#define W6_FLOOR floorf
#define W6_SIN sinf
#define W6_ABS fabsf
#define W6_POW powf
#include "shaders/w6Geology.hlsli"

// PTX is built as C++17. Keep this POD in lockstep with the C++20 Job ABI.
struct W6Job {
    int4 k;
    uint slot,seed,latentLod,components;
    uint corner[12]; // surface 0..3, solid 4..11
    float ox,oy,oz,step,gain;
    uint layer,flags,reserved;
};
static_assert(sizeof(W6Job)==112 && sizeof(W6Out)==16);

struct W6Corners {
    float v[12][14];
    W6_FN float bilinear(int i,int c,float x,float y) const {
        return w6Mix(w6Mix(v[i][c],v[i+1][c],x), w6Mix(v[i+2][c],v[i+3][c],x), y);
    }
    W6_FN float solid(int c,float x,float y,float z) const {
        return w6Mix(bilinear(4,c,x,y),bilinear(8,c,x,y),z);
    }
};

extern "C" __global__ void w6_material(const W6Job* __restrict__ jobs,
                                      const __half* __restrict__ features,
                                      uint4* __restrict__ decoded) {
    // All eight solid corners and four XZ patch corners are shared by 64 samples.
    // The provider already folded the palette weights into linear RGB.
    __shared__ W6Corners tile;
    const W6Job& j=jobs[blockIdx.x];
    const uint t=threadIdx.x;
    const uint i=t>>2, c=2*(t&3);
    if(i<12) {
        float2 p=__half22float2(*reinterpret_cast<const __half2*>(features+j.corner[i]*j.components+8+c));
        tile.v[i][c]=p.x; tile.v[i][c+1]=p.y;
    } else if(c<6) {
        float2 p=__half22float2(*reinterpret_cast<const __half2*>(features+j.corner[i-12]*j.components+16+c));
        tile.v[i-12][8+c]=p.x; tile.v[i-12][9+c]=p.y;
    }
    __syncthreads();
    int x=j.k.x*4+int(t&3), y=j.k.y*4+int((t>>2)&3), z=j.k.z*4+int(t>>4);
    // Masking implements the nonnegative remainder even for negative keys.
    uint n=1u<<(int(j.latentLod)-j.k.w);
    float fx=float(uint(x)&(n-1))/n, fy=float(uint(y)&(n-1))/n, fz=float(uint(z)&(n-1))/n;
    float pitch=j.step*(float(1u<<(j.k.w+4))*(1.f/16.f));
    W6In a;
    a.x=j.ox+float(x)*pitch; a.y=j.oy+float(y)*pitch; a.z=j.oz+float(z)*pitch;
    a.spacing=pitch; a.seed=j.seed; a.layer=j.layer; a.surface=float(j.flags&1); a.gain=j.gain;
#define SOLID(k) tile.solid(k-8,fx,fy,fz)
#define SKIN(k) tile.bilinear(0,k-8,fx,fz)
    a.r=SOLID(8); a.g=SOLID(9); a.b=SOLID(10); a.rough=SOLID(11);
    a.metal=SOLID(12); a.vein=SOLID(13); a.relief=SOLID(14); a.phase=SOLID(15);
    a.sr=SKIN(8); a.sg=SKIN(9); a.sb=SKIN(10); a.srough=SKIN(11);
    a.smetal=SKIN(12); a.svein=SKIN(13); a.srelief=SKIN(14); a.height=SKIN(15);
    a.nx=SKIN(16); a.ny=SKIN(17); a.nz=SKIN(18); a.grass=SKIN(19); a.snow=SKIN(20);
#undef SOLID
#undef SKIN
    W6Out result=w6Decode(a);
    decoded[blockIdx.x*64+t]=make_uint4(result.color,result.relief,result.masks,result.emission);
}
