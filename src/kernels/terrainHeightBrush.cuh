#pragma once
// The height and voxel authoring entry points share TerrainBrushParams.
// The input ordering matches terrainHeight.hlsl. No render buffers are bound.
namespace terrain_height {
__device__ inline float valueAt(int x,int z) {
    uint32_t h=uint32_t(x)*0x9e3779b9u ^ uint32_t(z)*0x85ebca6bu ^ 0x452821e6u;
    h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
    return float(h)/2147483647.5f-1.f;
}
__device__ inline float noise(float x,float z) {
    int u=int(floorf(x)), v=int(floorf(z));
    float tx=x-u, tz=z-v;
    tx=tx*tx*(3.f-2.f*tx); tz=tz*tz*(3.f-2.f*tz);
    float a=(1.f-tx)*valueAt(u,v)+tx*valueAt(u+1,v);
    float b=(1.f-tx)*valueAt(u,v+1)+tx*valueAt(u+1,v+1);
    return (1.f-tz)*a+tz*b;
}
__device__ inline void accumulate(float value,float h,float& sum,int& count) {
    if (__float_as_uint(value)!=0xff7fffffu) { sum+=value-h; ++count; }
}
}

extern "C" __global__ void terrain_height_brush(const float* input, float* output, TerrainBrushParams p, cudaTextureObject_t mask) {
    const uint32_t n=blockIdx.x*blockDim.x+threadIdx.x;
    if (n>=1024) return;
    const uint32_t x=n&31, z=n>>5;
    const float h=input[n];
    const float wx=p.ox+x*p.pitch, wz=p.oz+z*p.pitch;
    const float dx=fabsf(wx-p.cx), dz=fabsf(wz-p.cz);
    const float t=(p.square ? fmaxf(dx,dz) : sqrtf(dx*dx+dz*dz))/p.radius;
    if (__float_as_uint(h)==0xff7fffffu || t>1.f) {
        output[n]=h;
        return;
    }
    float weight=p.polarity;
    if(p.width) weight*=terrainAlpha(p,mask,p.worldMapping?wx:wx-p.cx,0.f,p.worldMapping?wz:wz-p.cz);
    if (t>p.hardness) weight*=powf((1.f-t)/(1.f-p.hardness),p.falloff);
    float shift=0.f, target=h;
    switch (p.tool) {
        case 0: shift=p.strength; break;
        case 1: shift=-p.strength; break;
        case 2: {
            // Sum local differences to leave a constant patch bit-exact.
            float sum=0;
            int count=2;
            terrain_height::accumulate(input[x==0 ? 1024+z : n-1],h,sum,count);
            terrain_height::accumulate(input[x==31 ? 1056+z : n+1],h,sum,count);
            terrain_height::accumulate(input[z==0 ? 1088+x : n-32],h,sum,count);
            terrain_height::accumulate(input[z==31 ? 1120+x : n+32],h,sum,count);
            shift=fminf(1.f,p.strength)*(sum/count);
            break;
        }
        case 3: target=p.reference; break;
        case 4: target=p.cy; break;
        case 5: shift=p.strength*terrain_height::noise(wx*p.frequency,wz*p.frequency); break;
        case 6: target=p.reference+roundf((h-p.reference)/p.frequency)*p.frequency; break;
        case 7: shift=p.strength*.5f*(1.f+cosf(3.141592653589793f*t)); break;
    }
    shift=weight*(shift+fminf(1.f,p.strength)*(target-h));
    output[n]=shift==0.f ? h : fmaxf(p.bottom,h+shift);
}
