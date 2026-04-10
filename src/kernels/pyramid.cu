#include <cuda.h>
#include <cuda_runtime.h>

// --- Mathematical functors (strategies) ---

struct MinMaxReducer {
    // For Level 0
    static __device__ float2 from_base(float val) { 
        return make_float2(val, val); 
    }
    // For Mip Levels
    static __device__ float2 reduce(float2 a, float2 b, float2 c, float2 d) {
        return make_float2(
            fminf(fminf(a.x, b.x), fminf(c.x, d.x)),
            fmaxf(fmaxf(a.y, b.y), fmaxf(c.y, d.y))
        );
    }
};

struct MaxComplexityReducer {
    // For Level 0
    static __device__ float from_base(float val) { 
        return val; // Simply pass through the complexity value
    }
    // For Mip Levels
    static __device__ float reduce(float a, float b, float c, float d) {
        return fmaxf(fmaxf(a, b), fmaxf(c, d));
    }
};

// --- Templated kernel implementation ---

template <typename T, typename Reducer>
__device__ void fillLevel0Impl(cudaTextureObject_t tex, uint32_t w, uint32_t h, CUsurfObject outSurf) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float u = (x + 0.5f) / (float)w;
    float v = (y + 0.5f) / (float)h;
    float val = tex2D<float>(tex, u, v);

    surf2Dwrite(Reducer::from_base(val), outSurf, x * sizeof(T), y);
}

template <typename T, typename Reducer>
__device__ void buildMipLevelImpl(CUsurfObject src, uint32_t sw, uint32_t sh, CUsurfObject dst, uint32_t dw, uint32_t dh) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;

    uint32_t sx0 = x * 2; uint32_t sy0 = y * 2;
    uint32_t sx1 = (sx0 + 1 < sw) ? sx0 + 1 : sx0;
    uint32_t sy1 = (sy0 + 1 < sh) ? sy0 + 1 : sy0;

    T p00 = surf2Dread<T>(src, sx0 * sizeof(T), sy0);
    T p10 = surf2Dread<T>(src, sx1 * sizeof(T), sy0);
    T p01 = surf2Dread<T>(src, sx0 * sizeof(T), sy1);
    T p11 = surf2Dread<T>(src, sx1 * sizeof(T), sy1);

    surf2Dwrite(Reducer::reduce(p00, p10, p01, p11), dst, x * sizeof(T), y);
}

// --- C-compatible wrappers (Entry points for Driver API) ---

extern "C" __global__ void fillLevel0_MinMax(cudaTextureObject_t t, uint32_t w, uint32_t h, CUsurfObject s) {
    fillLevel0Impl<float2, MinMaxReducer>(t, w, h, s);
}
extern "C" __global__ void buildMip_MinMax(CUsurfObject s1, uint32_t w1, uint32_t h1, CUsurfObject s2, uint32_t w2, uint32_t h2) {
    buildMipLevelImpl<float2, MinMaxReducer>(s1, w1, h1, s2, w2, h2);
}

extern "C" __global__ void fillLevel0_Complexity(cudaTextureObject_t t, uint32_t w, uint32_t h, CUsurfObject s) {
    fillLevel0Impl<float, MaxComplexityReducer>(t, w, h, s);
}
extern "C" __global__ void buildMip_Complexity(CUsurfObject s1, uint32_t w1, uint32_t h1, CUsurfObject s2, uint32_t w2, uint32_t h2) {
    buildMipLevelImpl<float, MaxComplexityReducer>(s1, w1, h1, s2, w2, h2);
}