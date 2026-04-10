#include <cuda.h>
#include <cuda_runtime.h>
#include <math_functions.h>

// --- Mathematical functors (strategies) ---

struct MinMaxReducer {
    // The function now reads the texture by coordinates itself
    static __device__ float2 from_base(cudaTextureObject_t tex, uint32_t x, uint32_t y, uint32_t w, uint32_t h) { 
        float u = (x + 0.5f) / (float)w;
        float v = (y + 0.5f) / (float)h;
        float val = tex2D<float>(tex, u, v);
        return make_float2(val, val); 
    }

    static __device__ float2 reduce(float2 a, float2 b, float2 c, float2 d) {
        return make_float2(
            fminf(fminf(a.x, b.x), fminf(c.x, d.x)),
            fmaxf(fmaxf(a.y, b.y), fmaxf(c.y, d.y))
        );
    }
};

struct MaxComplexityReducer {
    static __device__ float from_base(cudaTextureObject_t tex, uint32_t x, uint32_t y, uint32_t w, uint32_t h) { 
        float u = (x + 0.5f) / (float)w;
        float v = (y + 0.5f) / (float)h;
        
        // Normalized coordinate step for a 1-texel shift
        float du = 1.0f / (float)w;
        float dv = 1.0f / (float)h;

        // Central difference.
        // IMPORTANT: The source heightmap texture must be created with 
        // the CU_TR_ADDRESS_MODE_CLAMP addressing mode to avoid edge artifacts.
        float h_left  = tex2D<float>(tex, u - du, v);
        float h_right = tex2D<float>(tex, u + du, v);
        float h_down  = tex2D<float>(tex, u, v - dv);
        float h_up    = tex2D<float>(tex, u, v + dv);

        // Derivatives (gradient) dh/dx and dh/dy (height change per 1 texel)
        float dzdx = (h_right - h_left) * 0.5f;
        float dzdy = (h_up - h_down) * 0.5f;

        // The maximum directionless derivative is the magnitude of the gradient vector
        return sqrtf(dzdx * dzdx + dzdy * dzdy) * 100.0f;
    }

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

    // The reducer now knows how to extract the required info from the base texture
    T val = Reducer::from_base(tex, x, y, w, h);

    surf2Dwrite(val, outSurf, x * sizeof(T), y);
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