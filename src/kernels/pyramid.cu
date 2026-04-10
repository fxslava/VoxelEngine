#include <cuda.h>
#include <cuda_runtime.h>
#include <math_functions.h>

// --- Mathematical functors (strategies) ---

struct MinMaxReducer {
    // Ignored the scale parameter to keep signature consistent
    static __device__ float2 from_base(cudaTextureObject_t tex, uint32_t x, uint32_t y, uint32_t w, uint32_t h, float /*scale*/) { 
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
    // Uses the scale parameter
    static __device__ float from_base(cudaTextureObject_t tex, uint32_t x, uint32_t y, uint32_t w, uint32_t h, float scale) { 
        float u = (x + 0.5f) / (float)w;
        float v = (y + 0.5f) / (float)h;
        
        float du = 1.0f / (float)w;
        float dv = 1.0f / (float)h;

        float h_left  = tex2D<float>(tex, u - du, v);
        float h_right = tex2D<float>(tex, u + du, v);
        float h_down  = tex2D<float>(tex, u, v - dv);
        float h_up    = tex2D<float>(tex, u, v + dv);

        float dzdx = (h_right - h_left) * 0.5f;
        float dzdy = (h_up - h_down) * 0.5f;

        // Euclidean norm is the absolute magnitude of the slope.
        // Multiply by the user-provided scale to fit the dynamic range.
        return fminf(sqrtf(dzdx * dzdx + dzdy * dzdy) * scale, 1.0f);
    }

    static __device__ float reduce(float a, float b, float c, float d) {
        return fmaxf(fmaxf(a, b), fmaxf(c, d));
    }
};

struct DualMaxCurvatureReducer {
    static __device__ float2 from_base(cudaTextureObject_t tex, uint32_t x, uint32_t y, uint32_t w, uint32_t h, float scale) { 
        float u = (x + 0.5f) / (float)w;
        float v = (y + 0.5f) / (float)h;
        
        float du = 1.0f / (float)w;
        float dv = 1.0f / (float)h;

        // Read center and 4 neighbors
        float h_c     = tex2D<float>(tex, u, v);
        float h_left  = tex2D<float>(tex, u - du, v);
        float h_right = tex2D<float>(tex, u + du, v);
        float h_down  = tex2D<float>(tex, u, v - dv);
        float h_up    = tex2D<float>(tex, u, v + dv);

        // Calculate discrete Laplacian
        float laplacian = (h_left + h_right + h_down + h_up) - 4.0f * h_c;
        float scaled_laplacian = laplacian * scale;

        // X channel (R): Positive curvature (dents / valleys)
        float dent = fmaxf(scaled_laplacian, 0.0f);
        
        // Y channel (G): Negative curvature (peaks / ridges), stored as positive
        float peak = fmaxf(-scaled_laplacian, 0.0f);

        return make_float2(dent, peak);
    }

    static __device__ float2 reduce(float2 a, float2 b, float2 c, float2 d) {
        // Since both channels represent positive magnitudes, 
        // conservative expansion is simply the max for both.
        // x = max dent in the 2x2 area
        // y = max peak in the 2x2 area
        return make_float2(
            fmaxf(fmaxf(a.x, b.x), fmaxf(c.x, d.x)), 
            fmaxf(fmaxf(a.y, b.y), fmaxf(c.y, d.y))  
        );
    }
};

struct CombinedReducer {
    static __device__ float4 from_base(cudaTextureObject_t tex, uint32_t x, uint32_t y, uint32_t w, uint32_t h, float scale) { 
        float u = (x + 0.5f) / (float)w;
        float v = (y + 0.5f) / (float)h;
        
        float du = 1.0f / (float)w;
        float dv = 1.0f / (float)h;

        // Одно чтение креста для всех метрик!
        float h_c     = tex2D<float>(tex, u, v);
        float h_left  = tex2D<float>(tex, u - du, v);
        float h_right = tex2D<float>(tex, u + du, v);
        float h_down  = tex2D<float>(tex, u, v - dv);
        float h_up    = tex2D<float>(tex, u, v + dv);

        // 1. Вычисляем кривизну
        float laplacian = (h_left + h_right + h_down + h_up) - 4.0f * h_c;
        float scaled_laplacian = laplacian * scale;

        float dent = fmaxf(scaled_laplacian, 0.0f);
        float peak = fmaxf(-scaled_laplacian, 0.0f);

        // Возвращаем float4:
        // x (R) = min height (на 0-м мипе это просто высота)
        // y (G) = max height (на 0-м мипе это просто высота)
        // z (B) = pos curvature (вмятина)
        // w (A) = neg curvature (выпуклость)
        return make_float4(h_c, h_c, dent, peak);
    }

    static __device__ float4 reduce(float4 a, float4 b, float4 c, float4 d) {
        return make_float4(
            fminf(fminf(a.x, b.x), fminf(c.x, d.x)), // R: Min height
            fmaxf(fmaxf(a.y, b.y), fmaxf(c.y, d.y)), // G: Max height
            fmaxf(fmaxf(a.z, b.z), fmaxf(c.z, d.z)), // B: Max pos curvature (dent)
            fmaxf(fmaxf(a.w, b.w), fmaxf(c.w, d.w))  // A: Max neg curvature (peak)
        );
    }
};

// --- Templated kernel implementation ---

// Added float customParam = 1.0f
template <typename T, typename Reducer>
__device__ void fillLevel0Impl(cudaTextureObject_t tex, uint32_t w, uint32_t h, CUsurfObject outSurf, float customParam) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    // Pass customParam (scale) into the Reducer
    T val = Reducer::from_base(tex, x, y, w, h, customParam);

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

// Added float param to the wrappers
extern "C" __global__ void fillLevel0_MinMax(cudaTextureObject_t t, uint32_t w, uint32_t h, CUsurfObject s, float param) {
    fillLevel0Impl<float2, MinMaxReducer>(t, w, h, s, param);
}
extern "C" __global__ void fillLevel0_Complexity(cudaTextureObject_t t, uint32_t w, uint32_t h, CUsurfObject s, float param) {
    fillLevel0Impl<float, MaxComplexityReducer>(t, w, h, s, param);
}

// Mip kernels remain untouched
extern "C" __global__ void buildMip_MinMax(CUsurfObject s1, uint32_t w1, uint32_t h1, CUsurfObject s2, uint32_t w2, uint32_t h2) {
    buildMipLevelImpl<float2, MinMaxReducer>(s1, w1, h1, s2, w2, h2);
}
extern "C" __global__ void buildMip_Complexity(CUsurfObject s1, uint32_t w1, uint32_t h1, CUsurfObject s2, uint32_t w2, uint32_t h2) {
    buildMipLevelImpl<float, MaxComplexityReducer>(s1, w1, h1, s2, w2, h2);
}

extern "C" __global__ void fillLevel0_Curvature(cudaTextureObject_t t, uint32_t w, uint32_t h, CUsurfObject s, float param) {
    fillLevel0Impl<float2, DualMaxCurvatureReducer>(t, w, h, s, param);
}
extern "C" __global__ void buildMip_Curvature(CUsurfObject s1, uint32_t w1, uint32_t h1, CUsurfObject s2, uint32_t w2, uint32_t h2) {
    buildMipLevelImpl<float2, DualMaxCurvatureReducer>(s1, w1, h1, s2, w2, h2);
}

extern "C" __global__ void fillLevel0_Combined(cudaTextureObject_t t, uint32_t w, uint32_t h, CUsurfObject s, float param) {
    fillLevel0Impl<float4, CombinedReducer>(t, w, h, s, param);
}
extern "C" __global__ void buildMip_Combined(CUsurfObject s1, uint32_t w1, uint32_t h1, CUsurfObject s2, uint32_t w2, uint32_t h2) {
    buildMipLevelImpl<float4, CombinedReducer>(s1, w1, h1, s2, w2, h2);
}