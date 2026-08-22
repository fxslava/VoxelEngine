#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

#define CANVAS_OP_ADD 0u
#define CANVAS_OP_SUB 1u
#define CANVAS_OP_MAX 2u
#define CANVAS_OP_MIN 3u

struct alignas(16) ChunkParams {
    uint16_t cx, cy, cz, _pad;
    uint32_t pageIndex;
    uint32_t _pad2;
};

struct alignas(16) CanvasLayerParams {
    float minX, minZ;
    float maxX, maxZ;

    float amplitude;
    float baseHeight;
    float blendRadius;

    uint32_t blendOp;
    uint32_t hasTexture;
    uint32_t materialId;

    uint32_t _pad[2];
};

__device__ __forceinline__ float smoothMax(float a, float b, float k) {
    if (!(k > 0.0f)) return fmaxf(a, b);
    const float h = fmaxf(k - fabsf(a - b), 0.0f) / k;
    return fmaxf(a, b) + h * h * k * 0.25f;
}

__device__ __forceinline__ float smoothMin(float a, float b, float k) {
    if (!(k > 0.0f)) return fminf(a, b);
    const float h = fmaxf(k - fabsf(a - b), 0.0f) / k;
    return fminf(a, b) - h * h * k * 0.25f;
}

__device__ __forceinline__ uint8_t coverFor(float height, float worldFloorY) {
    return (height > worldFloorY) ? 255u : 0u;
}

extern "C" __global__ void canvas_clear_rect_kernel(
    CUsurfObject heightSurf,
    CUsurfObject coverSurf,
    uint32_t rectX0, uint32_t rectZ0,
    uint32_t rectW,  uint32_t rectH,
    float clearHeight,
    float worldFloorY,
    uint32_t defaultMaterial)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= rectW || j >= rectH) return;

    const uint32_t x = rectX0 + i;
    const uint32_t z = rectZ0 + j;

    surf2Dwrite(clearHeight, heightSurf, (int)(x * sizeof(float)), (int)z);

    const uchar2 cover = make_uchar2(coverFor(clearHeight, worldFloorY),
                                     (uint8_t)(defaultMaterial & 0xFFu));
    surf2Dwrite(cover, coverSurf, (int)(x * sizeof(uchar2)), (int)z);
}

extern "C" __global__ void canvas_composite_layer_kernel(
    CUsurfObject heightSurf,
    CUsurfObject coverSurf,
    CUtexObject  layerTex,
    uint32_t rectX0, uint32_t rectZ0,
    uint32_t rectW,  uint32_t rectH,
    float rectWorldMinX, float rectWorldMinZ,
    float stepX, float stepZ,
    float worldFloorY,
    CanvasLayerParams params)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= rectW || j >= rectH) return;

    const uint32_t x = rectX0 + i;
    const uint32_t z = rectZ0 + j;

    const float wx = rectWorldMinX + (float)i * stepX;
    const float wz = rectWorldMinZ + (float)j * stepZ;

    if (wx < params.minX || wx > params.maxX ||
        wz < params.minZ || wz > params.maxZ) return;

    const float spanX = params.maxX - params.minX;
    const float spanZ = params.maxZ - params.minZ;
    if (!(spanX > 0.0f) || !(spanZ > 0.0f)) return;

    float sample = 1.0f;
    if (params.hasTexture) {
        const float u = (wx - params.minX) / spanX;
        const float v = (wz - params.minZ) / spanZ;
        sample = tex2DLod<float>(layerTex, u, v, 0.0f);
    }

    const float layerH = params.baseHeight + params.amplitude * sample;

    float height = 0.0f;
    surf2Dread(&height, heightSurf, (int)(x * sizeof(float)), (int)z);

    switch (params.blendOp) {
        case CANVAS_OP_SUB: height -= layerH; break;
        case CANVAS_OP_MAX: height  = smoothMax(height, layerH, params.blendRadius); break;
        case CANVAS_OP_MIN: height  = smoothMin(height, layerH, params.blendRadius); break;
        case CANVAS_OP_ADD:
        default:            height += layerH; break;
    }

    surf2Dwrite(height, heightSurf, (int)(x * sizeof(float)), (int)z);

    const uchar2 cover = make_uchar2(coverFor(height, worldFloorY),
                                     (uint8_t)(params.materialId & 0xFFu));
    surf2Dwrite(cover, coverSurf, (int)(x * sizeof(uchar2)), (int)z);
}

extern "C" __global__ void canvas_apply_sculpt_kernel(
    CUsurfObject heightSurf,
    CUsurfObject coverSurf,
    const float* __restrict__ sculptDelta,
    uint32_t canvasRes,
    uint32_t rectX0, uint32_t rectZ0,
    uint32_t rectW,  uint32_t rectH,
    float worldFloorY)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= rectW || j >= rectH) return;

    const uint32_t x = rectX0 + i;
    const uint32_t z = rectZ0 + j;
    if (x >= canvasRes || z >= canvasRes) return;

    const float delta = sculptDelta[(size_t)z * canvasRes + x];
    if (delta == 0.0f) return;

    float height = 0.0f;
    surf2Dread(&height, heightSurf, (int)(x * sizeof(float)), (int)z);
    height += delta;
    surf2Dwrite(height, heightSurf, (int)(x * sizeof(float)), (int)z);

    uchar2 cover = make_uchar2(0u, 0u);
    surf2Dread(&cover, coverSurf, (int)(x * sizeof(uchar2)), (int)z);
    cover.x = coverFor(height, worldFloorY);
    surf2Dwrite(cover, coverSurf, (int)(x * sizeof(uchar2)), (int)z);
}

extern "C" __global__ void canvas_raycast_kernel(
    CUtexObject canvasHeight,
    float originX, float originY, float originZ,
    float dirX,    float dirY,    float dirZ,
    float worldMinX, float worldMinZ,
    float worldSizeX, float worldSizeZ,
    float tMax, float stepMetres,
    float* __restrict__ outHit)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;

    outHit[0] = 0.0f; outHit[1] = 0.0f; outHit[2] = 0.0f; outHit[3] = 0.0f;

    if (!(stepMetres > 0.0f) || !(tMax > 0.0f)) return;
    if (!(worldSizeX > 0.0f) || !(worldSizeZ > 0.0f)) return;

    auto sampleAt = [&](float px, float pz) -> float {
        const float u = (px - worldMinX) / worldSizeX;
        const float v = (pz - worldMinZ) / worldSizeZ;
        return tex2DLod<float>(canvasHeight, u, v, 0.0f);
    };

    float tPrev = 0.0f;
    float prevDelta = originY - sampleAt(originX, originZ);

    if (prevDelta < 0.0f) return;

    for (float t = stepMetres; t <= tMax; t += stepMetres) {
        const float px = originX + dirX * t;
        const float py = originY + dirY * t;
        const float pz = originZ + dirZ * t;

        const float delta = py - sampleAt(px, pz);

        if (delta <= 0.0f) {
            float lo = tPrev, hi = t;
            for (int i = 0; i < 16; ++i) {
                const float mid = 0.5f * (lo + hi);
                const float mx = originX + dirX * mid;
                const float my = originY + dirY * mid;
                const float mz = originZ + dirZ * mid;

                if (my - sampleAt(mx, mz) <= 0.0f) hi = mid;
                else                               lo = mid;
            }

            const float tHit = 0.5f * (lo + hi);
            outHit[0] = originX + dirX * tHit;
            outHit[1] = originY + dirY * tHit;
            outHit[2] = originZ + dirZ * tHit;
            outHit[3] = 1.0f;
            return;
        }

        tPrev = t;
        prevDelta = delta;
    }
}

extern "C" __global__ void canvas_seed_chunks_kernel(
    CUtexObject canvasHeight,
    const ChunkParams* __restrict__ chunkList,
    uint32_t chunkCount,
    uint8_t* poolLOD0,
    uint32_t lodDim,
    float worldMinY,
    float voxelSizeY,
    uint32_t gridX, uint32_t gridZ)
{
    const uint32_t chunkIdx = blockIdx.x;
    if (chunkIdx >= chunkCount) return;

    __shared__ ChunkParams s_chunk;
    if (threadIdx.x == 0u && threadIdx.y == 0u) {
        s_chunk = chunkList[chunkIdx];
    }
    __syncthreads();

    if (s_chunk.pageIndex == 0xFFFFFFFFu) return;

    const uint32_t lx = threadIdx.x;
    const uint32_t lz = threadIdx.y;
    if (lx >= lodDim || lz >= lodDim) return;

    const uint32_t gx = (uint32_t)s_chunk.cx * lodDim + lx;
    const uint32_t gz = (uint32_t)s_chunk.cz * lodDim + lz;

    const float totalVoxelsX = (float)(gridX * lodDim);
    const float totalVoxelsZ = (float)(gridZ * lodDim);

    const float u = (float)gx / totalVoxelsX;
    const float v = (float)gz / totalVoxelsZ;

    const float worldH = tex2DLod<float>(canvasHeight, u, v, 0.0f);

    const float voxelY = (worldH - worldMinY) / fmaxf(voxelSizeY, 1e-6f);

    float localH = voxelY - (float)(s_chunk.cy * lodDim);
    if (localH < 0.0f)             localH = 0.0f;
    if (localH > (float)lodDim)    localH = (float)lodDim;

    const int   solidTop = (int)localH;
    const float frac     = localH - (float)solidTop;

    const uint32_t pageVoxels = lodDim * lodDim * lodDim;
    uint8_t* chunkBase = poolLOD0 + (size_t)s_chunk.pageIndex * pageVoxels;

    for (uint32_t y = 0u; y < lodDim; ++y) {
        uint8_t density = 0u;
        if ((int)y < solidTop) {
            density = 255u;
        } else if ((int)y == solidTop && frac > 0.0f) {
            density = (uint8_t)(frac * 255.0f + 0.5f);
        }

        chunkBase[y * (lodDim * lodDim) + lz * lodDim + lx] = density;
    }
}

extern "C" __global__ void canvas_sculpt_brush_kernel(
    float* __restrict__ sculptDelta,
    uint32_t canvasRes,
    uint32_t rectX0, uint32_t rectZ0,
    uint32_t rectW,  uint32_t rectH,
    float rectWorldMinX, float rectWorldMinZ,
    float stepX, float stepZ,
    float brushX, float brushZ,
    float radius,
    float strength)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= rectW || j >= rectH) return;

    const uint32_t x = rectX0 + i;
    const uint32_t z = rectZ0 + j;
    if (x >= canvasRes || z >= canvasRes) return;

    if (!(radius > 0.0f)) return;

    const float wx = rectWorldMinX + (float)i * stepX;
    const float wz = rectWorldMinZ + (float)j * stepZ;

    const float dx = wx - brushX;
    const float dz = wz - brushZ;
    const float dist = sqrtf(dx * dx + dz * dz);
    if (dist >= radius) return;

    const float t = 1.0f - (dist / radius);
    const float falloff = t * t * (3.0f - 2.0f * t);

    sculptDelta[(size_t)z * canvasRes + x] += strength * falloff;
}
