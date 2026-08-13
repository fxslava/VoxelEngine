// terrain_canvas.cu
//
// The 2D compositor. Every kernel here writes the terrain G-buffer -- an R32F
// height surface and an R8G8 cover/material surface -- over a RECT, never over
// the whole canvas.
//
// WHY THE RECT IS IN EVERY SIGNATURE
//
// The bake this replaces launched (canvasRes/16)^2 blocks whatever it was
// baking: at an 8192 canvas that is 67.1 million threads to composite a hill
// 200 m across, of which 99.96% found themselves outside the footprint and
// returned. Every kernel below is dispatched over rect-local coordinates and
// offsets into the canvas, so the launch is proportional to what changed. See
// compute::svo::BakeRect.
//
// THE FIELD, AND WHY ALL FOUR OPS SHARE IT
//
//     layerH = baseHeight + amplitude * sample(u, v)
//
// The blend op decides only how layerH merges with what is already on the
// canvas. An author wanting a pure additive delta sets baseHeight to 0; one
// wanting an absolute surface sets it to where the surface sits. Keeping the
// field common is what lets the stack be REORDERED without every layer's
// authored numbers meaning something different afterwards -- which matters
// because layerOrder is an authored integer a user will drag around.
//
// COMPOSITING ORDER IS NOT DECIDED HERE. The host sorts the stack and issues one
// launch per layer in order. Nothing in this file knows its own position, which
// is why entt's iteration order cannot reach the result.
//
// Mirrors compute::svo::CanvasLayerParams in
// src/compute/svo/canvasContracts.h. Both sides are static_asserted.

#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

// Must match compute::svo::TerrainBlendOp.
#define CANVAS_OP_ADD 0u
#define CANVAS_OP_SUB 1u
#define CANVAS_OP_MAX 2u
#define CANVAS_OP_MIN 3u

// Mirrors compute::svo::RockChunkParams, the one chunk-list layout every
// per-chunk kernel in the engine takes. Repeated here rather than shared
// because the kernels are compiled to PTX independently; the host pins the
// layout with a static_assert.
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

// ---------------------------------------------------------------------------
// Polynomial smooth min/max, the same k-parameterised form density_csg.cuh uses
// for the 3D union. Kept here rather than shared because that header operates on
// quantised uint8 densities and this operates on world metres -- the two look
// alike and are not, and a shared helper would invite one to be called with the
// other's units.
// ---------------------------------------------------------------------------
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

// Cover byte. 255 where the canvas carries terrain, 0 where a Sub layer has
// driven the surface below the world floor and punched a hole. The hole is what
// a cave mouth looks like from above before the 3D promotion takes over inside
// it, so this is the 2D half of the seam.
__device__ __forceinline__ uint8_t coverFor(float height, float worldFloorY) {
    return (height > worldFloorY) ? 255u : 0u;
}

// ---------------------------------------------------------------------------
// canvas_clear_rect_kernel
//
// Step 1 of a recomposite. The stack is destructive over its dirty rect -- the
// only way to take a layer back out is to rebuild the rect from nothing -- so
// the rect is reset to a known floor before the first layer runs.
//
// Clears to `clearHeight` rather than to zero, because zero is a world
// coordinate like any other and a world whose floor is at -64 m would show a
// 64 m cliff at the edge of every dirty rect until the base layer covered it.
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// canvas_composite_layer_kernel
//
// One launch per layer, in stack order, over the intersection of the layer's
// footprint and the dirty rect. Read-modify-write against the height surface:
// no atomics, because the host serialises the launches on one stream and two
// layers never run concurrently over the same texel.
//
// The rect is given in canvas texels; the world mapping is given as the rect's
// own origin and step, so the kernel never needs the canvas resolution or the
// world bounds. That is what keeps this and BakeRect from drifting apart -- the
// affine has exactly one definition, in bakeRectToWorld().
// ---------------------------------------------------------------------------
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

    // Outside the layer's own footprint. The dispatch is already clipped to the
    // intersection, so this only rejects the fringe a partially covered texel
    // leaves -- but it has to be here, because BakeRect rounds OUTWARD and a
    // texel whose centre falls outside the authored rect must not be claimed.
    if (wx < params.minX || wx > params.maxX ||
        wz < params.minZ || wz > params.maxZ) return;

    const float spanX = params.maxX - params.minX;
    const float spanZ = params.maxZ - params.minZ;
    if (!(spanX > 0.0f) || !(spanZ > 0.0f)) return;

    // Footprint -> UV. Normalised across the layer's own rect rather than across
    // the world, so a layer covering a corner of the world uses its whole
    // texture instead of a corner of it.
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

// ---------------------------------------------------------------------------
// canvas_apply_sculpt_kernel
//
// THE LAST STEP OF EVERY RECOMPOSITE, and the reason manual brush strokes are
// not destroyed by one.
//
// The sculpt layer is an INPUT to compositing, never an output of it. A
// procedural recomposite rebuilds the canvas from the layer stack -- clear,
// then one launch per layer -- which by construction erases anything that was
// on the canvas before, brush strokes included. So the strokes are not kept ON
// the canvas: they are kept in a separate persistent delta buffer, and this
// kernel re-adds them after the stack has finished.
//
// The delta is a plain per-texel height offset in world metres, so "untouched"
// and "sculpted flat" are both 0 and cost nothing to re-apply. That is what
// makes this affordable to run on every recomposite rather than only when the
// brush moved.
// ---------------------------------------------------------------------------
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
    if (delta == 0.0f) return;   // untouched: leave the procedural result alone

    float height = 0.0f;
    surf2Dread(&height, heightSurf, (int)(x * sizeof(float)), (int)z);
    height += delta;
    surf2Dwrite(height, heightSurf, (int)(x * sizeof(float)), (int)z);

    // The cover byte has to follow the height, or sculpting ground back up out
    // of a hole leaves the hole mask saying there is still nothing there.
    uchar2 cover = make_uchar2(0u, 0u);
    surf2Dread(&cover, coverSurf, (int)(x * sizeof(uchar2)), (int)z);
    cover.x = coverFor(height, worldFloorY);
    surf2Dwrite(cover, coverSurf, (int)(x * sizeof(uchar2)), (int)z);
}

// ---------------------------------------------------------------------------
// canvas_raycast_kernel
//
// Where on the ground is the user pointing? One thread, marching a ray against
// the height field, so the sculpt brush lands where the cursor is rather than
// on a guessed plane.
//
// WHY THIS IS ON THE GPU AT ALL, for what is a single ray.
//
// The canvas lives in VRAM and is 256 MB at the default resolution. The
// alternatives are keeping a host mirror of it -- 256 MB of RAM plus a
// write-through on every composite, to answer one query per brush dab -- or
// intersecting a flat plane at a fixed altitude, which puts the brush metres
// away from the cursor on any slope. Marching here and reading back sixteen
// bytes is the cheap option, and the readback is on the critical path of a
// gesture that is already throttled.
//
// LINEAR MARCH, THEN BISECTION. A heightfield is not convex, so a long first
// step can tunnel through a ridge; the march is therefore fine enough to catch
// terrain features and the bisection recovers the sub-step precision that a
// fine march alone would cost far more to reach.
// ---------------------------------------------------------------------------
extern "C" __global__ void canvas_raycast_kernel(
    CUtexObject canvasHeight,
    float originX, float originY, float originZ,
    float dirX,    float dirY,    float dirZ,
    float worldMinX, float worldMinZ,
    float worldSizeX, float worldSizeZ,
    float tMax, float stepMetres,
    float* __restrict__ outHit)   // [x, y, z, hit]
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;

    outHit[0] = 0.0f; outHit[1] = 0.0f; outHit[2] = 0.0f; outHit[3] = 0.0f;

    if (!(stepMetres > 0.0f) || !(tMax > 0.0f)) return;
    if (!(worldSizeX > 0.0f) || !(worldSizeZ > 0.0f)) return;

    // Height at a world XZ, in absolute metres. Outside the canvas the address
    // mode clamps, which is what makes a ray leaving the world stop against the
    // edge column rather than reading garbage.
    auto sampleAt = [&](float px, float pz) -> float {
        const float u = (px - worldMinX) / worldSizeX;
        const float v = (pz - worldMinZ) / worldSizeZ;
        return tex2DLod<float>(canvasHeight, u, v, 0.0f);
    };

    float tPrev = 0.0f;
    float prevDelta = originY - sampleAt(originX, originZ);

    // Already underground at the eye: there is no surface crossing ahead of the
    // camera to find, and reporting the first step as a hit would drop the brush
    // behind the user.
    if (prevDelta < 0.0f) return;

    for (float t = stepMetres; t <= tMax; t += stepMetres) {
        const float px = originX + dirX * t;
        const float py = originY + dirY * t;
        const float pz = originZ + dirZ * t;

        const float delta = py - sampleAt(px, pz);

        if (delta <= 0.0f) {
            // Crossed the surface between tPrev and t. Bisect: the linear march
            // located the interval, this locates the point in it. Sixteen
            // iterations takes a 2 m step below a millimetre, which is finer than
            // a canvas texel and therefore free of visible error.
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

// ---------------------------------------------------------------------------
// canvas_seed_chunks_kernel
//
// PROMOTION, 2.5D -> 3D. Fills a macro-chunk's LOD0 density from the canvas
// height, so that a chunk which is about to have a cave carved out of it has
// solid ground to carve.
//
// WHY THE SEAM CLOSES
//
// A promoted chunk is drawn by the 3D mesher and its un-promoted neighbour by
// the 2.5D tile path, and the two surfaces have to meet along the shared edge
// to within nothing at all -- a crack there is a hole you can see the sky
// through, at exactly the cave mouth the user went to look at. They meet
// because BOTH derive from this same canvas texture through the SAME
// parameterisation:
//
//     u = gx / (gridX * lodDim)
//
// which is what voxel_tile.hlsl computes as pos.x / totalVoxelsX. Note the
// ABSENCE of the +0.5 texel offset voxelize_chunk_kernel uses -- that kernel
// samples a heightmap sized to match the grid, where the offset lands on texel
// centres; here the canvas is a different resolution from the voxel grid
// entirely (8192 vs 4096), so the only thing that makes the two consumers agree
// is using an identical UV, half-texel convention included.
//
// Writes hard 0/255 with one fractional voxel at the surface, matching
// voxelize_chunk_kernel rather than the band quantisation the modifiers use.
// That is deliberate and density_csg.cuh documents why it is safe: the
// dequantiser clamps saturated values to +/-band, which is precisely the region
// where a smooth blend has nothing to do.
// ---------------------------------------------------------------------------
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

    if (s_chunk.pageIndex == 0xFFFFFFFFu) return; // materialisation failed on the host

    const uint32_t lx = threadIdx.x;
    const uint32_t lz = threadIdx.y;
    if (lx >= lodDim || lz >= lodDim) return;

    const uint32_t gx = (uint32_t)s_chunk.cx * lodDim + lx;
    const uint32_t gz = (uint32_t)s_chunk.cz * lodDim + lz;

    const float totalVoxelsX = (float)(gridX * lodDim);
    const float totalVoxelsZ = (float)(gridZ * lodDim);

    const float u = (float)gx / totalVoxelsX;
    const float v = (float)gz / totalVoxelsZ;

    // ABSOLUTE world metres, not a 0..1 sample. The canvas composites Add, Sub,
    // Max and Min layers against each other and those only mean anything in a
    // common absolute unit.
    const float worldH = tex2DLod<float>(canvasHeight, u, v, 0.0f);

    // World metres -> voxels above the world floor.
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

// ---------------------------------------------------------------------------
// canvas_sculpt_brush_kernel
//
// Accumulates one brush stamp into the persistent delta buffer. Writes the
// DELTA, not the canvas: the canvas is rebuilt from the stack plus the delta by
// the two kernels above, so a stroke that wrote the canvas directly would
// survive exactly until the next procedural edit.
//
// Smooth-step falloff from centre to rim. Accumulating per stamp rather than
// per stroke means a held brush deepens the way a user expects, and means the
// editor can throttle stamp rate without changing what a stroke means.
// ---------------------------------------------------------------------------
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

    // smoothstep(1 -> 0) across the disc. Squared-then-cubed rather than a
    // cosine because the derivative vanishes at BOTH ends: a falloff that is
    // merely continuous leaves a visible ring at the rim where the second
    // derivative jumps, and a rim is exactly what a user drags over repeatedly.
    const float t = 1.0f - (dist / radius);
    const float falloff = t * t * (3.0f - 2.0f * t);

    sculptDelta[(size_t)z * canvasRes + x] += strength * falloff;
}
