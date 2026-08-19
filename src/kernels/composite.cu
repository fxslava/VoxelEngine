// composite.cu
//
// THE COMPOSITING PASS: a VoxelLayer's unpacked density, blended into the global
// canvas page.
//
// ============================================================================
// WHY THIS KERNEL EXISTS, AND WHAT IT REPLACES
// ============================================================================
//
// Until shift 23 there was exactly one source of density for a global chunk: the
// CSG stack, evaluated by csg_eval.cu. "Voxelize Procedural Layer" broke that --
// it migrates a layer into bitstreams and then DESTROYS its primitives, so the
// chunk's density had no expression behind it any more. The engine's response
// was to keep those voxels in the global arena and forbid anything from
// rebuilding them, which made the global arena hold irreproducible data and
// needed a guard on every path that might repaint it.
//
// The compositor removes that whole category. A global page is now OUTPUT:
//
//     zero -> seed the substrate -> evaluate the CSG stack -> BLEND EACH LAYER
//
// ...and the last step is this kernel. Because every input still exists after
// the primitives are gone -- the layer owns its own bytes -- the global page is
// reproducible again, which is the property the arena's whole eviction policy
// rests on (densityArena.h: `irreproducible()`).
//
// ============================================================================
// ⚠️ THE BLEND IS densityCsgCombine() AND NOT A LOCAL COPY OF IT
// ============================================================================
//
// A layer carries the blend mode and radius its procedural ancestor carried, so
// compositing it must mean EXACTLY what unioning/subtracting it meant while it
// was still an expression -- otherwise voxelizing a layer changes the picture,
// which is the one thing §0.13.7 promises it does not. density_csg.cuh's
// combine is the same function csg_eval.cu folds with and the same one the
// legacy stamp kernels use, so the three cannot drift.
//
// ============================================================================
// AIR IS A NO-OP, AND THAT FALLS OUT RATHER THAN BEING SPECIAL-CASED
// ============================================================================
//
// A layer voxel of 0 dequantises to +band -- "far outside the surface" -- and
// densityUnion() of a far-outside distance leaves `current` untouched. So the
// empty space inside a layer's footprint composites as nothing at all, without a
// branch and without the kernel needing to know where the layer's geometry
// actually is. The same argument holds for Subtract: -(+band) is far NEGATIVE,
// and fmaxf(current, far-negative) is current.
//
// ============================================================================
// ONE THREAD PER COLUMN, LOOPING Y
// ============================================================================
//
// The same block shape csg_eval_chunk_kernel uses (dim x dim, looping y), for
// the same reason: it is the shape the page's memory layout wants, and matching
// it means a compositing dispatch and an evaluation dispatch over the same chunk
// have the same occupancy characteristics rather than two different ones to
// reason about.

#include "density_csg.cuh"

#include <cstdint>

// ---------------------------------------------------------------------------
// ONE LAYER PAGE INTO ONE GLOBAL PAGE, GRID-ALIGNED.
//
// `srcPage` is the layer's own unpacked 32^3 page -- it lives in the LAYER's
// pool, not the global one, which is the whole point of the layer owning a
// local unpack cache. `dstPool`/`dstPageIndex` name the global arena slot the
// mesher will read.
//
// ⚠️ GRID-ALIGNED MEANS voxel (lx,ly,lz) OF THE LAYER IS voxel (lx,ly,lz) OF THE
// CHUNK. That is true today because a layer is voxelized out of the global grid
// and never moves. The moment a layer can be transformed, this kernel gains an
// inverse affine and a trilinear fetch, and `srcPage` becomes a neighbourhood
// rather than a page -- see the shift note in densityCompositor.h. Nothing else
// about the pass changes, which is why the transform was deliberately left out
// of the first landing rather than designed around.
// ---------------------------------------------------------------------------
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

        // THE DEQUANTISE IS NOT OPTIONAL AND IS NOT A ROUND TRIP FOR ITS OWN
        // SAKE. The stored byte is a quantised distance; the combine operates in
        // world metres because that is the only unit in which a smooth blend
        // radius means anything. Compositing the bytes directly would make
        // SmoothUnion's k a number of quantisation steps, which changes meaning
        // with the band.
        const float dWorld = densityDequantise(layerDensity, band);

        dst[idx] = densityCsgCombine(dst[idx], dWorld, blendMode, blendRadius, band);
    }
}
