# Wave 15.1 · Sampling terrain triangles

## Area weighting and identity

For triangle area A and requested density d, draw floor(A d) roots plus one with probability frac(A d). Equivalently, for a fixed total sample count, choose triangles in proportion to their world-space area. For independent uniform u and v, the barycentric weights are (1 − √u, √u (1 − v), √u v). Ignore zero-area triangles and temporary cross-LOD caps. A weight based on XZ area would drop vertical faces.

The small CPU control in [w151_triangle_sampling.py](../tools/w151_triangle_sampling.py) runs with Python 3.11 or newer. It uses the fixed-count method with the same random stream each time, including the identical triangle-selection and barycentric draws. The test surface is an unchanged one-metre square. This measures positional stability by candidate ordinal, not GPU performance.

| Change | Mean X, Z (m) | Median displacement (m) | Within 1 μm of same root |
| --- | --- | ---: | ---: |
| Repeat | Same as original | 0 | 4096 / 4096 |
| Reverse triangle order | 0.5085, 0.4974 | 0.5656 | 0 / 4096 |
| Flip diagonal | 0.5085, 0.4985 | 0.4433 | 0 / 4096 |
| Unequal-area fan | 0.4986, 0.5015 | 0.3583 | 0 / 4096 |

Sorting triangles canonically could address draw reordering. Retessellation still changes the samples, and a changed early triangle shifts all later cumulative areas. A separate, fixed-resolution extraction could attach the same random sequence to an absolute cell and sort its local crossings by their canonical edge triples. That approach bounds churn to the edited cells but requires a separate extraction or retained crossing data. Generating jittered rays from absolute lattice coordinates and intersecting a fixed surface also avoids the cumulative-area dependency. A surface exactly on a patch boundary needs a single half-open owner.

## Potential extraction byproduct

[computeMesh.hlsl](../src/shaders/computeMesh.hlsl) already computes the eight signs for every cell in Count. It reads the composed 33³ page, including the positive halo, and compares each value to 127. Cases 0 and 255 have no crossing. Count could pack the other cells into a 32³ bitset (4096 bytes per page), or mark only groups of 4³ cells (64 bytes per page). These sizes exclude addressing, version and fence metadata. Clearing, reducing and publishing the bitset would cost additional bandwidth and synchronization. This is a design estimate, not a measured implementation.

Copy hints for an absolute L0 page key and composition revision before scratch reuse. An empty coarse page cannot rule out an unresolved thin L0 feature. Emit, Compact and EmitCaps are unsuitable as sole sources because capacity, boundary and display choices can remove bodies or add temporary closure faces. A sign bitset cannot recover subcell position or the outward gradient. Retain nearby density samples or crossing weights for the independent placement cache and invalidate dependent neighbors on edits. Magnitudes are quantized and clamped during [composition](architecture/hybrid-modeling.md), so use a bracketed crossing instead of marching by the raw sample magnitude.
