# Wave 15.2 terrain vegetation

## Authoring and inspection

In the native geology controls open **Distant vegetation**. The checkbox
enables an independent representation. A legacy mesh distribution needs a
rebaked top-down footprint. The procedural blade distribution has an
analytic tuft area of 0.058 square metres at unit scale. Disabling this
checkbox restores the original material and prevents new vegetation uploads.
Previously allocated buffers stay alive for in-flight frames.

| Control | Startup variable | Initial value | Meaning |
| --- | --- | --- | --- |
| Enable | `ISOLITH_GEO_VEGETATION` | 0 | Native geology only |
| First material LOD | `ISOLITH_GEO_VEG_LOD` | 0 | Physical index of first contributing level, limited to the available root |
| Transition start and end | `ISOLITH_GEO_VEG_NEAR`, `ISOLITH_GEO_VEG_FAR` | 24, 55 m | Smooth distance ramp |
| Coverage strength | `ISOLITH_GEO_VEG_STRENGTH` | 1 | Optical depth multiplier |
| Boost start and end LOD | `ISOLITH_GEO_VEG_BOOST_START`, `ISOLITH_GEO_VEG_BOOST_END` | 3, 7 | Smoothstep domain in physical material levels |
| Coarse coverage multiplier | `ISOLITH_GEO_VEG_BOOST` | 1 | Multiplier at and beyond curve end, 1 through 8 |
| Grazing angle gain | `ISOLITH_GEO_VEG_GRAZING` | 0 | Adds gain times (1 − absolute geometric view cosine)², 0 through 4 |
| Coverage view | `ISOLITH_GEO_VEG_VIEW` | 0 | Inspection modes below |

Footprint variation, leaf normals and leaf roughness mix are independent
sliders. All artistic controls persist in the material recipe. Keep the main
geology view shaded and choose 0 for lit, 1 for final coverage, 2 for underlying
albedo, 3 for composited albedo, 4 for the representation ramp, 5 for signed
eligibility, 6 for material LOD, 7 for admission density and 8 for the strongest
projected footprint's alpha. Use an overhead view and a low oblique view at
the same anchor. Disable near vegetation to inspect the material alone.
Start the ramp within geometric range and finish it before final eviction.
The ramp is independent of the near renderer's configurable thinning and
billboard settings, so custom near ranges can require adjustment.

## Independent resident moments

The virtual material generators in `geoBake.hlsl` and `geoBakeP7a.hlsl`
invoke the same vegetation compiler for every level in the ordinary and
authored permutations. The CPU job dispatch, GPU camera dispatch and GPU
BrushFirst dispatch share the same job format, physical owner and barriers.
Each slot has 32 FP32 optical moments and a support epoch. The sign bit is
reserved for a conservative rejection of unsupported sparse regions. A
mismatched epoch makes rejection unavailable. This never disables coverage.
Coarse projected masks read their current snapshot without an absence proof.

For a layer, integrate the finest stored linear footprint with alpha as
weight. Preserve the fractional mass in floating point even when the
RGBA8 1×1 mip is empty. RGB and the paint response are alpha-weighted
means in an immutable layer record. Capture rectangle area times mean alpha
gives covered area. Multiply by the two independent scale second moments,
each (low² + low × high + high²) / 3, and divide by lattice pitch squared.
Every coarse page computes this same expected optical depth, including a
root requested before any children. Camera movement changes no stored value.
An entirely transparent source image carries zero mass.

At resolve, evaluate signed slope and elevation on the actual terrain
receiver. A 32-bin conservative slope index selects candidate rules.
Use assignment weight once, preserve the procedural base beneath RG density
overrides and cap overlapping blade rule admissions at one. Layer moments
times admission weight the linear pigment sum. Apply explicit color edits
according to the paint response before averaging. Underlying geology stays
available to near vegetation and contributes through uncovered ground.
Optical depth sums across overlapping layers. The shader converts that sum
to coverage using 1 − exp(−depth × strength × level gain × grazing gain × ramp),
with a stable small-argument expansion. The ramp operates on projected area before
overlap. If d is the smooth distance ramp and g is one minus the absolute view
cosine, the area ramp is d² × (1 + (1 − d) × (1 − g)), multiplied by the LOD ramp.
This delays filling gaps at shallow angles. The grazing multiplier is
1 + gain × g × (1 + g) / 2. Extra projected blade area uses the two stem vertices
and one tip of the actual procedural triangle for its average pigment. This leaves
the orthographic footprint and the persistent asset colors unchanged. The normal
slider mixes the covered part of the geological perturbation toward the terrain
surface normal plus the projected leaf detail. This continues after the normal
map itself has filtered to its mean.
Neither gain writes into material residency or changes brush density.

For authored volume masks the upload also builds sparse 4×4, 16×16 and
successively larger tangent-plane means up to the coarsest material pitch
(maximum eight reductions). Each principal axis retains the original depth
coordinate. Missing children supply their authored default. Tint filters in
premultiplied linear space. The shader limits filter width by local slope to
avoid widening through thin walls. Legacy VVM1 heightfield suitability uses
height-attached bilinear filtering, with up to 8,388,608 horizontal cells.
A full volume world uses independent 3D masks.

Only the strongest non-blade layer adds resolved decal detail. Reconstruct
the dominant-axis candidate from the placement hash, orientation, jitter,
scale and yaw. A tangent-plane crossing estimates the local root. Reject
detail across visible occluders, depth gaps or normal disagreement. Fade
detail across cell and axis changes and as the material pitch approaches
the footprint span. Manual bilinear and mip interpolation use premultiplied
samples from a chain beginning at up to 256². The area integral remains
available for other layers, hidden roots and unresolved footprints. This
statistical approximation does not reproduce the near renderer's exact
multiple-crossing lottery or tessellation.

## Resident granular detail

The full path (styles 2 through 5) writes four words per generated brick
in both geology generators. Styles 0, 1, 8 and 9 skip grain generation and
evaluation. Style 6 and extreme levels of style 7 write only one word.
The fixed slot layout reserves the space in every enabled mode. At the
standard capacity, the additional 16 bytes per slot cost 6,709,248 bytes.

The full path hashes the 27 nodes of a 3 × 3 × 3 lattice once per generated
brick. Both P14b and P7a already use `geoAxisKeys` and `geoAvalanche` for
signed sediment sites. Vegetation calls those same functions and gives
them a distinct stream. It shares the axis products across samples and
uses the cubic weights of `geoNoise`, the pocket and flow term in
`geoDeposit`. It skips `geoNearest` candidate scoring, Voronoi owner
selection, gravel morphology, warps and the scree octave loop.
World grid coordinates use a common integer scale across refinements. Slot recycling and camera motion do not enter the key.
Four bits per node encode values symmetric around zero. Opposite sides
of each shared brick face store identical samples.

Each full integral level reads one uint4 from its resolved slot.
Two cubic filters reconstruct value and analytic gradient in the volume.
One band has nodes every two material texels. The other uses the outer
corners at a four-texel interval. Its values coincide with the next
coarser level's two-texel band. The size control moves smoothly between
the bands with 12.5% minimum weight for either one. This keeps a shared
frequency through material transitions. Resolve does no noise hashing or
additional page lookup. The normal term can project the gradient onto
the signed receiver's tangent plane.

The reduced path reuses the sediment sampler's six axis keys and four XY
combinations to evaluate eight corners. It stores a single packed uint32,
reads four bytes and resolves only the four-texel band with its gradient.
The auto transition uses the actual resident level, including a fallback
parent. The full path increasingly favors its wider band over the three
levels leading up to the cutoff. The ordinary material interpolation then
crossfades into the reduced representation. Changes to a stored layout
require material invalidation. Camera motion never selects a different
layout for an existing page.

Run `python tools/w152_grain.py` for the offline numerical comparison.
The reference tests 512 signed bricks per level at 13 levels. Face value
and derivative discrepancies were zero. Parent-band disagreement was at
most 5.56 × 10⁻¹⁶ in float64. The reduced path exactly reproduced the
wide band's values and gradients at all tested levels. Across 65,536
signed random positions the
centered signal had the following statistics.

| Requested width in texels | Mean | Standard deviation | Gradient RMS per axis |
| --- | ---: | ---: | ---: |
| 2 | −0.001390 | 0.359765 | 0.313936 |
| 3 | −0.002423 | 0.310311 | 0.210576 |
| 4 | −0.003457 | 0.359910 | 0.168125 |
| Reduced | −0.003801 | 0.394167 | 0.177151 |

A precomputed 64³ R8 volume, quantized to the same four bits, gave a
similar standard deviation of 0.310063 at size 3. At an X displacement
of 128 material texels, correlation was 1 for that tile and 0.003618
for the hash. The tiled candidate needs a 256 KiB source and 27 node
fetches per brick. The selected hash trades these fetches for integer
arithmetic during generation, avoiding the short repetition period.
These are CPU reference statistics for the noise input. GPU cost and
the mean of the final composition require the integrated scene measurements.

## Residency, Vista and costs

`voxel_shell.hlsl` writes the same terrain marker family (at least 2) for
Vista and detail. The heightfield tile writes 2. Diagnostic caps write 1.25
and remain excluded. The shaded geology resolve handles both inspection and
full lighting. A complete fine and parent pair each compose with their own
underlying albedo before interpolation with the material smoothstep weight.
When fine taps are missing, `w6ResolveLevel` searches through the root at
7 + refinement and returns the actual resident slot and integral level.
When only the blend neighbor is missing, the complete fine level survives.
No resident level means the ordinary missing-material fallback. Near
geometry, billboard draw lists and transient placement buffers are never
read. Secondary probe and near grass geology sampling remain uncomposited.

The physical sidecar costs 148 bytes per decoded slot (62,060,544 bytes at
419,328 slots), allocated outside the historical geology budget. After
first activation, each retired frame ring owns a growable input buffer and
matching staging buffer. Inspect `[VegetationMaterial]` log lines for actual
allocation. The format supports sixteen blade and sixteen mesh assignments.
Layer structure and asset changes can reset residency. Local density and
color changes enqueue expanded world bounds in the existing material
invalidation path. Shader-side mask reads use the current frame snapshot,
including the coarse filter halo, independently of stale page refresh.
The input snapshot repacks sparse directories, reduced masks and footprint
data on edits. Very large authored fields can increase edit cost.

The `GrassRuntime.MaterialFootprintsAreSparseIndependentAndSigned` test
checks signed eligibility bins, shading-only settings, bounded invalidation,
three independent depth axes, coarse eraser mass, asset replacement and a
nonzero source with an empty 1×1 mip. Use the integration report for actual
build, device and capture results.
