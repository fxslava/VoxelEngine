# Mesh Solid density and invalidation

## Authoring contract

The caller binds a validated immutable `shared_ptr<const geometry::Mesh>` to
`core::VoxelMeshComponent`. Use a normal node, UUID and transform, with
`VoxelPrimitiveKind::Mesh` (9). The surrounding `ProceduralLayerComponent`
specifies the CSG mode, radius, order and content UUID. A Mesh Solid also works
as a child of a binary expression. Static `geometry://` references bypass the
density compiler and do not enter collision or sculpt evaluation.

All importers and scene loaders must validate before handing out a solid
reference. `MeshField::acquire` checks the solid marker and representation
limits. It is not a second topology validator. To change the shape, install a
new immutable reference. Editing a shared mesh in place would leave cached
geometry stale.

## Direct Mesh evaluation

`MeshField` is the interface for immutable CPU distance queries, bounds,
geometry signatures and device payloads. Its factory currently selects
`MeshRepresentation::DirectMesh`. It builds a `DirectMeshField` directly
from the validated positions and topology. No signed voxel volume is baked.
An additional representation would need its own factory choice, cache key,
packing and matching device evaluation. The serialized asset remains source
geometry, independent of temporary accelerators.

* The balanced median BVH splits on the widest centroid axis. A 32-byte
  preorder node contains two object-space corners, an escape index and a
  packed triangle range. Internal nodes have an empty range. Leaves hold
  up to four triangles with three float3 positions each. No traversal stack
  is allocated per voxel. A weak cache keyed by immutable source identity
  shares preprocessing across scene trees, snapshots and instances.
* CSG instruction 13 uses the existing 144-byte leaf. Relocation records
  the node count and the byte offset relative to the owning program.
  A batch uploads each referenced BVH once across all instances and pages.
  The packed bytes are owned by the normal fenced upload, so memory scales
  with referenced assets and in-flight batches. A later batch copies the
  payload again. The additional bytes are counted in density upload metrics.
* The point query measures the nearest triangle by plane projection or
  clamped segment distance. The shortest bounding axis in object space
  determines the parity ray. A cyclic permutation maps that direction to +X
  during packing. The top two bits of the internal root range identify this
  permutation. A single-leaf tree always uses +X. Half-open projected edge
  and node ownership match an infinitesimal negative Y then Z perturbation
  in this frame, so a shared diagonal contributes one crossing. Nested
  closed shells alternate between occupied space and cavities.
* Samples outside the root box cannot be inside the solid. With a finite
  distance cap, CPU sampling also skips the tree entirely when the box is
  farther than the cap. In larger trees, full-distance CPU queries descend
  greedily to a nearby leaf first. The distance to one of its authored
  vertices gives an upper bound. Traversal then considers every subtree
  which might improve that bound or change parity. A zero distance ends the
  query because sign is irrelevant on the boundary.
* DX12 caps the distance search just beyond the quantisation band at the
  active cascade, expanded by smooth blend radii. Ray parity stays unbounded,
  even deep inside matter. CPU picking and CUDA use the full search.
  All three include `src/shaders/meshDistance.hlsli`. Float precision and the
  resolution of the selected voxel cascade still limit feature retention.
  As with analytical shapes, the inverse transform maps queries to local
  space and a conservative scale factor maps distance back to metres. The
  zero set is preserved under invertible nonuniform scaling. The distance
  magnitude is conservative under anisotropy and shear.

### Complexity and limits

For T triangles the balanced median tree has at most T nodes. Each non-root
leaf contains two to four triangles. Packed storage is bounded by 68T bytes,
with up to 15 extra alignment bytes in a batch. During construction, temporary
triangle and node arrays reserve another 68T bytes before packing. These
figures exclude the imported mesh, validation scratch, allocator overhead and
other in-flight uploads. The factory enforces signed byte offsets and packed
index capacity. The importer sets the separate, much smaller authoring limit.

The expected construction cost is O(T log T), with logarithmic recursion
depth. The query uses constant auxiliary memory. In the worst case every
node bound overlaps a sample or its parity ray and a query takes O(T). Thin
shells, dense overlapping projections and unfavorable object orientations
can be expensive. The traversal never truncates the ray to a fixed number
of triangles. Such truncation could reverse the sign deep inside a solid.

## Propagation

The compiler merges live CSG with the composed input through the ordinary
seeded density instruction. Terrain export, picking and collision sampling
therefore see the same layered expression as rendering. Static geometry
does not participate. `CsgTree` hashes the packed shape as well as the
transform, so asset replacement with identical bounds, removal, movement and
undo all invalidate the old and new footprints. An intersection entering or
leaving the stack also invalidates the whole world. `TerrainContact` already
compares these revisions, republishes affected tickets and captures a fresh
sampler for collision extraction.

For scenes with a current or previous Mesh Solid, the editor forwards the
accepted dirty regions from DX12 residency to material geometry feedback and
the virtual material dirty list. A scene-local `MeshEdit` serial gives grass
the XZ footprints. After missing multiple edits, grass resets all retained
candidates. This covers undo of the last mesh without a second tree build.
It does not author vegetation masks, change the grass distribution seed or
create a parallel collision system.

## CPU checks

The native `Geometry_density` target builds `tools/test_w14_density.cpp`.
Run the executable without arguments for ordinary checks. An optional
path to the `wide.obj` emitted by `Geometry_export` enables the slab benchmark.
The executable returns nonzero on any failed check.

The test compares the signed and truncated fields against an analytic cube
on 12,167 positions. It checks a cavity, a disjoint component, mirrored and
rotated transforms at negative coordinates, seeding and subtraction opcode
order, relative payload relocation across programs, sharing, stale bounds,
same-bounds geometry changes and enabling and disabling a root mask. Another
155,925 points exercise all three ray axes on rotated boxes, including
almost edge-on projections.

One workstation run used 32,768 CPU queries per row on a regular 32³ lattice.
The radius was 1 and the distance band was 2/14. Each row subdivides the
faces of an octahedron projected onto the unit sphere. The final row adds a
second copy at X=3. Preprocessing excludes OBJ parsing and validation. Times
include ordinary workstation load and are indicative single-run values.

| Triangles | Packed bytes | Build ms | CPU ns per sample |
| ---: | ---: | ---: | ---: |
| 128 | 6,624 | 0.0604 | 415.61 |
| 512 | 26,592 | 0.2123 | 565.20 |
| 2,048 | 106,464 | 0.8898 | 859.21 |
| 8,192 | 425,952 | 5.8816 | 1,561.48 |
| 32,768 | 1,703,904 | 17.7241 | 1,833.59 |
| 65,536 | 3,407,840 | 42.5197 | 1,849.52 |

### Original 94,080-triangle export

The original `wide.obj` forms a 96 × 1.5 × 96 m slab, with 47,042 vertices
and volume 13,824 m³. It passed validation under an explicit 94,080-triangle
limit without welding, repair or simplification. Its 65,535-node BVH occupies
5,484,000 packed bytes. The fixed +X ray was parallel to the two large
planes and could visit long rows of coplanar leaves. Direct Mesh selects
+Y for this slab. Queries at the projected grid diagonals, edges and corners
were included in the comparison.

The same workstation and MSVC Release flags were used for the checkpoint
0409da0e and two optimized runs. These are elapsed times with concurrent
workstation activity. The second optimized run shows the variance under
higher CPU load. Both runs used the checkpoint OBJ importer and validator.

| CPU measurement | Checkpoint | Optimized | Optimized repeat |
| --- | ---: | ---: | ---: |
| Import with validation (ms) | 1,683.71 | 1,420.68 | 3,116.56 |
| Build BVH (ms) | 71.74 | 65.30 | 127.64 |
| Aligned, 0.25 m band (µs/sample) | 7.49 | 0.86 | 1.59 |
| Aligned, 2 m band (µs/sample) | 9.66 | 2.30 | 3.70 |
| Aligned, full distance (µs/sample) | 78.00 | 3.85 | 6.49 |

The timed loops include the analytic comparison. Each band used 84,681
samples per angle and the uncapped search used a subsample of 1,521.
Four XZ lattice rotations (0, 0.00001, 0.37 and 1.570796327 radians) produced
683,532 probes. All runs had zero sign mismatches outside 10 µm of the
surface and maximum absolute error below 0.954 µm against the exact box
distance clamped to the same reach.

The native compute shader also compiled offline with FXC cs_5_1, entry
Generate, LIVE_CSG=1, FILTER_CSG=1 and ISOLITH_FLAT_GROUPS=1. These CPU
checks and offline compilation do not establish device performance, CUDA
execution or rendered results.
