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

## Evaluation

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
  clamped segment distance. A positive-X ray counts crossings modulo two
  using half-open projected edge ownership. A shared diagonal contributes one
  hit. Nested closed shells alternate between occupied space and cavities.
  A subtree can only be skipped when it cannot improve distance **and** it
  cannot change ray parity.
* DX12 caps the distance search just beyond the quantisation band at the
  active cascade, expanded by smooth blend radii. Ray parity stays unbounded,
  even deep inside matter. CPU picking and CUDA use the full search.
  All three include `src/shaders/meshDistance.hlsli`. Float precision and the
  resolution of the selected voxel cascade still limit feature retention.
  As with analytical shapes, the inverse transform maps queries to local
  space and a conservative scale factor maps distance back to metres. The
  zero set is preserved under invertible nonuniform scaling. The distance
  magnitude is conservative under anisotropy and shear.
* Precomputed signed voxels would require a separate resolution policy and
  reliable sign storage outside populated narrow bands. The BVH avoids
  resampling at import and keeps memory proportional to triangle count.
  Highly overlapping triangle bounds can increase traversal time. This
  benchmark uses regular sphere tessellation, not an adversarial workload.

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
accepted dirty hull from DX12 residency to material geometry feedback and
the virtual material dirty list. A scene-local `MeshEdit` serial gives grass
the XZ footprint. After missing multiple edits, grass resets all retained
candidates. This covers undo of the last mesh without a second tree build.
It does not author vegetation masks, change the grass distribution seed or
create a parallel collision system.

## CPU checks

Build `tools/test_w14_density.cpp` together with `src/compute/svo/csgTree.cpp`,
`csgCompiler.cpp`, `csgBounds.cpp`, `rockModifier.cpp` and `src/core/logger.cpp`
using MSVC x64 C++17, /O2 /MD /EHsc /utf-8 /DNOMINMAX and include paths for
src, EnTT, spdlog and nlohmann JSON. Run the resulting executable without
arguments. It returns nonzero on any failed check.

The test compares the signed and truncated fields against an analytic cube
on 12,167 positions. It checks a cavity, a disjoint component, mirrored and
rotated transforms at negative coordinates, seeding and subtraction opcode
order, relative payload relocation across programs, sharing, stale bounds,
same-bounds geometry changes and enabling and disabling a root mask.

One workstation run used 32,768 CPU queries per row on a regular 32³ lattice.
The radius was 1 and the distance band was 2/14. Each row subdivides the
faces of an octahedron projected onto the unit sphere. The final row adds a
second copy at X=3. Preprocessing excludes OBJ parsing and validation. Times
include ordinary workstation load and are indicative single-run values.

| Triangles | Packed bytes | Build ms | CPU ns per sample |
| ---: | ---: | ---: | ---: |
| 128 | 6,624 | 0.0745 | 713.61 |
| 512 | 26,592 | 0.2617 | 1,026.73 |
| 2,048 | 106,464 | 1.5361 | 1,400.72 |
| 8,192 | 425,952 | 7.2949 | 2,178.49 |
| 32,768 | 1,703,904 | 25.9557 | 2,697.42 |
| 65,536 | 3,407,840 | 58.7126 | 4,417.41 |

The native compute shader also compiled offline with FXC cs_5_1, entry
Generate, LIVE_CSG=1, FILTER_CSG=1 and ISOLITH_FLAT_GROUPS=1. These CPU
checks and offline compilation do not establish device performance, CUDA
execution or rendered results.
