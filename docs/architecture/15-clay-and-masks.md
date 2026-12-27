# Clay Build and brush masks

## In the editor

Press B in an editable viewport, then 9. Hold the left mouse button to add
material and use Alt or Ctrl with the button to remove it. Switch polarity
during a stroke by pressing or releasing the modifier. Shift temporarily
smooths. Escape withdraws the open stroke. The Add and Subtract tools in
slots 1 and 2 still perform geometric CSG in Voxel. The shortcut editor
preserves existing user bindings. Reset Sculpt.Invert to adopt both defaults.

In Sculpt, click Alpha or scroll to the thumbnails. Solid skips projection.
Import PNG copies a single-channel 8-bit or 16-bit grayscale PNG into the
user profile. Samples represent linear intensity. White gives full effect.
The scale changes the footprint of the image. Rotation uses degrees around
the normal. Invert alpha complements samples inside the image. Intensity
multiplies the result. Depth sets the half-depth in brush radii. Ellipsoid
changes the axial radius of the volume. Heightfield projects in world XZ.

Choose Detail, Standard or Broad, adjust the settings, then click Save.
Each tool and representation has its own three slots. Version 1 stores
presets in `%APPDATA%/ISOLITH/Brushes/presets.json`. Imports live under
`Alphas` beside it. Removing a custom mask changes referring presets to
Solid. The original source PNG stays in place. Each PNG can be up to
2048 × 2048 pixels and 12 MiB encoded. The library accepts up to 16 custom
masks with a combined decoded size of 16 MiB.

## Evaluation and lifetime

A TerrainDab carries an operation, brush parameters, polarity and an
immutable mask reference. The palette captures a brush and spacing at
press. The path subdivides moving viewport rays and distributes the input
interval among their dabs. A stationary cursor still emits one live surface
sample per held frame. Scripted dabs have explicit integrated strength.
Terrain scripts accept `clayBuild` and optional `alpha` (0 through 9),
`rotation`, `scale`, `intensity`, `invertAlpha`, `depth`, `ellipsoid`
and a three-component `normal` on volumetric tools.

The spherical kernel uses squared world-space distance from the live hit.
The default radial weight is max(0, 1 − distance² / radius²) cubed.
Hardness specifies a full-strength inner radius fraction. Falloff sets the
exponent. A positive strength of 1 adds 127 density units per second at
full weight. Values above 127 are solid. Clamp once to the byte range,
carrying signed rounding error into the next update in the same transaction.
Exact arithmetic at a fixed point is independent of the number of frames.
Live moving surfaces can change the next hit as the brush builds.

Voxel Smooth uses six face neighbors and the center twice. It blends
toward that unrounded mean with response 1 − exp(−rate × seconds),
weighted by falloff and alpha. Each sweep reads the same pre-dab bytes,
including edits already staged in this transaction. A missing in-grid
neighbor fails the sweep. Beyond the grid a neighbor repeats the center.
Heightfield Smooth uses four neighbors, skips holes and sums offsets
from the center so a flat patch remains bit-exact.

Clay and Smooth share transient float rounding error keyed by layer and
fine brick. The error carries between operations in the stroke and never
contains pre-stroke geometry. Eight hot pages use 1 MiB taken from the
voxel stroke's revision-aware picking cache. Keeping the separate 64-page
base cache intact avoids repeated ancestor readbacks at chunk seams. Colder errors spill into an auto-deleted
scratch file with at most 4096 indexed pages. An I/O error or exhaustion
aborts the stroke. Preview payload stays capped at 32 MiB. The request
limits, scene format, history, regional invalidation and render cache
budgets are unchanged. Each brush worker caches one active R16 texture
(up to 8 MiB), with transient upload staging on DX12. Clay and Smooth
use the same 128 KiB residual plane per output and readback buffer.
Voxel Smooth uploads six 1 KiB faces after the 32 KiB density and
128 KiB error planes. The upload fits the previous seven-brick limit.
Neither device falls back to software after a failed dispatch.

Unprojected spherical Clay needs no ray normal. For projected dabs Hit
freezes the first triangle normal. Averaged freezes the hit plus up to
eight nearby local probes on the same live revision, rejecting opposing
faces. The ring radius is 35% of the brush radius, limited to half a voxel
through eight voxels. Live transports the tangent by the shortest rotation
between consecutive normals. The antipodal case keeps the previous tangent.
The axes remain fixed in both frozen modes while the center follows live
raycasts. No projection uses a pre-stroke surface.

## Validation

Build EditorDx12 with CUDA disabled and EditorCuda with CUDA enabled.
Deploy shaders for each. Run EditorShortcutTests, NativeVoxelTests and
the real ImGui controls in `tools/test_wave5_sculpt_ui.ps1`. Run
NativeTerrainIsolation and the following Python commands inside the slot's
benchmark lease with copies of Canyon and MountainVirtual, including layers
and Mountain's field files. Each output directory must be new.

```powershell
$editors = @('--dx12', 'out/native/src/editor/EditorDx12.exe', '--cuda', 'out/dual/src/editor/EditorCuda.exe', '--scenes', '../fixture')
python -B tools/test_clay.py @editors --out ../checks
python -B tools/test_clay.py @editors --out ../gallery --gallery
```

Open gallery/index.html next to its capture folders. The input replay uses
the ImGui key and mouse queue with a fixed 1/60 s per Clay update. The
normal editor uses elapsed input time. The measurement route omits captures.
The opt-in ISOLITH_VALIDATE_BRUSHES probe checks both signs at 30, 60 and
120 Hz, moving exposure, clipping, seams, bilinear projection and height
response against analytic values. Dispatch timings include transfers,
fence completion and readback. The Wave 5.1 audit matches a revision and
covering center page through Present return. Report unmatched revisions
alongside this proxy. It cannot measure pixel visibility or scanout.

The same probe logs 34 `[SmoothValidation]` cases. Run the scalar oracle
with `out/native/NativeVoxelTests.exe --gtest_filter=TerrainSmooth.*`.
It checks the response of both domains to an isolated impulse at 30, 60
and 120 Hz, then translates masked bumps and pits through interior,
face, edge and voxel corner positions. One path reads the private
stroke and the other reopens committed data with a one-page read cache.
The numerical checks are independent of viewport picking and shortcuts.
