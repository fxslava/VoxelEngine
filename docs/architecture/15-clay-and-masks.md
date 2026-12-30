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
exponent. Values above 127 are solid. Explicit script dabs retain the legacy
integrated offset of 127 density units per strength unit at full weight,
including the ability to create volume in air.

Interactive Clay Build advances the live density surface. For each axis
take the larger of zero and the two signed neighbor differences. Build
uses neighbor minus center and cut reverses it. Multiply the length of this
three-component slope by twice the integrated strength, radial weight and
linear mask. Apply the result with the selected sign, clamp to byte range
and carry signed rounding error within the transaction. This gives about
two voxel pitches per second at unit strength in the linear density band.
Discrete transport can diffuse sharp edges. Projected alpha and hardness
change the local speed, so a held cursor continues to build or cut.

The old uniform offset changed fully solid samples far ahead of the cut.
They crossed the isovalue together after roughly one strength unit, even
when the visible surface had hardly moved. There is no stored clay plane.
The live hit anchors the footprint and each sweep obtains its support
from the immutable pre-dab density, including across brick boundaries.
Saturated interiors now have zero slope. The ordinary CSG tools are
unchanged. A visible input interval is capped at 125 ms and divided among
spatial dabs with further time subdivision for a maximum half-pitch step.
The first hit after a gap receives at most one nominal sample.

### Reproducing the surface measurements

From a private checkout in an x64 MSVC developer shell, set TEMP and TMP
inside the lease and choose an unused report folder. The device-free
driver exercises the production path, CPU stencil, interactive page
transaction and live surface sampler. It replays the original density
offset on identical input for comparison. The report checks final
displacement spread at multiple input frequencies and spacings. Its
frequency is the simulated input rate, independent of GPU throughput.

```powershell
$src=$PWD.Path
Push-Location $env:TMP
cl /nologo /std:c++17 /EHsc /O2 /MD /DNOMINMAX /I "$src/src" "$src/tools/clay_response.cpp" "$src/src/compute/svo/terrainVoxel.cpp" "$src/src/compute/svo/terrainStore.cpp" "$src/src/editor/brushAlphas.cpp" /Fe:clay_response.exe
if ($LASTEXITCODE) {throw 'Build failed'}
./clay_response.exe ../reports/clay-curves
if ($LASTEXITCODE) {throw 'Measurement failed'}
py -3.12 -B "$src/tools/clay_response.py" ../reports/clay-curves
Pop-Location
```

### Smoothing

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
