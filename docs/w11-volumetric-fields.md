# Wave 11 • Editable volumetric fields

> For current panel names, controls and docking, see [Wave 11.2 workspace](w112-workspace.md). The instructions below document the earlier version.

## Try the Mountain study

From a resolved DX12 development checkout, launch `tools/LaunchMountainFields.cmd` inside the slot benchmark lock. This opens a private Mountain session and replays four manually placed brush paths. The original source assets remain unchanged. The editor marks the new fields dirty. Use Save As to keep a standalone scene.

Open **Window → Voxel Masks** in a normal session. Select **Mountain / formations** or **Mountain / mineral weight**. Move the Z offset through 19.53 m and step through adjacent cells. Toggle **Isolate** to see a single field against its default, or composite visible fields with the selected field last. In Wave 11.1 the camera mesh is clipped at the plane. The cap shows fields inside rock and leaves openings clear. **Field only** samples the raw plane through air and occluders. Neither view changes terrain density. See the [section guide](w111-sections.md).

Choose **Paint field** to arm editing. Left drag paints. Invert erases or swaps add and subtract. Temporary Smooth overrides the selected operation. Undo and redo are stroke-local while field painting is armed. Panel buttons work without arming. Escape cancels. Properties include rename, semantic description, origin, resolution, LOD, default, sampling and page budgets. Deleting a field requires confirmation and is separate from undoing a stroke.

* Surface uses the editor's asynchronous terrain sampler and local hit tangent slab. A miss or depth discontinuity interrupts interpolation.
* Free volume places a spherical dab at the specified distance along the camera ray, including inside rock.
* Cross-section places sphere centers on the plane. Each dab extends its full world radius on both sides. Linear inspection interpolates around the plane. Choose nearest to inspect exact samples.
* Fill applies uniform strength over the brush footprint. Smooth reads the six adjacent samples from the pre-dab image. Neither operation flood-fills the full world.

The maximum radius is 24 cells. Spacing is a fraction of radius with a minimum step of 0.1 cells. The working values are linear floats. A stroke journals the first and last image of each touched page. The journal holds up to 128 strokes or 16,384 page pairs and limits each gesture to 8,192 distinct pages. A rejected dab leaves prior writes available for cancellation. Undo history is session-local.

## Storage and semantics

The C++17 contract is in [fields.h](../src/core/fields.h). Stable 64-bit IDs are scoped to a library. A signed page spans four cells along each axis. Cell centers are at origin plus (index + 0.5) times pitch. Pitch is resolution times 2 raised to LOD, independent of geometry cascades. The page order is X fastest, then Z, then Y. Floor ownership applies on the negative side of zero. Trilinear sampling resolves eight owners independently.

| Meaning | Permitted runtime formats | Interpretation |
| --- | --- | --- |
| Scalar, vegetation | R8_UNORM, R16_UNORM, BC4 | Red weight |
| Pair | BC5, RGBA8_UNORM | Red and green weights |
| Color, colormap | RGBA8_UNORM, BC1, BC7 | Linear RGB and coverage, optional sRGB texture transfer |
| Four weights | RGBA8_UNORM, BC7 | Four independent linear weights |

BC1 uses binary coverage at 0.5. BC7 uses mode 6. Texture conversion is generated from the lossless working data. A populated format or transfer change requires confirmation. Role reinterpretation and changing a populated grid are rejected. There is no implicit resampling. Empty pages use the field default, constant pages store one value, and mixed pages use a 1,024-byte float payload. The per-field disk limit bounds occupied pages. The backing file recycles slots and can compact through a second bounded generation. Cache accounting includes logical directory entries, LRU links and cached payloads, excluding allocator overhead, scratch and OS caching. The working file is private and deleted on close.

The editor commits `fields.vvf` in the same immutable snapshot generation as terrain and the legacy mask datasets. VVF1 stores little-endian magic, count, next ID, ordered descriptors and pages, followed by CRC-32. Records include lengths, format, role, grid, filter, flags and budgets. Mixed pages are never reconstructed from BC textures. Load validates order, counts, finite values, role restrictions, CRC and the scene manifest before replacing the active library. Revisions are process-local. Saving never modifies mapped sources. Disk capacity for standalone saves must also cover the original frozen geometry and masks.

## Residency and consumers

[FieldStream](../src/renderer/passes/fieldPass.h) ranks page centers by camera distance, visibility and proximity to the active section. Each field has a page cap. A global cap divides 262,144 slots among visible fields. The CPU planner scans the field directory after changes or significant camera movement under pressure. An asynchronous worker reads and encodes up to 256 pages per batch. Only results matching the current key and revision can publish. Atlas replacement retains in-flight resources through the fenced frame. Each explicit page is a 4 × 16 texture tile with four XZ slices. Hardware texture loads decode the native formats. Constant values live in the hash table. Missing or pending samples use the default. Turning off display skips drawing and frees active streams after retirement.

`Library::changes(cursor)` returns world-space bounds including the interpolation halo. Consumers maintain independent cursors. A missed history window yields a complete invalidation. Existing VVM1 and VVC1 stores retain their surface attachment, terrain material refinement and streaming paths. Create a Vegetation or Colormap field to layer corrections on those immutable datasets. The first visible populated override of each kind in ID order supplies grass. Neutral vegetation is 0.5, zero suppresses density, and one raises it to full. Colormap alpha blends root color before resident terrain refinement. The correction cache is independent of panel selection, uses up to 16,384 pages per role, and packs normalized values to four bytes per cell. It rebuilds on edits. Distribution changes invalidate overlapping XZ chunks. Color changes update the tint stamps, leaving ribbon geometry in place.

Known boundaries include synchronous correction packing for large grass edits, CPU directory scans, axis-aligned sections, and session-local brush history. This wave provides diagnostic material views and hand-authored data. Procedural geology remains future work.

## Reproduction on the Intel workstation

Follow AGENTS.md to verify the intended base, acquire one slot and create the integration checkout. Set TMP and TEMP to its private tmp folder. Use a matching read-only dependency source cache and Python 3.12. Mountain conversion requires NumPy and torchvision with a matching CPU torch package. The review script needs Pillow. The captured run used NumPy 2.6.0, torch 2.16.0+cpu, torchvision 0.29.2+cpu and Pillow 13.0.0. Existing verified migrations need no torch installation for remapping.

```powershell
py -3.12 -B tools/isolith_dev.py
$inputs=Get-Content out/dev/src/editor/inputs.json -Raw | ConvertFrom-Json
./tools/isolith_build.ps1 -Icon $inputs.assets.'assets/branding/ISOLITH.ico'.source -Sources $pinnedSources
py -3.12 -B tools/w11_mountain.py
./tools/test_w11_fields.ps1 -Output "$dir/tmp/fields" -MigrationScenes out/w11/migration/assets/scenes
& $tool benchmark @lease -Run { ./tools/w11_validate.ps1 -Reports "$dir/reports/replay" }
& $tool benchmark @lease -Run { ./tools/LaunchMountainFields.cmd }
```

Use a fresh reports path for each replay. Verify run.json and engine.log, then open index.html for the comparison wipes. The scripts use the editor's terrain replay and the same painter and storage as interactive input. Automated field commands test the brush API and rendering, not physical mouse events. The grass run uses the original Mountain root pose. The other runs share the same camera at (−105.47, 34, 8), pitch 0.55 radians. Rerun the resolver and remap after changes of revision. Keep the private scene and its entire saved.layers directory together.
