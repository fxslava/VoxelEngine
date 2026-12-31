# Wave 17 surface materials

## Paint a coating

1. Open **Terrain Layers**, add **+ Surface Material** and select the row. Choose a **Graph or instance** or drag its asset onto the row. All surface rows in the scene share this selection. In the Mountain graph, **Graph input** X selects soil and Y selects rock.
2. Choose an existing **Mask** and channel, or aim the viewport center at a terrain surface and expand **Initialize surface band**. Set **Radius (m)** and **Depth per side (m)**. With **Both sides** off, only the solid side receives coverage. Click **Create band at viewport center** and leave the scene unchanged while it samples.
3. Select [**Paint layer**](w17-layer-paint.md). Paint or erase R on a generated band. Leave **GBA stores normal** checked for generated masks. Adjust **Weight**, **Invert** or the row's enable checkbox as needed. Inversion of a zero-default field applies coverage *outside* the painted area, including underground.
4. Use field undo and redo for strokes and layer history for assignment changes. Save the scene under a private name. The scene stores the field data, layer bindings and graph or instance path. Keep the referenced project assets available on reopen. Removing a layer leaves its mask available for reuse.

The band tool takes a bounded, background snapshot of the composed L0 voxel surface, including CSG. It searches nearby triangles in three dimensions around the viewport hit. The radius limit is 16 voxel pitches and the depth range is 0.5 to 6 pitches. Each successful run creates a new field. An edit during sampling cancels publication. A cell records the nearest interface, so distinct sheets closer than the sample spacing may share a normal.

Excavation is nondestructive to mask data. Cutting below the band reveals the underlying geological material. Undoing the cut restores coverage at the same world coordinates. Repainting or regenerating the band inside a cave is an explicit choice. Ordinary scalar fields supply a gradient for projection, with +Y as the fallback for constant regions. Generated bands retain the original outward normal in GBA. For a steep new wall, initialize a new band on the wall.

## Capture a hybrid field

Choose **Voxel Fields → + Hybrid** for a patch with one upward-facing interface per XZ column. Center the viewport on the patch. Set **Radius (L0)**, **Thickness**, **Two-sided**, **Feather**, **Inside** and **Default**. The snapshot samples the first upward-facing surface at one quarter of the L0 voxel pitch. The thickness applies below the frozen height and optionally above it. The feather fades from the inside value toward the default at each band edge.

Assign the resulting field to a surface row through **Mask**. Ordinary surface paint is restricted to the captured band. Enable **Volume paint** for a 3D stroke on a cave wall, ceiling or newly exposed face. To coat several surfaces stacked in the same column, use explicit strokes or the three-dimensional **Initialize surface band** tool. Sculpting moves the visible surface through these fields while the authored samples stay in place.

## Mountain fixture

Setting `ISOLITH_COATING=1` on the stock Mountain snapshot creates **Surface / soil** and **Surface / rock** in the editable document, leaving the source scene untouched. This one-time initializer reads Mountain's existing exterior height samples. The two fields cover a disk of radius 36 m around X = -105.47 m, Z = 19.53 m with a feathered edge and approximately 1.3 m depth on either side in Y. Both fields retain the captured height and outward normal even in columns where their initial coating weight is zero. This allows painting either finish across the supported patch. A saved scene reopens with its authored data without the environment flag.

For a quick check, disable both coating rows to inspect the underlying geology, re-enable them and subtract a sphere of radius 2.8 m centered near (-105.47, 29.8, 21). Inspect the floor below the band, undo and redo, then save and reopen. To test parameter changes, edit **metres** on a triplanar node in the [graph editor](w17-graph-editor.md) and apply. A value-only change should reuse the compiled program. The [node guide](w17-shader-graphs.md) covers HLSL extension.

### Compare field storage

Set `ISOLITH_FIELD_CASE` when opening the original Mountain fixture with `ISOLITH_COATING=1`. These letters select field storage independently of the shader workload letters below.

| Field case | Cell pitch | Initialization |
| --- | --- | --- |
| A | 0.48828125 m | Original coarse 3D coating |
| B | 0.1220703125 m | Materialize the fine band as explicit 4³ pages |
| C or unset | 0.1220703125 m | Frozen height tiles |
| D | 0.1220703125 m | Same as C, followed by separate excavation and volume-paint actions |

B and C use the same resampled height, inside value, feather and coverage rules. B writes only pages in the finite band, in bounded batches with a limit of 131,072 pages per field. C stores the original XZ samples until painting adds explicit pages. D requires an actual edit to exercise an override. Check that excavation alone leaves the override count unchanged, then paint below the band, undo, redo, save and reopen.

## Field resolution at a sample

The CPU field library and `voxelFieldSample.hlsli` resolve storage at each grid tap before nearest or trilinear filtering. A signed 4³ brick can override the entire local volume with a constant or 64 values. An explicit default-valued brick suppresses the base, which is necessary for erasing a coating. With no override, a 16×16 XZ tile supplies the frozen world height and inside value. Missing tiles or holes return the field default.

For a center at height `y` and captured height `h`, the interpolation weight from the default to the inside value is `saturate(min(y - h + below, h + above - y) / feather)`. Thus even a valid tile returns the default outside its finite Y support. Filtering can cross both brick and tile boundaries.

Surface coatings and authored geological weights and colors use `StackUpload::Mask` and the shared shader sampler. The packed tile uses a float height and four UNORM8 lanes per XZ sample. A 3D page stores four UNORM8 lanes per site. Fine explicit and hybrid masks can differ slightly near the feather because the packed explicit path quantizes after coverage, while the tile path evaluates coverage in the shader. Existing vegetation consumers can still request synthesized 3D pages through the field library.

## Residency and execution

A stack can contain eight mask assignments. Each contributes a clamped, weighted value to one of two graph inputs. Their saturated sum controls opacity. The graph computes the finish and relative material blend. This bounds specialization to one graph per stack. To combine two different finishes, wire them into that graph. There is no per-page CPU sort or separate dispatch per mask.

Camera and BrushFirst jobs use the same [bake kernel](../src/shaders/geoBakePage.hlsli). [Coverage classification](../src/shaders/graphSurface.hlsli) runs before geological generation. Groups outside the field bounds skip mask reads. Within the bounds the kernel checks the 64 material sites. The signed 3D page key remains authoritative for all storage modes.

| Resident header | Coverage | Geological generator | Coating storage |
| --- | --- | --- | --- |
| 0 | Empty | Runs | No fragment read or graph evaluation |
| 1 | Partial | Runs | Up to 64 evaluations, one per covered site |
| 2 | Full | Runs | 64 XYZ sites |
| 3 | Full with opaque halo | Skipped | 64 XYZ sites |
| 4 | Full, sheet-compatible | Runs | 16 XZ columns |
| 5 | Full, sheet-compatible with opaque halo | Skipped | 16 XZ columns |

The graph supplies the complete finish. Partial coverage mixes linear albedo with geology before applying authored terrain color. [Grass roots and deferred lighting](../src/shaders/w6Lighting.hlsli) filter the same stored substrate before Vista modifies the visible receiver. The fragment stores gamma-encoded RGB8 and coverage, three 5-bit signed normal perturbations, roughness (5 bits), AO (4), metallic (3) and height (5). Lighting projects the perturbation onto the current visible geometric tangent plane. The cache contains no view-dependent lighting.

### Two independent eligibility checks

- **Skip hidden geology.** `ISOLITH_SURFACE_EXECUTION=1` permits skipping [geological detail](../src/shaders/geoDetail.hlsl) and procedural generation only when the coating also covers the neighboring support. The check extends five material pitches on every side for the four-step AO stencil and filtering. It visits each distinct XZ field tap and verifies that the whole vertical interval lies in the fully weighted band. On a shared trilinear grid, clamping each nonnegative weighted input after filtering can only raise the sum relative to filtering the clamped inputs. A minimum of 255 packed opacity units across all taps therefore guarantees opaque coverage. Unsupported grids, inversion, sparse overrides in the tested interval, missing tiles, feather and spans over 16 field cells on any axis retain geology. The physical slot gets neutral initialized values for skipped geological channels. Raw geological palette, cell and bump diagnostics under such a coating require a control run with `ISOLITH_SURFACE_EXECUTION=0`.
- **Evaluate on a sheet.** Use `ISOLITH_SURFACE_EXECUTION=7` only with a graph whose intended coordinates lie on the captured sheet. The 2D check requires a fully covered page, trilinear height tiles, upward-facing stored normals, coincident height anchors, fully weighted vertical support, no local override and no active authored terrain color operation. A successful check evaluates one material per XZ column at its interpolated world height and writes 16 entries. It preserves signed XZ lattice coordinates for distant tiling. Deliberate variation through Y requires 3D mode. Bit 1 selects sheet evaluation and bit 2 additionally allows [Vista grain](../src/shaders/geoVegetationBake.hlsli) to form a signed XZ lattice over eligible pages. Meadow moments already use XZ rows. Vista distribution, eligibility, projected clusters and light response still depend on the receiver. Complex regions keep the volumetric path. The two tests are independent, so a page can retain geology for its neighbors while evaluating its own coating on the sheet.

### Edits and memory

Parameter, code and texture revisions invalidate the occupied mask regions. Reassignment includes the previous and new supports. Brush changes extend through the neighboring stencil. Inverted masks and nonzero defaults can require broad invalidation. While edits are pending, the slot's resident header determines how to read its old payload. The incoming field does not reinterpret an existing page. A replacement with no mask support clears the header and regenerates geology. A local override forces 3D evaluation where the proof fails, including after painting inside a cave. Removing that override can restore eligibility on the next bake. An incompatible pipeline transition can reset the directory and require renewed coverage.

The coating allocation shares ownership and eviction with the geological atlas. Each physical slot reserves 516 bytes for a 4-byte header and 64 eight-byte fragments. The reset upload costs another 4 bytes per slot. Only 16 fragments are written on an eligible sheet. The current fixed-capacity allocator still reserves the remaining space, plus the original geological and height planes, even when the generating shaders skip work. Savings are in shader evaluations and fragment writes. Source PBR textures and frame-owned field uploads are separate.

### Diagnostics

With a material CSV trace, `ISOLITH_BAKE_AUDIT=1` adds counters and three timed replays on the production job ranges. Limit these replays with `ISOLITH_BAKE_AUDIT_END`. On audited frames, `geological_pages + geology_skipped` equals the generated count. `surface_pages` includes all nonempty pages, `sheet_pages` counts compact ones, and `surface_evaluations` counts actual calls including partial coverage. `vista_pages` and `vista_sheet_pages` count the vegetation paths. The isolated Vista replay reads the just-published storage mode. The geology replay includes classification. The substrate replay adds the graph and excludes vegetation. Their duration difference estimates the graph increment under replay conditions. Replays perturb GPU load and cache state. Keep an unaudited run for ordinary frame timings and consult the [historical batch comparison](w17-bake-timing.md) when interpreting cost per page.

## Reading the comparison

Run `python -B tools/w17_compare.py` from a resolved integration checkout under its slot benchmark lock, with builds paused. The runner writes private graph variants and per-case evidence. Use `--visual --cases CDLFG --frames 1080 --roundtrip` separately for paired images and a saved-scene check. Consult `--help` for frame count and profile controls.

| Case | Workload |
| --- | --- |
| A | Baseline geological pages |
| B, C | One soil scale with planar or triplanar projection |
| D, E | Three soil scales with linear or height-priority weighting |
| L, F | Two three-scale finishes with linear or height-priority weighting |
| G | Hybrid material during excavation and field edits |
| R | Fresh process reopening the saved G scene |

Compare C to D to isolate scale count, D to E to isolate height weighting and L to F for weighting across both finishes. G has a different editing workload. The historical control includes underlying geology and averages across covered and uncovered pages. Texel throughput counts 64 sites per published page. Lighting is an inclusive pass and its timing includes other shading work. These traces do not measure hardware texture bandwidth. The integrated quality profile can run on a discrete adapter. Check the recorded device name before attributing results to any GPU.
