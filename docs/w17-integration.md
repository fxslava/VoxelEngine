# Wave 17 evaluation guide

The integration starts at `origin/feature/editor-mcp-w16-01a2c940` commit `6655838487735d352f47be6deeffffb2d9453b8f`. This includes the supplied `b5966b95` checkpoint, the UndergroundBunker assets and their verified input resolution. The editor MCP files and existing scene inputs are unchanged.

## Production Mountain

From the held slot root, **LaunchMountain.cmd** opens the standard scene with the LOD graph. **LaunchFullMountain.cmd** opens the saved full reconstruction at altitude. See [material switches and LOD authoring](w17-ground-detail.md) and [full Mountain measurements and repro steps](w17-full-mountain.md). The smaller fixtures below are preserved for comparisons.

## Start in a resolved slot

Use the normal sparse checkout and shared LFS input workflow. Run `python -B tools/isolith_dev.py` at the intended revision, then build `EditorApp,GraphTests` in Native DX12 Release with `tools/isolith_build.ps1` under the slot build lock. The deployment step refreshes engine HLSL. It seeds missing example graphs and PBR sets without overwriting local edits. Add project nodes directly under `out/dev/src/editor/assets/nodes`. Those files survive deployment.

In `out/dev/src/editor` run one launcher at a time. Each one acquires the adapter lock for the lifetime of the native process. They use the same private preferences, logical asset map and writable content directory.

| Launcher | What to inspect |
| --- | --- |
| LaunchMaterialGraph.cmd | Select Soil1 on the canvas. Change **metres** with the plane albedo preview visible. Hover over **Ready** for the shader key and PSO reuse. **Revert** restores the saved graph. |
| LaunchHybridMountain.cmd | Inspect soil and rock in Terrain Layers, change a mask weight, then paint the mask. Save the scene under a new name to keep the initial Mountain fixture available. |
| LaunchExcavation.cmd | The script subtracts a sphere after frame 600. Look into the cut and use terrain undo and redo. The mask stays in the original volume. |

The small Hybrid Mountain demo stores both masks as hybrid height tiles at 0.12207 m intervals. This is four times finer in each horizontal direction than the original Mountain coating grid. The initial coating is confined to a small part of Mountain. Approaching an edge can reveal the finite mask support. The measured views disable vegetation only for image inspection. The three graph launchers above keep it enabled at reduced density.

## Vegetation scenes

The slot root has five vegetation launchers plus the local calibration and control where available. Run one at a time. Each opens the native editor under the adapter lock. The vegetation examples use the production spacing of 0.24 m, blade LOD ends of 14, 32 and 60 m, and the billboard settings embedded in the distribution assets.

| Launcher | Scene |
| --- | --- |
| LaunchGrass.cmd | The Grass variant from Waves 15 and 15.1, with the built-in blade rule over the Mountain vegetation mask. |
| LaunchMixedVegetation.cmd | Mountain with the Understory distribution settings and MixedClusters weight and slope edits from 15.2. The 15.3 exterior test protects newly exposed floors. |
| LaunchHybridVegetation.cmd | Dense grass, mixed outdoor plants, soil and rock graph, authored color, automatic Vista with a 20–51 m transition, and environmental lighting. The two coating fields cover the starting patch. |
| LaunchMountainCaves.cmd | The original MountainCaves terrain and external masks with the exterior Meadow rules. |
| LaunchCalibratedMountain.cmd | Eight private Megascans presets with two active choices per sample, mixed vegetation, Vista and the captured-sheet optimization. See the [execution study](w17-hierarchy.md). |
| LaunchWave17Control.cmd | Preserved Hybrid Mountain build from before the painting and execution changes. |
| LaunchVistaFlight.cmd | The 15.3 flight from the meadow to altitude and back, followed by the two archived lighting changes. |

The resolver creates a small private scene document per launcher under the slot’s **vegetation** directory. Relaunching preserves manual saves. The scene and its asset map use this revision’s shared inputs. The distribution editor works on the nine writable local assets. Running the input resolver restores the launchers without resetting the scene documents. The Vista flight retains the original pigment settings. The hybrid example enables terrain tint and uses full material refinement.

For a vegetation stroke, select **Paint wildflowers** and paint or erase **Meadow / density**. This explicit field is independent of the exterior test. To inspect the ground, toggle the vegetation layers. Excavate near the starting point as described in the [surface guide](w17-surface.md). The exterior mask stays at its authored height.

The page generator computes geology on uncovered and partially covered taps. A fully opaque page with certified neighboring support can skip geological generation. On a covered tap the generator applies authored color after combining the eligible terrain finishes with any visible geology. Both root refinement and deferred lighting filter this same color. The receiver applies Vista pigment, normals and occlusion afterwards. The lighting pass uses the resulting surface. The optional grass audit reports **coatedRoots** for successful blade refinements with nonzero filtered coating coverage. It counts samples and can include repeat visits to a root.

## Where the interfaces meet

The [node extension guide](w17-shader-graphs.md) explains the ProceduralPlanet comparison, syntax, source inspection, dependency resolution and compiled reflection. The [editor guide](w17-graph-editor.md) covers the asset workflow and the live test. The [hybrid field guide](w17-fields.md) describes the bounded sheet capture and explicit cave painting. The [surface guide](w17-surface.md) covers assignment, masks, invalidation and page ownership.

- The source registry snapshots declarations and helper files. Versioned documents store typed connections by stable endpoint IDs. A domain supplies context expressions and physical binding conventions. The graph compiler emits ordinary HLSL calls and has no terrain scheduling policy.
- The preview and page adapters use the same graph. The editor holds an independent draft. DXC, reflection, PSO creation and image decoding run on workers. Publication checks the requested revision. A retired frame releases its previous pipeline, bindings, uploads and textures. An error preserves the previous valid result. A new graph without a valid product falls back to underlying geology.
- Each tiled scan has three GPU planes. Diffuse data uses sRGB with linear displacement in alpha. XY normals support GL and DX conventions. AO, roughness and metal share a linear plane. Scalar files can override individual packed channels. Omitted maps use defaults. Refer to [scan credits](../src/graph/examples/ScanCredits.md). Each scan uses about 16 MiB at 1K across the three RGBA8 mip chains. BC formats would reduce this footprint but require derived data generation and separate channel quality checks, particularly for normals and height.
- The soil scales span 0.57, 1.97 and 7.13 metres. Rock uses 0.86, 2.91 and 9.71 metres. One deterministic low-frequency signal changes the relative scale weights. A single normalized height rule combines eligible axes, then scales, then finishes. It rejects zero weights, reduces the priority of vanishing inputs and returns an empty result for an entirely excluded blend. Set contrast to zero for linear weighting.
- Absolute positions on the default projection path retain the signed page site, grid origin and world spacing. For distant repeats, the shader reduces each signed site in byte-sized pieces modulo one tile before adding the origin phase. The shader requires no double precision. Explicitly transformed positions, mask coordinates and arbitrary user functions that consume a plain float3 still have floating-point limits. World positions outside signed 32-bit grid addressing are outside the tested contract.
- A terrain stack uses up to eight spatial assignments routed to two inputs of a shared graph. This bounds PSO count and preserves single-pass indirect scheduling. Combining unrelated programs requires composing their functions into the graph. Zero coverage skips the graph. A covered site can evaluate both branches even where only one finish contributes. Coarser LODs use explicit texture mip levels and the same graph. BrushFirst regenerates geological data for newly exposed pages. The [execution study](w17-hierarchy.md) describes eligibility, the [Lit painting checks](w17-layer-paint.md) and the [measured scan families](w17-mountain-substrates.md).
- A separate 3D slot plane prevents a 2D projection from conflating vertically stacked surfaces. It shares page eviction with geology. The measured 419,328 slots allocate 216,373,248 bytes of fragments and occupancy, plus the reset buffer. This trades memory for deterministic ownership. Independent eviction would require a second feedback and replacement policy. Mask occupancy is sparse, fragment allocation is capacity based. A band thinner than the field or virtual page spacing can disappear or become soft at coarse resolution.

## Reproduce the checks

Run `out/dev/GraphTests.exe` for the portable compiler checks. The native test suites cover existing field, sculpt, material persistence, undo, residency and vegetation contracts. See the [live acceptance procedure](w17-graph-editor.md#live-acceptance-run) for the post-launch HLSL test. Its last shader checks zero eligibility, near-zero priority and signed tile phases at ±67,108,865 sites and equivalent LODs by comparing a GPU readback with the baseline.

Use the following commands from the integration directory under the slot benchmark lock, with no concurrent builds. The runner uses the lease identity and fails on a mismatched input revision. Replace the two directory variables in the last command with the report directories printed by the corresponding runs.

```powershell
python -B tools/w17_compare.py --cases ABCDEFG --width 960 --frames 1540
python -B tools/w17_compare.py --fields --width 1280 --frames 1260
python -B tools/w17_review.py $images $images --fields --performance $timings
```

The image comparison requires Pillow and NumPy. The result includes a local comparison page and machine-readable per-case profiles. A through F follow a fixed camera path. The comparison chooses one common window after activation and initial refresh. Page cost sums both bake dispatch timings on productive frames, divides by published page count, and excludes shared detail generation. Small batches make this sensitive to dispatch overhead. G uses a separate edit sequence. Use an optional separate run with `--fields --cases G` to repeat just the editing and reopening check. Pass that report directory as the second positional argument to the review script. The G snapshot stores the modified voxel fields and references its generated graph, so keep that graph in the runtime when reopening the scene. The R check opens the saved scene in a separate process with the fixture initializer disabled.

GPU frame time is the span of recorded graphics scopes. Lighting includes other work alongside material sampling. Read the adapter string in the output. An integrated quality preset does not identify the physical GPU. These runs have no hardware texture-bandwidth counters.

## Qualification on the RTX 5070

For the latest matched execution measurements see the [hierarchy study](w17-hierarchy.md). The [batch breakdown](w17-bake-timing.md) explains the historical 2.67 µs figure below.

The shader workload comparison used the original coarse masks at revision `0aabb172`, before the hybrid field change. The camera cases each generated 3,410 pages over frames 1002 through 1540 at 960×540. Each row is one replay with the integrated quality preset. The timings include the original geological generator and uncovered bricks. The later field experiment below uses the final shared field sampler and a different camera interval.

| Shader workload | Bake µs per page | M sites/s | Median GPU span ms | Median lighting ms |
| --- | ---: | ---: | ---: | ---: |
| A · geology | 2.67 | 23.99 | 2.62 | 1.10 |
| B · planar | 3.26 | 19.64 | 2.72 | 1.18 |
| C · single triplanar | 3.26 | 19.64 | 2.69 | 1.18 |
| D · three scales, linear | 3.63 | 17.64 | 2.61 | 1.17 |
| E · three scales, height | 3.73 | 17.15 | 2.69 | 1.18 |
| F · two height-blended finishes | 4.33 | 14.77 | 2.62 | 1.17 |

G combined excavation, a field dab and undo and redo. The largest recorded visible edit latency was nine frames. Its 228,586 generated pages came in much larger batches, so it should be compared only to other edit replays. The roughly equal frame spans in A and F do not establish equal shader cost. The page timestamps include dispatch overhead. Neither rendering measurements nor cache timings predict Intel UHD 630 performance. That adapter was unavailable.

The earlier post-launch check used the executable with SHA-256 `2fe616a4c552ddec0ec0c3ed9e53a71b919bd2894040afd2eef34fd2296c8b93`. The albedo mean fell from 117.54 to 62.58 after the new node was wired to gain. Reopening produced identical pixels. A source edit raised the mean to 99.94. The subsequent scalar, tile width and compatible texture edits reused the PSO and published in 3.01, 2.07 and 2.04 ms respectively, including waiting for the next render update. An intentional undeclared function call tested diagnostics and image retention. These observations come from the panel's live command interface with GPU readbacks, without simulating mouse drags.

### Interpreting the field comparison

`--fields` combines the field test and three visual comparisons. It uses the two-finish graph in X, Y, F and G, which correspond to field cases A, B, C and D. The graph controls C, D and L each use hybrid fields. The input memory column counts one packed mask snapshot. It excludes per-frame replication, the separate 3D material cache and source scan textures. CPU memory includes field metadata and decoded page cache, with backing file size reported separately. The explicit volume case stores only occupied 3D pages across the entire support band. This is a lower-memory comparison than allocating air across a full bounding box.

The 1280×720 field runs used identical geometry and the same shader key. The three pre-edit cases each generated 820 pages over 300 frames. These smaller batches were more sensitive to per-dispatch overhead than the shader workload comparison.

| Field | Pitch m | GPU mask MB | CPU RAM MB | Backing MB | Bake µs per page |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · original volume | 0.48828 | 0.798 | 2.97 | 2.67 | 13.27 |
| B · fine volume | 0.12207 | 33.340 | 18.64 | 114.26 | 13.30 |
| C · frozen fine sheet | 0.12207 | 2.466 | 3.95 | 0 | 13.11 |

C uses 7.4% of the mask input memory of B and about three times as much as A. C and B have close timings on this trace. The new representation improves resolution per byte. It does not eliminate the cost of sampling. An R8 64×64 plane and a 16×16×16 volume both contain 4,096 bytes of channel values. The sheet additionally stores reference heights, depth settings and address metadata.

The matched B image supplies the reference for a simple boundary check. At 23,091 high-contrast pixels, the mean absolute difference per 8-bit RGB channel was 1.56 levels for A and 0.0038 for C. The selection includes any pixel that differs by at least 16 levels in any channel from its upper or left neighbor. This measures agreement with B, including geometric edges. It cannot rule out artifacts shared by B and C. In particular, the distant Mountain coating has soft areas and abrupt transitions where the source surface support ends.

### Local excavation and edit trace

Field D used the same two fine masks, followed by a 2.8 m subtraction, terrain undo and redo and a separate 0.85 m paint stroke near the floor at Y = 27 m. The original coating stays in its captured band. The cut reveals geology below that band. New walls inside the remaining band can show streaking because their authored normal still belongs to the original sheet. Use a new 3D band to capture the changed wall orientation.

The first stroke plus local conversion took 0.87 ms in this run. It introduced 48 explicit pages on rock and left soil untouched. Both sheets still had 586 tiles. The packed mask grew to 2,480,352 bytes and the new backing data occupied 49,152 bytes. A prior trace invalidated 139,185 pages for this stroke because the geological palette search radius was applied to the surface mask. Coating-only edits now use the field filter halo and normal per-LOD planner support. The repeat invalidated 1,168 pages, followed by 1,175 on undo and 1,179 on redo. Materials still using the geological generator retain its wider dependencies. No GPU bandwidth saving can be inferred directly from these counts.

`TerrainEditingTests` includes a separate 16 m CPU patch test with 8,192 taps. It compares signed seams and a sloped reference at 1 m and 0.25 m pitch. Median sample costs over five timed sweeps for A, B, C and D were 124, 212, 167 and 183 ns. The fine sheet and the sheet with cave edits agreed with the explicit fine volume at every exterior query. The corresponding saved field sizes were 27,151, 865,391, 20,799 and 29,119 bytes. This CPU test uses a scalar field and a smaller brush than the native Mountain trace. The CPU backing store retains editable float channels for volume pages.
