# ISOLITH Wave 4 — virtual terrain and hybrid sculpting

## Revisions and scope

Local integration branch `wave4/integration` in `E:/ISOLITH4/main`, based on `develop` at `ad7d176fad6b684840d967bf22f71f1b32284c6c`. The original checkout at `D:/Projects/DX12Project` retains both pre-existing documentation changes. No remote publication. The release runs below use Windows x64, MSVC 19.50, NVIDIA GeForce RTX 5070, driver 595.79, 12,227 MiB reported VRAM. A CUDA-free binary on this machine proves software independence. It does not measure a second graphics vendor.

Read [the pre-implementation contract](wave4-contract.md), [Wave 3](wave3.md), [Wave 3.1](wave3.1.md) and [the roadmap](../ARCHITECTURE_ROADMAP.md) with the source. Initial contracts and executable key/format fixtures landed at `98ef5f0` and `59e3072`. Nine parallel workstreams used isolated trees in batches. The lead owned shared headers, manifests, CMake, cherry-picks and serial GPU runs.

| Owner | Integrated milestones |
|---|---|
| Storage | `95764e5` |
| Vista and occupancy | `4fd23f3`, `a18591d`, `5e993fa`, `b548ceb`, `6ee09cc` |
| Import and projection | `9d1d6cc`, `a6a079b`, `14ced55` |
| CUDA | `f3cc34d`, `d541731`, `bf57552`, `c34e5b2` |
| DX12 | `f844370`, `9b42905` |
| Heightfield | `58ae8a8`, `33bb7bd`, `8cc8f7a` |
| Voxel, ray and transactions | `90690ba`, `5000b87`, `918527e`, `d534c3b` |
| Editor | `aece654`, `bb77263`, `894e172`, `afa7036` |
| Adversarial validation | `3e6679a`, `2e7af72`, `536b807` |

Shared integration includes `118c404`, `1c673a7`, `9052b50` and `6fbfd84`. The packaged code is `536b807e2d418fec186b77ab92d7ae38f0b65414`. The extra reference and pressure scripts are `e1d566d`. See `artifacts/ISOLITH/Wave4/` in this worktree for evidence. The delivered packages and a compact copy of evidence are in `D:/Projects/DX12Project/artifacts/ISOLITH/Wave4/`. In this document `run/` means `run-20261225-223933/` there. Build logs, CMake cache copies, launcher selection, process logs, arguments, captures and journals are local artifacts, excluded from Git.

## Ownership audit

Before Wave 4

```text
CSG / frozen .voxel / edits.vxd -> scene provider -> funded density -> MC mesh -> draw
                                            ^              ^
private bake / voxel edit -> manifest ------+              |
camera -> Vista and dependency planning -------------------+
CUDA draw -> PageID feedback -> demand
DX12 procedural draw -> Vista roots
separate Mountain session -> legacy converter and fixed benchmark route
```

Wave 4

```text
raw windows / explicit top projection / private viewport ray and dabs
                       |
                       v
worker transaction -> checked terrain.vta + flush -> immutable sparse generation
                                                         |
CSG / frozen /.vxd -------------------------------------->+-- occupancy and local revision
                                                         |              |
camera -> Vista roots + observed PageIDs -> coverage dependencies <-----+
                       |                                 |
                 ranked scheduler                        |
                       |                                 v
                admitted keys -> read-through RAM and disk -> private render staging
                       |                                      |
                       +--> device composition -> density mirror -> MC -> draw -> PageIDs
```

There is no producer edge to the admission queue. A writer lacks a render slot or a temperature handle. The first cold page test used local storage and private sample oracles before the large editor import. An early CUDA pressure replay still had 56 steady traversal holes. Limiting the root partition by actual mesh capacity restored coverage but initially suppressed L0. The final traversal keeps a parent until the complete family is ready and budgets optional observed splits under pressure. The `refine.log` replay reached 64 L0 draws with zero holes at its last sampled frame. Initial cold holes are reported separately.

* **Cold and miss.** The source can have zero live CSG. CUDA uses `SimulationEngine`, `VirtualGeometryManager`, `VistaManager`, `VistaRenderManager`, fine and coarse pagers, and the mesh arena. DX12 uses `dxcompute::VirtualGeometryManager`, `refineVista`, `Residency`, `Density` and the existing compute mesh packet. Vista bootstraps the roots. PageID feedback refines observed families. A cut invalidates previous observations. Ancestors are expanded before admission. Only a current visibility observation changes temperature.
* **Authoring.** The legacy offline voxelizer streams immutable sectors. An explicit lossy top projection samples the composed scene into local height patches. The importer validates all finite raw values and byte length, then resamples bounded windows. Raycasts traverse fine cells and intersect Marching Cubes triangles from privately sampled composition. The worker subdivides viewport rays at world-space spacing and rejects gaps. Device kernels apply the brush. Host work includes file I/O, ray intersection, dirty-key sets and bottom-up filtering on both paths. No device failure retries scalar arithmetic.
* **Publication.** A stroke has one commit across dabs. The current fine writes are visible inside the transaction. Height smoothing retains original edges and voxel smoothing spills the sweep before installation. Each distinct ancestor is rebuilt once. The journal appends payloads, checksums and a commit marker, flushes durable media and swaps a copy-on-write index root. Undo and redo append independent markers. Both old and new spans get stamps, including removals. The local revision sums independent maxima over relevant VXD and terrain neighbors.
* **Reconciliation.** A generation change retests occupancy for stationary Vista coverage. It cannot grant an edited key a slot. The scheduler checks visibility and revisions again on staged work. A pending read defers work. Corruption fails the read. A missing contribution is identity. A known-empty mesh is distinct from an outstanding bake. GPU fences and CUDA events protect staging reuse. A clean render eviction has no writeback.
* **Restart.** The scene manifest selects immutable `<stem>.layers/<id>/` files by name, length and checksum. The provider clones working journals under `%LOCALAPPDATA%/ISOLITH/Recovery/<id>`. Clean or successfully saved sessions can be reclaimed. Failed saves and unsaved journals remain there. Recovery of an unsaved journal is manual. A normal open uses the saved manifest. No source raw file is required. Existing VXD and frozen layers keep their formats. Bad manifests fail closed. Legacy heightmap URI/canvas data remains legacy data, without automatic promotion or reconstruction. The old Mountain session remains a separate legacy test route.

## Geometry and data conventions

Each store is scene-local. A height descriptor identifies layer, cascade and XZ, with an inclusive vertical cell span. Use distinct layer IDs for stacked patches at identical XZ. A voxel descriptor identifies one signed XYZ brick at a cascade. The grid pitch is X extent divided by `32 * gridX` on all axes. World samples are at `origin + pitch * 2^lod * (32 * key + local)`. The adjacent positive owner supplies sample 32. Negative parent keys use floor division. Out-of-grid support is absent. Grid extents and authored bounds can differ.

A height page contains 1,024 binary32 world heights in XZ order. The hole sentinel is `-FLT_MAX`. Solid lies below the height within authored support. An internal Y boundary never clips it. The transition uses clamped byte density `127.5 - (y - height) * 127 / (2 * step)`. A voxel brick stores 32,768 XZY density bytes followed by a byte mask of the same size. Zero mask leaves the prior sample alone. Legacy procedural, frozen and VXD composition precedes terrain sorted by order, layer and kind. Union takes max, subtraction takes min with the complemented sample, intersection takes min, masked use replaces only marked samples. Unsupported samples are identity even for intersection. Explicit replacement is required for importing into a layer.

Filtered world levels 1 through 10 are separate from intra-brick mips. Height filtering averages valid 2 by 2 children with conservative descendant bounds. Voxel filtering averages the composed 2 by 2 by 2 neighborhood and propagates masks locally. Uniform interiors require four complete uncontested height owners. The VTA1 journal uses 96-byte little-endian records, payload and header checksums, operation digest, grid binding and sequence. Word 19 marks complete coverage. Older zero flags conservatively disable the optimization. A torn final transaction rolls back to its preceding complete marker. Corrupt pages are never substituted with regenerated density.

## Operating the editor

Launch `LaunchCanyon.cmd` from either package for the editable example, or `LaunchEditor.cmd` for Foundry. In the dual package pass `--backend cuda` or `--backend dx12` to force a path. Automatic mode may retry a failed CUDA startup. An application, asset or script error after startup returns failure. The DX12-only package contains no CUDA executable or PTX.

Open **Sculpt** in the viewport. In **Gaea import**, browse to the source, set dimensions, format, byte order, X/Z orientation and extents, mapping, layer ID and operation. Confirm replacement and import. To preserve Canyon proportions use 8192 square float32 little-endian, origin (−2500, −2500), width and depth 5000 m, bottom and offset 0, scale 2600 m. The reference scene uses 256 by 134 by 256 chunks. Endpoint mode maps u to u(N−1), center mode to uN−0.5 clamped to valid samples. Bilinear is the default. Observed min and max never renormalize input.

**Brushes** offers Raise, Lower, Smooth, Flatten, Level, Noise, Terrace and Stamp for heights. Voxel tools are Add, Subtract, Smooth, Flatten, Inflate, Deflate, Noise and Stamp. Select height ID 1 or a separate voxel ID 2 ordered above it. Drag on a hit, Ctrl to invert, Shift to smooth, Esc to cancel. Release commits the stroke. Terrain history is separate from entity undo. Preset updates last for the session. Save the scene to publish a portable snapshot and keep its matching layers directory beside it.

## Budgets and pressure

These are separate counters and configured limits. They cannot be added to estimate peak process memory. Host metadata estimates omit container spare capacity, allocator overhead, temporary copy-on-write versions and driver accounting.

| Owner | Bytes and lifetime |
|---|---|
| Render DX12 | 1,536 density slots of 33³ 32-bit samples, 220,796,928 B. The per-batch terrain staging limit is 16 MiB. Upload resources rotate with retired frames. Mesh cache is a separate scene setting. |
| Render CUDA | Fine and coarse pagers each stage up to 32 contributors of 65,536 B, 2 MiB device plus 2 MiB pinned per initialized ring. The cold test checks zero virtual staging allocation before demand. The existing density and mesh pools are separate. |
| Authoring DX12 | Brush upload 229,376 B, UAV 32,768 B, readback 32,768 B. A private query uses 143,748 B each for scratch and readback plus source staging. Its compute queue waits on a private fence. |
| Authoring CUDA | Brush stream uses 262,144 B device plus 262,144 B pinned. Separate private sampling, codec and offline scratch have their own lifetimes. Canonicalizing offline compressed records uses at most 8 KiB per list in host scratch. |
| Transient | Raw window of 257 blocks of 16 KiB plus tags and tile scratch, reported 4,229,128 B for Canyon. Scoped to one job. Large-stroke reported scratch 16,896 B height and 659,648 B voxel. These counters exclude the tracking sets, disk spill and driver allocations. |
| Host payload | 16 MiB decoded LRU, 64 queued locations, up to 16 simultaneous contributors per spatial key. Preview cache up to 64 fine bricks (2 MiB). 8,192 viewport rays and 65,536 dabs per interactive stroke. Refuse or defer over-budget work. |
| Metadata | Sparse index in 1,024 copy-on-write shards. Up to 1,048,576 pages and columns, 2,097,152 revision stamps, 1,048,576 changes per commit, 32 history entries bounded by a retained change count. Host memory is OS-pageable. There is no separate application-managed disk paging tier for index shards. |
| Journal and disk | Canyon publication 366,309,632 B for 87,383 put records and a marker. Edited snapshot 375,268,416 B including history. Large-stroke test 427,368,672 B. The journal is append-only. Copies for the live session and immutable saves each need additional space. VTA has no automatic history compactor. |

The fixed-footprint ramp test uses a two-page RAM cache and one queued read. Each run removes the input, accesses tiles 0,1,2,3,0 and byte-compares every returned float. Peak and steady decoded bytes were both 8,192, five reads and three evictions per run. No decoded payload was installed at import.

| Source side | Scratch B | Metadata estimate B | Journal B | Pages | Queue peak |
|---:|---:|---:|---:|---:|---:|
| 128 | 4,229,128 | 27,080 | 121,664 | 29 | 1 |
| 512 | 4,229,128 | 144,104 | 1,454,720 | 347 | 1 |
| 1,024 | 4,229,128 | 520,568 | 5,743,136 | 1,370 | 1 |
| 8,192 Canyon | 4,229,128 | 32,173,352 | 366,309,632 | 87,383 | separate editor run |

`run/dx.txt` reports a single 4,320-page raise in 726.41 ms and a single 4,320-page voxel flatten in 4,459.78 ms with 1,454 unique ancestors apiece. The latter exceeds both the physical GPU mirror and the RAM tier. Across 321 submissions, 320 L0 evictions, 4,451 RAM evictions, queue peak 8, 42 reads on return and 11,186,208 GPU values checked, the measured RAM peak was 16,777,216 B. The test denied save and journal writes, truncated the final commit, recovered the previous generation and verified undo, process-style reopen, redo, shared samples and a restored ray.

## Reproduction

Run from the root in x64 PowerShell with a VS C++ installation, Windows SDK, CMake, Ninja, Python, the CUDA toolkit and driver, and the D3D12 debug layer. The paired legacy trace inputs are `tests/data/big_scene.trace` and `tests/data/pose.trace`, originally from the developer checkout. They are ignored by Git. Supply `-Traces` if they live elsewhere. Source overrides for the local dependency cache avoid refetching libraries.

```powershell
Set-Location E:/ISOLITH4/main
./tools/validate_wave4.ps1 -DependencyCache D:/Projects/DX12Project/out/build/release/_deps
```

The runner accepts `-Canyon` and `-SkipBuild`. By default it configures both builds, serializes GPU checks, logs independent failures and creates a fresh run directory. It exits unsuccessfully when any gate fails. Each route records its command arguments. To repeat just the builds from a developer shell with dependency fetching available, run

```powershell
cmake --preset release -B out/w4-dx -DVOXEL_ENABLE_CUDA=OFF
cmake --build out/w4-dx --parallel 8 --target VoxelRelease
ctest --test-dir out/w4-dx -V
cmake --preset release -B out/w4-cu -DVOXEL_ENABLE_CUDA=ON
cmake --build out/w4-cu --parallel 8 --target EditorApp CudaAlgoTests deploy_ptx_CudaAlgoTests deploy_hlsl_CudaAlgoTests
$env:DX12_GEOMETRY_TRACE_DIR=(Resolve-Path tests/data).Path
Push-Location out/w4-cu
./CudaAlgoTests.exe
Pop-Location
```

The full runner also stages test assets into the CUDA test working directory. To reproduce the separate legacy benchmark and the camera-switch check, run

```powershell
./tools/validate_dx12.ps1 -Build out/w4-dx -Output out/mountain-check
./out/w4-dx/src/editor/EditorApp.exe --backend dx12 --debug-layer --scene assets/scenes/Foundry.scene --switch-scene assets/scenes/Big.scene --headless-size 960 540 --exit-after-frame 300
```

## Acceptance evidence

### Isolation and independent numerical tests

Both `run/dx.txt` and `run/cuda.txt` contain the 1,537-frame paired test. Each treatment interleaves 308 imports, 308 procedural projections, 307 height strokes, 307 voxel strokes and 307 offline bakes with the same camera as the control. Producers lie outside the outermost Vista and ancestor influence. The fixture uses synthetic visible keys with real scheduling and private GPU work. It checks ordered per-frame decisions, slots, evictions and visibility ages. There is no producer pin interface. A separate visible publication checks refresh in place. The fixture does not establish a deterministic paired full-graphics trace.

| Path | Requests | Grants or fills | Evictions | Temperature updates | All compared deltas |
|---|---:|---:|---:|---:|---:|
| DX12 | 9,401 | 9,401 | 9,372 | 1,537 | 0 |
| CUDA | 3,230 | 3,230 | 2,974 | 1,537 | 0 |

DX12 mean planning was 27.80 µs control and 31.17 µs treatment. CUDA uses different pool sizing and a different route, so the two rows are independent comparisons. DX12 cold device coverage checked 35,937 samples, 1,089 shared face samples and 32,768 private samples with 131,072 upload bytes. CUDA tests include `VirtualTerrainIsColdUntilDemandAndRefreshesInPlace` and `PrivateVirtualTerrainWorkerMatchesEveryCascadeWithoutRenderGrants`.

The density tolerance was one byte and lossless storage required exact bytes at contract time. The cross-device height tolerance of 0.0001 m was chosen before the journal comparison and independent brush reference test, after the first exploratory editor runs. It is not a storage tolerance. For every brush the two device tests compare against a separate scalar journal on an analytic fixture over all eleven levels. Both report maximum error 0.000000953674316 m, zero density byte difference and zero mask changes. This compares the independent arithmetic paths, while hierarchy construction is shared. The file reader in `tools/compare_wave4.py` separately compares the two saved Canyon histories in bounded records.

### Editor, pressure and regressions

* The original file at `C:/Users/Vladislav/Documents/Gaea/Builds/Canyon/002/Height.r32` is 268,435,456 bytes. The build log reports 8192x8192. SHA-256 is `364BCABDCEA37C94D1F082B16EF8E60121D7DEE8F70647133E058EE7EA7BD275`. The two editor runs use a verified copy. The harness withdraws that copy before cross-backend open. The original stays untouched. `assets/mountain.r32` is the distinct 268,500,996-byte 8193x8193 case. It goes through the new import command in `raw8193.log` separately from the legacy Mountain benchmark.
* The imported scene starts with an empty entity list. Proportional samples ranged from 0.12891251 to 0.2247861. At scale 2,600 this maps to about 335.17–584.44 m. DX12 import took 3,808.873 ms and CUDA editor import 3,623.085 ms. These include validation and disk publication. Each produced 65,536 fine pages and 21,847 ancestors. The producer's decoded cache peak at publication was zero. In an earlier run the harness required shutdown at exactly 300 even while the snapshot worker was saving. Both saves finished after 300. The final import routes run 600 frames, retain every script assertion and require the completed save.
* The Canyon script applies seven ridge dabs, cuts a tunnel with 26 dabs, undoes and redoes it, then smooths a four-page seam. The surface hit moved from Y 529.098511 through 538.543213 to 538.492188 m. The upward tunnel hit stayed at Y 516.300171 m after smoothing. The height transactions touched 4 fine and 31 ancestor pages each. The tunnel touched 12 fine and 35 ancestor pages. The saved terrain generation was 6.
* The separate real input trace queues mouse positions in the docked viewport during frames 35–85, presses at 55, drags and releases at 68. See `run/dx-input/frame-60.png.ui.png` and `run/cu-input/frame-60.png.ui.png` for the brush cursor, normal and dock. `run/*-input.log` records each event. Each `*-brushes.log` exercises all 16 tools and undo via the editor command API. These are separate checks. Only the default Raise gesture was replayed through the dock, so there is no claim of clicking every palette item or testing all DPI settings.
* Cold DX12 in `run/dx-stationary.log` began with 744 Vista roots, 173 dependencies, no PageIDs and 744 uncovered units. By frame 30 there were 114 IDs, 16 splits, 53 fallbacks and zero uncovered. L0 draws appeared by frame 60. The two teleports occurred at 180 and 360. Removal at 540 gave zero demand and zero resident pages at 630. The miss, undo and hit after restoration succeeded. Frame 960 had 1,049 resident, 8 new, zero fallback and zero uncovered. The 960-frame route includes the cold interval and scene changes. Stationary feedback can still cause cache churn.
* A pre-Wave 4 report suggested a mesh-budget mismatch. Instrumented baseline `baseline-switch.log` shows Foundry requested and effective 768 MiB at frame 30, Big requested and effective 1,024 MiB at frame 40. The final replay agrees. The small instrumentation diff is `switch-probe.patch`. The route uses the real asynchronous scene open.
* The forced DX12 Foundry comparison uses 300 frames at 960 by 540 without the debug layer. `reference.log` at the instrumented baseline measured 19.88 ms mean and 20.14 ms peak with 351 fills and 330 evictions. The earlier prebuilt baseline measured 19.84 and 41.95 ms. The final integrated run in `run/smoke/foundry.log` measured 19.91 and 20.25 ms with 780 fills and 731 evictions. Feedback substantially increased work and changed the final mesh. The similar wall times on this paced route do not establish equal GPU cost.

### Pre-existing and unresolved failures

The local baseline's targeted CUDA run in `baseline-cuda.log` reproduced the two halo-count failures, two asynchronous mesh timing failures and an intermittent offline compressed-sector equality failure. The original checkout's `out/verification-ad7d176/REPORT.md` independently records both volumetric benchmark failures and earlier Mountain route differences. These results remain part of the gates. No assertion was weakened.

| Final CUDA failure | Measured result |
|---|---|
| VirtualGeometryBakeTest.InvalidationTouchesTheSevenNegativeNeighbours | 30 halo chunks, expected 7 |
| VirtualGeometryBakeTest.HaloIsClippedAtTheGridBoundary | 9 halo chunks, expected 0 |
| VirtualGeometryBakeTest.TheBatchIsFinishedWhenTheTickReturns | 0 published in that tick, expected positive |
| StarvedScratchTest.AReBakeTheScratchRefusesLeavesTheOldGeometryStanding | Refusal count stayed 249 on the second pass |
| VolumetricBenchmarkTest.SolidChunks | 14,680,064 mismatches, expected 0 |
| VolumetricBenchmarkTest.HeightmapTerrain | 619,457 mismatches, expected 0 |

The final CUDA suite ran 1,133 tests with 1,127 passes and six failures. Five pre-existing disabled TerrainCanvas tests stayed disabled and are excluded from pass counts. Canonicalizing the two unordered CUDA append lists on offline compressed readback made the sidecar check pass in this run. The older failure log truncated the differing bytes, so it cannot prove this was the only cause.

The legacy DX12 Mountain forced/automatic comparison failed at the original 1,920 by 1,080 and 900 frames. Frame 30 already differed in fallback count (42 versus 44). PNG hashes differed at 240 and 540, and matched at 900. See `run/mountain.txt` and both `run/mountain/` subdirectories. The earlier baseline report had matching 540 and 900 captures. The additional 540 difference remains open. This test is distinct from the passing Foundry comparison.

### Runtime comparison

| Measurement | DX12 Compute | Native CUDA |
|---|---:|---:|
| Editor import, ms | 3,808.873 | 3,623.085 |
| Ridge transaction, ms | 154.551 | 156.483 |
| Tunnel transaction, ms | 110.750 | 82.056 |
| Seam smooth, ms | 4.665 | 4.566 |
| Docked Raise, release to worker completion observed, ms | 883.97 | 859.90 |
| Stationary cold uncovered at first report | 744 | 724 |
| First sampled zero-gap coverage | by frame 30 | by frame 120 |

These are single observations. Interactive latency includes private picking, subdividing the input path, device work and publication. It varied materially between trials. The 300-frame DX12 input run measured 22.07 ms mean and 266.77 ms peak with 1,592 fills and 543 evictions. CUDA stationary reporting showed 344 draws by the second sample. The return teleport temporarily showed 324 holes and recovered at the next report. Removing the only terrain returned zero roots. Undo restored 344 draws with zero holes. A plug is a parent used for pending refinement. Zero reported gaps does not prove pixel-perfect seams.

The 8,192-page second stress fixture spans 128 by 1 by 64 base chunks. Each backend issued one height Raise followed by one voxel Flatten with 2,734 distinct parents per stroke. Undo and redo, source withdrawal, save, exit and restart on the opposite backend test the same authored result. The overhang test builds a connected horizontal ledge above Canyon. From a point in the gap the upward hit was Y 547.000916 and the downward hit Y 529.098511. The incoming ray from above hit Y 552.997864. A first supplemental harness invoked PowerShell Select-String with an ambiguous positional argument. See the initial `run/pressure.txt` for that harness failure. The corrected test uses explicit path and pattern arguments. The runner now invokes this extra test and the binary32 oracle. Both were executed separately after the main run. The updated runner also redirects subsequent test recovery journals under the new evidence directory.

### Test ledger

| Result | Check | Evidence |
|---|---|---|
| PASS | Both Release variants and deployment targets | `run/build-dx.log`, `run/build-cu.log`, `run/cache-*.txt` |
| PASS | CUDA-free CTest, 4/4 groups including 392 host tests and GPU validation in 42.15 s | `run/dx.txt` |
| PASS | Both paired 1,537-frame isolation checks and positive visible refresh | `run/dx.txt`, `run/cuda.txt` |
| PASS | Stacked local layers, negative keys, height crossing, seams, masks, filtered ancestors, cancellation, corrupt payload and journal tail | TerrainStoreTest, TerrainHeightTest, TerrainImportTest, VirtualVoxelStroke in `run/dx.txt` |
| PASS | Cold GPU compositions, 16-tool scalar reference at 11 levels, clipped support and fault handling | `run/dx.txt`, `run/cuda.txt` |
| PASS | Bounded growth, large DX12 strokes, denied commit, cache eviction and disk reload | NativeTerrainIsolation in `run/dx.txt` |
| PASS | Original Canyon and separate 8193 R32 | `run/dx-import.log`, `run/cu-import.log`, `run/raw8193.log`, `run/source.txt` |
| PASS | Unedited journals identical by SHA-256, 262,149 exact binary32 checks against raw endpoints and 2 by 2 reference filtering across 87,383 pages | `run/import-oracle.txt` |
| PASS | Canyon ridge, tunnel, seam, sculpt history and cross-backend reload after input withdrawal | `run/*-sculpt.log`, `run/*-reload.log` |
| PASS | 87,600 edited put records, 33 differing records, 209 differing heights, maximum 0.00006103515625 m, exact voxel density and masks | `run/parity.txt` |
| PASS | Editor brush API, actual docked drag, screenshots | `run/*-brushes.log`, `run/*-input.log`, `run/*-input/frame-60.png.ui.png` |
| PASS | Cold camera, teleports, stationary removal, restoration and feedback disabled | `run/*-stationary.log`, `run/*-vista.log` |
| PASS | Forced and automatic Foundry match across five captures, Wave 3.1 independent samples and exact final PNG on reload, Foundry to Big budget | `run/procedural.txt`, `run/wave31.txt`, `run/switch.log` |
| PASS | Packaged CUDA and automatic CUDA-free DX12 reload and ray checks | `run/portable-*.log`, `run/portable-*-backend.txt`, `run/packages.txt` |
| PASS | 20 repeated compressed offline publication tests and launcher rejection of an invalid command without fallback | `run/smoke/sidecar-20.log`, `run/smoke/reject-backend.txt`, `run/smoke/reject.log` |
| PASS | Packaged overhang, 8,192-page strokes, cross-restart and parity | `run/delivery-pressure.txt`, `run/pressure-20261225-224958/` |
| FAIL | Legacy DX12 Mountain forced/automatic equivalence | `run/mountain.txt` |
| FAIL | Full CUDA regression suite including benchmarks | `run/cuda.xml`, `run/cuda.txt` |
| UNVERIFIED | Every brush button through real mouse input, focus loss and multi-DPI drag matrix | The two real viewport traces exercise Raise only |
| UNVERIFIED | Full graphical paired capture under adversarial off-screen production, exhaustive per-pixel LOD transitions and simultaneous device loss with disk failure | Per-frame isolation uses synthetic visibility. Graphics and storage injection were separate runs |

### Limits and gates

Terrain patches are grid-aligned. The importer supports placement, dimensions, transpose and flips. Terrain is ordered after the legacy base. There is no arbitrary transform or freely interleaved legacy/terrain layer stack. Projection copies the top of the composition. It cannot isolate one procedural node. The interactive ray evaluates finest composed triangles and can diverge from a coarse fallback mesh during streaming. The host index remains sparse but grows with authored coverage. Its explicit limits, growing journal, cold convergence gaps, sampled coverage telemetry and input latency are important constraints on larger projects.

The delivery stress replay used the copies at `D:/Projects/DX12Project/artifacts/ISOLITH/Wave4/`. DX12 took 1,782.121 ms for Raise and 11,812.396 ms for Flatten. CUDA took 1,590.575 and 11,531.687 ms. The two 808,699,296-byte journals compared with zero differing payloads in 32,778 records. The 2 by 2 constant source was withdrawn before the opposite executable reopened the result. To replay against that delivery, run

```powershell
./tools/validate_wave4_pressure.ps1 -Run artifacts/ISOLITH/Wave4/run-20261225-223933 -PackageRoot D:/Projects/DX12Project/artifacts/ISOLITH/Wave4
```

| Gate | Verdict | Reason |
|---|---|---|
| Architecture and isolation | **GO** | Both paired schedules had zero differences. Cold Vista, feedback, visible refresh, disposal, spill, journal recovery and pressure checks passed. This approves the ownership split. |
| DX12 development | **NO-GO** | Native terrain tests and Foundry passed. The retained Mountain equivalence gate failed. |
| Native CUDA | **NO-GO** | Real execution and terrain-specific checks passed. Six regression failures remain. |
| Dual-backend release | **NO-GO** | Both implementations ran on the device. Regression gates remain open, so the packages are evaluation builds. |

Keep `wave4/integration` recoverable and leave local `develop` at the audited tip. The generated editor packages contain the saved scene and its journal, compiled runtime, shaders, redistribution DLLs and a checked file manifest at `config/wave4.json`. The user’s Gaea source is not packaged. No tag or push was made.
