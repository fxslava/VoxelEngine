# Wave 3 · Authoring and render residency

**Historical Wave 3 baseline.** See the [Wave 3.1 assessment](wave3.1.md) for current status. The native DX12 device and shared host checks below pass. CUDA device execution, concurrent compressed voxelization and full visual transition checks are open. The [governing rules](../ARCHITECTURE_ROADMAP.md) apply even where a device test is still outstanding.

## Before · b6d18c6

```mermaid
flowchart LR
    Camera --> Planner --> Pages[Render pool and page tables]
    Probe -->|fault| Pages
    Brush -->|pager, materialize or stamp| Pages
    Rock[CSG placement] -->|topology or writes| Pages
    Offline[Offline voxelization] --> Layers[Layer registry]
    Layers -->|eager decode allocation and table stamps| Pages
    Pages -->|encode| Storage
    Storage -->|sector and sibling fills| Pages
    Pages --> Mesh
    Scene[DX12 scene change] -->|retire affected slots| Ledger[DX12 ledger]
    Ledger --> Mesh
```

These edges represent capabilities across modes. Some required the unpaged path or a diagnostic call. The old Forced flag itself was ignored. The underlying fault, topology, victim and mutation paths were the problem.

## After · ownership and ordering

```mermaid
flowchart TB
    Input[Ordered brush commands] --> A[Private authoring GPU LRU and scratch]
    A -->|fenced readback and filter| P[Scene edit provider in RAM]
    P -->|async journal| D[edits.vxd]
    D -->|async fault| P
    P -->|exact read| A
    B[Procedural scene and immutable layer files] -->|base on verified miss| A
    O[Private offline worker and codec] -->|complete sidecar| B
    C[Camera coverage and PageID] --> V[1. Visible units and dependencies]
    V --> Q[2. Match budget and eligible victims]
    Q --> R[3. Fill and flip render tables]
    R --> M[4. Mesh and publish behind fence]
    P -->|version and requested samples| R
    B -->|requested samples| R
    P -.->|content metadata only| I[Staleness and occupancy]
    B -.-> I
    V -->|query inside coverage| I
```

The two GPU owners have separate execution, scratch and staging. The renderer never needs a brush handle. The brush never needs a render address. A source may change what is inside camera coverage. Publication alone has no route into the admission queue. Visibility-derived parents and halos can be protected without being heated. Coverage and direct camera observations are distinct.

## Audit index and integration findings

The five linked inventories identify incoming source locations, active and dormant paths, resolutions and open risks. Three parallel investigators used five isolated worktrees. Integration and the native authoring implementation were performed on develop.

| Domain | Source-level inventory | Result |
| --- | --- | --- |
| Requests, pools, table flips, victim order and visibility | [Pager](wave3-pager.md) | Removed Forced, sibling grants and writer-driven release. The camera owns temperature. |
| Brush, rock modifiers, lifecycle and generation | [Brush](wave3-brush.md) | Private CUDA evaluator, decoder, scratch and LRU. Replaced placement writes with source changes. |
| Offline production, sidecars, persistence and streaming | [Storage](wave3-store.md) | Private file construction and late publication. Stale reads and superseded jobs cannot install old content. |
| Invalidation, remesh, boundaries, coarse addressing and probes | [Geometry](wave3-mesh.md) | Refresh only on demand. Check exact sampled keys and retain the prior run through replacement. |
| CUDA and DX12 resource lifetime and synchronization | [Backend](wave3-backend.md) | Isolated command resources. Remaining waits and device risks are listed below. |

Additional findings from integration use baseline line numbers.

| Incoming location | Exposure | Resolution or remaining gate |
| --- | --- | --- |
| `src/compute/svo/voxelizer.cpp:86-248` | Disabled heightmap path still contained synchronous readbacks, render allocation and page mutation. | Removed the implementation and scratch. The disabled entry point still refuses import. |
| `src/editor/editorVoxelWorld.cpp:2265-2286,2352-2425` and `svoLayerTopology.cpp:52-125` | Scene load and completed bakes stamped the render page tables. Source deletion could race completion. | Check the submitted source signature, publish a private completed layer, invalidate occupancy and leave allocation to visibility. Legacy stamp helper is linked only in test fixtures. Incoming grid determines file validation. |
| `src/compute/simulationEngine.cpp:642-690` and `voxelRenderManager.cpp:434-449` | Replacing a pool could strand the old page owners. Rebuilding geometry could lose pager bindings. | Retire dependent resources before replacing the grid. Rebind the ledger, both pagers, streaming window, sampling and geometry. Preserve pipeline-facing object identities. Requires CUDA resize stress. |
| `src/editor/editorApp.cpp:461-480` and `src/editor/editorVoxelWorld.cpp` terrain canvas route | Disabled heightfield route provided no usable independent 3D brush. | Add and subtract use a screen ray on the camera pivot plane. This placement choice avoids depth-buffer reads. It is not a surface raycast. |
| `src/dxcompute/residency.h:31-35,66,104-117` and `virtualGeometry.cpp:57-72,122-158` | Content changes could drop unrelated cold slots and cause reallocations. | Keep slot and age, re-evaluate occupancy in the current camera sweep, refresh up to eight already-needed slots alongside up to 24 admissions. Only the chosen drawable keys update temperature. |
| `src/compute/svo/voxelLayer.cpp:41-52`, `src/dxcompute/density.cpp` and `src/kernels/csg_eval.cu` | Eager allocation, missing override resolution and coarse point sampling. | Lazy camera-side decode. Exact cascade overrides and positive halo snapshots on DX12. Four world-space taps approximate coarse CSG filtering. |
| `src/editor/editorScene.cpp` scene lifecycle | No independent mutable density sidecar across save or scene swaps. | Scene-scoped shared provider. Session journal isolated from saved files. Save As emits a compact snapshot. Detached readers retain their source lifetime. |

## Storage and backpressure

- [VoxelDataProvider](../src/compute/svo/voxelDataProvider.h) is the authoritative mutable layer for both backends. Keys are signed integer coordinates at the named LOD. Existing CSG and voxelized layer files supply the base on a confirmed miss. A pending or failed read cannot generate air. Each committed override is one dense 32 KiB page.
- A transaction compares the revisions of one fine page and its ten ancestors. It replaces the corresponding octant with 2×2×2 averages and preserves the other octants. A conflict retries the cursor. Overlapping dabs execute in order. Visibility never enters that order. Multi-chunk strokes become visible incrementally.
- The provider defaults to 256 RAM pages, 64 queued page credits, one transfer page and at most 1,048,576 indexed keys. Immutable queued versions can outlive a RAM replacement. Queue and index limits are separate. A failed write retains dirty data and stops new commits. The worker validates checksums and commit footers. An incomplete tail is recoverable. A damaged record is an error.
- [CUDA](../src/compute/svo/autonomousBrushManager.cpp) defaults to 256 fine LRU pages, one transaction chain, 128 queued dabs and at most four chunk completions per update. It uses a nonblocking stream. [DX12](../src/dxcompute/authoring.cpp) uses 32 fine slots plus ten ancestor scratch slots, one in-flight transaction, 64 queued dabs and a private compute queue, allocator, command list and fence. Both refuse excess input and retain unpublished work on transient pressure. Cancellation discards uncommitted work according to the backend's stroke boundary.
- The scene stores `<scene>.layers/edits.vxd`. Work journals live under `%TEMP%/VoxelEngine/<UUID>`. The journal uses raw page records. Existing RAW and compressed sector codecs remain with voxelized layer storage. The production offline path streams sector payloads into a private file and limits the sector index. Test-only in-memory sinks have separate limits.
- A full page override freezes its composed base. Later procedural changes underneath it do not automatically rebase the page. A changed grid needs an explicit migration policy for old edits. No resampling policy was inferred.

## Validation

See [measured output](wave3-validation.txt). The tests use deterministic inputs and compare state, never elapsed-time thresholds for correctness.

| Comparison | Each run | Delta attributable to offscreen edits |
| --- | --- | --- |
| Shared vista, planner and three-slot pool, 48 moving frames | 48 allocations, 45 ordinary evictions, 48 temperature updates. Compared each requested key, page, victim and counter. | 0 requests, 0 allocations, 0 evictions, 0 temperature updates |
| DX12 ledger, 180 moving frames under dirty notifications | 10,667 requests, 4,320 fills, 4,236 retirements, 1,249 temperature updates | 0 for each counter |
| DX12 ledger with real GPU brush and disk pressure, 1,537 frames | 9,401 requests, 9,401 fills, 9,372 retirements, 1,537 temperature updates | 0 for each counter, 0 offscreen refreshes |

The last comparison interleaves two copies of the production residency planner with a real brush queue. Only the treatment consults the live source revisions. Both camera paths follow the same coordinates in a disjoint LOD10 region. The test compares every retained slot and last-visible frame plus per-LOD totals. It exercises CPU residency decisions during GPU edits. It does not submit two full graphics frames. The stricter per-frame equality and zero extra retirements are the evidence for zero forced evictions in these traces.

- [Shared planner](../tests/suites/test_page_residency_planner.cpp) revisits an edited location and reads the last committed version. [Native ledger](../tests/suites/test_dx12_residency.cpp) covers visible and partially visible changes, disappearing keys, halo staleness and parent protection.
- [Native GPU](../tests/test_dx12_density.cpp) overlaps a read with brush execution, edits across a RAW and procedural seam twice, cancels an in-flight command, saves and reopens. The shader matched all 360,448 interior bytes of the reloaded eleven-level chain. The test also checks the seam against an independently expected value of 167, all seven positive halo regions and return after GPU and RAM eviction. The chain comparison checks replay fidelity. The [provider tests](../tests/suites/test_voxel_data_provider.cpp) independently check filtering, every octant, conflicts, failed writes, shutdown, snapshots and racing readers.
- [Offline CUDA](../tests/suites/test_offline_voxelizer.cpp) exercises camera demand during a private voxelization, cancellation, both storage modes and lazy unpack allocation. [CUDA brush](../tests/suites/test_editor_rock_world.cpp) covers procedural and stored composition. These tests were syntax checked and await device execution.
- Per-owner telemetry is available from `Authoring::stats`, `AutonomousBrushManager::stats`, `VoxelDataProvider::stats`, `Residency::counters`, the shared pool and coordinator, and each CUDA pager's upload statistics. Editor logs carry bytes, resident and dirty counts, queue depths, transfers, write time and render measurements. Render dirty counts represent stale mirrors. Only authoring has dirty write-back. Reported pool and staging sizes exclude driver allocations, shader pipelines and evaluator scratch unless separately stated.

### Measurements on Intel UHD Graphics 630

The final Release run passed 344 host tests and both GPU executables in 90.13 s. The D3D12 debug layer reported no errors. The GPU mesh test matched all 256 Marching Cubes cases. NVCC 13.3.33 and ptxas produced device binaries for both changed kernels using the compiler compatibility overrides recorded in the evidence. MSVC syntax checks covered 23 CUDA-side host and test files. No CUDA application was linked or run.

| Trial | Result |
| --- | --- |
| 1,537 moving camera decisions, paired | Mean CPU planning 65.97 us for control and 99.20 us including revision probes. The difference was 33.23 us per decision in this run. |
| 1,538 private GPU commits with 12 RAM slots | 1,506 GPU evictions, 3,080 RAM evictions, 360,448 bytes read from disk, queue peak 11 of 11. The worker wrote 554,369,024 payload bytes in 14.358 s of write work, or 36.82 MiB/s. |
| DX12 memory | 6,037,416 bytes of authoring density, 1,941,676 bytes of authoring readback and CPU results, 220,796,928 bytes of render density. |
| Foundry control, 150 frames | 18.74 ms mean, 46.37 ms peak, 105 fills, zero refreshes. |
| Same route with procedural move at frame 46 and undo at frame 86 | 19.73 ms mean, 53.90 ms peak, 105 fills, 58 refreshes. Both ended with 105 resident pages, zero broken chains, zero uncovered units, 403,956 drawn vertices and hash fa3a81bf. |

The editor comparison covers visible procedural edits. The observed mean difference of 0.99 ms comes from one pair of runs and includes ordinary scheduling variance. The private brush measurements come from the separate pressure test.

### Reproduce

From a Visual Studio x64 developer prompt at the repository root, with the dependencies available to the release preset, run

```powershell
cmake --preset release -B out/build/wave3 -DVOXEL_ENABLE_CUDA=OFF
cmake --build out/build/wave3 --parallel 4 --target VoxelRelease
ctest --test-dir out/build/wave3 -V --output-on-failure
& .\out\build\wave3\src\editor\EditorApp.exe --backend dx12 --scene assets/scenes/Foundry.scene --debug-layer --headless-size 960 540 --exit-after-frame 150 --exercise-edits
```

For the control, omit `--exercise-edits`. The measured build additionally supplied `-C out/deps.cmake` for pre-existing local FetchContent sources. The GPU tests require a D3D12 device. A skip is insufficient for sign-off.

## Original release gate before Wave 3.1

1. **CUDA execution remains unverified.** Run the CUDA-enabled build, full CTest suite, cross-grid scene replacements, queue saturation and real PageID feedback on NVIDIA hardware. Require zero unauthorized grants, matching density on all LODs, correct partial coverage and no stale GPU accesses. Offline code generation and host parsing do not establish device behavior.
2. **Layer parity remains incomplete.** The DX12 interactive editor accepts procedural scenes and the edit journal. The native file-based density path also reads RAW layers. Compressed CUDA layer decoding and the full offline voxelization UI are unavailable in native DX12. The compressed camera window currently resolves one matching source per sector. Overlapping compressed sources require further work.
3. **Latency remains a gate.** Legacy CUDA teardown, grid and world changes, diagnostics, batch estimates and saturated staging rings may wait. Explicit CUDA scene save and load still contain synchronous work. Full interactive frame latency under continuous brush and simultaneous voxelization has not been measured. No unsupported performance guarantee is inferred from ledger timings.
4. **Failure and quality limits.** A save spans scene JSON, layer files and the journal without a common atomic transaction. Journal size grows between snapshots, and nonempty working journals are retained for recovery. Simultaneous failure of both the journal and emergency snapshot during final destruction is fatal. Thin features, coarse seams and transient mixed-stroke geometry need visual checks. Smooth and material painting are unsupported. The visible tool exposes add and subtract. CUDA also has a plane-flatten operation.
