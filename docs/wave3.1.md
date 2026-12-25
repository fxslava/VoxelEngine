# Wave 3.1 release assessment

Measured on 25 December 2026 against the Wave 3 baseline `72e3aae`. This supersedes the [original gate and inventory](wave3.md#original-release-gate-before-wave-31) and follows the [governing rules](../ARCHITECTURE_ROADMAP.md). See the [measured output](wave3.1-validation.txt).

**GO for the tested DX12 development path. NO-GO for a dual-backend release.** The CUDA editor, test executable and kernels build. No NVIDIA driver or device was present. A prior diagnostic DX12 build also produced one incorrect stroke result. Seven consecutive integrated trials passed the independent journal check. Retain the independent sample check and investigate any recurrence before production sign-off.

## Gate review

| Wave 3 issue | Integrated change | Verification and remaining exposure |
| --- | --- | --- |
| CUDA execution and build | The complete editor and test targets link, including the deferred estimates and the private authoring kernels. | 821 tests passed and 298 skipped in the CUDA-enabled binary. Five disabled tests and benchmarks were outside that run. No claim of CUDA execution. |
| One compressed source per sector | [Window source selection](../src/compute/streaming/windowLayerSource.h) admits only an unambiguous compressed union to the fast path. Both pagers and the streamer route overlaps, RAW and other blend modes through exact composition. | Host overlap and ordering checks pass. The actual CUDA decode and event dependencies need device comparison. |
| Missing native layer and bake support | [Portable codec](../src/compute/streaming/portableVoxelDecoder.cpp), [immutable layer reads](../src/dxcompute/rawLayer.cpp), [ordered staging](../src/dxcompute/density.cpp) and [offline evaluation](../src/dxcompute/offlineBake.cpp) support RAW, CUDA v2 compressed containers, RAW bypass and concurrent native baking. [Editor publication](../src/editor/dx12EditorWorld.cpp) rejects cancellation, scene changes and stale signatures. | The Intel GPU matched 360,448 procedural reference samples, including all 11 cascades. A compressed subtract layer cuts both copies of a shared edge. A real 56-page Foundry bake ran during rendering and editing. Actual NVIDIA-produced streams still need cross-device replay. |
| Latency and stale work | [Mesh audit](wave3-mesh.md) covers deferred estimates, stale victim and halo checks, per-LOD refresh, busy rings and stream events. The [editor](../src/editor/editorApp.cpp) captures immutable sources and defers saves until ready. The owner no longer reads back legacy terrain rows on save. Existing terrain deltas round-trip through the registry. | Bounded staging and late-estimate host tests pass. Pending estimates cost at least one tick. Explicit diagnostic, configuration, scene lifecycle and shutdown barriers remain. The scene thread still serializes its JSON snapshot. |
| Independent files, growing journal, fatal failure | [Scene transactions](../src/editor/editorScene.cpp) publish a flushed manifest after checking its immutable layer set and journal. [Provider](../src/compute/svo/voxelDataProvider.cpp) compacts above two live payload sets plus 32 pages of slack, applies admission pressure and retains dirty data on failed recovery. | Grid binding, legacy adoption, corruption, blocked replacement, failed replacement, stale open, cancellation and dual-media recovery tests pass. See [storage audit](wave3-store.md) for failure semantics. |
| Brush parity and boundaries | [DX12 authoring](../src/dxcompute/authoring.cpp) and [CUDA authoring](../src/compute/svo/autonomousBrushManager.cpp) implement add, subtract, smooth and flatten. Original faces survive a forward smoothing sweep. Busy or oversized jobs can be refused. | Native seam result 50/25, plane 127, 5,445 procedural face comparisons and all 256 Marching Cubes cases passed. CUDA smoothing has compiled but still needs hardware evidence. |

## Publication boundaries

```mermaid
flowchart LR
    Dab --> Author[Private brush queue and LRU]
    Author -->|one fine page plus filtered ancestors| Provider[Scene provider]
    Provider <-->|versioned async I/O| Journal[Working VXD2]
    Bake[Private bake worker] -->|checked completion| Files[Immutable voxel files]
    Files -->|exact source bytes| Author
    Provider -->|exact source bytes| Author
    Files --> Save[Staged generation]
    Provider --> Save
    Save -->|atomic JSON replacement| Scene[Committed scene]
    Camera --> Plan[Visibility and matching]
    Plan --> Refresh[Funded fill or stale refresh]
    Files -->|read| Refresh
    Provider -->|read| Refresh
    Refresh --> Flip[Table flip]
    Flip --> Mesh[Mesh publication]
```

The previous pathways are in the [before diagram](wave3.md). Each frozen layer has at most 320 decoded CPU pages and 64 pending reads. The native editor accepts up to 16 frozen layers. The scene-open worker validates coarse roots in the ordinary CPU caches where the whole cascade has at most eight cells. This addressed 24 uncovered units on the first cold frame. It creates no render slots or camera observations. Render staging polls, withholds incomplete data and uses ready cover. A private bake owns its compute queue, 16-page buffers, encoder and fence. It shares immutable shader code with the other consumers.

An explicit save can leave older immutable generations on disk while readers use them. There is no cross-session garbage collector. If both storage paths fail, pending recovery remains in process RAM and cannot survive process loss. Each provider has finite limits. The recovery list can grow across separate failed sessions. No durability claim covers the loss of all writable media.

## Measured validation

The native Release suite passed 369 host tests and two debug-layer GPU executables in 76.46 s on Intel UHD Graphics 630. The CUDA-enabled test executable has overlapping host coverage. Do not sum those test counts.

* The [paired pressure test](../tests/test_dx12_density.cpp) stepped two ledgers through 1,537 identical moving camera decisions, checking exact slots and last-visible ticks after every decision. The edited run concurrently exercised a private GPU queue and journal in a disjoint region. Each run recorded 9,401 requests, 9,401 fills, 9,372 evictions and 1,537 temperature updates. **All four deltas were zero.** There were zero off-screen refreshes. Mean planning time was 55.97 and 72.48 microseconds respectively. This comparison uses the real ledger and synthetic visibility. It does not measure CUDA PageID feedback.
* 1,538 private commits caused 1,506 GPU and 3,080 RAM evictions. The peak queue held 11 pages. The worker wrote 554,369,024 payload bytes in 12.592 s of write work (41.99 MiB/s). Returning to the first evicted region read 360,448 bytes. A separate GPU reload comparison matched 360,448 samples across all levels.
* Private native density occupied 7,043,652 bytes plus 2,088,496 bytes of reported staging before an optional smoothing frontier of up to 4 MiB. Render density occupied 220,796,928 bytes. These counts exclude shader objects, driver memory, variable uploads and registry metadata.

| Foundry run, 960 × 540, 300 frames | Mean ms | Peak ms | Fills | Evictions | Uncovered / broken chains / overflow |
| --- | ---: | ---: | ---: | ---: | --- |
| Control | 19.36 | 147.10 | 351 | 330 | 0 / 0 / 0 |
| 38 visible dabs, compressed bake and save | 20.20 | 154.84 | 351 | 330 | 0 / 0 / 0 |
| Cold reload | 19.31 | 138.03 | 351 | 330 | 0 / 0 / 0 |

The measured 0.84 ms mean increase includes frame captures, ordinary scheduling variability and a visible content change. It is not a latency guarantee. Save completed at frame 215. The combined run transferred 60,086,664 authoring bytes and wrote 13,697,024 journal bytes. Both edited and reloaded views drew 1,280,208 vertices at frame 210. Comparing the captured RGBA bytes found 17 of 518,400 pixels with a maximum channel difference of one. The final PNGs matched byte for byte. The sparse center hash is order-dependent and is insufficient to validate density.

### Failures found during integration

* Device-removal breadcrumbs located a DX12 hang inside brush dispatch. The cached fine job now encodes reuse separately from the loop bound and skips base evaluation on complete authoring overrides. The debug path records device removal and unfinished operations. No recurrence in the seven integrated runs. The driver-level cause was not independently isolated.
* One earlier diagnostic build recorded 38 revisions but violated the expected brush bounds at 50 fine samples. The [release replay](../tools/validate_wave31.ps1) now computes independent monotone bounds for all 32,768 samples, including 1,035 with a unique result regardless of initial density. It checks each of 40,960 filtered parent samples, key coordinates, footer and revision. Seven subsequent journals had identical checksum `33764ea6b1378843` and passed. Three of these runs included control and cold replay. The remaining four repeated the combined leg. This establishes repeatability in the measured runs. The earlier mismatch remains unexplained.
* The original seam test expected 254 for a cell outside the cutter. It now compares the untouched cell with its original procedural GPU byte and checks zero on both copies of the cut boundary. The damaged-packet test counted every unrelated packet read. It now counts corrupt completions and permits at most one retry during the 200 ticks spanning the 180-tick cooldown. Shader-dependent tests require deployment targets.

### Reproduce

From a Visual Studio x64 developer prompt at the repository root with the release dependencies available, run

```powershell
cmake --preset release -B out/build/wave3 -DVOXEL_ENABLE_CUDA=OFF
cmake --build out/build/wave3 --parallel 4 --target VoxelRelease
ctest --test-dir out/build/wave3 -V --output-on-failure
./tools/validate_wave31.ps1
```

For the CUDA-enabled checks use a separate build directory and an installed CUDA toolkit.

```powershell
cmake --preset release -B out/build/w31both -DVOXEL_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build out/build/w31both --parallel 3 --target EditorCuda deploy_ptx_EditorCuda deploy_hlsl_EditorCuda deploy_ptx_CudaAlgoTests deploy_hlsl_CudaAlgoTests
Push-Location out/build/w31both
./CudaAlgoTests.exe '--gtest_filter=-*Benchmark*'
Pop-Location
```

The measured builds used local dependency overrides from `out/deps.cmake`. The available NVCC 13.3.33 toolchain required `NVCC_PREPEND_FLAGS=-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` with this VS 18 STL. Twenty PTX files deployed. Offline ptxas produced sm_75 binaries for rock and csg_eval. This compatibility override is a validation caveat. Use a supported compiler pair for release.

## Remaining sign-off

Require NVIDIA runtime results for real PageID and partial visibility, pressured streams and ring reuse, delayed estimate cancellation during camera changes, cross-grid replacement, brush and overlapping compressed layer parity, stale GPU accesses, visual seams and frame cost. A skipped device test provides no evidence. Keep the native journal oracle in repeated driver stress runs. Captured frames and analytic fixtures do not cover every transient thin feature or view.

Material paint is still unsupported. The authoritative format carries one density byte per sample. A material channel would require storage, composition, migration and renderer semantics beyond the residency change. Do not encode material into density. Commits are atomic per fine page and its ancestor chain, so a multi-page stroke can be visible incrementally. Legacy heightmap editing remains disabled.
