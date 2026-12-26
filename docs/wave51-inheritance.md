# Wave 5.1 inheritance audit

The integration source at `af52f4a` contains all three local wave milestones and the primary checkout's committed history. The Wave 3 installer is still a separate product path. Earlier packages, replay inputs, performance numbers and release decisions belong to their original revisions. One unmerged diagnostic experiment had useful missing coverage. The adaptation is recorded below. This report freezes the **pre-integration** comparison, before the Wave 5.1 worktrees diverged.

## Reproduce the inventory

Use Git and Python 3.11+ with full local history. Run from the repository root.

~~~powershell
python -B tools/audit_wave51.py artifacts/lineage.json --evidence
python -B tools/audit_wave51.py artifacts/after.json --target HEAD
git log --oneline --graph --decorate --all --simplify-by-decoration
git diff --stat ad7d176 af52f4a
git diff --numstat ad7d176 af52f4a -- tests
git range-diff 41d925d^! 1ce053c^!
git range-diff 66384fb^! 64fcf5c^!
git diff ed1db3e c6e3f4e
git cherry -v af52f4a claude/amazing-wiles
git cherry -v af52f4a experiment/focused-fermi-density-residency
~~~

The JSON includes full commit IDs, per-file changes, every local and remote-tracking branch, all worktrees, tracked dirty patch IDs, status including untracked paths, and Mountain LFS checks. No fetch. Local refs and worktree contents can change between runs. The optional scan verifies the historical packages that exist locally and records hashes for locally available inputs. Missing evidence produces an absent entry. Expect six ZIPs, two Wave 4 directories and one setup manifest for the inventory below. Digest or member disagreement stops the scan. Use a fresh output filename for each audit.

| First parent path | Commits | Net paths | Insertions | Deletions |
|---|---:|---:|---:|---:|
| develop `ad7d176` → Wave 4 `744de84` | 37 | 102 | 8,109 | 296 |
| Wave 4 → Wave 4.1 `226a1cc` | 18 | 62 | 3,267 | 230 |
| Wave 4.1 → Wave 5 `af52f4a` | 19 | 70 | 4,141 | 408 |
| develop → Wave 5 | 74 | 160 | 15,171 | 588 |

All 74 commits are single-parent. Each starting tip equals the merge base with its successor. At the audit start `develop` and `origin/develop` both pointed to `ad7d176`. There were no named reverts or net path deletions at those boundaries. Under `tests/` the total diff is 4,094 insertions across 31 paths with zero deletions. These checks cannot detect a semantic regression on their own.

## Feature matrix at Wave 5

The entries identify source changes and the checks that distinguish preserved behavior from changed behavior. Historical run results come from the linked reports. This source audit did not execute GPU workloads.

| Area | Origin | Inherited behavior and deliberate changes | Evidence and limits |
|---|---|---|---|
| DX12 compute, portability | Remote-tracking compute waves 1–3 `578ae55`, `ec1b5b0`, `2a3e1dc` | Ancestors. Native DX12 world, compute shaders and independent CUDA editor remain. The launcher retains forced and automatic selection. | `src/editor/dx12EditorWorld.cpp`, `src/shaders/computeDensity.hlsl`, `test_dx12_residency.cpp`. Legacy auto/forced image parity still open. |
| Setup and product assets | `origin/feature/isolith-deployment-wave3` at `7af6277`, merge `d5efb3d` | Root CMake version 0.3.0, branding, `tools/Build-Installer.ps1`, `tools/ISOLITH.iss`, `tools/Test-Deployment.ps1` and `scripts/package_editor.ps1` unchanged through Wave 5. The native executable is staged as VoxelEditor.exe with seed data and per-user settings. | [Deployment report](deployment-wave3.md). The separate `tools/package_wave4.ps1` stages EditorApp.exe with EditorDx12.exe and optional CUDA. Its ZIPs cannot establish installer behavior. |
| DX12 resource safety | 12 develop commits `78b5a2b` through `ad7d176` after deployment | Scene transitions, allocation failures, queue fence propagation, dual-queue retirement, compacted mesh preflight, coarser cover, diagnostic timestamps and reuse after matching submissions inherited. Later work changes pacing and admission. | `src/dxcompute/virtualGeometry.cpp`, `src/rhi/device/d3d12CommandQueue.cpp`, `596935f`, `19a9dfd`. A coarser fallback can preserve coverage while losing detail. |
| Virtual terrain and persistence | Wave 4 `95764e5`, `9d1d6cc`, `a6a079b`, `14ced55`, `6fbfd84` | Store, streaming import, scene links, journal and recovery retained. Wave 4.1 adds reversible previews and regional revisions. Wave 5 bounds immutable preview staging and persists final page versions. | `terrainStore.cpp`, `terrainImport.cpp`, `test_terrain_store.cpp`, `test_terrain_import.cpp`. Generated sidecars required. |
| Heightfield and Voxel | Wave 4 `58ae8a8`, `90690ba`, `1c673a7`, `d534c3b`, `894e172` | CPU authoring, CUDA and native DX12 dispatch, brush ray and transaction contracts retained. Wave 4.1 adds worker previews. Wave 5 reuses unmasked voxel input and latches each active sample before planning. | `terrainHeight.cpp`, `terrainVoxel.cpp`, `terrainDispatch.cpp`, `test_terrain_isolation.cpp`. Preview publication and visibility have different deadlines. |
| Vista and occupancy | Wave 4 `4fd23f3` through `6ee09cc` | Wave 4.1 adds adaptive projected error, hysteresis, covered-victim ordering and preflight. Wave 5 shares split selection, dependency planning and the 24 mesh admissions cap, heats selected CUDA draws and retires cold leaves. | `adaptiveResidency.h`, `virtualGeometryFrame.cpp`, `test_vista_render_manager.cpp`, `test_wave5_parity.cpp`. Shared replay passes. Live input, governors and representations still diverge. |
| Retained refresh | Wave 4.1 `423877b`, `3386c12`, `68a77ab`, `1fa928a` | Both managers gate publication, preserve retained bindings and check revisions. Wave 5 carries an immutable refresh frame through estimation and protects camera halos. | `virtualGeometryManager.cpp`, `src/dxcompute/residency.h`, `test_virtual_geometry_frame.cpp`. Root divergence during a live stroke still needs separate verification. |
| Migration | Wave 4.1 `d23505e`, `0048403` | Legacy Mountain and independently migrated 11-level MountainVirtual coexist. Portable scripts stage the migrated scene. | `tools/migrate_mountain.*`, [Wave 4.1](wave4.1.md). Six clear pixels on the CUDA slope remain unexplained. |
| Editor and UI | Wave 4 panels, Wave 4.1 stroke, Wave 5 `64fcf5c`, `1a57b02`, `57f1024` | Scriptable input, contextual palette, presets, layer guard, 16 selections, bounded sample handoff. | `sculptPalette.cpp`, `terrainPanel.cpp`, `editorApp.cpp`. Multi-DPI and focus-loss coverage remains incomplete. |
| Instrumentation | Wave 4.1 `1ff596e`, Wave 5 `18b0611`, `e472c04`, `389ebc9` | Opt-in logical requests, residents, heat, coverage, per-Present comparisons and recorded queue schedules remain available. | [Wave 5 audit](wave5-audit.md), [profiling](wave5-profiling.md). Diagnostic runs can perturb asynchronous completion. |
| Planned grants | Side experiment `5cab58c` | Absent as a patch. `07a0ed9` had already stopped treating planned page assignments as errors. Wave 5.1 adaptation `7d42a97` restores the planned counter, tenant lookup, editor telemetry and arena/pager tests. A conflicting live tenant increments desync and refusal counters and is protected from overwrite. | `CoordinatorResidency::chooseSlot`, `DensityArena::macroAt`, `test_density_arena.cpp`, `test_density_pager.cpp`. A new conflict test exercises the refusal. Only this row includes post-Wave 5 source. |

## Side branches, omissions and worktrees

An unmerged ref can already be integrated by cherry-pick. The script compares stable patch IDs of non-merge diffs after the develop base. Each branch's `side` map records the integrated commit or null for manual review. Counts below include repeated patches on different branches. Matching IDs do not prove the implementation remained unchanged.

| Local branch group | Exact matches / side commits | Exceptions |
|---|---:|---|
| `wave4/` cuda, dx, height, import, qa, store, ui, vista, voxel | 23 / 23 | Includes two shared patches carried on voxel. |
| `wave4.1/` adaptive, audit, migration, refresh, stroke, validation | 11 / 14 | `41d925d` → `1ce053c` changes only surrounding context at `takeRefresh`. The two validation-only commits are discussed below. |
| `wave5/` audit, profiling, sculpt, ui | 11 / 12 | `66384fb` → `64fcf5c` changes only surrounding context at the new frame and input arguments of `terrainPanel.draw`. |

Wave 4.1 validation `b852aa7` and `c6e3f4e` instrument the older Wave 4 controller. Reapplying them would duplicate events. The later implementation records draw keys, evictions, additions and publications in `traceMesh` and native residency events. A new mesh add requires a valid run. A refresh may publish an empty result. The old probe used a placeholder slot on CUDA.

The four `Branch_*` refs, master, virtual_voxel_geometry and the claude branches cool-antonelli, elastic-bose, elastic-mcclintock, exciting-joliot, flamboyant-williams, focused-fermi-efd0c0 and reverent-goldstine are ancestors, including their origin counterparts. The two other histories are the restored experiment above and `claude/amazing-wiles` (also on origin). Its `97c450f` and `a58f599` are an older BFS codec port and alignment change off `e58b4e2`. Neither is patch-equivalent, neither is a wave dependency, and the active CUDA encoder lives in `src/compute/cuda/voxelEncoder.cpp` and `src/kernels/voxel_encoder.cu`. No codec substitution.

The 14 earlier registered checkouts comprised primary develop, E:/ISOLITH4/main, E:/ISOLITH41/{integration,adaptive,audit,migration,refresh,stroke,validation} and E:/ISOLITH5/{integration,audit,profiling,sculpt,ui}. Only three had tracked or untracked changes at inspection. The four E:/ISOLITH51 worktrees integration, lineage, deploy and sculpt were created from Wave 5 and are active work, excluded from the side-branch totals.

* D:/Projects/DX12Project had edited `docs/architecture/09-risks-and-debt.md` and untracked `docs/backlog.md`. These local files are outside the comparison of committed trees.
* Adaptive's dirty patch `a5baeff1d2e8` adjusts CUDA density blockage and clears stale DX12 split history at an empty frontier. Both checks are present in the two geometry managers.
* Refresh's dirty patch `b0d1da5710da` adds publication gates and refresh telemetry across five paths. `68a77ab` integrates the changes with adaptations. See `TerrainStore::holdPublication`, provider swaps, both manager gates and `refreshSlotChecks`. Neither dirty patch matches a single integrated patch ID. Both were left intact.

## Asset and evidence inventory

* Git tracks the source scenes, Foundry assets, branding and test recipes including `tests/fixtures/wave4`. The three materialized Mountain LFS files matched the pointer SHA-256 values for height `d8f7bd3ac831`, albedo `56af89f469b0` and normals `cac511b5c15f`. An attribute for a BMP does not supply the file.
* A clean checkout lacks the ignored .layers directories, .voxel and .vta data, replay traces, binaries, PTX and evidence. Keep scenes with their adjacent layers. The legacy Mountain bake `0123456789abcdef.voxel` matched `658689a6502b` across develop and all three previous integration roots. Develop also has local Untitled, voxelized and voxelized_rebake sidecars.
* `tests/data/big_scene.trace` and `pose.trace` match in develop and Wave 4 (`326fb6cbf37f`, `d9af8fb031df`). Confirm availability before counting trace-dependent tests. The Wave 4 Canyon input is `Wave4/run-20261225-223933/dx-live.scene` with terrain `8020948c6a6c`. Migrated Mountain is `Wave41/mountain/MountainVirtual.scene` with terrain `6566f9fdba67`. Paths start at each corresponding integration checkout's ignored `artifacts/ISOLITH` directory.

### Independently verified historical payloads

SHA-256 prefixes below identify local bytes. The scan checked the setup digest, all listed loose Wave 4 files, and both adjacent archive checksums and every embedded payload digest for each ZIP. File counts exclude the manifest. The config revision is a packaging claim. It cannot prove a clean build or bind an arbitrary staged executable to source.

| Local evidence | Revision | DX12 / Portable files | DX12 / Portable ZIP SHA-256 prefixes |
|---|---|---:|---|
| develop 0.3.0/win-x64 setup | `ad7d176` | one setup | `bcb4a8714002` unsigned |
| develop Wave4 directories | `536b807` | 53 / 74 | loose manifests |
| Wave41/release | `b6fcc18` | 58 / 79 | `4b6b272bf77e` / `4dc741ee4ee2` |
| Wave5/release | `798e0e1` | 58 / 79 | `c3d3b21b15ec` / `0bdd51c65343` |
| Wave5/editors | `57f1024` | 58 / 79 | `fbe39aa1c213` / `928cad41863b` |

The [Wave 3 report](deployment-wave3.md) refers to a different host and `6ad3017`. Its installer checks cannot be assigned to the local rebuild. The [Wave 4](wave4.md), [4.1](wave4.1.md) and [5](wave5.md) packaged revisions precede their respective final report tips. Only documentation, tests, fixtures or tools changed after those final packages. The two Wave 5 ZIP pairs have identical names in different directories. Only **editors** contains the final input handoff. Camera controls and native tests in that report used `798e0e1`. Its editor differences from `57f1024` are in editorApp.cpp and terrainPanel.cpp/.h.

### Claims to retire or qualify

1. Zero CUDA reloads in the old 4.1 comparison did not establish stability. The mesh budget was mismatched and no mesh evictions occurred. Even the corrected baseline had spare density capacity. At 384 MiB matched mesh budget both Wave 5 profiles lost L0. Density still used different slot counts and formats.
2. The 1,537-frame equal-input replay passed. Live traces differ immediately in halo grants and later in feedback and roots. Zero traversal holes cannot certify equal raster output. The 1,920 × 1,080 legacy replay still differed at 240 and 900.
3. Six prior CUDA failures were superseded by the recorded Wave 5 run of 1,144 enabled tests and four DX12 groups. Five disabled canvas cases remained excluded. This does not certify Wave 5.1.
4. The final Wave 5 trials published 110/110 active samples by the next Present in each tested profile. Stationary CUDA Height matched only 8/110 exact changed samples. A selected covering page does not establish a visible pixel. The historical UI pass leaves performance, image continuity, admission isolation and overall release open.
