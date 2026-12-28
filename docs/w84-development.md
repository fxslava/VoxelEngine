# ISOLITH Wave 8.4 Development workflow

## Source and inputs

The branch starts at develop 1baea6d8ff7f7aec442bd7166c991b47b164aa4b. The expected experiment 2d6b9e04e19f5800fefa307d821fa4e347905c7c is an ancestor. The infrastructure commit is 0c161ab. Follow AGENTS.md to inspect leases, ancestry and worktree state before acquiring a new session. From a checkout containing the updated tool, run the checkout action for integration, then for each named worker. Use a fresh branch on subsequent sessions. Existing leases, reports and unrelated changes remain in place.

Integration and workers are sparse, with assets omitted before checkout and LFS smudging suppressed for that command only. The resolver verifies primary files against the target tree. It can reuse a different revision of an LFS object by SHA-256 from the common object store. Ordinary Git files must match the target blob using the Git clean filter. Missing or invalid inputs stop preparation. Re-run preparation after a change of revision or source assets. Keep those sources unchanged while using the runtime. In particular, keep the exact version named by terrain.base available for recovery.

Each editor gets private generated content, DLLs, shaders, preferences, scratch data and saves. Launchers set the runtime as the working directory. A saved local scene or sidecar takes precedence over the shared one. Benchmarks reject such overrides to avoid silent workload changes. A shared VTA is read through the mapped base. The private journal has a terrain.base marker binding the path and record fingerprint, and an appendable terrain.delta. Explicit saves verify the committed base prefix and combine it with the local delta into an independent snapshot. Keep unsaved journals and their base together. No hardlinks or scene bundles are required.

## Build and start

Use a fresh leased integration checkout, PowerShell 7.3 or later, Git LFS, Python 3.12 with Pillow 10.3 or later for image analysis, a Visual Studio C++ toolchain, Ninja and CMake. Put scratch, downloads and Python caches in the lease. A version-matched read-only directory of FetchContent sources can be supplied with `-Sources`. It must remain available for rebuilds. This session reused the existing source cache under S03/deps. No generated targets or build directories are shared.

```powershell
$leaseRoot=(Resolve-Path ..).Path
$env:TMP=$env:TEMP=Join-Path $leaseRoot tmp
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
$env:PYTHONDONTWRITEBYTECODE='1'
python -B tools/isolith_dev.py
./tools/isolith_build.ps1 -Targets EditorApp,NativeVoxelTests
./out/dev/NativeVoxelTests.exe --gtest_filter='TerrainStoreTest.*'
```

Complete compilation before acquiring the adapter for performance work. For manual use, launch `out/dev/src/editor/Wave84Canyon.cmd` or `Wave84MountainCaves.cmd`. The two Control launchers disable the six experiments. The two Launch scripts accept environment overrides. The editor uses DX12 and the shared asset map. The experiment launchers select Integrated geometry settings and leave ordinary interactive presentation unchanged. They accept additional editor arguments. Do not mix an interactive editor with measurements.

## Reproduce

From the same integration checkout, set the slot and session to the values of the new lease. The runner creates a new report directory for each side and case. A collision stops the run, preserving prior evidence. Use fresh output locations for repeats. Each benchmark block takes the shared device lock and rejects concurrent compiler processes. Avoid other GPU clients.

```powershell
$id=@{Slot=$slot;Session=$session}
./tools/w84_matrix.ps1 @id -Phase Controls,Experiments
./tools/w84_matrix.ps1 @id -Phase Reference,Review
./tools/w84_matrix.ps1 @id -Phase Final,Repeat,Latency
./tools/w84_matrix.ps1 @id -Phase Untraced,Isolated,Factors,Room
./tools/w84_matrix.ps1 @id -Phase Pacing,Settling,Convergence
python -B tools/w84_evidence.py ../reports --gallery
python -B tools/w84_hiz.py ../reports/RefImages/Still ../reports/RefImages/Entrance
python -B tools/w84_report.py ../reports
```

The current runner always fixes Heightfield input to 1/60 s per preview. Earlier discovery runs in this session used elapsed stroke time. The later Fixed, Final, Repeat and paired response runs are intended for direct comparison. Clay Build uses its original fixed time. Both deliver 110 previews beginning at frame 55. The older Clay stress also includes subtraction and undo. Never substitute it for Build. Scene scripts use native camera poses and frame-indexed actions, including the repository's chamber experiment. Visual runs fix atmosphere time, record IA and occlusion queries, and flush to capture PNG, D32 and per-cascade depth fingerprints. They are unsuitable for speed claims. Untraced runs retain the editor's shorter in-memory profiler. Integrated uses the integrated preview limits. Cinematic uses the same terrain budgets with preset 9 and quality 2. Room uses the underground preset and scripted light modes.

Open index.html in the lease's reports directory. Select a route and run to inspect its pass table. Use the paired Gantt link to explore queue order, waits, critical work, page history and modeled sensitivity. The gallery supports a wipe, signed temporal changes, depth and coverage masks. Captures are numbered from one. The timestamp trace starts at frame zero. The projection files identify the producing tick directly. Inspect publication.csv for the page set and lod.csv for same-view losses. Each run.json stores its full command, feature flags, scene revision, editor digest and checkout revision at invocation. The checkout can advance independently of the executable. Use the executable digest for matched controls.

Development is the default delivery. Portable Evaluation and qualified Release each require an explicit request. An integration-only request performs Git operations unless validation or builds are separately requested.
