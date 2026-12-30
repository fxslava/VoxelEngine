# ISOLITH Wave 13.1 review

The successor branch is `feature/w13.1-material-authoring` in `C:\ISOLITH\Slots\S03\integration`. The user requested a new lease when transfer was unavailable. The S03 lease belongs to session `w131-01a2c677`. Read the [device investigation, architecture and regression report](docs/w131-regression.md) and [editor guide](docs/w13-editor.md) first. Use the S03 launchers and reports/index.html. Keep the S03 integration tree, workers, evidence and S02 dependency sources in place for manual review. Neither publication nor integration into develop is authorized.

The following handoff describes the original S02 checkpoint b1f13343. Its lease and build instructions apply to that earlier session only.

---

# ISOLITH Wave 13 handoff

Prepared 2026-12-30 on the Intel UHD 630 workstation. Implementation has stopped. Resume this same work only after the previous session has ended. Manual acceptance and further implementation are pending. Do not merge into develop, push, publish, prune, retire workers or release S02.

## Identity and resume

The active work is in `C:\ISOLITH\Slots\S02\integration`, branch `feature/w13-unified-brush`. The held lease is owned by Admin, session `w13-01a2c59f`. This is a continuation of that lease. The workstation tool checks Windows owner, session and branch. It has no transfer command. Keep the existing identity for this continuation. Do not acquire another slot, rewrite the lease, or use an unrelated session ID. If ownership, checkout or concurrent use is uncertain, stop before writing.

The code and qualification tip before this documentation commit is `bf3c27344246d5a8de83ef0359d1d916e404813a`. The slot-root `HANDOFF.md` records the resulting documentation commit as well. In the integration checkout, `git log -1 --format=%H -- HANDOFF.md` identifies this commit at handoff. The local develop and origin/develop refs both pointed to `1811b2ac165f9441aedfdb376f238d186f0ba8f1` (0.12.2). No refetch was needed for handoff.

Use PowerShell 7.3 or newer. Read `AGENTS.md`, `.agents/skills/isolith/SKILL.md` and the user skill `C:\Users\Admin\.codex\skills\isolith-workspace\SKILL.md` first.

~~~powershell
Set-Location C:\VoxelEngine
$tool = 'C:\ISOLITH\isolith_slot.ps1'
$d = 'C:\ISOLITH\Slots\S02'
$lease = @{Slot='S02'; Session='w13-01a2c59f'}
$env:TEMP = $env:TMP = "$d\tmp"
git worktree list --porcelain
git status --short --branch
& $tool status
Get-Content "$d.lease.json"
Set-Location "$d\integration"
git status --short --branch
git rev-parse HEAD
git merge-base --is-ancestor 1811b2ac165f9441aedfdb376f238d186f0ba8f1 HEAD
if ($LASTEXITCODE) {throw 'Unexpected ancestry'}
$rt = "$d\integration\out\dev\src\editor"
~~~

The workstation tool matches the repository tool's recorded upstream hash and adds S05 and S06. S01 is a separate held workstation session. Leave it and the primary checkout's untracked `docs/big-scene-flight-handoff.md` alone. At handoff the integration tree and all seven workers were clean and every worker tip was an ancestor of integration. No separate partial Wave 13.1 work was found in the worktrees, refs or stash. Do not infer completion of a new Wave 13.1 scope.

## Preserved worker refs

Each row names the full branch and its tip. Its directory is the suffix after `brush-` under `S02\workers`. All worktrees remain registered.

| Branch | Commit |
| --- | --- |
| `feature/w13-unified-brush-assets` | `8da05271102857075a16dc639003604fc3be0c42` |
| `feature/w13-unified-brush-clay` | `6fd8085a71662448ddab6fe613f7790cc2a2ee69` |
| `feature/w13-unified-brush-materialui` | `df42eca1609164f311aa81bb480b612cc78e65dd` |
| `feature/w13-unified-brush-pages` | `260dd1afacfabc9cc66622bf0567d9a2682de471` |
| `feature/w13-unified-brush-physics` | `498b16042043d309e7ed67c2d3ff24128a8f22e0` |
| `feature/w13-unified-brush-preview` | `f5b0dd89505ffd16cc55d5a42022becda23931a8` |
| `feature/w13-unified-brush-runtime` | `30d36729a2024ec3278396bea1f0b77cf30ebf71` |

## Delivered work

- One controller coordinates Selection, Transform and Brushes, stroke capture, suspension, cancellation, history and shared settings. S selects, W/E/R transform, B restores the last brush. Right mouse navigation owns camera keys. See [editor controls](docs/w13-editor.md).
- Clay Buildup uses a gradient-based surface sweep. The held masked cut's peak step fell from 0.250 to 0.054 voxel pitches. See [Clay notes](docs/architecture/15-clay-and-masks.md) and `reports\clay-curves\index.html`.
- Versioned geological assets, per-terrain mask assignments, field-free fallback, a dockable editor, independent volume preview, P14b/P7a switching and save/reopen are integrated. Mountain and MountainCaves migrate on open. The original assets remain untouched. Controls are preset-relative, with first-mineral frequency per component and global octaves.
- BrushFirst shares the GPU pool, indirection and shaders with CoverageFirst. It tags resident owners directly, coalesces revisions and prioritizes brush and fallback footprints across LODs. See [invalidation and budgets](docs/w13-page-invalidation.md). The optional real-mask grass check used a private derived map. The production asset map was restored.
- Native frozen-layer collision, cave and slope contact, collider replacement and Jolt sphere probes passed in the last four production checks. See [physics](docs/w13-physics.md). The final relinked editor passed the Mountain input replay in `reports\release\brush`. Earlier focused checks include 32 shortcut/settings tests, 26 physics tests, 3,234,368 field-channel checks and signed boundary tests across 13 LODs.

## Preserved environment and rebuild

The ready-to-use private Release build is in `out\dev\src\editor`. CUDA is off. The handoff changes documentation only. Keep the existing binaries, runtime DLLs, shaders, private preferences, mapped assets, reports and all temporary evidence. The six slot-root launchers are `LaunchMountain.cmd`, `LaunchMountainCaves.cmd`, `PhysicsMountain.cmd`, `PhysicsMountainCaves.cmd`, `MaterialsMountain.cmd` and `MaterialsMountainCaves.cmd`. They call `tools\w13_launch.ps1`, verify the session and commit, and take the adapter lock. Run one at a time outside any other benchmark block.

The build uses Visual Studio x64 via vswhere, CMake, Ninja, Windows SDK and Python 3.12. The matching read-only FetchContent sources, including Agility SDK, PIX, Jolt, ImGui, ImGuizmo and GoogleTest, are in `S02\deps\*-src`. No dependency on another slot is required. The resolver maps verified primary assets and shared Git LFS objects in `assets.tsv` and records provenance in `inputs.json`. Do not copy scene collections or smudge workers. Keep terrain.base and terrain.delta together with their referenced source. The optional grass inputs, helper and local Python packages remain in `S02\tmp\grass-source`, `grass_source.py` and `grasslibs`. The height seed is `$rt\Mountain.grass.f32`. The L2 map used the repository conversion math with OpenCV for RGB16 decoding. See `docs/w10-distributions.md`. The isolated production view suppresses grass.

Only rebuild if needed. From the integration directory with the variables above, stop device work first. Re-resolve on any revision or asset change. Verify the map before using the launchers.

~~~powershell
py -3.12 -B tools/isolith_dev.py
if ($LASTEXITCODE) {throw 'Asset verification failed'}
$inputs = Get-Content "$rt\inputs.json" -Raw | ConvertFrom-Json
if ($inputs.commit -ne (git rev-parse HEAD)) {throw 'Stale asset map'}
& ./tools/isolith_build.ps1 -Icon $inputs.assets.'assets/branding/ISOLITH.ico'.source -Sources "$d\deps" -Jobs 7 -Targets @('EditorApp','NativeDensityTest','EditorShortcutTests','TerrainPhysicsTests')
Get-Content out/dev/CMakeCache.txt | Select-String '^CMAKE_BUILD_TYPE:|^VOXEL_ENABLE_CUDA:'
Get-FileHash "$rt\EditorDx12.exe"
~~~

## Outstanding issues and reproduction

1. **Intermittent DXGI_ERROR_DEVICE_HUNG on Intel UHD 630** (0x887A0006). Mountain failed during early warm-up in three prior runs. See `reports\brush\brush`, `reports\physics-final\Mountain\reopened` and `reports\ordered\Mountain\stock`. Each contains engine.log and run.json with the actual arguments and binary hash. DRED returned 0x887A0004 with no usable breadcrumb or fault address. The reset failures following removal do not establish cause. Sharing an ordered collision queue did not eliminate the failure. A 100-frame debug-layer run, later physics and material runs, and final input replay passed. Long-session stability and cause remain open. No driver change was made.
2. **Large brush convergence**. Under a 9 m overlapping scalar stroke the detailed center appears first. Temporary coarse coverage is visible around it. The capture-free run published direct samples on all ten editing frames. Median action to GPU lighting completion was 75.69 ms including queue depth, excluding monitor scanout. After erase, undo and redo the peak was 45,868 dirty owners. The queue emptied in 62 frames (2.29 s). The nominal 3 ms brush, 800 µs preparation and 600 µs camera budgets are soft. Camera baking measured 2.026 ms and estimated edit preparation 0.820 ms. A 128-tile BC7 slice also showed incomplete coverage until capacity returned to 1,024. Avoid treating the current results as proof of seamless refresh. CUDA changes were not built or tested.
3. **Next investigation**. Review the existing logs before launching anything. Prioritize capturing useful device removal diagnostics and distinguishing driver failure from resource lifetime or submission ordering. Preserve normal streaming and compare any follow-up with `reports\brush-timing\metrics.json`. No further implementation or test campaign was started for this handoff.

For an authorized repro, use one of the following invocations at a time after the resume checks. Each creates a fresh destination. The first uses the production Mountain camera at (0, 69.94, −30) for an input replay. The second runs the 800×450 slope sweep, 3.25 m cut, save and cold reopen with DRED enabled. The last reproduces boundary painting, erase, undo, redo and color pressure at 1280×720. Add `--timing` to the pages command for a separate capture-free replay. No command guarantees a device hang.

~~~powershell
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
& $tool benchmark @lease -Run {
    Set-Location "$d\integration"
    $env:ISOLITH_DRED = '1'
    py -3.12 -B tools/w13_brush.py "$d/reports/input-$stamp" brush
}
& $tool benchmark @lease -Run {
    Set-Location "$d\integration"
    py -3.12 -B tools/w13_physics.py "$d/reports/contact-$stamp" --scene Mountain
}
& $tool benchmark @lease -Run {
    Set-Location "$d\integration"
    py -3.12 -B tools/w13_pages.py "$d/reports/pages-$stamp"
}
~~~

The debug-layer route is preserved in `S02\tmp\debugcontact.py` and takes a fresh output directory under the same benchmark lock. Check the log and printed status. Do not reuse older destinations. The material panel replay uses `tools/w13_demo.py` under that lock and `tools/check_w13_materials.py` against its output. Each saved terrain snapshot can consume several GiB.

## Evidence

Open `C:\ISOLITH\Slots\S02\reports\index.html` and [the regression report](docs/w13-regression.md). Keep `contracts.txt`, `build13.log`, `reports`, `tmp`, `deps`, the integration checkout, all worker branches and all launchers in place. In particular retain the failed runs alongside `contact-qualified`, `debugcontact`, `final-material`, `brush-ordered`, `brush-timing`, `grass-real`, `global`, `release` and the Clay baselines. Leave the slot held through acceptance with `& $tool hold @lease`.
