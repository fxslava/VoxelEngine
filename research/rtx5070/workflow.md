# Replaying the two-generator study

Use the registry-aware ISOLITH workspace procedure. Reserve a fresh sparse lease at this revision and resolve shared inputs. Keep each runtime, preferences, scratch, captures and journals inside that lease. Use Python 3.11 with NumPy and Pillow, PowerShell 7, an x64 MSVC developer shell, DXC, CMake, Ninja and Node. Use the same shell and interpreter throughout.

[reproduce.ps1](reproduce.ps1) accepts a phase, the slot and owning session, a new slot-local run directory and an optional matching read-only dependency source cache. The build rechecks the Intel archive, prepares the two named candidates from pinned commits and creates private executables. The remaining phases use the slot adapter lock. Never overlap a build with measurements. Preserve existing runs by using a new directory. Result reducers write to this checkout’s research folder, so use a separate research branch for a new campaign.

```powershell
$run = @{
    Slot = $slot
    Session = $env:CODEX_THREAD_ID
    RunDirectory = "$((Resolve-Path ..).Path)/reports/rtx5070"
    Sources = $pinnedSources
}
$replay = "./research/rtx5070/reproduce.ps1"
& $replay @run -Phase Build
& $replay @run -Phase Audit
```

Open the returned trajectory.html before continuing. The audit is a distinct, untimed launch. It queries diagnostic paths without moving the camera along them. The composed L0 lattice and two-sided rays establish clearance even where a top-down height query cannot distinguish cave air. The Wave 10 height lattice supplies a conservative first lift for the rapid route. Every interpolation interval has a swept-volume test. The clearance audit also checks the close approach and the reversal used for the gallery. The two cave controls test bounded air. The performance routes stay above the surface.

The normal runners require a matching camera receipt, exact float32 positions, validated segments and the same asset mapping. A repositioning between two independently safe endpoints still needs a swept test. The only permitted edit removes volume while stationary, after the last movement. Changing composed inputs requires re-resolving and repeating the audit in a fresh directory. Replaying a path with the original height, skipping an edge or adding solid terrain fails the [gate tests](validation/check_routes.py). A second check verifies the executed camera commands and frame numbers in the log. This gate covers the qualification runners here. Historical tools and interactive manual controls do not certify new routes.

```powershell
# The current flight study only requires these phases after Build and Audit.
& $replay @run -Phase Screen
# After reviewing the screen, reuse those runs and measure the remaining cells.
& $replay @run -Phase Finalists -Finalists MotionAdaptive,CoverageFirst

```

The archive holds the standalone sweep and hardware probes unchanged. The earlier revision before the route correction contains the historical matrix script. Do not mix its motion results into this analysis. The corrected baseline used the frozen production editor and private trace build. Replaying this revision uses the original policy in the current research build. Its opt-in distance and ownership diagnostics are off for reactive timings. The camera report in the run directory is authoritative for a new run. Keep the matching profile, camera CSV and digests together with the regenerated reports. For repeating the ownership reductions see [key analysis](validation/ownership.md) and [pixel analysis](validation/pixel-results/README.md).

## Interactive comparison

[Launch P7a](LaunchP7a.cmd) and [Launch P14b](LaunchP14b.cmd) use the same [launcher](Interactive.cmd) and the private runtimes in the held lease under reports/rtx5070/interactive. Double-click in Explorer for Mountain, or pass MountainCaves as the first argument. Close one before opening the other. The start pose, native DX12, preset 9, quality 2, 8× tiling, 1 texel/pixel, 512 MiB pool, 64 MiB translations, 4,096 grants, refinement 5 and production scheduler are identical. These are manual sessions. Use the scripted runners for measurements.

[Flight launchers](flight/README.md) use the same local Adaptive runtimes with the screened 0.5 target, 8× linear feedback reduction, refinement 3 and the recommended policy in FlightSettings.txt. LaunchP7aAdaptive and LaunchP14bAdaptive retain the earlier 1.0 target with refinement 5 and AdaptiveSettings.txt. The interactive viewport follows the editor window. Only the flight runner pins render resolutions.

Each settings file is one plain-text line. Order is strategy, generation target in microseconds, maximum motion bias in mips, reference speed in m/s, reference angular speed in radians/s, recovery time constant in seconds and utilization fraction. Choices are Legacy, ProximityFirst, CoverageFirst and MotionAdaptive. The file is polled every 30 frames. Malformed input retains the prior configuration. The GPU Legacy strategy shares the indirect generation path. Use the original launchers above for the CPU control.

The independent historical comparison phases are Owners, Reactive, Editor, Hierarchy, Feedback and Adaptive. Review reduces all of these captures and checks the corresponding offline reports. Traverse is an optional additional workload outside this qualification. The new flight phases stand alone after Build and Audit. Use a separate run directory to preserve the original captures. Earlier binary and shader versions remain identified by receipts. Small run-to-run variations in timing, visibility and atomically ordered choices are expected.
