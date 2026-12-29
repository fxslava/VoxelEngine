# Wave 12 residency and CPU palette checks

## Residency policy

The DX12 geometry producer publishes its occupied Vista root boxes in world units. Material bootstrap intersects these boxes with a camera window of two coarse material bricks on each axis, plus the filter halo. Delayed feedback takes over as soon as the current camera and source are available. Interior cuts, hidden sections and unrelated density edits keep their own geometry rules.

Both sinks use the ordering, duplicate reduction, camera cut, ancestor traversal, retention, matching, regional invalidation and victim ordering in `core/virtualResidency.h`. Geometry keeps its page keys, occupancy, frame grants and dirty handoffs. Materials have signed 4³ sample owners, an independent pitch and origin, their own dispatch cap and a separate ownership table. A missing child requests a guaranteed coarse filter footprint. The upper trilinear tap can depend on a neighbor even if every fine tap was local. The shader takes the sharpest complete level available. Pending refinement protects already complete intermediate covers under pressure.

An arbitrary GPU hash insertion order used to choose which misses made the first dispatch. Pinning every prior exact hit could leave no room for a new visible parent. The new policy first selects a deterministic working set by level, guarantee, distance and key, then protects funded hits, then chooses a bounded set of misses. A recent draw can survive on spare capacity. Dirty and cold entries lose under pressure. No material request originates from a grass tint sample.

A field edit withdraws only overlapping published keys, including filter support. The field owner expands world bounds for source sampling and dependent cell anchors. The slot stays owned through a visible refresh, and incremented generations reject obsolete tickets. Withdrawal removes a stale page from the table even when decoding is paused. Consumers of the height halo can inspect `Atlas::removed` alongside new jobs. Direct queue order, transitions and per-frame upload resources protect earlier reads. Geology skips W6 latent expansion. A geometry-only revision affects feedback and leaves intrinsic rock samples valid.

## Reproduce

Run from the resolved integration checkout under the assigned slot. Use the same unmodified material recipe and scene for all legacy comparisons. Generate the route with Python 3.12 and use separate fresh output directories for each case. Run device work serially under the existing benchmark lock, after compilation has stopped.

```powershell
py -3.12 -B tools/w12_residency.py --route "$reports/path.json"
$env:ISOLITH_MATERIALS='1'
$env:ISOLITH_SECTION_TRACE='1'
$env:ISOLITH_MATERIAL_POLICY='1'
$env:ISOLITH_MATERIAL_COVERAGE='0'
$env:ISOLITH_MATERIAL_MIB='64'
./tools/isolith_slot.ps1 benchmark @lease -Run {
    py -3.12 -B tools/w9_run.py "$reports/policy64" --trace --frames 125 --script "$reports/path.json"
    if ($LASTEXITCODE) {throw 'Residency replay failed'}
}
py -3.12 -B tools/w12_residency.py "$reports/policy64/Mountain"
```

Repeat at 8 MiB and with policy 0 at each fixed capacity. Policy 0 uses the ordered W6 planner. The separate baseline is the original adf53c7 executable. Repeat with coverage 1 only for diagnosis. This enables an extra GPU pass after publication that probes every visible terrain pixel. Exclude its frame times from performance comparisons.

- `exact_requests` counts unique two-level feedback keys, before extra guaranteed roots. `requested` includes the deduplicated union with coarse support. `pending` includes unfunded keys. `capacity_deficit` isolates the amount that cannot fit. A pending count alone cannot identify visible holes.
- `visible_pixels` partitions into exact filter support, a valid fallback and no complete level. All four counters are zero when the diagnostic is disabled. Counters reflect the submitted frame even though its readback retires later.
- `gpu_us` times decode dispatch only. The report computes complete GPU frame spans from the profiler and includes sample counts. The profiler retains 120 frames with delayed GPU timestamps. Short phase P95 and P99 estimates often equal the maximum.
- `section.csv` tracks geometry coverage, refreshes and evictions independently. Asynchronous editing can shift completion between frames.
- Same-camera repetition is deterministic for the same key set. Geometry changes and jitter can still change that set. A working set smaller than the coarsest visible support cannot guarantee full coverage.

## CPU checks

Use a VS x64 developer PowerShell with output and temp paths inside the lease.

```powershell
$root=(Get-Location).Path
Push-Location $env:TEMP
cl.exe /nologo /EHsc /std:c++20 /O2 /DVOXEL_DX12_ONLY /I "$root/src" "$root/tests/w12_residency.cpp" "$root/src/compute/svo/virtualGeometryFrame.cpp" /Fe:residency.exe
./residency.exe
cl.exe /nologo /EHsc /std:c++20 /O2 /fp:precise /D_CRT_SECURE_NO_WARNINGS /I "$root/src/shaders" "$root/tools/w12_resident_palette.cpp" /Fe:palette.exe
py -3.12 -B "$root/tools/w12_resident_palette.py" "$slotDir/ref/ISOLITH-Wave12" "$reports/palette_raw.csv" --exe ./palette.exe > "$reports/palette_validated.json"
Pop-Location
```

The residency fixture checks 63,232 signed parent taps, shuffled pressure convergence, teleport, in-flight rejection, local edits and stable refresh slots. Its 100 synthetic geometry sweeps returned digest 6487663351020755050 on MSVC x64 for both the original and factored frame planner.

The scalar palette fixture includes the generated HLSL tables directly and validates all modes against the supplied reference algebra. It uses one generator hash per signed lattice anchor. The timed loop excludes hashing, mixes support cases per object and includes the final indexed RGB read. Read counts are algorithmic accesses, measured separately from timing. They describe neither physical memory transactions nor GPU performance. The division-free and normalized paths match on the tested variates. Near an arbitrary floating-point threshold, a multiply and a divide need not round identically.
