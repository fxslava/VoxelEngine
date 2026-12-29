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

## Trace review

Name the five output directories `base64`, `base8`, `after64`, `after8` and `coverage8` under one reports directory. Set `ISOLITH_GEO_ENABLE=0` throughout for an independent policy comparison. Use the original build for the first two, the current build for the others and enable coverage only in the last case. Run `py -3.12 -B tools/w12_residency_report.py "$reports"` to check the traces and write `summary.json` and `residency.html`. The latter links the CPU palette study if its JSON was saved as above.

In the first integrated replay all five runs ended at 1,046 geometry fills, 615 evictions, 442 refreshes, 431 resident and 224 visible pages. Geometry had zero uncovered pages throughout. At 64 MiB warm generation fell from a median of 2 bricks to 1 with no pending keys. The constrained 8 MiB result remained insufficient. Its post-warmup GPU median improved, but the final warm phase regressed from 132.42 to 180.05 ms and regeneration rose from 31 to 37 bricks per frame. The diagnostic showed 64.94% exact pixels at rest. The largest uncovered intervals occurred during the first two frames before distant feedback, the two frames after a sculpt publication, and the two frames following the return from a low camera to a distant view. Local Vista bootstrap alone cannot cover all distant surfaces.

For the signed-site hash with the negative-octant salt, scalar CPU medians over nine interleaved runs were 44.06 ns per flattened draw, 23.91 ns for normalized residual and 20.83 ns for division-free comparison. The hierarchical methods used 2.847 CDF reads on average and one final RGB read each. The two methods agreed on all 11,534,336 tested objects, and worst absolute frequency error against the supplied oracle stayed below 0.175 percentage points. The timings are machine- and workload-specific.

## Scaling checks

The material CPU ledger grows in 256-owner blocks with intrusive age links. On a replacement, it walks from the cold end, skipping current pins and unresolved submissions, and orders at most the dispatch grant plus 32 eligible victims. The number of slots in the configured pool no longer determines startup metadata. The index allocator counts requested bytes for live entries and buckets. `Atlas::metadataBytes()` adds the reserved job, history, preview, withdrawal and frontier vectors, excluding serialized source payloads, GPU resources, allocator overhead and the separate patch-directory mirror.

The MSVC standalone test uses 8, 64, 128, 256, 512, 1024 and 2048 MiB **logical** capacities at 1 KiB per slot. The 8 MiB case stresses replacement. Each starts at 504 bytes of dynamic atlas metadata and reaches 510,792 bytes after 2,048 jobs. A separate 131,072-owner case used 13,637,780 bytes for the decoded ledger and examined 96 candidates for 64 replacements with 8,192 owners pinned. The GPU physical budget also charges the additional FP32 height plane, so the same number of MiB funds fewer geological owners. These CPU tests allocate no device memory.

The `PageIndex` oracle applies actual incremental patches to a contiguous CPU table, compares every lookup to an independent ordered map and checks all preview IDs. It covers wrapped collision chains, deletion with backwards shifting, same-key refresh, resets and unchanged frames. It processed 31,880 patches over 320 churn frames with a longest successful probe chain of 193 entries. A fixed 128-probe cutoff would lose valid pages in this fixture.

A follow-up diagnostic in `coverage8b` adds a comparison to the initial 8 MiB coverage run. The updated handoff can recall a previous settled view's coarse request keys during the feedback delay. It retains up to four lists of 4,096 keys each, bypasses active clipping and always regenerates evicted content from the current source. A geometry revision keeps the local occupied Vista active for 12 additional ticks while the geometry changes become visible.

## Physical pool sweep

Run the following command block in the assigned integration checkout, using the active lease, a freshly built DX12 binary, and a fresh output directory under that lease. The final zero budget is a separate legacy control. It enables the 8 MiB follow-up comparison if the other five legacy controls are present in the same folder.

```powershell
$env:POOL_REPORTS = "$slotRoot/reports/resident"
$env:POOL_FIELDS = "$slotRoot/reports/fields/granite/Mountain.vvf"
./tools/isolith_slot.ps1 benchmark -Slot $slot -Session $session -Run {
    py -3.12 -B tools/w12_pool.py $env:POOL_REPORTS $env:POOL_FIELDS
    if ($LASTEXITCODE) { throw 'Material pool survey failed' }
}
py -3.12 -B tools/w12_pool_report.py $env:POOL_REPORTS
```

All physical budgets use the same camera and sculpt script followed by two 32-frame stationary windows. Inspect `pools.html`, `pools.json` and the linked source traces. The report verifies per-frame request totals, allocated capacity, index layout, memory high watermarks, generation cap and identical executable hashes. Coverage instrumentation adds a separate pass and GPU work to each measured frame. Frame timings cannot be compared directly to a replay with that pass disabled.

The measured DX12 sweep used Tiling 8 and 1,536 pages per frame on Intel UHD 630. At 64, 128, 256 and 512 MiB the peak active counts were 40,657, 36,044, 37,583 and 34,489. Each reached 33,954 active pages at tick 83. Subsequent demand differs with the published geometry after the asynchronous edit. All four had 4,664 bytes of initial CPU metadata and 16,318,556 bytes of peak scratch. The directory grew from 2,359,296 to 18,481,152 allocated bytes. The last 64 frames needed 50, 54, 50 and 72 patch records respectively. GPU residency medians including coverage instrumentation were 4.857, 5.975, 4.854 and 4.629 ms. These timings show no proportional growth with capacity on this route. They do not predict performance of a full 512 MiB working set.

From 64 MiB up, final-view coverage exceeded 99.9996% exact, with zero uncovered pixels. Geometry had zero uncovered pages and material feedback had no reported overflow in all five physical runs. Cold starts remain visible. With an empty history and no occupied geometry bounds at the starting camera, the first two frames were entirely uncovered. Frames 3–125 at the production budgets had 0.05454% uncovered pixels, predominantly during generation ramp-up and flight. The 8 MiB physical stress case held 6,400 slots. It reached 42.16% exact in the final view, used fallback for 57.84%, and still had 0.00011% uncovered. This case is capacity-limited, with a median deficit of 6,331 keys.

The legacy 8 MiB follow-up retained 8,192 slots. During the sculpt, uncovered pixels fell from 1.9772% to zero. On return they fell from 12.4718% to 0.0002%. Recall and Vista protection improved handoff but did not change the warm exact share of 64.94%.
