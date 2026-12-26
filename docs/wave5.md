# ISOLITH Wave 5 evaluation

**Release NO-GO.** The rebuild fixed the silent mesh-budget mismatch, exposed real density turnover and restored input-frame publication. Full policy parity, fine-detail recovery under pressure, surface continuity and predictable visibility latency remain open.

The local integration branch is `wave5/integration` in `E:/ISOLITH5/integration`, based on `wave4.1/integration` at `226a1cc`. Earlier worktrees, uncommitted changes and [Wave 4.1 evidence](wave4.1.md) are preserved. Audit, sculpt, UI and profiling ran in separate worktrees. Shared key, input, measurement and ownership contracts preceded integration. No merge or push.

## Review and run

- [Ownership before and 24 findings](wave5-audit.md) · [After diagram, limits and disposition](wave5-architecture.md) · [Profiler method](wave5-profiling.md)
- [Portable with CUDA and DX12](../artifacts/ISOLITH/Wave5/editors/ISOLITH-5-Portable.zip) · [CUDA-free DX12](../artifacts/ISOLITH/Wave5/editors/ISOLITH-5-DX12.zip) · [Screenshots and raw framebuffer pairs](../artifacts/ISOLITH/Wave5/visuals.html)
- [Camera timeline](../artifacts/ISOLITH/Wave5/timelines/travel.html) · [Height timeline](../artifacts/ISOLITH/Wave5/final-charts/height.html) · [Voxel timeline](../artifacts/ISOLITH/Wave5/final-charts/voxel.html) · [Per-frame comparisons](../artifacts/ISOLITH/Wave5/camera/parity/frames.csv)
- [Native tests](../artifacts/ISOLITH/Wave5/tests) · [Legacy replay](../artifacts/ISOLITH/Wave5/legacy) · [Original event logs](../artifacts/ISOLITH/Wave5/frame)

Extract one archive into a writable folder. `LaunchCanyon.cmd` opens Sculpt, `LaunchMountain.cmd` opens the migrated example and `LaunchEditor.cmd` opens Foundry. Automatic selection is the launcher default. Both archives contain Release binaries from `57f1024`, a manifest and adjacent SHA-256 files. ZIP contents were verified against 79 portable and 58 DX12 entries. The DX12 build was configured with CUDA disabled. Inspection of its two executables showed no CUDA dependency. It ships no PTX or CUDA editor.

All evidence paths below are relative to [the local evidence root](../artifacts/ISOLITH/Wave5). Large artifacts stay outside Git. `798e0e1` supplied the camera, no-edit controls and native tests. The final executable changes only the Sculpt input handoff and a conditional join that is idle without input. The test binaries and camera policy did not change. `verify` is the last asynchronous run. `frame` and `repeat` use the final handoff. `live` contains an earlier pacing experiment. `comparison` contains the baseline and intermediate runs. Discard the original unmatched `bench` attempt for numerical comparisons.

## Residency and quality

All paired Canyon trials used the RTX 5070, the same saved Canyon content, camera script and 960 × 540 scene target. The interface occupies a separate 1600 × 900 swapchain capture. The 390-frame pressure route cuts 96 m at frame 135 and returns at 250. The rapid route teleports 50 times three frames apart and returns at 222. Both use a 384 MiB mesh pair. The separate 1,024 MiB route holds a stationary pointer or moves the camera slowly while editing. The baseline runner makes isolated copies of the old programs and requests 192 MiB per CUDA buffer. Requiring matching *effective* logged sizes caught the original 2× CUDA configuration.

The density formats remain different. CUDA has 6,144 × 32³ one-byte pages, 192 MiB plus mip storage. DX12 has 1,536 × 33³ floats, about 210.6 MiB including padding. Only the logical replay fixes both to 1,536 slots. GPU captures match the scene mesh budget only. A comparison of total memory at identical byte caps remains outstanding.

| Route | Present interval P50 / P95 ms | Mesh or coupled reloads | Density reloads | First covered frame | Later gap frames | Mean selected L0 |
|---|---:|---:|---:|---:|---:|---:|
| 4.1 CUDA | 20.31 / 123.22 | 78 | 0 | 36 | 18 | 22.96 |
| 5 CUDA | 20.00 / 20.16 | 135 | 482 | 3 | 0 | 0 |
| 4.1 DX12 | 1.07 / 2.16 | 332 | 332 | 2 | 0 | 0 |
| 5 DX12 | 20.01 / 20.18 | 332 | 332 | 2 | 0 | 0 |
| 5 rapid CUDA | 20.00 / 20.13 | 399 | 1,457 | 3 | 0 | 0 |
| 5 rapid DX12 | 19.99 / 20.17 | 1,201 | 1,201 | 2 | 0 | 0 |

Sources are `comparison/summary.json` and `camera/summary.json`, using `baseline` and `profile` arms only. DX12 uses one coupled population. Full decision tracing and image capture have separate processes. Counts vary with async completion. The DX12 baseline was substantially faster. Its headless VSync setting was already off. The candidate's long host waits and small GPU work intervals show that presentation pacing can dominate. No controlled evidence isolates a single cause of the DX12 slowdown. No throughput gain is claimed.

The older report's zero CUDA mesh reloads occurred with no mesh evictions and a larger mesh allocation. On the corrected baseline, density had 2,461 additions, zero evictions and substantial spare capacity. Mesh churn and refinement still occurred. Wave 5 consumed feedback, heated the selected runs and reclaimed cold leaves. At 384 MiB both systems lost L0 for the entire measured route. CUDA retained coverage across cuts at the expense of detail. At the final cut-return frame 302,118 of 518,400 pixels differed by more than four levels in at least one channel between backends. Zero traversal holes cannot establish an identical or complete raster image.

### First divergence

The [decision trace](../artifacts/ISOLITH/Wave5/camera/parity/comparison.json) pairs 390 Presents. It reports no local slot, heat, revision-binding or capacity violations. Strict equality fails.

1. Initial roots, need and request sets match at 744, 917 and 917. Both controllers allow 24 logical additions. CUDA grants 53 density owners including separate halo dependencies. DX grants 24 padded slots. The first additional CUDA key is `(5,2,0,3)`. All initial stamps are cold. This is a physical layout difference.
2. On Present 2 DX has one selected page, eight refreshes and 893 outstanding requests. CUDA has 917 requests and a pending estimate. On Present 5 DX alone has 68 feedback keys. Split and need first differ on Present 6. These later decisions have different inputs.
3. At Present 34 DX retires the first unmatched 29 victims. At Present 86 roots diverge. CUDA rebuilds Vista with a restricted live mask under the mesh governor. DX applies a delayed floor to the refined partition and can substitute geometry in the shader. This policy discrepancy is unresolved. The sampled maximum floors were L3 and L4 respectively.
4. CUDA and DX peak at 1,593 and 883 occupied slots in this diagnostic run. At the last Present they have 283 and 375 currently heated mirrors. The diagnostic CUDA arm counts 481 density reloads. That differs by one from its non-diagnostic counterpart. No zero-reload criterion is used.

### Independent tests

`Wave5Parity.MatchedDensityDecisions1537` replayed the same visibility, saturating grants, slow travel, jumps and recovery against both actual ledger implementations. It verified 11,256 ordered grants, 9,720 evictions, 47,809 heat updates and 1,436 retained refreshes. The fixed L1 dependency set, unbacked slots and retained warm leaves deliberately isolate matching. This does not exercise hardware or the default eager retirement paths.

Both original 1,537-frame private-producer isolation tests recorded zero deltas between control and edit. CUDA had 3,230 grants and 2,974 evictions. DX12 had 9,401 fills and 9,372 evictions. The fixtures differ. Cross-device comparisons use the new replay instead. All 1,144 enabled CUDA tests and all four DX12 CTest groups passed. The five disabled canvas tests remain excluded. Both ImGui runs selected all sixteen tools, switched modes and exercised presets and the layer guard.

The six previous CUDA failures now pass without changed assertions. Separate negative, gradient and cascade accounting preserves the wider invalidation footprint. Standalone unpaged completion restores synchronous return for its callers. Paged estimates still poll. The dense decoder now visits chunks beyond the first 64 while sparse decoding respects the mask. A new standalone pager regression in `regression/cuda.txt` led to the explicit feedback-camera marker. The successful rerun is in `tests`.

The unchanged legacy 1,920 × 1,080 debug-layer route still fails. At frame 30 forced DX12 reported 513 requests, 666 resident and 43 fallbacks. Auto DX12 reported 522, 678 and 44. Both had zero uncovered. Captures differ at 240 and 900 and match at 540. The first difference already includes camera demand, before interpreting later pixel differences. The exact timing or feedback cause remains unresolved. See `legacy/differences.txt`. Prior intermittent compressed-sector evidence, multi-DPI and focus-loss coverage remain open.

## Continuous sculpting and critical path

An input tick counts already completed Presents. Held inputs 55–164 belong to intervals ending at Presents 56–165. `tools/check_wave5_sculpt.py` checks per-input identity, positive elapsed time, exactly one publication, a deadline at the next Present return, retained bindings, no duplicate refresh of a key per interval, revision order and one durable commit.

The asynchronous implementation published every sample eventually, but missed the deadline on all 110 frames in both CUDA profiles. DX12 met 109 Height and 91 Voxel deadlines. Earlier, repeated reads of the same ancestor bricks had driven CUDA Voxel's exact-match median to 5.18 seconds. The private unmasked input window cut that to 1.36 seconds. The final change removed the backlog with a single-slot handoff. Camera work overlaps the worker, then the frame consumes the preview before geometry planning. Hover, release and journal commit remain independent. This can move a slow GPU sample onto the editor's frame path.

The final four stationary and two moving profiles all met 110/110 deadlines, with no slot changes or duplicate refreshes across 6,919 matched checks. The stationary CUDA Voxel frame maximum was 258.74 ms and DX12 Voxel reached 212.64 ms. This includes cold first-use costs. The four commit operations took 1.44–1.94 seconds on the local evidence volume. They run after the stroke.

### Input to first qualifying Present

All times in ms. The first pair measures writer publication. Exact requires a matching refresh submission, acceptance, selected page containing the brush center or its ancestor, and a Present return. The inclusive measurement also counts a later matching preview covering the same center in the same transaction. The per-input records preserve the actual revision used. This is a conservative software proxy. A later combined result can omit an intermediate state. A selected run may be occluded, empty or replaced on the GPU. Input device latency, exact pixel attribution and display scanout are unmeasured.

| Profile | Publication P50 / P95 | Exact / changed | Exact P50 / P95 | Inclusive P50 / P95 | Inclusive before release |
|---|---:|---:|---:|---:|---:|
| CUDA Height | 7.13 / 8.44 | 8 / 110 | 39.99 / 139.99 | 199.98 / 500.03 | 101 |
| CUDA Voxel | 8.17 / 9.52 | 10 / 110 | 39.97 / 99.98 | 140.01 / 600.05 | 105 |
| DX12 Height | 2.93 / 3.92 | 89 / 110 | 19.99 / 20.11 | 20.01 / 340.13 | 110 |
| DX12 Voxel | 3.80 / 5.72 | 90 / 110 | 19.99 / 20.19 | 20.00 / 320.04 | 110 |
| CUDA moving Height | 7.53 / 8.49 | 9 / 110 | 40.03 / 80.07 | 160.00 / 280.02 | 104 |
| DX12 moving Height | 3.40 / 4.25 | 90 / 110 | 20.00 / 20.11 | 20.00 / 320.06 | 110 |

See `frame/analysis/*/inputs.csv`, `sculpt.json`, `frames.csv` and `frame/summary.json`. These profiles exclude Nsight and screenshot stalls. No sample subset alone can clear the 33 / 50 ms objective. The four-dab [4.1 results](wave4.1.md) used a different held-frame workload.

CUDA's first L0 selections were at Presents 197 and 195 for Height and Voxel, after release. Both ended at 214 selected L0 pages. DX12 first selected L0 at 57 and 56 and ended at 294 and 296. This is a practical cost of the new ordering. CUDA estimates can span a publication. Held input changes the revision every frame. In-flight new admissions still reject mismatched revisions, while retained replacements can reuse a coherent snapshot of the same stroke. This can leave a whole family waiting for an up-to-date child. The refresh scheduler also prefers the finest retained focus candidate, which can differ from the selected fallback. Track the selected center and generation of every rejected new estimate before attributing the entire delay to either cause. Accepting stale estimates or forcing detail on a brush hit would violate the contract.

### Nsight Systems and Max-Plus

The [method and initial diagnostic](wave5-profiling.md) explain the recurrence, queue joins, assumptions and fitted delay. The final HTML timelines run offline. Use the backend switch, select a window, isolate the path and click an interval to inspect its service and slack. The Node tests enumerated 934 travel and 718 views per brush trace. Chrome also exercised controls at 1,540 and 730 px. Final trace alignment residuals were below 10 µs. Adjacent JSON and CSV files contain all windows and per-frame service.

| Scope | Mean interval | Captured GPU gap | Inclusive host wait | GPU on chosen path | Fitted path delay |
|---|---:|---:|---:|---:|---:|
| Travel CUDA | 19.66 | 19.06 | 13.52 | 0.26 | 17.99 |
| Travel DX12 | 19.93 | 19.42 | 18.58 | 0.31 | 19.33 |
| Held Height CUDA | 20.12 | 17.37 | 4.18 | 0.32 | 15.87 |
| Held Height DX12 | 20.04 | 16.93 | 13.75 | 0.67 | 17.80 |
| Held Voxel CUDA | 23.92 | 21.53 | 3.09 | 0.23 | 14.50 |
| Held Voxel DX12 | 23.14 | 20.02 | 10.96 | 0.68 | 16.21 |

The table uses all 389 travel intervals and the 110 held intervals ending at Presents 56–165. The JSON also retains the old 55–164 window to reproduce earlier diagnostics. GPU gaps denote no captured application workload. Fitted delay includes display pacing, omitted dependencies and driver scheduling. The columns overlap. Summing them would double count time.

CUDA Height fell from 10,405 intermediate refresh submissions to 814 in the aligned active window. Mean wait-to-query gaps fell from about 17.9 to 0.56 ms after the occupancy and frame pacing changes. CUDA compaction still took 1.73 of 2.32 ms mean kernel time on Height and 1.54 of 2.01 ms on Voxel. Height transferred 61.04 MB to device and 5.40 MB back. Voxel transferred 131.38 MB and 22.90 MB respectively. The retained snapshot crosses estimate completion and table reuse. The measurement exposes both repeated worker transfers and the cost of rebuilding geometry. DX12 recorded 880 refreshes and 1,540 editor-thread dispatches per held window. Its aggregate queue trace cannot separate transfer bytes. Investigate reuse and per-page compaction while preserving publication gates, physical binding checks and compute-to-graphics dependencies.

### Repeats and image checks

The second independent stationary replay in `repeat` also met all 440 publication deadlines. Exact / changed and inclusive P50 / P95 in ms were CUDA Height 78/110 and 40.01/220.00, CUDA Voxel 10/110 and 160.04/436.51, DX12 Height 90/110 and 20.01/320.06, DX12 Voxel 92/110 and 20.00/280.01. One changed CUDA Height input had no qualifying inclusive match. CUDA Height varied from eight to 78 exact responses across runs. Keeping that variation visible matters more than a best-case median.

The [gallery](../artifacts/ISOLITH/Wave5/visuals.html) compares raw images against no-edit controls. `visuals.json` records channel differences over four levels inside a 160 × 160 square centered on the cursor and in the remaining image. At frame 300, CUDA Height and Voxel differed from control at 9,352 and 7,220 central pixels. DX12 differed at 9,728 and 7,398. Every case had zero changes above threshold outside the center. Before convergence some runs already differed at frame 45, before the press. At frame 125 CUDA Height had 238,676 differences outside the square, CUDA Voxel 336,609, and each DX12 run 44. Those early images cannot establish isolated brush effects.

All four cancellation saves preserved the original terrain payload hashes. Frame 300 differed from the control by at most one channel level, at 1,321, 1,458, 1,105 and 953 pixels respectively. The PNGs are not byte-identical. Both editors reopened the other's two saves, undid and redid them at revisions 3 and 4 and saved again. The replay captures differed from the original edits at zero central and 139 exterior pixels above threshold in each direction.

Both packaged builds reached frame 300 on Mountain. At 210, 240 and 300 the skylines agree exactly, but the same six clear-color pixels appear in the CUDA slope region at x 820–949, y 250–289. DX12 has none there. A cross-LOD defect remains plausible. The PNGs do not identify a specific triangle or kernel.

### Admission isolation

[Control and edit event differences](../artifacts/ISOLITH/Wave5/frame/paired.json) include first timing differences and signed occurrences. CUDA moving Height had 11 unmatched mesh additions, 11 evictions and 34 unmatched density grants and releases each. Differences started at Present 5, before input. DX12 moving had equal unordered event keys. Neither moving case had a coverage gap after initial coverage. DX12 stationary Height matched its control. DX12 Voxel gained three slots exactly at Present 56.

The [DX12 diagnostic](../artifacts/ISOLITH/Wave5/isolation/dx-admissions.json) and [CUDA diagnostic](../artifacts/ISOLITH/Wave5/isolation/cu-admissions.json) each pair the first 300 requested Presents of Voxel against control. DX12 had 12 extra edit frames draining commit, checked separately for local violations. CUDA planning timing already differed at Present 13. Both gained the same two L0 roots `(128,25,126)` and `(128,25,127)` at Present 56. DX12 requested and admitted those two and L1 parent `(64,12,63)` on that frame. Demand came through the occupancy sweep when the preview changed the source. The refresh queue did not append allocation requests. Across 1,061/1,064 DX12 and 2,633/2,634 CUDA grants, the trace found no grants outside the reported demand or its conservative physical dependency closure. That check measures membership, not causality. The edit still influenced residency indirectly. The stronger no-change requirement fails and is a release blocker.

## Verdicts

| Gate | Decision | Evidence |
|---|---|---|
| Architecture | NO-GO | Pressure floors, physical dependency handling and aggregate storage limits remain divergent or unproven. |
| Residency correctness | NO-GO | Replay passed. Live roots changed under input, pressure lost fine detail and the Mountain slope remains suspect. |
| Interactive sculpting | NO-GO | Input-frame publication, retained slots, history and cancellation passed. Draw convergence and timely exact feedback did not. |
| Editor UI | GO | Shared palette in both original editors, 16 real selections, preset and mode tests and four packaged captures. Scope excludes untested DPI and focus-loss combinations. |
| CUDA performance | NO-GO | Both inclusive objectives missed. Refinement can stall throughout a drag. |
| DX12 performance | NO-GO | Median meets target on the tested edits. Inclusive P95 exceeds 50 ms and travel performance regressed. |
| Release | NO-GO | Quality, latency, admission isolation and legacy deterministic replay remain open. |

## Reproduction

Use a fresh Windows x64 worktree, MSVC, CMake/Ninja, CUDA for the portable build, Nsight Systems, Node, Python 3.11+ with NumPy and Pillow, and the original fixtures. Keep the 4.1 binaries at the baseline path. Give the legacy script the matching baked `assets/scenes/Mountain.layers/0123456789abcdef.voxel`. The original fixture here came from the Wave 4 checkout. The editor runs must be serial on one GPU. Choose a fresh output directory to avoid mixing data.

```powershell
./tools/build_wave41.ps1 -Modes cu,dx -DependencyCache D:/Projects/DX12Project/out/build/release/_deps -Jobs 8
$ns=(Get-ChildItem 'C:/Program Files/NVIDIA Corporation/Nsight Systems*' -Recurse -Filter nsys.exe | Select-Object -First 1).FullName
$params=@{
    Destination='artifacts/ISOLITH/Wave5-reproduction'
    Canyon='E:/ISOLITH4/main/artifacts/ISOLITH/Wave4/run-20261225-223933/dx-live.scene'
    Mountain='E:/ISOLITH41/integration/artifacts/ISOLITH/Wave41/mountain/MountainVirtual.scene'
    Baseline='E:/ISOLITH41/integration'
    TraceDir='E:/ISOLITH4/main/tests/data'
    Nsight=$ns
}
./tools/validate_wave5.ps1 @params
```

The runner consolidates the individual commands used here. It collects failures and returns an error on the unresolved legacy test. The consolidated script was syntax checked. The component steps ran separately over successive builds. Reproduction regenerates all controls and tests on the final source. For the existing evidence layout, use these commands to regenerate the two reports that share pre-handoff controls.

```powershell
$w='artifacts/ISOLITH/Wave5'
python -B tools/report_wave5.py $w --controls verify
python -B tools/compare_wave41_routes.py "$w/frame" "$w/verify"
python -B tools/check_wave5_admission.py "$w/isolation"
python -B tools/test_analyze_wave41.py
python -B tools/test_compare_wave5.py
```

For the optional browser smoke test, set `NODE_PATH` to a Playwright installation and `CHROME_PATH` to Chrome. Use `node tools/test_wave5_browser.cjs "$w/timelines/travel.html" "$w/final-charts/height.html" "$w/final-charts/voxel.html"`. The browser test opens local charts and saves screenshots beside them.
