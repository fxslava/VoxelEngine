# ISOLITH Wave 8.3 · GPU-driven geometry on shared memory

These are the experimental checkpoint defaults. See [0.8.3 development integration](release-0.8.3.md) for the promoted integrated profile and current launchers.

## Running the evaluation

Each ZIP is a self-contained Release DX12 editor with one pinned terrain scene and Foundry. Extract the entire archive to a writable directory. **Evaluate.cmd** runs the 24-byte, capacity-reuse experiment. **Control.cmd** uses 60-byte exact prefix packing. Both use the integrated profile and a 512 MiB reference budget. The root launchers next to the ZIPs expand their own edition on first use. Open **index.html** for the measured gallery or **Timeline.html** for the queue comparisons. The reports run offline.

Use **LaunchCanyon.cmd** or **LaunchMountainCaves.cmd** inside the corresponding extracted directory for custom settings. These launchers inherit environment variables. The two presets clear inherited ISOLITH settings. Keep the scene bundle intact. The launchers request DX12 explicitly. No CUDA runtime, driver or kernel is required. The native CUDA path was left unchanged and has not been run on this adapter.

## What changed

The reference is the Wave 8.2.1 handoff f8accb4f6556557d7ac90b39bc62542e7388b01c. Its only change over verified 54a3777d60d19a26cd8cea6002579dab3da16167 is documentation. The same verified editor was replayed from a slot-local copy. The package receipt records the editor source commit. The publication manifest identifies the later review checkpoint. Packaging checks that sources, assets and build configuration did not change in between.

See [the findings and limitations](w83-results.md), [the dispatch audit and diagrams](w83-batching.md), [placement models and queue lifetimes](w83-allocator.md) and [the vertex field audit](w83-vertices.md) in the checkout or Reports folder. Relative source links in those audits are for the checkout.

| Process option after ISOLITH_ | Default | Scope |
|---|---:|---|
| DENSITY_BATCH | 0 | Maximum pages per Generate dispatch, 1–64 or 0 for the full input |
| MESH_BATCH | 0 | Maximum pages per incoming Count, ScanPages and Emit dispatch, same range |
| FLAT_GROUPS | 0 | 1 maps local group and page into X for density and MC cell passes |
| PACK_CELLS | 0 | 1 packs exact case and relative offsets into 16 bits and stores subblock origins |
| VG_ALLOCATOR | 0 | 0 exact, 1 passive append, 2 capacity reuse |
| VG_HEADROOM | 0 | Eighths on growth, evaluate 0, 1, 2 or 4 with allocator 2 |
| VERTEX_BYTES | 60 | 60, 48, 32, 24 or 16. Only 16 approximates normals |
| VERTEX_EQUAL_DETAIL | 1 | Preserve reference vertex limit. 0 instead spends the full physical budget |
| VG_SCRATCH | 32 | Incoming page capacity, 9–64 |
| VG_FRAME | scratch | Combined admission and refresh ceiling, 9 to scratch capacity |
| VG_CAMERA | 24 | Camera admission cap, 1–64 |
| VG_REFRESH | 8 | Dirty grants outside active focus, 8–63 |
| VG_SCULPT | refresh | Dirty grants during active focus, 8–63 |
| VG_TARGET_US | 0 | Optional compute target in microseconds, 0 disables, maximum 500000 |
| DENSITY_SLOTS | automatic | Existing 512–1536 density slots on this build |
| MESH_MIB | automatic | Existing pair budget, minimum 128 MiB. The authored setting remains an upper limit |
| BRUSH_BATCH | existing | Private authoring queue. Independent from public density refresh |

The shared frame cap reserves room for eligible dirty work first, with one camera lane kept available. Nine is the lowest experimental **frame** cap because eight L0 consumers can share one edited owner. Width one still processes an entire granted cohort in a single submission. The original Vista sort, protection, progress epochs, fine refresh, parent prerequisites, focus retry and revision gate remain active. A larger grant can include more neighboring faces. It cannot guarantee that a missing source or a raced revision will become ready. Family traces retain these exceptions.

Adaptive mode timestamps the density-through-mesh interval using two queries per frame and the existing retirement fence. On a nonempty result over 110% of target or under mesh pressure, the controller cuts the next ceiling by one quarter, down to nine. Below 85%, a saturated grant admits two more up to the configured frame limit. This reserves bounded memory and never waits for a new timestamp. It has two ticks of lag, sees fixed movement and cap costs, and cannot guarantee a graphics frame deadline. Frame grant markers expose each decision. Keep adaptation off unless it improves the measured workload.

## Reproduction

Use PowerShell 7.3+, a new leased integration checkout, a VS x64 developer environment with Ninja and CMake, Git LFS assets, Python 3.12 and Pillow. Direct TEMP and TMP into the lease. Set the Python module search path for tools and dependencies. Run these commands from the checkout with the variables for your own slot, session and fresh output paths. The original traces are read-only.

~~~powershell
$env:TEMP=$env:TMP="$lease/tmp"
$env:PYTHONUTF8='1'
$env:PYTHONPATH="$lease/integration/tools;$lease/py"
$root="$lease/reports"
$pkg="$lease/candidate/DX12"
cmake -S . -B out/w4-dx -G Ninja -DCMAKE_BUILD_TYPE=Release -DVOXEL_ENABLE_CUDA=OFF
cmake --build out/w4-dx --parallel 5 --target EditorApp VoxelTests VgBench
./out/w4-dx/NativeVoxelTests.exe
./tools/test_isolith_slot.ps1 -FixtureParent "$lease/tmp"
python -B tools/package_integrated.py assemble "$lease/candidate"
./tools/vg83_micro.ps1 -Slot $slot -Session $sid -OutputRoot "$root/micro"
./tools/vg83_formats.ps1 -Slot $slot -Session $sid -OutputRoot "$root/formats"
./tools/isolith_slot.ps1 benchmark -Slot $slot -Session $sid -Run {
    $PSNativeCommandUseErrorActionPreference=$true
    foreach ($mode in 2,1,0) {
        $env:ISOLITH_VG_ALLOCATOR="$mode"
        $env:ISOLITH_COPY_WORDS='1'
        ./out/w4-dx/tests/Release/MeshGpuTests.exe
    }
    $env:ISOLITH_DENSITY_BATCH='1'
    ./out/w4-dx/tests/Release/NativeDensityTest.exe
    Remove-Item Env:ISOLITH_VG_ALLOCATOR,Env:ISOLITH_COPY_WORDS,Env:ISOLITH_DENSITY_BATCH
}
$opts=@{Slot=$slot;Session=$sid;Package=$pkg;OutputRoot="$root/live";DeltaProfiles=$true}
./tools/vg83_suite.ps1 @opts -Experiments Control,Append,Fit,V24,V16,V32,V48,Combined -Shots
./tools/vg83_suite.ps1 @opts -Experiments Wide,Adaptive,Clean,Timed,Fast,NoShot,Repeat
./tools/vg83_suite.ps1 @opts -Experiments Combined,Control -Cases Cave,Flight -Shots
./tools/vg83_suite.ps1 @opts -Experiments Control,Combined -Cases CaveClay,Boundary,Smooth,Clay,Empty
./tools/vg83_suite.ps1 @opts -Experiments Combined,Control,Physical -Cases Flight128,Flight256
./tools/vg83_suite.ps1 @opts -Experiments Physical,Focus,FocusPhysical -Cases Height
./tools/vg83_suite.ps1 @opts -Experiments Combined,Control -Cases Clay256,CaveFlight
~~~

Every suite entry starts a new process with a private profile. The optional DeltaProfiles switch stores only changed 64 KiB blocks of the disposable recovery copy against its packaged terrain asset. The encoder verifies both SHA-256 digests by reconstructing the file before replacing this new run's scratch copy. The authoring journal and original package remain intact. Restore with `python -B tools/vg83_recovery.py base.vta terrain.vta.delta --restore new-file.vta`. The chosen base must match exactly.

For an additional debug run, add the following command inside a separate benchmark lock. Debug timing is excluded from all comparisons.

~~~powershell
./tools/isolith_slot.ps1 benchmark -Slot $slot -Session $sid -Run {
    python -B tools/vg821_run.py $pkg "$root/debug" full Boundary --diagnostics --set VG_ALLOCATOR 2 --set VERTEX_BYTES 24
}
~~~

Use the allocator replay instructions in the allocator audit to populate `reports/pool/policies.csv`. After the last hardware run, generate the review into a fresh directory. Reusing an output directory resumes an interrupted reduction using the existing immutable captures. Use a new directory after changing inputs.

~~~powershell
python -B tools/vg83_report.py "$root" "$lease/review"
python -B tools/vg83_verify.py "$lease/review"
python -B tools/vg83_package.py "$pkg" "$lease/review"
./tools/vg83_publish.ps1 -Slot $slot -Session $sid -Stage "$lease/review"
~~~

The publisher verifies the extracted ZIPs under the adapter lock, runs their evaluation launchers through 35 frames, checks log markers, hashes the published tree and updates the Wave8.3 pointer only after success. Publication is local.

## Interpretation

- **Hardware** includes command queue timestamps, GPU pass intervals, CPU markers, frame intervals, draw proofs, raster LOD coverage and driver-reported process memory usage. Clock intervals can include preemption. The GPU clock separation between geometry submissions is an upper bound on idle time within that interval. Graphics and private queues may still run. The submit marker interval includes ExecuteCommandLists, signal and the graphics wait enqueue.
- **Derived work** uses executed stage rows, descriptor counts and shader launch rules to reconstruct dispatches. Timing a whole stage does not isolate a barrier. The original explicit UAV ordering remains. The per-stage marks include preceding barriers. Workgroup counts, declared scratch and operation payloads cannot determine register pressure, achieved occupancy, utilization or memory-controller bandwidth. No hardware counter capture was available for these runs.
- **Logical payload** counts copied vertices once, excluding read traffic. New writes include incoming bodies and regenerated caps. Reuse frames emit no vertices. Density and MC per-page costs divide total active-stage time by total incoming jobs. MC includes classification, segmented scan and emission. Global preflight, compaction, caps and copies remain separate. Pages per second count both additions and refreshes over the first-to-last submit interval. The memory table reports resource widths and process-wide UMA usage separately.
- **Offline models** use the recorded history, including actual owner changes. A replay of mouse positions can change time-integrated brush strength, asynchronous staging, feedback or lighting. Read the matched-tick comparisons and the pressure controls before attributing a frame delta to one kernel. Screenshots stall the editor. Use the no-shot runs for latency conclusions.
- **Input matching** joins each changed input to a matching or later same-stroke revision and the end of the corresponding terrain pass. The center-pixel proxy additionally requires page agreement inferred from the raster sample. It cannot establish primitive identity or display latency. Exact and coalesced counts are separate in each summary. The Max-Plus timelines use observed durations with reconstructed edges and signed clock residuals. Their sensitivity estimates are analytical.

