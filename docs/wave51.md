# ISOLITH 0.5.1 evaluation

The [inheritance matrix](wave51-inheritance.md) freezes the inventory before integration. The following changes build on Wave 5 at `af52f4a`. Keep `develop` at its merge commit while collecting results. A separate local evidence branch can record reports derived from that exact parent without changing the executable revision.

| Area | Wave 5.1 change | Check |
|---|---|---|
| DX12 geometry | Recover conflicting tenant diagnostics against the planned binding | Native residency regressions |
| Both authoring paths | Service selected focus first, preserve finest detail and rotate remaining levels without resetting the queue on every sample | Height and Voxel, full and coarse-only profiles, device-free L1 through L10 |
| CUDA streaming | Allow a coherent same-stroke snapshot to progress for victim-free camera work with slot and generation guards | Cold and travelling input, L0 arrival during hold |
| Camera feedback | Keep a selected family with observed sparse feedback through 32 missing ticks. Regular families still expire after 24. Page cost, pressure, camera cuts and projected error still apply. | Regular and sparse Halton tests and stationary draw stability |
| Deployment | Shared seed discovery, two archives, symbols, launcher suite and Inno Setup | Fresh local profiles, clean PATH, native DLL inspection and SHA-256 |

## Reproduce from a fresh build tree

Use PowerShell 7, Python 3.11+ with Pillow, MSVC, CUDA, CMake, Ninja and Inno Setup. Use the existing source-only dependency cache or omit `-DependencyCache`. Restore the ignored traces, legacy data and scene sidecars described in the matrix. Choose a new output directory for each run. Supply the two saved scene paths through `$Canyon` and `$Mountain`.

~~~powershell
$w='artifacts/ISOLITH/0.5.1'
./tools/build_wave41.ps1 -Modes cu,dx -DependencyCache D:/Projects/DX12Project/out/build/release/_deps -Jobs 8
./tools/package_wave51.ps1 -Canyon $Canyon -Mountain $Mountain -Destination $w
./tools/test_wave5.ps1 -Destination "$w/Logs/Tests" -TraceDir tests/data
python -B tools/smoke_wave51.py $w
python -B tools/bench_wave51.py "$w/Benchmarks" --release $w cu-cold-height dx-cold-height cu-cold-voxel dx-cold-voxel cu-warm-height dx-warm-height cu-warm-voxel dx-warm-voxel cu-pressure-height dx-pressure-height cu-pressure-voxel dx-pressure-voxel cu-moving-height dx-moving-height cu-cascade-height dx-cascade-height cu-cascade-voxel dx-cascade-voxel cu-coarse-height dx-coarse-height cu-coarse-voxel dx-coarse-voxel
python -B tools/report_wave51.py "$w/Benchmarks" --release $w
./tools/package_wave51.ps1 -Destination $w -VerifyOnly
python -B tools/audit_wave51.py "$w/Reports/lineage.json" --target HEAD --evidence
./tools/validate_dx12.ps1 -Build out/w4-dx -Output "$w/Logs/Legacy"
~~~

Run GPU workloads serially. Cold means a new process and session with input at tick 55 during startup. This does not flush Windows or driver caches. Warm and pressure start at tick 420 and require at least 60 consecutive identical selected draw sets without holes or recorded cache turnover immediately beforehand. Pressure limits mesh memory to 384 MiB and rejects any selected L0 through release. Other cases use 1,024 MiB. Density pools and formats differ. Moving uses the travelling stroke. Cascade and coarse turn on expensive per-key diagnostics for correctness only.

Each hold lasts 110 ticks. Audit input publication separately from the first exact revision or a superseding revision on the drawn center cover. Neither proves a pixel changed. Report sample counts alongside percentiles. Track each demanded dirty key to retirement or a current revision after drain. Dormant invalidations may remain pending until demand. Keep the legacy comparison and image checks independent. A local evaluation merge carries no production approval.
