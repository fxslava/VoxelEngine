# RTX 5070 hardware qualification

**The production Bake kept the SMs busy, with 81.61% instruction issue and only 1.03% DRAM read throughput in sampled intervals.** A wider wave did not rescue divergent arithmetic. Native half arithmetic was slower in both the diagnostic recurrence and the large P5 batches. These results apply to the frozen generator, this DXC toolchain and driver. No generator was modified for fitness testing.

## Sampled hardware counters

Nsight Systems 2026.2.1, NVIDIA GB205, general GB20x metrics, 10 kHz, native DX12, AO 1, 8,192 pages. Each row represents 400 isolated timed command lists, each containing one candidate's Bake and Detail. The times below include profiler overhead. Use the separate paired GPU timestamps for ranking.

| Candidate | Median profiled list µs | Samples | SM Issue % | Compute Warps in Flight % | DRAM read % | DRAM write % |
|---|---:|---:|---:|---:|---:|---:|
| Ref | 854.51 | 2,370 | 79.93 | 46.78 | 1.01 | 0.42 |
| X6 | 834.25 | 2,285 | 80.23 | 46.84 | 1.03 | 0.55 |
| P7a | 780.84 | 2,062 | 81.61 | 46.19 | 1.03 | 0.51 |
| P14b | 386.58 | 497 | 79.81 | 54.89 | 1.04 | 0.34 |
| X4 | 790.72 | 2,114 | 80.89 | 54.70 | 1.03 | 0.52 |
| P16 | 556.28 | 1,177 | 77.86 | 30.98 | 1.03 | 0.40 |

[Counter samples](counters.csv) are device-wide. We matched profiler timestamps to ExecuteCommandLists ranges and discarded the upload and both validation lists. For each timed list we removed the first 110 µs and last 150 µs to reduce boundary effects and exclude the short Detail tail. This favors the interior of Bake. Every list contributed at least one sample. P14b has fewer samples because it runs faster. SMs Active averaged at least 99.99% in each trace.

The percentages are simple means of the retained samples, with equal weight per observation. **Compute Warps in Flight is sampled occupancy.** The trace does not give a whole-dispatch duration-weighted occupancy or a per-shader register allocation. The values come from the profiler's integer throughput percentages. Means below 1% reflect a mixture of quantized readings. The profiler also reported denied access to the Windows Perf event source and no NVTX events. Its GPU counter and DX12 workload tables contained all six captures. [Trace hashes](traces.json) bind each private shader pair and frozen dataset to its SQLite export.

The [Nsight Systems metrics guide](https://docs.nvidia.com/nsight-systems/UserGuide/) defines four instruction issue slots per SM cycle. P7a's sampled issue corresponds to about 3.26 instructions per SM cycle, a conversion from the percentage. P14b's much shorter duration at slightly lower issue indicates that the number and nature of operations matter more than maximizing issue alone. The simultaneous high SM activity and low DRAM traffic make external bandwidth saturation unlikely here. No L1 or L2 hit rate was collected.

## Wave size, pressure and control flow

The diagnostic Wave shader returned **32 lanes for all 131,072 samples** on the 2,048-page input, corroborated independently by Counts. The [UHD 630 evidence](../../uhd630/evo/counts.json) records 16 lanes. At the stone loop the RTX run counted 343,202 active lanes across 12,147 wave visits, or 88.29% participation versus 89.46% on Intel. The denominator uses the observed width. This is utilization within one branch, distinct from resident warp occupancy. The reference averaged 480.93 hash evaluations, 246.09 site visits and 48.57 octave steps per voxel. [Counters and readback hashes](counts.json) are from separate instrumented shaders, excluded from speed measurements.

The [RTX 5070 is compute capability 12.0](https://developer.nvidia.com/cuda/gpus). The [Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) lists 48 resident warps and 65,536 32-bit registers per SM. A 64-thread Bake group uses two 32-lane warps. For illustration, at 64 registers per thread the register-only ceiling would be 16 groups or 66.7% occupancy. At 96 registers it would be 10 groups or 41.7%. These hypothetical limits ignore allocation granularity, scheduling and other resource constraints.

The [DXIL table](dxil.csv) gives a separate static pressure proxy. We computed peak live SSA values by propagating uses across the control-flow graph, including predecessor-specific phi operands. A structure, pointer, predicate, half and full-width scalar each count as one definition. The driver may split, combine, reschedule or eliminate them. There is no conversion from these counts to physical registers or spills.

| Bake | Static operations | Peak live SSA | Conditional branches | Selects |
|---|---:|---:|---:|---:|
| Ref | 12,051 | 96 | 139 | 250 |
| X6 | 11,775 | 92 | 139 | 250 |
| P7a | 10,950 | 94 | 145 | 251 |
| P14b | 10,749 | 99 | 133 | 358 |
| P16 | 11,392 | 105 | 139 | 452 |

P16 combined high static pressure and the lowest sampled occupancy. P14b had more live values than Ref yet higher sampled occupancy. Static counts alone cannot diagnose register limits. S2 reduced peak live values from 96 to 92 and improved paired Bake speed by 1.218× at 128 pages, 1.048× at 2,048 and 0.997× at 8,192. Its benefit was specific to smaller batches.

All 99 stage bodies across 49 builds matched the archived instruction sequences after removing comments and non-body metadata. The archive used dxcoob 1.9.2602.17 and this run used 1.8.2502.11. Object hashes differ. Body equivalence cannot establish identical machine code. A static operation is one DXIL statement, independent of loop trip count. FP columns count explicit add, subtract, multiply, divide, remainder, negate and multiply-add operations. Reads and writes count buffer and texture intrinsics, excluding constant-buffer loads.

## Controlled DX12 measurements

The independent [diagnostic shaders](probes.hlsl) ran in a [native Release harness](probes.cpp). Six warm-up blocks preceded 41 randomized blocks with seed 5070. Each probe used GPU timestamps around dispatches and UAV barriers. The fence and one MiB checksum readback were outside the interval. Reported rates divide useful work by median time. [Raw timings](probes.csv) preserve order, ticks, frequency and checksum. [Summary](probes.json) includes paired time ratios and P10–P90 spreads.

| Workload | Median µs | P10–P90 µs | Effective rate |
|---|---:|---:|---:|
| FP32 vector | 136.960 | 136.352–139.456 | 31.36 TFLOP/s |
| FP32 scalar | 136.992 | 136.384–139.840 | 31.35 TFLOP/s |
| Native FP16 vector | 245.856 | 244.704–247.232 | 17.47 TFLOP/s |
| Native FP16 scalar | 245.792 | 244.640–245.888 | 17.47 TFLOP/s |
| FP32 uniform branch per wave | 138.976 | 138.432–140.320 | 30.90 TFLOP/s |
| FP32 alternating lanes | 273.472 | 272.192–273.600 | 15.71 TFLOP/s |
| Repeated 2 MiB working set | 209.696 | 209.504–209.792 | 1,280 GB/s |
| Swept 256 MiB working set | 399.264 | 394.496–401.856 | 672 GB/s |

**Arithmetic.** Each of 1,048,576 threads runs four independent chains of 512 MADs each. One MAD counts as two useful FLOPs. The native half shader has half-typed MADs and eight width conversions outside the loop. Both HLSL forms lowered to scalar DXIL operations with different phi ordering. The scalar and vector checksums agree within each precision, and paired median times differ by at most 0.03%. This tests dependency chains with the given coefficients and conversion costs. It cannot determine the peak rate of packed device instructions.

**Generator transfer.** P5 introduced 362 half arithmetic operations and 222 width conversions into X1's Bake. Median paired X1/P5 Bake time ratios were 1.039, 0.928, 0.917 and 0.874 in ascending batch order. Half arithmetic offered no consistent advantage. Scalar site math S1 improved RTX Bake by 1.010× at 2,048 pages versus 0.992× in the [original Intel pairing](../../uhd630/evo/g1-2048.csv). Group-shared integer keys X4 gave 1.073× versus X1 on RTX and 0.955× in [Intel generation 3](../../uhd630/evo/g3-2048.csv). Shared work is worth evaluating per architecture and per batch.

**Branches.** Each FP32 thread executes one equally long path. Selecting the path by bit 0 instead of bit 5 makes adjacent lanes alternate instead of moving a wave together. This cost 1.97× in paired time. It isolates a severe divergence case. The real stone-loop participation above is much higher, so this ratio should not be applied to Bake.

**Memory.** Both copies execute 128 dispatches with one UAV barrier per dispatch and 256 MiB of logical read-plus-write traffic. One repeats the same source and destination MiB. The other visits 128 consecutive disjoint MiB pairs. The 1.90× difference is consistent with reuse. These effective rates include command overhead and any cache service. They do not measure physical DRAM byte counts. In the 2,048-page replay, instrumented field directory and sample accesses requested 20.65 MiB before caching. The stone traversal revisited 92.09% of lattice positions by coordinate overlap. That is an opportunity for arithmetic reuse, independent of cache hit rate.

## Reproduction

Use a fresh private replay evidence directory in the same slot. Start from the sparse integration checkout in an x64 MSVC developer environment with DXC on PATH. The parent campaign prepares `$r` with the frozen inputs, candidate folders and Release replay executable. Resolve `$slotTool` to the registry-aware script and `$id` to the leased Slot and Session arguments. Keep TMP and TEMP inside the lease.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$hardware = (Resolve-Path research/rtx5070/hardware).Path
& $slotTool build @id -Run {
    & "$hardware/build.ps1" -Output "$r/hw"
    # Omit this build.py call if already built as part of the campaign.
    python -B tools/evolution/build.py $r Wave Counts Reuse
}

$nsys = 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.2.1/target-windows-x64/nsys.exe'
$env:GEO_ADAPTER = 'RTX 5070'
& $slotTool benchmark @id -Run {
    Push-Location "$r/hw"
    try {
        ./probes.exe > probes.csv 2> probes.log
    } finally {
        Pop-Location
    }
    $env:GEO_PAIR_SEED = '507002'
    $env:GEO_SAVE_RAW = '1'
    try {
        ./tools/evolution/measure.ps1 -Root $r -Label counts -Dataset p2048 -Rounds 2 -Ids Ref,Wave,Counts,Reuse
    } finally {
        $env:GEO_PAIR_SEED = $null
        $env:GEO_SAVE_RAW = $null
    }

    foreach ($candidate in 'Ref','X6','P7a','P14b','X4','P16') {
        $dir = "$r/profile-$candidate"
        New-Item -ItemType Directory "$dir/Ref" | Out-Null
        Copy-Item "$r/$candidate/*.dxil" "$dir/Ref/"
        Copy-Item "$r/p8192.bin","$r/fields.bin" $dir
        Push-Location $dir
        try {
            & $nsys profile --trace=dx12 --dx12-gpu-workload=individual `
                --sample=none --cpuctxsw=none --gpu-metrics-devices=0 `
                --gpu-metrics-frequency=10000 --export=sqlite -o trace `
                "$r/replay.exe" p8192 400 1 diagnostic Ref > log.txt 2> stderr.txt
        } finally {
            Pop-Location
        }
    }
}
python -B "$hardware/inspect_dxil.py" $r
python -B "$hardware/summarize.py" $r
python -B "$hardware/counters.py" $r
```

The replay CLI requires the literal first ID `Ref`. Each profiler run therefore uses that local alias for one candidate in a fresh folder. The extractor verifies the actual DXIL hashes against [dxil.csv](dxil.csv) and both input hashes against the frozen archive. The ranking runs use the real Ref and original candidate names throughout.

For offline review, `python -B research/rtx5070/hardware/counters.py` reproduces the table from the compact samples. The three XZ readbacks preserve source instrumentation and wave observations. The full profiler exports and compiled objects stay in the held slot.
