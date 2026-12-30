# Vista vegetation GPU replay

This microbenchmark uses the unmodified [evolution DX12 replay](../tools/evolution/replay.cpp) with two compute passes. It does not start an editor. Use it to compare the costs of specific operations on one adapter. It does not predict an integrated frame rate.

## Run in a leased sparse checkout

Use an x64 Visual Studio developer PowerShell, the Windows SDK with DXC, and Python 3.11+ with NumPy and cbor2. Set the slot, owning session and registry-aware slot tool for your lease. Set the library to a verified read-only directory containing ShortGrass, DryGrass and FloweringGrass .isodist files. Use a fresh output directory per run. On the test machine the launcher in S08 uses the locally extended slot tool.

~~~powershell
$env:TEMP=$env:TMP=(Resolve-Path "$slotRoot/tmp").Path
$id=@{Slot=$slot;Session=$session}
$output="$slotRoot/reports/bench"
$PSNativeCommandUseErrorActionPreference=$true
& $slotTool build @id -Run {
    python -B tools/vista_bench/run.py build $output $library
}
& $slotTool benchmark @id -Run {
    python -B tools/vista_bench/run.py measure $output --adapter 'RTX 5070'
}
~~~

Use --optics followed by the training directory from the [directional acquisition](w153-optics.md) to enable Table and StatisticalTable. The directory must contain a *-train.npz file per input species. The runner fits the four coefficients and the 6 � 6 � 10 half-precision table to identical acquisitions. It checks both shaders against independent CPU reconstruction at sampled directions with a 0.0002 maximum absolute tolerance. These checks exercise GPU implementation accuracy. Use the separate held-out directions and seeds to assess model error.

The build command accepts --pages 256 through 16384 and a subset such as --variants Generate Grain Statistical Projected. Ref is always included. Measurement defaults to 24 timed rounds after four unreported warm-ups. Use --rounds with an even integer of at least four. The seeded order changes every pair and reverses within each pair.

Read bench.json for the source and binary hashes, input identity and selected variants. timings.csv contains raw GPU timestamps converted to microseconds. summary.json contains medians, P95 and output statistics. The two negative rounds validate completeness and bit stability after distinct buffer fills. The runner rejects missing samples, poison-dependent output, non-finite values, incorrect normal lengths and out-of-range visibility. Only nonnegative rounds enter the summary. Readbacks, device setup, shader compilation and image capture are outside dispatch timings. The replay resolves timestamps once per round and fences between rounds.

## Interpretation

The default workload covers 8,192 signed virtual bricks at level five. Each brick has 64 receiver samples. The generation pass invokes the production vegetationBake function with the three active asset records and fills the replay buffer tail. Ref writes zeroes of equal size. Both controls execute the same receiver position and output stores. Inspect the bake_us difference between Generate and Ref. All other candidates run the same generation dispatch as Generate. Use detail_us to compare their receiver costs. The overall total_us also includes transition and barrier work.

| Variant | Timed receiver work |
| --- | --- |
| Ref and Generate | Write sample coordinates to a 16-byte output |
| Cluster | Bilinear top projection, premultiplied pigment, local normals, independent ground visibility, leaf visibility, roughness and variance |
| Grain | Production two-band vegGrain interpolation and derivatives |
| AO and Normal | Grain plus analytic visibility or tangent reconstruction |
| Reflectance | Weighted three-species coefficients, normalized directional inputs, shared vistaResponse |
| Table | Three trilinearly interpolated per-species FP16 tables with signed relative azimuth |
| Palette4, Palette8 and Palette16 | Grain plus a weighted blend using one lookup per species in a luminance quantile table |
| Statistical | Integrated material, analytic ambient visibility and direct response on a controlled substrate |
| StatisticalTable | Statistical with the same LUT alternative |
| Projected | Statistical with the four-tap cluster update |

The material combinations are controlled research shaders. They use a constant three-species density ratio, synthetic directions, a flat receiver and a single projection mip. The harness omits geometry, streaming, distribution mask traversal, terrain shadows, full sky transport and postprocessing. Some stages share inputs and intermediate operations. Their times cannot be summed into per-feature frame costs. Each output is observable through validation, so compiler dead-code elimination can remove unrelated calculations. The cost of output bandwidth and dispatch overhead can dominate these small kernels.

The version 3 input path uses saved visibility, roughness, variance and reflectance coefficients. Palette tests resample the saved weighted palette at three quantile resolutions. Version 2 uses the measured untinted colors, normals, coverage and dimensions with neutral visibility, fixed roughness and the shared response defaults. Its quantiles come from coverage-weighted texels. The version 2 path is useful for timing channel access and cannot establish AO quality. The benchmark does not alter the source library or replace the editor's palette extraction.

## RTX 5070 observation

The S08 reports/bench-full run used the v3 S08 clusters-stats library, the 128² ShortGrass mip, training matrices in reports/optics, 8,192 bricks, 524,288 receivers and 24 measured rounds. The build used the front-lit phase term in the integration shader (vistaOptics SHA-256 prefix 6ffcffd0). The generation control took 6.02 µs for the entire batch. Writing the real moments and grain took 14.18 µs. Both use identical output sizes. These times exclude geology generation.

| Receiver | Median µs | P95 µs |
| --- | ---: | ---: |
| Ref | 5.84 | 7.39 |
| Generate | 5.79 | 6.75 |
| Cluster | 12.56 | 14.36 |
| Grain | 10.85 | 11.56 |
| AO | 10.19 | 11.60 |
| Normal | 11.04 | 12.27 |
| Reflectance | 6.94 | 8.03 |
| Table | 16.54 | 17.63 |
| Palette4 | 12.02 | 14.13 |
| Palette8 | 11.94 | 12.95 |
| Palette16 | 11.94 | 13.99 |
| Statistical | 16.93 | 18.14 |
| StatisticalTable | 27.14 | 28.13 |
| Projected | 26.78 | 28.06 |

All 14 variants wrote deterministic data. The peak sampled transfer differences from CPU reference were 6.03 × 10⁻⁸ or less for the analytic shader and 1.12 × 10⁻⁷ or less for the table. The directional table increased the median cost of the combined statistical receiver by 60%. It also requires 720 bytes per species compared with 16 bytes for four FP32 coefficients. The table remains useful as a higher-quality reference. The three palette resolutions were within 1% on this workload. The AO kernel outputs the scalar grain and visibility, allowing DXC to omit unused derivatives. Its lower time than Grain does not imply a negative AO cost.
