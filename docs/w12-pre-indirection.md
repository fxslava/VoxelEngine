# Wave 12 · 8× review checkpoint

This is the last measured flat page index. The adjacent [machine-readable results](w12-pre-indirection.json) record the tested source, build and field identifiers, four camera matrices of scale results, CPU paint probes, pool totals, pitch bins and GPU timestamps. The S01 report root contains the native frame files, index.html, raw traces, engine logs, original reference comparison and unmodified field seed. Results came from successive builds. In particular the 8× pool suite predates the configurable feedback shift. The executable identifiers are retained per run.

## Reproduction in a registered integration

Use PowerShell 7.3+, a resolved asset map and Release DX12 on Intel UHD 630. Follow [field generation](w12-geology-fields.md), [policy tests](w12-residency.md) and [generator reproduction](../tools/w12/README.md). Use fresh run directories inside the lease. Stop compilation before measurement. With the verified slot, session, immutable dependency sources and Python dependencies already set, run the following from the integration root.

```powershell
$env:TMP=$env:TEMP="$s/tmp"
$env:PYTHONPATH="$s/py"
python -B tools/isolith_dev.py
./tools/isolith_build.ps1 -Sources C:/ISOLITH/Handoffs/pre-w112-6e38d77/S03/deps -Jobs 5
python -B tools/w12_launchers.py
$fields="$s/reports/fields/granite/Mountain.vvf"
$study="$s/reports/replay"
./tools/isolith_slot.ps1 benchmark @lease -Run {
    python -B tools/w12_tiling.py "$study/tiling" --fields $fields
    python -B tools/w12_pool.py "$study/resident" $fields
    $env:ISOLITH_GEO_TILING='8'
    $env:ISOLITH_GEO_BATCH='2048'
    $env:ISOLITH_MATERIAL_POOL_MIB='256'
    python -B tools/w12_cost.py "$study/cost8" --fields $fields
    python -B tools/w12_authoring.py "$study/authoring8" --fields $fields
    python -B tools/w12_motion.py "$study/motion" --fields $fields
    $env:ISOLITH_MATERIAL_COVERAGE='1'
    $env:ISOLITH_GEO_REFINEMENT='2'
    $env:ISOLITH_GEO_DENSITY='280'
    $env:ISOLITH_MATERIAL_FEEDBACK_SHIFT='1'
    python -B tools/w12_gallery.py "$study/dense" --fields $fields --pose 0 69.94 -30 .30 6
}
```

OpenMountain and OpenMountainCaves both passed 18-frame launcher smoke tests. Review uses 8× tiling at 20 octaves. Reference launchers start at 1×. The combined granite treatment cost 2.696 ms versus 2.251 ms for the discontinued speckle and 2.618 ms for adapted sandstone contacts per 512 pages. Granite uses the unchanged 5,729,472 nonzero ridge samples. Signed 3D topology is a visual adaptation of the approved 2D study. Matched-loop pruning changed no cell or palette IDs in 3,145,728 samples. The separate loop policy test had one near-tie change.

## Cost and quality

The close foreground at 8× resolved 13.59 pixels per material voxel at 30.52 mm. Increasing the fine limit to 7.63 mm yielded 5.63 pixels at density 170 and 3.57 pixels at 280. The 5.38 mm grain remains undersampled. At density 280 the old request limit reported 930 overflows. Doubling the request buffer to 131,072 produced zero, with identical RGB frames 69, 79, 119 and 149. Both reached first full coverage on frame 75. The denser repeated run took 1,251 ms summed decode across 119,926 pages compared with 237 ms across 35,304 baseline pages. Capture windows include asynchronous fills. This is a quality experiment, with no speedup claimed.

At eye height, cold GPU frames measured 23.04 ms median. The 80 warm frames measured 17.35 ms median and 31.94 ms P99 without regeneration. Warm lighting changed from 9.11 to 9.14 ms with bump enabled. The 28,160–28,180 page detail refresh medians were 4.14 ms for gradients, 6.13 ms with axial horizons and 15.69 ms with diagonals. The first three rebuilds overlap the last arrivals. AO and three signed slopes share one 32-bit word. Gradient projection preserves the original surface normal for arbitrary orientations. Signed 8-bit slopes clip at ±4. Synthetic quantization P95 was 0.498°. Relief affects shading only.

The former 65,536-slot control used 16 B per voxel and 1,024 B per 4³ page, 67,108,864 B of payload, 2,359,296 B for the index, 5,242,880 B latent and 6,881,336 B logical scratch. The first geology run at equal slot count used 20 B per voxel and 1,280 B per page, including a separate reusable FP32 height plane. This gives 83,886,080 B payload, unchanged index and 22,872,156 B scratch. The later sparse publication path at a total physical budget of 256 MiB held 209,664 slots, 268,369,920 B payload, 65,536 B unspent, 9,240,576 B allocated index, 16,318,556 B logical scratch and 7,394,888 B peak dynamic host metadata in the sweep. The JSON separates ring staging, padding, table, capacity and useful active bytes.

**GO for review.** Retain 8× as an evaluation setting, axial AO, combined granite, 20 octaves and 256 MiB. Both scenes passed paint, undo, redo and clipping. The saved cave brush probe reopened at 0.875. The terrain subtraction task took 400.47 ms and image motion remained measurable even at a settled pose.

**NO-GO for production.** Cold starts lost two frames of coverage. Flight left small gaps, the constrained legacy warm phase regressed and 8 MiB held only 42.16% exact stationary coverage. The 64–512 MiB runs held at least 99.99966% exact steady coverage with zero uncovered pixels. They exercised about 40,000 active owners. Dense physical capacity alone cannot establish alias-free filtering, fine pitch or full-pool throughput. The higher 1–2 GiB settings remain untested on hardware.
