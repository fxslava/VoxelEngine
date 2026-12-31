# Mountain XZ execution study

## Why fewer calls did not reduce Bake in the hierarchy run

[Hierarchy C and D](w17-hierarchy.md#matched-page-generation) used the same Mountain graph on the RTX 5070. The retained traces are in `S10/reports/hierarchy-1798725902369503600/{C,D}/materials.csv`. The generated, support, camera, geological, skipped, surface and Vista page counts agree on **each** of frames 1001–1200. Both modes skipped geology on 98,609 of 149,972 pages. D switched 103,271 pages to XZ, saving 48 calls per page or 4,957,008 evaluations. Bake increased from 17.323 to 17.838 ms across 179 productive frames.

Using the [historical threshold](w17-bake-timing.md) of 512 generated pages leaves 80 matched frames, 135,384 pages and 93,133 sheet pages. Each delta below subtracts the C timestamp interval from D in the same frame. Negative means D was faster.

| GPU interval | Median delta per frame, µs | Total delta, µs | Frames faster in D |
| --- | ---: | ---: | ---: |
| Production Bake | +6.336 | +448.000 | 8 / 80 |
| Classification and geology replay | +4.992 | −557.504 | 11 / 80 |
| Substrate replay | +6.336 | +209.920 | 8 / 80 |
| Vista records replay | −0.240 | −22.656 | 52 / 80 |
| Shared Detail | +0.256 | +32.512 | 34 / 80 |

The production increase persists in large batches. In 69 of these 80 frames, D also spent longer on classification and geology with surface shading and Vista disabled. Several large intervals reverse the sign of the total for this replay. Across all 179 productive frames the median Detail delta was zero, despite a total saving of 531.808 µs. Timing only the aggregate can hide the behavior of most frames. No samples were discarded as outliers.

## Isolate surface and Vista

Run `python -B tools/w17_xz.py` under the owning integration slot's benchmark lock after resolving inputs. The [runner](../tools/w17_xz.py) uses three private copies of the hierarchy D recipe, the same 960 × 540 camera sweep, sky, terrain, two-source graph and Vista. Near vegetation geometry and authored terrain color remain off. Each process exits at frame 1206, before the second sweep and edits. It writes a new `reports/xz-<time>` directory containing one manifest, commands, scene documents, trajectories, frame traces, logs and `summary.json`. The launcher and editable demonstration stay untouched. Use `--order 173` for a reverse-order repeat if necessary.

| Execution mode | Geological rejection | Eligible coating | Eligible Vista grain |
| --- | --- | --- | --- |
| 1 | Opaque halo | XYZ | XYZ |
| 3 | Opaque halo | XZ | XYZ |
| 7 | Opaque halo | XZ | XZ |

Read **3 minus 1** for the surface change and **7 minus 3** for switching Vista grain with the same projected substrate. **7 minus 1** repeats the combined comparison. All modes retain the 3D fallback where the field proof fails. The runner checks the adapter, published shader key, scene and camera script hashes. It lists frames with unequal admission or coverage counters separately and reports matched frames only. Matching counters cannot prove bit-identical page addresses across processes. Within a dispatch the [audit replays](../src/material/geoStream.inl) use identical camera and edit job ranges.

`bake` is the production dispatch with audit counters active. The classification and geology replay includes output stores. The substrate replay adds surface shading. `surface_difference` subtracts those two replays per frame and can be noisy or negative. Vista measures generation of cached records, excluding receiver lighting. None of the replay intervals are additive components of production Bake. Compare medians and totals together. This focused test does not measure unaudited frame rate.

## Isolated replay results

The follow-up run at `056eb31b` used the same RTX 5070 and order 3, 7, 1. See `S10/reports/xz-1798726858331785400/summary.json`. All 200 frames matched the workload checks. Counts reproduced the original C and D totals. Mode 3 used 103,271 XZ pages and zero XZ Vista pages. Mode 7 used 103,271 of each. Both projected modes made 1,898,368 graph calls.

The table reports the **median paired difference in µs per productive frame** for the same 80 large batches. These medians are calculated independently for each interval.

| Change | Bake | Classification and geology | Substrate | Vista records | Faster Bake frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 minus 1, XZ coating | +5.328 | +4.944 | +5.984 | −0.048 | 17 / 80 |
| 7 minus 3, XZ grain | −0.592 | +0.016 | +0.480 | −0.160 | 45 / 80 |
| 7 minus 1, both | +5.568 | +5.728 | +6.880 | −0.224 | 15 / 80 |

The classification and geology replay excludes the graph call. That interval increased in 73 of 80 large batches when enabling the XZ coating. This points to the projection eligibility check and surrounding control flow as the first optimization target. Switching Vista grain alone changed median Bake by less than one microsecond.

Total Bake over all 179 productive frames was 18.766 ms in mode 1, 17.947 ms in mode 3 and 18.248 ms in mode 7. This reverses the earlier ordering of modes 1 and 7. Individual slow dispatches matter at this scale. In frame 1072 all three modes generated 1,823 pages and took 436.384, 181.536 and 333.568 µs respectively. The two runs agree on the direction of the large-batch paired median but leave the total-time benefit unresolved.

## Where to optimize

1. **Share the field work.** [graphClassify](../src/shaders/graphSurface.hlsli#L120-L170) samples the mask for all 64 XYZ sites, then [graphColumn](../src/shaders/graphSurface.hlsli#L24-L71) repeats four height lookups per row and column to prove Y independence. The separate opacity proof still runs. For a fully eligible page with two masks, the projection check alone visits 16 × 2 × 4 = 128 XZ taps. A fast path could compute the height, normal and two mask weights during that proof, return the 16 complete contexts and use the 64-site evaluation only when a column fails. Retain the independent five-pitch halo proof before skipping geology.
2. **Group XZ work into contiguous threads.** [P14b's Morton mapping](../src/shaders/geoBake.hlsl#L24-L35) and [the Y=0 exit](../src/shaders/graphSurface.hlsli#L174-L200) leave group indices 0, 1, 4, 5, 8, 9, 12 and 13, plus those same indices offset by 32. Under consecutive 32-lane scheduling, both waves retain graph work with only eight active sites apiece. The [archived RTX 5070 wave probe](../research/rtx5070/wave.json) measured 32 lanes. This trace has no instruction-issue or occupancy counters. Assigning columns to threads 0–15 would let the second wave bypass graph shading. Keep the existing physical XYZ indices on fallback.
3. **Preserve the storage contract.** Each eligible page writes 16 fragments but retains a full physical slot. [geoBakePage](../src/shaders/geoBakePage.hlsli) still initializes the geological and height planes. [Vista](../src/shaders/geoVegetationBake.hlsli) still generates the per-rule records. The XZ change replaces its grain lattice only. Even a fourfold reduction in graph calls leaves this other work in the batch.

Use mode 1 as the performance control. Validate any projected implementation against identical counters, signed neighboring pages, mask edits, tilted surfaces and excavation. The projected graph evaluates at the captured height, which changes materials with intentional Y variation.
