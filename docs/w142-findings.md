# Wave 14.2 pre-correction findings

[Source audit](w142-audit.md) · [Flight and live editor protocol](w142-comparison.md) · [Materials](w142-material-audit.md) · [Lighting](w142-lighting-audit.md) · [Interaction](w142-field-audit.md)

## Motion and recovery

Two independent runs of the original builds covered the same float32 flight with simplified and full lighting. A third pair kept the launchers' different lighting and automatic grass choices on this route. The quality, EV, camera light, pixel extent and material recipe were held constant. This isolates those launcher choices from desktop size, dock layout, profile quality caps and scene startup. It does not predict the exact speed of a particular user's window. All 61 swept checks passed in each build. Minimum downward clearance was 8.948 m. Runtime traces verified matching poses.

| Pair and rendering | Moving GPU mean in ms, 14 → 14.1 | Pages per moving frame | Exact within 15 m | Elapsed seconds to 90% exact within 15 m after stopping |
| --- | ---: | ---: | ---: | ---: |
| Simplified, grass off | 46.68 → 52.08 | 559 → 559 | 15.0695% → 15.0686% | 1.972 → 2.064 |
| Full, grass off | 149.64 → 150.81 | 559 → 559 | 15.0775% → 15.0692% | 6.872 → 6.187 |
| Launcher choices at quality 2 | 54.57 → 144.90 | 559 → 559 | 15.0695% → 15.0676% | 1.956 → 5.970 |

The exposure to under-refined material **lasts longer in seconds** with the heavier rendering choices. Both revisions cross the near-field 50%, 90% and 99% thresholds at frames 377, 380 and 383. Frame 341 begins the stationary tail. In the simplified pair 5–15 m accounts for 2.5% of visible samples, with no samples closer than 5 m. The requested level averages 3.198 in each. Mean resolved level is 5.962 and 5.961. The 15–50 m band covers about 41% of visible samples, with average loss 2.210 and 2.209 levels. In the full pair the nearest band has a deficit of 2.763 and 2.764. These are similar, often **substantial** losses of detail in both releases.

No camera grant regression is evident. With no editing there are zero edit jobs, edit regions, evictions or mid-flight resets. The stock stack tail is empty. The UMA estimate of 3 µs gives an initial grant of 150. Retired samples hit the inherited 0.8 µs cap, the raw grant approaches 566 and the deadband holds 559. The configured 600 µs target is soft. Actual camera bake plus repair averaged 3.94 and 3.68 ms during the simplified pair. No budget or density change is justified by these data. The GPU plan stage varies from 12.52 to 15.80 ms in the simplified pair, 13.09 to 12.23 ms in the full pair, and 17.62 ms on the additional Wave 14 simplified run. There is no consistent direction across the controls.

The sequence viewer exposes the coarse foreground on turns and the same seams resolving when stationary. At 1280 × 720, the moving simplified captures give a Wave 14.1 / 14 mean gradient ratio of 0.99997 overall, 0.99991 on the lower 252 rows, and 1.00000 at the center. Mean absolute luma difference is 0.00205 in 8-bit display units. Small owner-selection differences are possible. The two independent scene sequences are excluded from timings.

The trilinear footprint and mip selection in w6Lighting.hlsli and the 64-phase feedback pattern are shared. 17bf7cc3 clamps the last derivative tap at clipped viewport edges. A resulting zero-length slope fails the existing derivative validity test. The shader falls back on a coarser viable footprint when exact dependencies are missing. TAA runs in all 240 full-lighting motion frames and none of the simplified ones. Its 3 × 3 clamp, depth rejection and history weighting are unchanged. The largest displacement is 6.953 m with 0.0494 rad of yaw, below the pose cut thresholds. The traces establish the pass cost. They do not measure each pixel's history uptake. The equal-lighting controls give no reason to change filtering or the camera scheduler.

## Grass

On the exact accepted Wave 10.1 launcher pose, the two explicit production-mode images agree at 99.997% of pixels at frame 100. In the **automatic** Wave 14.1 capture the foreground is green, midrange amber and distance blue. It agrees with the explicit Wave 14 LOD diagnostic at 99.994% of pixels. This confirms ab429a30 as the mode-selection cause. The older shaded route is recoverable. Both explicit runs read VVM suitability with 1024 chunks and 262144 candidates. At frame 97 they draw 1500, 970 and 272 patches by LOD. Grass is absent from isolated material evaluation in both revisions. The stored terrain albedo still changes the surviving production shader as pages resolve.

## Independent controls

The matched full-lighting sequence confirms the same result. Mean edge contrast ratio was 0.99992 overall and 0.99980 in the foreground strip. All 18 original spatial maps reconcile with both the per-frame and per-band counters. The large orange to purple regions at frame 240 are genuine fallback. The near strip reaches teal last in both builds.

The two Clay runs each use 110 dabs from frames 55 through 164 on Canyon. Frames 75, 120 and 165 show a whole-screen coarse replacement only in Wave 14.1. Frame 180 shows a jagged gap before the two images converge. Switching off the e39d260d coverage policy on the **same 14.1 binary** restores the ridge at every one of those frames. Canyon has no active geological page demand in this case. This separates the geometry experiment from material priority. Wave 14 has transient local seams during the stroke. They remain an important baseline limitation.

The same Mountain field commands show the upper white ridge, thin Talus ribbon and a new high-valued patch in the foreground. Returning to Lit changes the geological facets to red. The original Wave 14 erase leaves red on the field. 14.1 removes it and keeps straight authored RGB at the edge before erasure. The 14.1 renderer also shows Selected correctly when replay primes an ID. The recovery target is tool ownership and predictability. Ordinary row selection should have no visualization side effects. Keep the 14.1 first-use Isolation Box placement and section handle. The box and plane replays change camera position as the gesture evolves, so they are excluded from pixel metrics.

## User-observed transient blackouts

The operator reported two blackouts during the instrumented Wave 14.1 manual run. The same process, PID 8944, remained active and exited normally after 1,387 frames on Intel UHD 630 driver 31.0.101.2141. DRED settings and breadcrumb contexts were active before device creation. No failing Present, device removal, DRED fault or corresponding Intel Graphics, Application, System, kernel PnP or WER event was recorded in the accessible logs from 18:34:00 to 18:36:20 local time on 2026-12-30. Access to system crash dumps was unavailable. The application log includes 11 swap-chain resizes, all interval zero, FLIP_DISCARD, tearing enabled, two buffers.

The desktop was 1920 � 1080 at a reported 59 Hz. Five Windows maximizations gave a 1920 � 1009 client with a 1185 � 883 docked scene. Restoring to a narrow 902 � 900 or 902 � 523 client yielded 167 � 774 or 167 � 397 scene targets. The material pool filled, evicted 144,841 pages and recorded zero feedback overflow. It reset once at startup. The longest gap between consecutive material trace rows after startup was 819 ms around a window border change. Elapsed trace rows are not direct presentation measurements. The original build did not timestamp every Present and fence poll. The blackouts have no individual timestamps. A Windows display output interruption, driver or compositor transition remains possible even though an application device removal was not observed.

The manual run stores the exact flags, binary hash, client transitions, engine log, error log and frame traces under `141/windowManual`. Later runs must keep the actual integrated profile, both source fields, automatic grass, full lighting, material settings and real client sizes. Changing the quality override used by the earlier headless comparison would invalidate a presentation comparison.
