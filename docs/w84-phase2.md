# Wave 8.4 · Phase 2 decision

Intel UHD 630, DX12 Release, 1280×720, integrated preview, 24-byte FP32 terrain, 512 MiB mesh reference budget, 32 warmup frames removed. Development control from 1baea6d with shared journals and instrumentation. Full diagnostic traces include pipeline and occlusion queries. Use separate timing and image runs to qualify changes.

| Canyon Heightfield, 176 complete frames | GPU P50 ms | Mean critical work ms/frame | Modeled saving at half duration ms/frame |
|---|---:|---:|---:|
| Deferred composition | 16.57 | 17.80 | 8.01 |
| Terrain G-buffer | 8.60 | 7.96 | 3.83 |
| GI raster | 4.15 | 4.73 | 2.37 |
| Shadow 0 | 3.06 | 3.80 | 1.90 |
| Shadow 1 | 2.92 | 3.61 | 1.80 |
| Emit and caps | 2.78 | 0.14 | 0.06 |

The max-plus reconstruction follows queue order, submissions, back-buffer waits, compute publication, two-frame reuse and feedback. Its 9.715 s observed window includes 1.677 s critical residual. No overlapping lanes were added together. Halving one duration holds observed scheduling lags fixed. These sensitivities are upper-level experiments, not forecasts of realized savings. The CPU median was 51.45 ms and graphics span median 45.05 ms. The stationary census was anomalously slow (131.84 ms CPU). Repeat with lighter tracing. Headless Present uses interval zero. Interactive uses interval one. A back-buffer fence can still pace both.

The entrance has a larger deferred cost (41.42 ms P50) and material feedback (8.17 ms). Evaluate shader work first. Inspect probe address/visibility redundancy, W6 shading and sky rejection before changing quality. Inspect the 3.55 depth-passing samples per terrain pixel for near-first ordering. Keep the uncompressed world-position target pending precision proof. Graph logical estimates are 266.3 MB/frame in Canyon Integrated and 536.2 MB/frame with the cinematic look at High. These are models, not memory-controller measurements.

Geometry is independently actionable. In Heightfield the camera already selects 125 nonempty pages from 436 resident. Each shadow and GI raster submits 283 nonempty pages and 3.118 M vertices. Light-space rejection can avoid 1.065 M and 0.044 M vertices respectively. XZ-only GI rejection can avoid 1.933 M while keeping exterior columns. Match indirect count and IA counters, preserve page order and off-camera coverage. Evaluate reuse only with unchanged publication, projection and capture parameters. Avoid stale depth occlusion on edits and camera cuts. GPU queue compute has much less exposed cost. Do not change admission, resolution, probe budgets or detail.
