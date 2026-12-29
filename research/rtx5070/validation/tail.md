# What kept Mountain from staying exact before frame 146?

The P7a Mountain 512 MiB depth diagnostic first reached full visible coverage at frame 99 and lost it again at 101. **Frame 146 began the uninterrupted exact interval through 224. Frame 147 finished publishing the keys used during that interval.** The trace measures a stationary 1280 × 720 view at 8× tiling, 1 texel/pixel and 4,096 pages/frame. Times are host elapsed milliseconds at material trace retirement, including the cost of ownership and depth diagnostics. Use the timing runs for editor performance.

| Frame | Elapsed ms | Visible pixels | Fallback pixels | Current keys absent after publication | Pages published |
|---:|---:|---:|---:|---:|---:|
| 99 | 4,881.002 | 921,200 | 0 | 0 | 2,747 |
| 100 | 4,930.171 | 921,222 | 0 | 0 | 0 |
| 101 | 4,984.263 | 921,222 | 148,038 | 26,014 | 0 |
| 144 | 7,125.847 | 921,337 | 1 | 1 | 5 |
| 145 | 7,170.285 | 921,317 | 2 | 2 | 1 |
| 146 | 7,216.256 | 921,333 | 0 | 0 | 1 |
| 147 | 7,265.435 | 921,306 | 0 | 0 | 2 |
| 148 | 7,308.269 | 921,325 | 0 | 0 | 0 |
| 161 | 7,877.489 | 921,317 | 0 | 0 | 0 |

All rows shown had zero uncovered pixels. Two of the 173,741 keys gathered at frame 145 were new. They were also the only two absent from the live atlas, reconstructed from all withdrawals and publications.

| Signed world (x, y, z, LOD) | First owner mask | Prior publications | First publication | Later gathers |
|---|---|---:|---:|---|
| (3846, 516, 4334, +2) | 2, detail only | 0 | 147 | 161, 177, 193, 209 |
| (3859, 522, 4334, +2) | 2, detail only | 0 | 147 | 161, 177, 193, 209 |

The [gather and coverage shaders](../../../src/shaders/w6Feedback.hlsl) require the full filter footprint at each contributing level. Frame 145 had 921,315 exact pixels and two fallback pixels. The trace deduplicates keys, so it cannot assign an individual fallback pixel to a particular key. Both keys were published directly from frame 145 feedback two frames later, 95.150 ms apart in the trace. Neither was requested at 146 or 147. They did recur at **lag 16**, the [Halton sample period](../../../src/rhi/dxHelper.h). All 173,741 frame 145 requests matched frame 161. Only 173,589 had matched frame 129, so the repeating jitter phase alone did not guarantee identical earlier requests.

**Conditional lower bound.** Both keys are nonroot (+2 versus +8). No earlier request reached either even by recursively applying the [parent filter rule](../../../src/material/frontier.h) to finer keys. This makes them leaves of the observed demand through that point, even though the engine supports finer LODs. For a cold cache, the same request sequence, delayed feedback and generation restricted to roots, observed requests and their ancestors, no priority order could make frame 145 exact. Sustained exact coverage could therefore begin no earlier than 146. This bound does not extend to different visibility, prefetch, prior cache contents or same-frame feedback.

The union of requests in frames 146–224 contained 231,236 keys. The live atlas lacked three of them after 145, two after 146 and none after 147, the last frame with any publication. Over the full run 443,234 of 894,187 historically observed keys were never published. There was no frame when every historical request had been served.

Run `python -B tail.py PATH/TO/ownership/Mountain-512-depth` from this directory with NumPy and the raw trace. The [audit](tail.py) reads run.json, materials.csv and its .owners and .keys streams. [Frame-level churn](churn/Mountain-512-depth.csv) includes the lag-16 intersections and first-seen counts.
