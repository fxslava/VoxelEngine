# Where a reading around 100 FPS is plausible

The strongest match is stationary **Mountain, P7a, 512 MiB, 0.5 texel per pixel**, 8× tiling and the original CPU planner with 2,048 pages per frame. A 120-interval rolling rate stayed between 95 and 105 FPS at every endpoint from frame 201 through 224. The final 64 intervals averaged **103.33 FPS**, then rapid flight averaged **72.19 FPS**. P14b also reached the same neighborhood. No saved capture identifies the exact session that prompted the question.

These are rates at which the application retired material records. The [editor readout](../../../src/editor/editorUI.cpp) displays ImGui's frame-rate estimate. These headless captures contain neither that history nor a display presentation trace. They cannot establish scanout FPS. The interactive launcher also uses a different [configuration](../Interactive.cmd) with 1.0 texel per pixel and 4,096 pages.

## Stationary references

Frames 161–224 use the same fixed Close pose, 1280 × 720, native DX12 Release, interval zero and no engine frame limiter. The first six rows use 2,048 pages per frame. The final two use 4,096 pages. Values are from a single launch per configuration. CPU, GPU and Present are means in milliseconds. Present measures time inside the CPU call and overlaps the CPU frame. Wall P95 uses retirement intervals. Δ P95 measures the magnitude of the change in consecutive intervals. The last column sums time in individual 9–11 ms intervals.

| Scene | Shader | MiB | Target | Path | Wall FPS | CPU | CPU plan | GPU | Present | Wall P95 | Δ P95 | 9–11 ms time |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mountain | P7a | 512 | 0.5 | Original | 103.33 | 9.684 | 7.703 | 1.211 | 0.170 | 12.574 | 4.129 | 162 ms |
| Mountain | P14b | 256 | 0.5 | Original | 99.02 | 10.146 | 8.007 | 1.210 | 0.179 | 12.520 | 4.083 | 252 ms |
| MountainCaves | P7a | 512 | 0.5 | Original | 104.16 | 9.618 | 7.363 | 1.304 | 0.143 | 11.384 | 3.136 | 343 ms |
| MountainCaves | P14b | 512 | 0.5 | Original | 101.83 | 9.839 | 7.656 | 1.297 | 0.131 | 11.830 | 3.483 | 244 ms |
| Mountain | P7a | 512 | 1 | Original | 24.78 | 40.347 | 36.626 | 1.469 | 0.243 | 43.522 | 4.481 | 0 ms |
| Mountain | P14b | 512 | 1 | Original | 24.63 | 40.534 | 36.878 | 1.444 | 0.232 | 43.814 | 4.133 | 0 ms |
| Mountain | P7a | 512 | 1 | GPU 8× | 472.14 | 2.115 | 0 | 1.918 | 1.033 | 2.571 | 0.863 | 0 ms |
| Mountain | P14b | 512 | 1 | GPU 8× | 476.49 | 2.105 | 0 | 1.912 | 1.060 | 2.565 | 0.578 | 0 ms |

The original planner consumed about 80% of the CPU frame in the first row **even with zero pages generated**. Raising the target also changes the replay's refinement settings. The corresponding 1.0 trial spent 36.626 ms per frame in CPU planning, again with zero generated pages in this interval. A faster generator alone cannot recover that time. The later GPU path moved planning off the host and changed sampling, the budget and instrumentation. Its rapid-flight wall rates were 222.65 FPS for P7a and 233.49 FPS for P14b, each over only 12 intervals. See [feedback results](../feedback.html) for the corresponding quality and workload.

## Reproduction and limits

Run `python -B fps.py` in this directory to read the [retained frame deltas](fps.csv.gz). Use `--phase still` for frames 2–224, `--phase tail` for 161–224, `--phase near` for 225–248, `--phase flight` for 249–260 or `--phase extended` for 261–308 where available. To regenerate from raw slot evidence supply `--capture-root <reports/rtx5070>`. The run column identifies the source folder. The 42 launches comprise all 16 validated editor cases, 16 validated budget sweeps and ten timed feedback cases. Each logged VSync off and no limiter. Earlier penetrating routes, still captures with screenshot stalls, uninstrumented interactive sessions and validation-only runs are excluded.

The [script](fps.py) uses the steady-clock stamp at [material ring retirement](../../../src/material/materialPass.h) and divides the interval count by elapsed seconds. The GPU span covers all top-level graphics scopes including Thumbnails, Scene and Editor UI. CPU and GPU workloads can overlap. The wall timestamp is taken when a ring slot is read back, so a phase boundary can mix in later work. The per-frame file stores raw retirement intervals and profiler spans in microseconds, rounded to the closest microsecond for profiler scopes. The final five drain frames are outside the analyzed intervals.

For every phase the rolling columns use all 104 overlapping 120-interval windows ending at frames 121–224. They test a longer average independently of the shorter tail. Five launches ever averaged 95–105 FPS on that test, all at the 0.5 target. The first and last qualifying endpoints can have gaps. These windows share samples and cannot establish run-to-run variance. An isolated 10 ms frame or a GPU timestamp near 10 ms carries much less evidence about sustained wall throughput.
