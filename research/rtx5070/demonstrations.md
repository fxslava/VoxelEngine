# Mountain visual player

[Play all six in order](Demo-All.cmd) · [Playback receipts](playbacks.jsonl) · [Flight graphs](flight.html) · [Engineering handoff](handoff.md)

| Order | Generator | A · MotionAdaptive | B · CoverageFirst | C · ProximityFirst |
|---|---|---|---|---|
| First | P14b | [1 · Play](Demo-1-P14b-MotionAdaptive.cmd) | [2 · Play](Demo-2-P14b-CoverageFirst.cmd) | [3 · Play](Demo-3-P14b-ProximityFirst.cmd) |
| Second | P7a | [4 · Play](Demo-4-P7a-MotionAdaptive.cmd) | [5 · Play](Demo-5-P7a-CoverageFirst.cmd) | [6 · Play](Demo-6-P7a-ProximityFirst.cmd) |

Double-click a launcher in the held integration checkout. The adapter lock covers the entire selection. The sequential launcher verifies the six private runtimes and camera paths before the first window opens. It waits for each editor process to exit before starting the next. A failed launch stops playback. There are no automatic retries.

The title card identifies the configuration for 2.5 seconds before the [certified 15-second flight](flight/README.md). The path and yaw use the measured flight's wall-clock progression, with 2.5 seconds of stationary recovery at the end. The fixed camera driver uses the editor's headless-size option for a **visible 1920 × 1080 scene** scaled to the borderless 16:9 presentation area. Lighting, quality 2, preset 9, 8× tiling, 0.5 texel per pixel, refinement 3, 512 MiB, 600 µs, 8× GPU feedback, VSync off and no frame limiter are shared across all six.

The overlay updates about every 160 ms. FPS, mean frame time and peak frame time use elapsed camera intervals. Generation is the mean retired GPU Bake plus repair duration. Valid coverage includes exact and fallback hits. It is an estimate from one rotating pixel per 8 × 8 block, with sky excluded. Only three additional 32-bit counters return in the existing timing ring. Full-resolution coverage probes, distance bands, screenshots, heatmaps, material traces, profiler exports and camera CSV recording are disabled. The playback receipts preserve launch identities and foreground checks only. The visual runs do not contribute additional benchmark trials.

On this workstation the launchers use the installed PowerShell 7 runtime and Python 3.11. Each invocation creates a timestamped folder under the slot's reports/rtx5070/demos. Keep the resolved build, the P7a and P14b frozen overlays and the published camera audit in place. To recreate these inputs in a fresh lease, follow [Build and Audit](workflow.md) using this revision.
