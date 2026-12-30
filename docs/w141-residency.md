# Wave 14.1 viewport feedback and edit residency

## Resize findings

PageID previously dispatched the correct number of 8 × 8 tiles but supplied only the tile count to the shader. With a 1281 pixel wide target the last tile starts at x = 1280. Seven horizontal jitter phases could request a pixel outside the image. This can drop observations at an edge. It does **not** establish the cause of an Intel device removal. The earlier density bounds and DRED diagnostics remain in place.

The renderer now supplies actual pixel dimensions. PageID scales each temporal offset over the valid part of a clipped tile. The same host grid computes material scratch capacity and dispatch dimensions with ceiling division. The material shader already redistributed its reduced samples. Neighboring footprint reads now clamp at the edge, so the zero-length tap is discarded. Every lane in the material compaction group still reaches the shared-memory barrier before out-of-range lanes return.

A window resize and a scene-target resize are separate operations. The editor drains submitted work before recycling back buffers or the scene SRV and depth views. The scene image submitted to ImGui stays valid through that frame. A removed device ends the resize before views are rebuilt. Minimized windows suspend frame production and zero-sized panels keep the previous target. The render graph retires transients on fences and rebuilds size-dependent temporal history. Actual target changes can still cause a synchronous queue wait during a drag.

The old PageID observations, including pending readback slots, expire on a size change. The GPU material planner discards old pending screen requests and visibility stamps while retaining physical page ownership and dirty edit records. Optional trace rows retire with their original dimensions before readback growth. The PageID hash and append counter are cleared before deduplication. The compact list remains capped at 4096. Bake and repair dispatch argument blocks are regenerated on every pass, including zero-work frames. A bounded repair append reports overflow through the existing audit word. Extremely large viewports can exceed the adapter allocation budget despite valid dimensions.

## Coverage after edits

The material planner keeps the existing camera and BrushFirst budgets separate. It can temporarily grant up to two thirds of BrushFirst to visible coarse support when that support is missing. Remaining capacity services direct shading taps, ordered by brush proximity, age and LOD within a radial band. Hidden work remains last. The stale bit suppresses sampling a withdrawn owner until the direct queue publishes the latest field snapshot. No generator, density kernel, pool or camera target changes are required.

Native geometry can reserve up to one third of an overloaded refresh batch for visible coarse pages and the immediate parents of dirty draws. It retains focus and FIFO exceptions. A parent can replace a sibling family when it has been rebuilt since the local edit. A stamp on each submitted rebuild protects handoffs during CSG changes that have no terrain journal revision. Existing dirty slots do not require new camera admissions. If no current parent is available, the previous coherent geometry can remain visible during staging. Coarse representations can temporarily omit features smaller than their sample spacing.

## Focused qualification

Use a fresh report directory from the integration checkout. Run device commands serially inside the lease adapter lock after stopping compilation.

* Run `NativeVoxelTests --gtest_filter=PageIdFeedbackTest.*:Dx12Residency.*:AdaptiveResidency.*:GeometryBudget.*` for the device-free grid, ownership, scheduling and handoff contracts.
* Run `py -3.12 -B tools/w141_resize.py ../reports/resize --debug` for DRED, the debug layer, 12 window sizes, minimize/restore, a dock divider drag, 30 odd-size target changes and six material updates. Inspect `resize.json` and the retained logs. This exercises the editor input queue and its own window.
* Run `py -3.12 -B tools/w141_coverage.py ../reports/coverage` for a matched Mountain field, sculpt and moving CSG comparison. `ISOLITH_GEO_EDIT_COVERAGE=0` selects the prior scheduling policy in the same binary. Safety checks stay enabled for both runs. Use `--verify-only` on retained reports.

The comparison requires three consecutive qualifying frames. Delays start at the last field dab, the first tick after the final sculpt job finishes, or the final CSG move. The replay holds the camera pose for 48 ticks after sculpt and CSG, independent of how long the asynchronous jobs took. The verifier rejects a short observation interval. A null result means the condition did not settle within the measured window. The reported intervals use retired material telemetry and include frame-ring latency. They do not measure display scanout.

* Material coverage counts zero uncovered visible pixels. A fallback pixel can use current coarse data while a direct tap is dirty. Support measures when the visible coarse invalidations have drained. Detail also requires no pending direct invalidations. Complete settlement includes hidden repairs. Concurrent camera demand can still use fallback pages.
* Geometry coverage requires a nonempty selected set, complete coverage and zero dirty selected owners. A dirty draw indicates a potentially stale density owner in that set, including pages that can be empty or occluded. The metric does not count stale screen pixels. Clean temporary parents count as valid coverage. Detail additionally requires zero fallback and no dirty requested leaves. Dirty owner counts are summed over the edit and recovery period. They include all four sculpt jobs or all thirteen CSG updates.

Short runs cannot rule out intermittent driver failures.
