# Wave 3 geometry audit

References are to the incoming b6d18c6 tree. Only camera PageID feedback, vista
coverage and coverage-derived plug requests may enter the geometry frame.

| Path before integration | Result |
| --- | --- |
| chunkInvalidation.cpp:5–31 and voxelRenderManager.cpp:727–736 evicted geometry, density and sectors during content notification | Invalidation marks existing content stale only. Runs remain drawable and evictable. |
| virtualGeometryManager.cpp:405–473,555–622 held empty results and used a coarse anchor to decide staleness | Demand checks the provider revision of each exact sampled unit including the eleven-unit halo, using group coordinates for coarse cascades. CSG and layer notifications mark halo content stale. |
| vistaManager.cpp:231,291 froze empty coverage when camera stopped | Camera-clipped units also consult the provider. A changed generation rechecks occupancy for the existing shells. |
| virtualGeometryManager.cpp:490–509, meshResolution.cpp:35–39 used zero or publication age for eviction | Queue reads the last PageID visibility epoch. Neither publication nor draw-list assembly heats a run. |
| virtualGeometryFrame.cpp:89–99,151–185 billed replacements as new slots | Only an already wanted stale key may refresh. A replacement spends mesh work and keeps its run until publication. |
| virtualGeometryManager.cpp:623–660,743–819,974–1051 reserved for unmatched additions, and could skip a previously refused dependency | Density planning uses the matched batch. Pending or failed dependencies withhold every dependent mesh and victim. A provider change racing a fill retries affected keys. |
| virtualGeometryManager.cpp:1161–1178 faulted and heated a debug probe | Probe observes current page state only. Explicit diagnostic readback still waits on its own stream. |
| virtualGeometryManager.cpp:1322–1325,1422 cached a sampling view over a flip | Resolve the active front and parent chain on the geometry stream after each flip. |

The CPU frame test exercises visibility gating, zero budget, replacement under
pressure and the phase barrier. GPU mesh output, filtered seams, crossing a
provider commit during a CUDA dispatch and diagnostic readback require GPU validation.
The existing batched estimate still waits on one event per submitted batch.
