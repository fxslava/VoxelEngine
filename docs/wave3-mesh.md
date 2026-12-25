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


## Wave 3.1 follow-up

References below use 72e3aae.

| Historical path | Resolution |
| --- | --- |
| virtualGeometryManager.cpp:1148–1164 and 1515–1620 released victims before blocking for the estimate | One bounded Phase 4 continuation owns the sampled tables and pinned counts. The next update polls its event before any new plan. An unfinished estimate preserves the current front. A completed estimate checks both sides of the camera match, exact generation and provider halo revision before allocating, evicting or memoizing empty. |
| virtualGeometryManager.cpp:421–474 and meshResolution.cpp:11–49 missed three face consumers and cleaned all cascades at one anchor on a partial publish | The renderer reverses all eleven sample offsets. Stale state and generation are specific to each LOD, including disabled LODs. A camera move drops prior plug requests. |
| virtualGeometryManager.cpp:930–971 reused one pinned copy list even if all meshes were withheld | A separate completion event guards reuse. A busy list falls back to ordered device copies. |
| streamingManager.cpp:745–803 selected the first available compressed source | The streamer and both pagers use windowLayerSource. Only a single compressed union source can own a sector. RAW, overlap and nonunion inputs go through camera-demanded composition. A disjoint layer in another sector leaves the fast path unchanged. |
| sectorCodec.cpp:321–415 and densityCompositor.cpp:59–80 waited for staging and could silently miss one contribution | Render decoders defer when event or byte capacity is exhausted. An incomplete contribution withholds the whole mesh. The streamer retains deferred payloads and deduplication keys within its outstanding read limit. |
| gpuBitstreamCache.cpp:64,99–125 and voxelLayerCache.cpp:97 used context or host waits | Producer and consumer streams use event dependencies. A toroidal page reader releases the source after copying, before meshing. The next writer waits on that release on-device. Cache destruction drains only its own dependencies. |

The host suites WindowSourceTest, RenderStagingTest and GeometryEstimateTest check
source selection, wraparound pressure, estimate validation and reverse dependencies.
MeshCacheTemperature checks independent LOD refresh in the CUDA build. Remaining
device checks include holding an estimate across a camera move, queue saturation
under simultaneous upload and extraction, and comparing the resulting LOD seams.
The continuation costs at least one tick of publication latency. Explicit drain,
configuration resize, diagnostics and teardown can still wait on owned resources.
