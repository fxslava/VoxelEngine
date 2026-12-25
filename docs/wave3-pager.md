# Wave 3 density residency audit

References use baseline b6d18c6. The budget coordinator is the sole owner of
camera demand in a paged world. Physical addresses belong to the render pool.
Neither the provider nor a persistence worker holds a render address.

| Source path and former behavior | Resolution |
| --- | --- |
| densityPager.h:131–145 and densityPager.cpp:160–168 exposed Forced, which was ignored | Removed the mode and updated call sites. The geometry probe no longer requests pages. |
| densityPager.cpp:478–609 and voxelLayerCache.cpp:420–517 decoded siblings into new slots | Only the requested sector slot can be unpacked. The container is indexed by the population count preceding its slot. |
| densityPager.cpp:728–748 erased sectors, released slots and revoked mappings on invalidation | Mark a bounded per-slot stale bit only. Refetch on camera demand. |
| densityPager.cpp:170–264 gave the toroidal window precedence over committed density | Exact provider key and current revision checked before the window, including already resident pages. Pending data withholds a mesh. |
| coarsePager.cpp:225–388 treated reservation as proof of fill and reused the prior slot’s stamp | Check exact group table identity and provider revision. Stored filtered pages supersede the window. RAW and mixed groups preflight layer availability before evaluation and composition. |
| cascadeBudgetCoordinator.cpp:125–145,226–240 stamped grants and hits as visible, densityArena.cpp:160,209 stamped allocation and pin | Only camera feedback changes temperature. Repeated feedback in the same frame counts once. The planner excludes currently visible pages. |
| coordinatorResidency.cpp:54–86,94–99 counted planned slots as desync and could never evict a grant awaiting data | Planned grants bind without a second plan. A grant awaiting data can be reclaimed on departure. |
| voxelStreamer.cpp:179–203,418–511 faulted radial placement and layer candidates, pinned pages and stamped fallback density | Paged mode accepts only bounded PageID feedback. The dormant standalone unpaged camera harness is separate from arena-owned pools. |
| unifiedPagePool.cpp:34–125 and cascadePageOwner.cpp:39–110 | Passive ownership accounting and exact-unit revocation retained. No author callback added. |
| densityPager.cpp:692–726,762–795 offered explicit encoding helpers | Moved synchronous encoding and its resources to tests/suites/densityPagerFixture.h. The production renderer has no encoder. |
| svoManager.cpp:175–204,599–625,663–691 | Table writes remain on render fills and revokes. Geometry refreshes sampling after each coordinated table flip. |

The render hierarchy reports pool capacity, in-use pages, actual acquires and
releases, budget requests, grants, evictions and camera temperature updates.
Each CUDA pager owns 32 pinned transfer pages (1 MiB) and events. Its uploadStats
tracks allocation, copies in bytes, failures and deferrals. No render page is
dirty for write-back. A stale page remains a replaceable mirror.

The device-free paired replay drives the real vista, geometry queue primitives,
cascade ledger and adopted three-slot pool with a bounded disk-backed provider.
It compares every grant, victim, request, update and allocation in 48 moving
camera frames. This does not execute CUDA or measure hardware latency. CUDA syntax
was checked with MSVC and CUDA runtime headers. Device execution and mixed-layer
image correctness require separate validation.
