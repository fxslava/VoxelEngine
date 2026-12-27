# Wave 8 probe residency and scheduling

## Ownership and addressing

Each rendering pipeline owns one ProbeScheduler and its GPU atlas. No lighting page is a geometry slot. The scheduler only inspects the scene registry, the voxel edit provider and immutable metadata published by the terrain store. It does not submit page visibility, acknowledge Vista requests, acquire authoring payloads or reserve physics storage.

For spacing s at the finest level, lighting level L has pitch s × 2^L metres and page side 4 × pitch. Four levels share the world origin. For each interpolation tap compute its signed integer grid coordinate g, page floor(g / 4) and local index (g.x & 3) + 4 × (g.y & 3) + 16 × (g.z & 3). The parent lattice is nested. Recompute the page for each tap when crossing a boundary, including the boundary at zero.

Each level has an 8 × 8 × 8 toroidal directory. The 2,048 directory entries occupy 64 KiB total. The address uses the low three bits of each signed page coordinate, x fastest, and nine low bits per level. Verify the signed coordinates, the nonzero slotPlusOne field and the tap's bit in initializedMask before using an atlas record. This guards against wrapped pages and uninitialized slots. A directory entry grants no samples until a dispatch publishes those bits. The GPU still needs to classify each submitted sample because it may lie in rock or lack valid ray coverage.

Admission considers only brick centers within min(9 × pitch, 48 × s) of the eye. All levels overlap to allow fallback during camera travel and refinement. Each level considers at most 343 candidates. Admission favours close pages, the forward hemisphere, active editing and already resident pages. The atlas capacity independently limits admission. There is no TerrainStore payload I/O during planning. The lighting atlas can be substantially smaller than the directory's addressable range.

## Invalidation and priorities

* The scene identity, material grid, provider, spacing and atlas capacity identify a coordinate domain. Clear the scheduler after replacing the underlying atlas, even at equal capacity.
* On terrain view changes inspect the regional owner stamps, including preview withdrawals and tombstones. Choose the finest terrain cascade whose page spans a lighting brick. Include the interpolation and normal sampling halo. TerrainStore::mayCross excludes known interiors. Live CSG bounds, including deletions, come from CsgTree. For legacy file layers without equivalent metadata, defer classification to the GPU.
* Invalidate affected geometry masks immediately. A separate refresh of their face neighbours retains old samples until replaced. Radiometric changes to sun, sky or material settings preserve all current display masks and reset history individually on the next update. Overlap coalesces per brick. A local change may touch most of the small camera neighbourhood when its owner cells are large. Work remains bounded by the camera directory.
* A conservative forward cone estimates visibility without consuming camera feedback. Edited visible pages get first priority, followed by active edits, nearby visible surfaces, coarser visible coverage and other pages. Reserve one in eight jobs for an address-ordered sweep, even at one job per frame. A second small rotating share revisits nearby completed probes as streamed geometry becomes available. One dispatch never includes duplicate atlas indices.
* Record the entire scheduled list before sampling the table snapshot on the ordered direct queue. Directory and job uploads must survive until the associated queue fence. Page generations distinguish replacements. No asynchronous CPU results are installed. Any future independent queue must additionally check the current generation at publication and order its writes against atlas reuse.

The active counter measures submitted taps with published mask bits. Invalid measures outstanding first submissions or replacements. These counts can overlap while retaining prior radiance. Convergence time measures wall time from the first dirty plan to submission of the last pending replacement. It excludes delayed GPU execution and is distinct from convergence of the radiance estimator.

## CPU checks

The standalone test in tests/test_probe_scheduler.cpp covers negative coordinates, wrapped addresses, slot reuse, per-frame unique writes, low budgets under continuous sun movement, undo, redo, layer visibility, live CSG changes, material changes, regional stamps and cache isolation. For an optional scene check, pass the path of a scene with a committed terrain.vta and the eye in metres. The test copies only the selected journal into a fresh private temporary directory and edits that copy's in-memory stamps. Set TEMP and TMP to a directory in the lease.

~~~powershell
./ProbeSchedulerTests.exe
./ProbeSchedulerTests.exe "$fixtures/MountainCaves.scene" 92 162 -266
./ProbeSchedulerTests.exe "$fixtures/Canyon.scene" 0 556 -48
~~~

One device-free MSVC Release run at worker commit ba5bf62 used 2 m spacing, a 1,024-page cap and 128 jobs per frame. Steady time is the mean of 200 calls after initial submissions. The last column times planning immediately after a synthetic 1 m cube invalidation at the eye.

| Fixture | Resident bricks | First coverage in frames | Cold CPU µs | Steady CPU µs | After edit CPU µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| MountainCaves | 141 | 87 | 143.1 | 8.67 | 97.2 |
| Canyon | 89 | 55 | 192.9 | 7.17 | 149.9 |

Both runs reported zero terrain payload reads during scheduling. These tests establish submission order and metadata behaviour only. Assess final GPU visibility, radiance and latency separately using the packaged editors.
