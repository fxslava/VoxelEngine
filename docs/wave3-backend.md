# Wave 3 backend audit

This inventory records the Wave 3 baseline. See the [Wave 3.1 corrections](wave3.1.md) and [stream and mesh audit](wave3-mesh.md) for current event, estimate, staging and queue behavior.

Source references use baseline b6d18c6. The release gate includes device traces on both backends. Static inspection alone cannot establish GPU ordering.

| Source | Ownership and exposure | Disposition |
| --- | --- | --- |
| src/compute/cudaManager.cpp 87–88, streaming/streamingManager.cpp 176, svo/virtualGeometryManager.cpp 254, svo/offlineVoxelizer.cpp 26 | Distinct nonblocking CUDA streams. Sharing mutable evaluator or encoder scratch across them breaks ordering. | Preserve separate streams and evaluator/codec instances per owner. Separate CUDA brush stream and resources in the brush change. |
| src/compute/svo/sectorCodec.cpp 77–80, 95–155, 221, 316, 565–606, 641 | Global teardown barriers, inconsistent null-stream gather vs encode, scratch transfer reuse across streams, raw transfer from borrowed pageable storage. | Changed to named streams, completion events on encoder and decoder, stream dependency on reuse, pinned raw ring, explicit reserve for bounded authoring. |
| src/compute/cuda/voxelEncoder.cpp 102–103, 209–211, 271–273 | Legacy diagnostic and test access used default stream. | Removed default stream fence and ordered diagnostic reads on active stream. Diagnostic helpers are still synchronous to their callers. |
| src/compute/simulationEngine.cpp 624, 647, 672, 782–830, svo/rockModifierSystem.cpp 345, 692 | World reset and individual placement operations synchronized the GPU. | Remove per-edit GPU work and waits. Reset remains a scene lifecycle barrier. |
| src/compute/svo/voxelizer.cpp 159–244, terrainCanvas.cpp 283, 381, src/editor/editorVoxelWorld.cpp 2599 | Legacy heightmap baking wrote page tables and resident pages directly. Canvas CPU snapshot reads and synchronous painting were additional stalls. | Removed the legacy allocation and write path. Heightmap import remains disabled. Canvas snapshots require a distinct readback audit before interactive use. |
| src/compute/svo/densityPager.cpp 131, gpuBitstreamCache.cpp 64, voxelLayerCache.cpp 97 | Legacy teardown still contains context fences. | Remaining lifetime debt outside isolated codec. Do not trigger destruction per dab. |
| src/compute/svo/sectorCodec.cpp 351, gpuBitstreamCache.cpp 121, streaming/streamingManager.cpp 542 | Staging reuse may wait for an event when rings saturate. GPU bitstream ring records the last reader only. | Ring pressure needs device stress testing. Brush decoder has no render GPU bitstream cache attached. |
| src/compute/svo/virtualGeometryManager.cpp 1171–1185, 1309, 1412, 1995, meshBuilder.cpp 81, 207, voxelRenderManager.cpp 2303–2368 | Diagnostic probes, synchronous estimates and legacy mesh paths contain blocking reads or waits. | Separate render-owned work. No authoring calls allowed. Frame impact requires GPU measurement. |
| src/dxcompute/residency.h 31–35, 66, 104–117, virtualGeometry.cpp 57–72, 122–158 | Dirty scene refresh could discard an invisible slot and feed a new plan. | The DX12 ledger retains keys in place and defers stale content refresh to camera demand. |
| src/dxcompute/virtualGeometry.cpp 127, 249–253, 281–287, mesh.cpp 148–172 | Compute waits for graphics consumers of reused frame resources. Graphics waits for published compute results. CPU inspects fenced diagnostics and shutdown flushes. | Genuine frame dependencies. Authoring must never borrow these command allocators, upload buffers or fences. |
| src/dxcompute/importMountain.cpp 75–131, main.cpp 220 | Import owns a private compute queue and batched readback slots, with a CPU fence before slot reuse. | Keep behind asynchronous import boundary. No residency API involved. |

The codec isolation changes cover resource dependencies inside each instance. They do not make a single instance safe for concurrent calls from different CPU threads. Each owner must serialize its submissions. Render-layer caches and GPU bitstream compaction remain separate from mutable edit storage.
