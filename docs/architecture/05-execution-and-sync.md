# 05 — CPU/GPU execution and synchronisation model

## Threads

| thread | created by | what runs on it | binds the CUDA context? |
|---|---|---|---|
| **main** | process | window, ImGui, frame loop, all four geometry phases, render graph, D3D12 submission | yes, via `bindCudaContextToThisThread()` in `finalizeBoot` |
| **boot worker** | `BootTask::start` | CUDA init, SVO init, physics init, scene load, asset wait | yes — `cuda.initialize()` creates the context here |
| **bake worker** | `VoxelizeTask::start` | `OfflineVoxelizer::voxelizeLayer` | yes — `cuCtxSetCurrent` at the top of `run()` |
| **packet I/O x4** | `PacketIoThreadPool::start` | disk read/write of packets | no — pure file I/O |
| **asset loaders** (detached) | `AssetManager::loadTextureAsync` etc. | image/glTF decode on the CPU only | no |
| **Jolt job threads** | `PhysicsEngine::initialize` | physics stepping | no |

`[confirmed]` — `src/editor/bootTask.cpp`, `src/compute/svo/voxelizeTask.cpp:67-74`,
`src/compute/streaming/packetIoThread.h`, `src/assets/assetManager.cpp:127`,
`src/editor/editorApp.cpp:268-333`.

Two disciplines keep this safe, and both are worth stating because neither is enforced by
a type:

- **All D3D12 resource creation and upload happens on the main thread.** Asset workers
  decode into host memory and push a `GPUUploadTask` onto a mutex-guarded queue;
  `AssetManager::update()` drains it on the main thread and only then touches the device.
  `[confirmed]` — `src/assets/assetManager.cpp:96-104, 314-360`.
- **The bake worker writes only into objects no other thread can reach.** `pendingLayer`
  is created before the task starts and is not registered in `VoxelLayerRegistry` until
  the main thread polls the task to completion. `[confirmed]` —
  `src/editor/editorVoxelWorld.cpp:1948-1975, 2380-2412`.

## CUDA streams

Six streams exist. Five are `CU_STREAM_NON_BLOCKING`; two ask for lowest priority.

| stream | owner | created at | carries |
|---|---|---|---|
| `mainStream` | `CudaManager` | `cudaManager.cpp:43` | sim graphs, edits, the sim-fence signal |
| `asyncStream` ("extract") | `CudaManager` | `cudaManager.cpp:44` | `extractRenderData`, indirect-arg uploads |
| geometry | `VirtualGeometryManager` | `virtualGeometryManager.cpp:252` (lowest priority) | the whole four-phase frame: residency, estimate, mesh waves, compaction |
| streamer | `VoxelStreamer` | `voxelStreamer.cpp:47` (lowest priority) | radial fault-in, CSG stamping, page-table flushes |
| voxelize | `OfflineVoxelizer` | `offlineVoxelizer.cpp:26` | the bake, on the worker thread |
| packet VRAM | `VramPacketManager` | `vramPacketManager.cpp:69` | compressed packet uploads/downloads |

`[confirmed]` by exhaustive grep for `cuStreamCreate`.

## The CUDA/DX12 handshake

One shared `ID3D12Fence` created with `D3D12_FENCE_FLAG_SHARED`, exported as a HANDLE and
imported into CUDA as a `CUexternalSemaphore`. `[confirmed]` —
`graphicsDevice::getSimFenceHandle`, `SimulationEngine::registerSyncFence`.

The value schedule is the design: **the two parties signal disjoint sets of values.**

```
timeline = previous frame's drawSignal

simWait    = timeline          <- CUDA waits (satisfied by the QUEUE)
simSignal  = timeline + 1      <- CUDA signals
drawWait   = simSignal         <- the QUEUE waits (satisfied by CUDA)
drawSignal = simSignal + 1     <- the QUEUE signals
```

`[confirmed]` — `src/core/frameSync.h:26-33`.

The comment states the failure this prevents exactly: when both sides signal the *same*
value, each side's own signal from the previous frame already satisfies its wait this
frame, and the handshake orders nothing at all — the draws go out alongside the meshing
and compaction they are reading. This is device-free and covered by `FrameSyncTest`.

`withoutSimulation()` collapses the schedule for a frame whose simulation half did not
run, so the queue is never left waiting on a value that will never arrive.
`[confirmed]` — `frameSync.h:38-44`; applied at `editorApp.cpp:1662`.

### The ordering chain, per frame

```mermaid
sequenceDiagram
    participant Q as D3D12 direct queue
    participant M as CUDA main
    participant X as CUDA extract (async)
    participant G as CUDA geometry
    participant S as CUDA streamer

    Note over Q: frame N-1 signalled drawSignal
    M->>M: waitExternalSemaphore(simWait)
    X->>X: waitExternalSemaphore(simWait)
    G->>G: waitExternalSemaphore(simWait)
    Note over S: NO WAIT — outside the handshake

    S->>S: fault-in, CSG stamp, flushTableToGPU
    G->>G: Phase 3 residency, flipTables, Phase 4 mesh, compactAndSwap
    G-->>X: fenceInto: record m_frameDone, extract waits
    X->>X: extractRenderData, buildCachedMeshCommands
    X-->>M: bridgeExtractionToMainStream: record m_extractDoneEvent, main waits
    M->>M: signalExternalSemaphore(simSignal)

    Q->>Q: Wait(simFence, drawWait)
    Q->>Q: ExecuteCommandLists
    Q->>Q: Signal(simFence, drawSignal)
    Q->>Q: Present + flush (CPU blocks until idle)
```

`[confirmed]` — `src/editor/editorVoxelWorld.cpp:1225-1248, 1731-1736`,
`src/compute/simulationEngine.cpp:602-624`, `src/editor/editorRenderer.cpp` (render tail).

The chain closes **transitively**: main waits on extract, extract waits on geometry, so
the single `simSignal` on `mainStream` covers geometry's work too. That is why the
mesh-pool compaction of frame N cannot race the draws of frame N-1 — the geometry stream
took `waitOnSyncFence(simWait)` at the top. `[inference]`, following directly from the
three recorded events.

**The streamer stream is in neither half of this handshake.** It does not take
`waitOnSyncFence`, nothing waits on it before the signal, and `fenceAgainst()` — its only
ordering primitive — is called from exactly one place: `orderEditAfterStreaming`, which
runs on the *edit* commands (`applyRockModifier` and friends), not on the frame path.
`[confirmed]` by exhaustive grep. See [09](09-risks-and-debt.md), risk C1.

### Cross-stream events

| event | recorded on | waited on by | purpose |
|---|---|---|---|
| `SimulationEngine::m_simDoneEvent` | main | extract | sim graphs before extraction (`Engine` path) |
| `SimulationEngine::m_extractDoneEvent` | extract | main | extraction before the fence signal |
| `VirtualGeometryManager::m_frameDone` | geometry | extract | `fenceInto` |
| `VoxelStreamer::m_tickDoneEvent` | streamer | edit stream | `fenceAgainst` (edits only) |
| `VoxelStreamer::m_pageClearEvent` | async | streamer | page clears before stamping |
| `RockModifierSystem` page-clear fence | — | — | `fenceAgainstPageClears` |
| `GpuBitstreamCache::m_fence` | retiring region's `lastRead` | the writer | ring overwrite vs. in-flight decode |

`[confirmed]`.

### Deliberate host/device blocks

| site | call | why |
|---|---|---|
| `VirtualGeometryManager::waitForEstimate` | `cuEventSynchronize` | Phase 4 must size mesh blocks from the estimate. Measured as a CPU scope on purpose so "hasn't landed" and "is slow" stay distinguishable. |
| `SectorEncoder::drain` | `cuEventSynchronize` | encode is a request/response |
| `SectorDecoder::claimStaging` | blocking retire | pinned ring exhausted |
| `GpuBitstreamCache::retirePassed` | `cuEventSynchronize(m_fence)` | before re-recording the fence event |
| `SimulationEngine::applyRockModifier` etc. | `cuStreamSynchronize` | editor commands, off the frame path |
| `SimulationEngine::waitForVoxelWorkIdle` | `cuCtxSynchronize` | teardown / world clear |
| `graphicsDevice::present` | `flush()` | **every frame** — see below |

## The frame is fully serialised

`graphicsDevice::present()` calls `flush()`, and `d3d12CommandQueue::flush()` is
`waitForFence(signal())` — signal, then block the CPU on an event until the GPU reaches
it. `[confirmed]` — `src/rhi/device/graphicsDevice.cpp:112-121`,
`src/rhi/device/d3d12CommandQueue.cpp:41-59`.

Consequences, all `[inference]` from that one fact:

- Frame time is `CPU + CUDA + GPU draw`, with **no overlap**. There is no frame
  pipelining at all.
- The `frameCount = 2` double-buffering of command allocators, dynamic buffers, mesh
  command buffers and the PageID readback ring is *architecturally* correct but currently
  buys nothing, because the CPU is never more than one frame ahead.
- Several latent races are masked. Removing the flush is not a local change: it is what
  currently makes the PageID readback safe to map during graph build, and what makes the
  streamer's unfenced stream survive.

## The GPU profiler, and how to read it

Three lanes feed one ring (`core::Profiler`, 120 frames):

- `ProfileLane::GpuCompute` — `CudaGpuProfiler`, CUDA event pairs, **never blocking**
  (`cuEventQuery` only; a block that hasn't landed is retried next frame).
- `ProfileLane::GpuGraphics` — `rhi::GpuTimestampProfiler`, D3D12 timestamp queries.
- `MainThread` / `Render` / `Worker` — `steady_clock`.

`[confirmed]` — `src/core/profiler.h`, `src/compute/cuda/cudaGpuProfiler.h`.

Two rules that make the numbers trustworthy, both documented at the head of
`cudaGpuProfiler.h`:

1. **A CUDA lane's zero is the frame's first launch on that stream**, not the CPU frame
   origin. Queue latency before that is not shown and cannot be.
2. **A zone must bracket submissions and nothing else.** The events go *into the stream*,
   so a zone wrapped around a host function that sorts a vector before launching bills the
   sort as GPU time. This is why the compaction's zone lives inside `compactAndSwap` and
   the estimate's zone opens after the pinned request array is filled.

Compiled out entirely in `Retail` via `ENGINE_PROFILING`, applied `PUBLIC` on every engine
target — one target with it and another without would be an ODR violation.
`[confirmed]` — `CMakeLists.txt:96-113`.

## CUDA/DX12 interop pattern

Every shared buffer follows the same two-call shape:

```cpp
// D3D12 side: create with D3D12_HEAP_FLAG_SHARED, CreateSharedHandle
// CUDA side:
CUdeviceptr ptr = cuda->importDx12Buffer(sharedHandle, size, &extMem);
```

`[confirmed]` — `CudaManager::importDx12Buffer` / `importDx12Texture` /
`importDx12Surface` / `importDx12TextureAndSurface`, `src/compute/cudaManager.h:52-72`.

Shared resources in the frame path: the two ping-pong mesh buffers, the mesh indirection
table, the per-cascade indirect command buffers, the tile args/instance buffers, the
smooth vertex/index pools, and the global heightmap texture (now disabled). Each keeps a
`CUexternalMemory` alongside its `gpuBuffer*` and both must be released together.

The shader-side read is constrained by the **bindless space**: `StructuredBuffer<...>
VoxelInstances[] : register(t0, space6)` and friends. A shader edit that does not reach
the runtime is the classic failure here — a shader test reporting `-1` is the tell.
`[confirmed]` — `src/shaders/voxel_shell.hlsl:59`, `cmake/PostBuild.cmake`.
