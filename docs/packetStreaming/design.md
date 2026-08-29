# The Waterfall — Tiered Packet Streaming

**Status:** implemented and unit-tested. The codec seam it was waiting on has since been built,
but **no density flows through these tiers in production** — see §7, rewritten at `d04448a`.
**Written against:** `develop` @ `6a6c1db`. **§0 and §7 re-verified at:** `d04448a`.
**Scope:** move compressed voxel geometry between disk, system memory and VRAM as the
editor camera moves, without ever blocking the editor thread
**Namespace:** `compute::streaming`, `src/compute/streaming/`

This is step 5a of [virtualVoxelPaging/design.md](../virtualVoxelPaging/design.md): the
storage hierarchy that document's §3.1 describes, built as its own subsystem so it could be
made correct and observable before anything depends on it.

---

## 0. Why packets, and not chunks

The unit of streaming is **not** the macro-chunk. It is a fixed 4×4×4 cube of them, called a
**packet**, and everything above `SvoManager` in this subsystem counts in packets.

The reason is the codec. `VoxelEncoder` classifies, seeds, runs the CA and packs over a
*contiguous run of chunks* — one thread block per chunk, one scan across the batch, one
container with a **24-byte** header and a 20-byte TOC entry per chunk
([voxelCodec.h](../../src/compute/cuda/voxelCodec.h)). Encoding one chunk at a time is legal
and close to the worst thing you can do with it: **44 bytes** of container overhead per chunk, one
launch of one block, and a device-to-host copy per chunk.

> The header was 16 bytes when this was written. `VoxelBitstreamHeader` grew to 24 when the
> occupancy word was added to it (`occupancyLo` / `occupancyHi`), which is what lets a container
> say *which* of its 64 slots it actually holds. `sizeof(VoxelBitstreamHeader) == 24` is
> `static_assert`ed. The paging document predicted this
in §3.3.5 and recommended synthesising batch containers; grouping the chunks permanently is the
same conclusion taken one step further.

**Why 4×4×4 = 64:**

| | |
|---|---|
| **Batch size** | 64 chunks is 2 MiB of LOD0 density — a comfortable encoder batch, and it amortises the fixed container overhead 64×. |
| **Occupancy fits a word** | 64 chunks is exactly one `uint64_t` of chunk occupancy, so a packet says which of its chunks have geometry in one word rather than a side vector. |
| **It divides the shipping grid** | The editor's default world is 128×20×128 macro-chunks. 4 divides 128 and 20, so the packet grid is **32×5×32 = 5,120 packets** with no partial packets anywhere. |

Partial packets are still handled — `chunksInPacket()` clamps against the world grid and
`validSlotMask()` reports which slots exist — because an authored grid may be any size and a
packet that silently addressed chunks past the edge would read the page table out of bounds.

**Measured payload size.** At the codec's benchmarked 11.76× ratio on heightmap terrain
(`VolumetricBenchmarkTest.HeightmapTerrain`), a 64-chunk packet is **~178 KiB compressed**
against 2 MiB raw. Every budget below is derived from that figure.

---

## 1. The layers

Strictly bottom-up, and the ordering is what makes three of the four test suites run on a
machine with no GPU.

| File | Depends on | Tier |
|---|---|---|
| `packetSpace.{h,cpp}` | `<cstdint>` only | — the coordinate algebra |
| `voxelPacket.{h,cpp}` | packetSpace | — the state machine and the disk container |
| `packetStore.{h,cpp}` | voxelPacket, `<filesystem>` | **3 — disk** |
| `packetIoThread.{h,cpp}` | packetStore, `<thread>` | **3 — the only blocking code** |
| `ramStagingCache.{h,cpp}` | packetIoThread | **2 — host memory** |
| `vramPacketManager.{h,cpp}` | CUDA, `MeshBlockAllocator` | **1 — device memory** |
| `waterfallStreamer.{h,cpp}` | all of the above | the coordinator |

`packetSpace.h` deliberately holds **no engine types at all** — the transforms in it are the
one part of the system that is provable rather than observable, and a test of them must not
need a device. The `static_assert`s tying `kChunkVoxelDim` to `svo::SVO_PAGE_DIM` live in the
`.cpp`, which is the only file in the subsystem that includes the SVO.

---

## 2. The state machine

Three tiers and two directions give eight states. Writing them out is worth it because the
**in-flight ones are states, not booleans hanging off the resident ones**: a packet being read
off disk is not "unloaded with a pending flag", it is `LoadingFromDisk`, and the coordinator
cannot schedule a second read for it because `Unloaded` is the only state a read may start from.

```
     Unloaded ──request──► LoadingFromDisk ──io done──► InRam
        ▲                        │                       │  ▲
        │                        └──── failed ───────────┼──┘
        │                                                │
        │                        ┌──── upload ───────────┘
        │                        ▼
        │                 UploadingToVram ──xfer done──► InVram
        │                        ▲                        │  │
        │                     (cancel)         clean ─────┘  │ dirty
        │                        │             (free block)  ▼
        │                        │                    EvictingToRam
        │                        │                           │
        ├──── clean drop ◄── InRam ◄──── download done ───────┘
        │                     │
        └── write done ◄── WritingToDisk ◄── dirty drop ──────┘
```

`isLegalTransition()` encodes exactly that graph. It is not decoration —
`WaterfallStats::illegalTransitions` counts violations, the cascade suite treats any non-zero
value as a failure, and the metrics panel shows it in red.

### 2.1 No single component owns the state

The RAM tier knows about host memory and disk; the VRAM tier knows about device memory;
neither can see the other. So each tracks its **own** residency in its own vocabulary
(`RamStage`, `VramStage`) and the coordinator composes the two with `composeState()`. The
alternative — one shared `PacketState` written by both — would need every transition to know
what the other tier was doing in order not to clobber it, which is the coupling the split
exists to avoid.

**The higher tier wins.** A packet in VRAM is `InVram` whatever the RAM cache still holds for
it; the host copy is a cache of a cache.

### 2.2 The clean demotion, which is the interesting one

`InVram → InRam` is legal and costs **nothing**. The VRAM band is a strict subset of the RAM
band and the coordinator pins the host copy for as long as the device copy exists, so demoting
a packet nothing edited on the GPU is a block free and a state that falls back to what the RAM
tier already says. Only a packet whose *device* copy is newer (`vramDirty`, set by whatever
encodes straight into the ring) pays for a read-back.

Forcing every demotion through a download would put a PCIe copy on the exit of every packet the
camera drives past, to recover bytes the host already has.

---

## 3. Memory budgets

| Tier | Default | Reasoning |
|---|---|---|
| **RAM staging** | **384 MiB**, 8,192 packets | ~2,200 packets at 178 KiB — about 140,000 macro-chunks. Several times wider than VRAM can hold and a small fraction of a workstation's memory. |
| **VRAM ring** | **96 MiB** | ~550 packets, 35,000 macro-chunks. Deliberately an order of magnitude smaller than RAM: this is a hot ring, not the authority. A rounding error against the 1.14 GiB of resident density the paging design frees. |
| **Pinned staging** | **8 slots × 512 KiB = 4 MiB** | Pinned memory is not swappable and is charged against the whole machine. Eight slots against five concurrent uploads and three downloads. |

**The VRAM allocator is `MeshBlockAllocator` with a different element.** Its header states it
counts *elements*, and the paging design says the same about reusing it for the cached Cubes
representation. Here an element is a **64-byte granule**, so its 45-class 1.25× table spans
4 KiB to 8 MiB of payload, which brackets the real range comfortably. Reusing it buys the
segregated free lists, the measured 1.09× internal fragmentation and seven existing unit tests;
a second allocator would buy a second set of the same bugs.

The price is a floor: a packet smaller than 4 KiB still occupies 4 KiB. Empty packets are never
uploaded at all, so the waste is bounded by the number of nearly-empty packets in the ring.

### 3.1 Per-tick budgets

Every pass is capped, per **direction**, so a burst of inbound work cannot starve the evictions
making room for it. A teleport across the world puts thousands of packets into the desired set
at once; the budgets turn that into several seconds of streaming rather than one frame of stall.

| | Default |
|---|---|
| RAM requests per tick | 64 |
| Uploads per tick | 4 |
| Demotions per tick | 4 |
| RAM releases per tick | 16 |
| Reads in flight (RAM tier) | 24 |
| Writes in flight (RAM tier) | 8 |

---

## 4. The bands, and why there are four radii

```
         camera
           |<-- vramRadius -->|              |<---- ramRadius ---->|
    -------+------------------+--------------+---------------------+-------
           :   in VRAM        :  in RAM only :   prefetched RAM    : gone
                              |<-vramEvict-->|                     |<-ramEvict
```

A packet is promoted at `vramRadius` and demoted only past `vramRadius + vramEvictMargin`; the
same for RAM. Without that hysteresis a camera hovering on a boundary uploads and evicts the
same packet on alternate frames forever — both the most expensive thing a streamer can do and
the hardest to see, because the packet is always resident when you look. `VoxelStreamer`
documents the same trap for chunks.

`WaterfallConfig::normalise()` enforces `ramRadius >= vramRadius` and a positive margin on
both. A VRAM radius outside the RAM radius asks for packets to be uploaded that the RAM pass is
simultaneously releasing; the packet would flicker between `Unloaded` and `LoadingFromDisk` and
never arrive, with nothing in any log to say why.

### 4.1 The governor

When an upload is refused for want of pool space, the radius alone cannot free anything —
everything resident is inside it. The governor demotes the farthest resident packet anyway, and
**only if it is farther than the packet that was refused**.

That condition is the difference between a governor and a thrash. The desired list is
nearest-first, so the refused packet is the nearest one that would not fit; if every resident
packet is nearer, the ring already holds the best set it can, and evicting anything would swap a
near packet out for a far one — which the next tick would undo, forever. This was a real bug
caught by `TheGovernorMakesRoomWhenTheVramPoolIsFull`.

---

## 5. Synchronisation

### 5.1 Disk — a thread pool, and it is the only blocking code

`PacketIoThreadPool` owns a fixed set of workers on a request queue and a completion queue the
editor thread drains once per tick. Every file read, every file write, every blob encode and
every hash lives behind it. `submitRead`, `submitWrite` and `drainCompletions` never block.

Three rules make that safe:

1. **The blob is built on the worker.** `submitWrite()` takes the coordinate, occupancy and
   payload, not a finished blob — wrapping one costs a header, a copy and an FNV pass over
   ~180 KiB, and paying that on the editor thread would put a measurable stall into every
   eviction. The payload is *moved* into the request, so the submit is a pointer swap.
2. **One outstanding request per packet.** A second submit for a packet already in flight
   returns `kNoTicket`. That single rule is what lets `IPacketStore` implementations be
   thread-safe only across *different* indices, and it is also what stops a read racing its own
   write-back. The caller does not have to track it — the refusal is the tracking.
3. **Cancellation is best-effort and says so.** `cancel()` drops a request that has not been
   picked up. One already in a worker's hands runs to completion and arrives with `cancelled`
   set, because the alternative is a thread that can be interrupted mid-write.

`FilePacketStore` writes through a temporary and renames into place. A crash mid-write leaves a
`.tmp` nobody reads rather than a `.vpk` whose header promises bytes that are not there, and
rename-over is atomic on NTFS so a concurrent reader sees one version or the other.

### 5.2 GPU — events, never a stream sync

Every transfer goes on a dedicated `CU_STREAM_NON_BLOCKING` stream and records a `CUevent`.
`update()` polls with `cuEventQuery` and does nothing else. There is no `cuStreamSynchronize`
anywhere in the tick path — the same discipline `VoxelStreamer` documents and
`VoxelBakePipeline` inherits.

The source of an upload and the destination of a download are **pinned staging slots**, not the
caller's memory:

- `beginUpload()` copies the payload into pinned memory before returning, so the caller's buffer
  is free the moment the call ends (~18 µs for a 178 KiB packet — the one synchronous cost in
  the path).
- A transfer holds its slot until its event fires, so slots are the real limit on concurrency.
  `initialize()` clamps `maxUploadsInFlight + maxDownloadsInFlight` to the slot count rather
  than deadlocking on a slot that will never come free.
- **A download does not free its block when requested, only when it completes.** The block is
  the copy's source; handing its range to the next upload would overwrite bytes the copy has not
  read yet.

The only two synchronising calls in the subsystem are `VramPacketManager::drain()` and
`RamStagingCache::flushAllDirty()`, both reachable only from teardown and an explicit save.

### 5.3 The one memory-safety rule, and how it is enforced

> **No payload that a transfer is reading may be freed.**

- `hasRamResidency()` returns true for `WritingToDisk` and `UploadingToVram` — both are *source*
  states — so the RAM budget pass cannot reclaim them.
- The coordinator **pins** the host copy from the moment an upload starts until the device copy
  is gone. Pinned entries are skipped by eviction entirely.
- `RamStagingCache::insert()` refuses outright over an entry that is mid-transfer, and says so
  loudly: it is a programming error, not a runtime condition.
- A dirty eviction keeps its bytes counted against the budget until the write lands, and
  `effectiveBytes()` — resident minus already-scheduled — is what the budget loop ranks against.
  Using `bytesResident` instead made the pass schedule the *entire cache* out one packet at a
  time, because a dirty eviction frees nothing until it completes. That was a real bug, caught
  by `LruEvictionFlushesDirtyPacketsToDisk`.

### 5.4 Two backoffs, both added after a test caught a busy loop

| Failure | Backoff | Why |
|---|---|---|
| Write-back failed | `RamStagingCache::kWriteRetryTicks = 60` | A full disk with a hundred dirty packets would otherwise queue a hundred doomed writes per frame, forever. |
| Read failed / blob damaged | `WaterfallStreamerSystem::kFailedReadRetryTicks = 180` | The RAM tier will not retry a failed read on its own; the coordinator clears the failure by releasing the packet, so without rationing the two halves make a loop between them: release, re-request, fail, release. |

---

## 6. Testing

**83 tests across four groups**, three of which need no device at all.

| Suite | Device | Covers |
|---|---|---|
| `PacketSpace` / `PacketState` / `PacketBlob` (27) | none | Floor division on negatives, the world↔voxel↔chunk↔packet partition, macro-index bijection, slot order vs. macro order, partial packets at the grid edge, radius queries against a brute-force scan, the transition table, the disk container against five kinds of damage. |
| `PacketStore` / `PacketIoTest` / `RamCacheTest` (29) | none, **real threads** | Both stores, latency and fault injection, the one-request-per-packet rule, cancellation, LRU **and** distance eviction, pins, dirty write-back byte-for-byte, failed writes, the backoff, `flushAllDirty`. |
| `VramPacketTest` (12) | **CUDA** | RAM→VRAM→RAM round trips byte-identical, 24 packets without cross-contamination, block-overlap checks, empty packets, every refusal reason distinguished, pool-full, download block lifetime, staging-slot leaks. |
| `WaterfallTest` / `PacketStateComposition` (15) | none (**mock tier**) | The full cascade in both directions, hysteresis, teleport budgeting, the governor, failed uploads, damaged files, flush ordering, reset. |

### 6.1 The two assertions that carry the most weight

**The cascade is asserted as an ordered path, not sampled.** A transition observer records
every state each packet passes through, and the test compares the whole sequence:

```
Unloaded → LoadingFromDisk → InRam → UploadingToVram → InVram
         → EvictingToRam → InRam → WritingToDisk → Unloaded
```

Sampling would pass for a cascade that skipped a tier and came back within one frame — which
means a payload was freed under a transfer. Getting this to hold exposed a real ordering bug:
the coordinator observed state only at the *end* of a tick, so a read that completed and was
uploaded in the same tick published `LoadingFromDisk → UploadingToVram` and never `InRam`. The
tick now observes twice, once for what the tiers finished and once for what it started.

**Non-blocking is asserted from the side.** "Did it complete" and "did it complete without the
caller waiting" are different claims and only the second is hard. With 2 ms of injected latency
per operation, a tick that drains a thousand reads must return in microseconds — and the proof
is that reads are *still outstanding* when it does. The same trick catches a
`cuStreamSynchronize` smuggled into the VRAM tier's `update()`.

### 6.2 The mock VRAM tier

`IVramPacketTier` exists so the cascade suite can run without a GPU. The mock is not a stub: it
models transfer *latency* (in ticks, so a test controls it exactly) and a pool *ceiling*, so
admissions can be refused and the governor has to make room. A mock that completed instantly and
never filled up would let a coordinator that ignored back-pressure pass.

---

## 7. What this does not do yet

> **Rewritten at `d04448a`.** The three decoder blockers below were all cleared, and the seam is
> wired — so the sentence this section used to lead with ("it does not decode") is no longer why
> nothing flows through these tiers.

**The codec is wired. Nothing writes to the tiers.**

The three things this section listed as missing are done:

| was blocking | now |
|---|---|
| `mega_cellular_decoder_kernel_256` writes to `chunkIdx * 32768` with no page indirection | `SectorDecoder`/`VoxelDecoder::decodeBatchAsync` take `d_pageIndices` **and** a `chunkMask`; a chunk the mask clears is neither decompressed nor written, and the kernel ranks its own bit to find its destination page |
| `VoxelDecoder::decodeBatchAsync` uses a fixed `m_stream` | it takes `CUstream stream = nullptr` and honours the caller's |
| the X↔Z transpose is a trap for anything reading bitstream coordinates as world coordinates | **unchanged — still a trap.** Self-consistent for a round trip, wrong for anything that interprets the coordinates |

`WaterfallBitstreamStore` is installed as the durable tier of the `TieredBitstreamStore` the
`DensityPager` reads ([editorVoxelWorld.cpp:914](../../src/editor/editorVoxelWorld.cpp:914)), so
the seam exists and a fetch would find its way here.

**What is missing is the writer.** The only production path that would `put` density into the
durable tier is `DensityPager::writeDurableChunk()` / `encodeSectorNow()`, and **neither has a
caller outside `tests/`**. Sculpted density survives eviction today only because an edit *is* a
CSG node, so regeneration reproduces it — the `AutonomousBrushManager` that would own a
non-CSG-representable brush stroke exists as a header with no `.cpp` and no users.

So `VoxelStreamer` is not "what fills the page pool" either, which this section used to say:
Phase 3 of the geometry frame fills it. `VoxelStreamer` is a radial prefetch and the servicer of
the sector ticket queue.

**The live compressed tier for density is `BitstreamArena` + `SectorBitstreamStore`**, not this
hierarchy. Whether that makes the packet path a future durable tier or dead weight is an open
architectural question, not a status.

**Open questions.**

1. **The packet edge is a guess validated on one axis.** 4×4×4 divides the shipping grid and
   fits the occupancy word, but no measurement says 64 chunks is where the encoder's throughput
   curve flattens. Worth a benchmark before it becomes load-bearing.
2. **RAM eviction ranks on distance alone.** A background bake sweeping the world is not the
   camera, and `EvictionPolicy::LeastRecentlyUsed` exists for it, but nothing switches between
   them automatically yet.
3. **One cache directory per process, not per world.** Fine while exactly one scene can be open.
