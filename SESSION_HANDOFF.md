# Session Handoff — Voxel Engine Roadmap

**Last updated:** 2026-08-21, end of shift 28 (the codec audit, the cascade census, visibility eviction)
**Branch:** `develop` · **Baseline before this commit:** `eca6a6a`
**Build:** clean, zero `/W4` warnings · **Tests:** 49/49 ctest entries pass
**Uncommitted:** none — shifts 27 and 28 landed together; see §0.20 and §0.21.

> ⚠️ **THE SHIFT NUMBERING IN THIS DOCUMENT IS OFF BY ONE AND IT ARRIVED THAT WAY.** §0.17's
> header explains it. The section numbers are what every cross-reference uses, so each shift's
> section follows the previous NUMBER rather than matching the name the developer gave the shift:
> §0.18 was called shift 25, §0.19 was called shift 26, §0.20 was called shift 27,
> §0.21 was called shift 28.

## §0.21 — THE CODEC IS EXONERATED, THE BAKE WAS ALWAYS ELEVEN DEEP, AND EVICTION LEARNS WHAT IS ON SCREEN

Opened as a codec investigation on the Lead Architect's reading of the scrambled-LOD artefact.
It ends with the codec cleared and two real defects found elsewhere — one of them the reason the
codec looked guilty in the first place.

### 1. The sector codec cannot mix cascades, structurally or in measurement

⚠️ **NOTHING IN THE CODEC TAKES A CASCADE.** Audited end to end:

| | inputs that could carry LOD |
|---|---|
| `VoxelEncoder::encodeVolumetric` | none — `(devicePtr, count, stream, occupancy)` |
| `pack_bitstream_kernel_optimized` | none — every address is relative to `out_bitstream` |
| `mega_cellular_decoder_kernel_256` | none — writes `out_densities + page_indices[blockIdx.x] * 32768` |
| `VoxelDecoder::decodeBatchAsync` | none — `(bitstream, poolBase, count, pageIndices, stream)` |

Every cascade decision is made by the **host before the codec is called**, in exactly three
places: the pool base (`getVoxelPool(0)` vs `getCoarsePool(lod)`), the page-index list, and
`makeSectorKey(lod, sectorIndex)`. All three are LOD-parameterised and range-checked, and
`SectorBitstreamStore::putSector()` additionally refuses an occupancy naming slots outside that
cascade's own `validSlotMask`.

The one genuine cross-cascade hazard the design documents — a shared `SectorDecoder` staging
buffer driven from two streams — is **not live**: `CoarsePager::makeResident()` has exactly one
caller (`voxelBakePipeline.cpp:721`), `tick()` issues no decodes, and the other two decoders are
separate objects.

**And the bypass measured it.** Two `Big.scene` runs, identical but for `--raw-codec`:

```
                    codec on      bypassed
sectors / pages     259 / 11,102  259 / 11,102     <- bit-identical
per-cascade census  identical     identical
payload             151.90 MiB    347.16 MiB
coarser than asked  12,10,33,0    20,0,0,0
HOLES               96,76,73,15   98,2,2,1
```

⚠️ **THE STRONGER FACT IS THAT THE DECODER IS BARELY IN THE PICTURE.** Both runs logged
`L2 recovery: 0 decoded` and `Coarse L2: … decoded 0` — the drawn geometry is live CSG plus layer
blends. A component that decodes nothing cannot corrupt what is drawn, whichever metric you pick
for the artefact. `BothStorageModesDecodeToTheSameDensity` closes it on the read path too: **zero
differing voxels of 32,768** through install-and-composite.

What "scrambled LODs" actually is: `coarserUnits` from `VoxelMeshCache::drawResolution()` — the
mesher's LOD fallback drawing a coarser ancestor while the fine mesh is still baking. Read it
beside `allocFail` (198 → 3072 over one run) and the bake backlog, not beside the codec.

### 2. ⚠️ THE BAKE ALWAYS WROTE ELEVEN CASCADES. TWO LOG LINES SUMMED THREE.

`OfflineBakeStats::written[]` is `SVO_MAX_LODS` wide; `offlineVoxelizer.cpp` and
`editorVoxelWorld.cpp` both printed and totalled slots 0, 1 and 2 only:

```
before:  11035 pages (LOD0 9427, LOD1 1416, LOD2 192)
after:   11102 pages [L0:9427 L1:1416 L2:192 L3:46 L4:9 L5:4 L6:4 L7:1 L8:1 L9:1 L10:1]
```

The 67 pages in LOD3..LOD10 are the whole deep field, and their absence from the log is what made
"the voxelizer cannot generate coarse LODs" look true. The counts are arithmetically right — each
cascade halves per axis, and LOD7..LOD10 are one page each over the whole world. Both sites now go
through `formatPerCascade()` + `totalWritten()`, which omit an empty cascade and cannot omit a
populated one.

⚠️ **THIS IS THE THIRD HARDCODED THREE TO OUTLIVE THE CASCADE CHAIN**, after `PageIdColour()`'s
`lod >= 3` sky test (§0.20) and `meshBudget`'s stage 2a/2b below. When a number looks like a
cascade count, check it against `SVO_MAX_LODS`.

**The bake was already independent of the runtime caches** — private scratch, its own evaluator,
encoder and stream, on a worker. `ABakeLeavesTheGlobalArenaUntouched` already pinned it; verified
rather than rebuilt.

**`VoxelStorageMode::{Compressed,Raw}` is now a per-request field** on `OfflineBakeRequest`,
threaded through `VoxelizeTask` to `SectorEncoder`. The process-wide `--raw-codec` switch supplies
only the default, so the mode travels on the request instead of being read from process state a
tick after the decision was made — which is what lets the two modes be compared page for page in
a test rather than by a procedure.

### 3. The scout stops giving up after the first hole

⚠️ **THE MARCH EMITTED ITS FIRST PENDING PAGE AND RETURNED.** The argument was sound — what is
behind a missing page cannot be judged until it arrives — and it meant a column *n* pages deep
took *n* frames to be requested. That is what a camera turning towards cold geometry sees as
holes filling in one layer at a time.

It now emits and marches on, bounded by `SvoScoutConfig::maxHolesPerRay` (4). The cost is requests
that turn out to be occluded once the nearer page lands; the dedup table bounds the tick's work
either way.

⚠️ **`SVO_PAGE_FALLBACK` IS STILL SKIPPED, DELIBERATELY.** It means the 2.5D heightmap owns that
column — there is no 3D page behind it to serve — so emitting it would be a request nothing can
satisfy, which the same ray re-finds every frame forever. Making fallback cells requestable is a
topology-stamping change, not a march change.

**And the Spike debug view is on screen**, over the engine's existing CUDA/D3D12 interop rather
than a new one. `SvoScout` now owns a `bufferDesc::structured(..., isShared)` persistent buffer,
imports it with `CudaManager::importDx12Buffer()` — the same two calls `VoxelMeshCache` makes for
its vertex pool — and the march writes one uint per ray into it. `ViewportRenderMode::SpikeHoles`
reads that memory directly: no readback, no upload, no copy in either direction.

⚠️ **THE BUFFER IS ATTACHED AFTER `bringUpScout()`, NOT INSIDE IT.** The scout comes up with
density paging and the `renderTargetManager` with the renderer, so there is no single moment both
exist — `SimulationEngine` wires them where it already wires the page-visibility sink. A refused
attach is not fatal: the view draws its "the pass did not run" blue.

⚠️ **AND IT IS READ THROUGH `RWUintBuffers[]`, WHICH IS NOT A PREFERENCE.** The root signature
declares SRV spaces 0..5 and every one is already a structured type of a different stride; a uint
view over any of them is a stride mismatch, i.e. undefined. `u0, space3` is the one bindless space
holding stride-4 uint buffers, which is why the PageID views read through it too.

Measured end to end by reading the buffer back at teardown on `Big.scene`:

```
233x135 -> none 0  resident 31455  solid 0  SPIKE 0  heightmap 0  exhausted 0
```

31,455 is exactly the ray count the heartbeat reports, so every tile was written by CUDA and read
back intact. **Zero SPIKEs is this fixture being right, not the view being broken**: a fully baked
static view has no holes, which is the same reason the scout reports `0 unique pages last march`
here. Seeing red needs a moving camera, which a headless run cannot provide.

### 4. Eviction follows visibility

Three rules, specified by the Lead Architect and implemented in `planMeshBudget()` where they can
be exercised without a device:

* **Rule A** — a chunk absent from the frame's PageID request buffer is INVISIBLE.
* **Rule B** — invisible chunks are surrendered before any visible one is touched.
* **Rule C** — within the invisible population, strictly finest-cascade-first: every invisible
  LOD0 block before any invisible LOD1 block, out to the coarsest.

⚠️ **THE LOD LOOP IS THE OUTER ONE, AND THAT IS WHAT MAKES RULE C A RULE.** Iterating chunks
outermost would take one chunk's whole chain before touching the next chunk's LOD0 — furthest-first
eviction wearing a hierarchy's clothes. Within one (visibility, cascade) bucket the order is still
furthest-first, which is a tie-break and not a fourth rule.

⚠️ **AND THE SWEEP RUNS TO `SVO_MAX_LODS`.** The stages it replaces surrendered LOD0 and LOD1 **by
name** and then evicted whole chunks, so on an eleven-deep chain every block from LOD2 outward
could be freed only by the pass that makes holes.

Feeding Rule A needed care: **a coarse PageID entry carries a GROUP index, not a macro index.**
`VoxelRenderManager::submitPageVisibility()` resolves it to the group's ANCHOR chunk — the record a
coarse pixel actually keeps alive — because passing it through raw marks unrelated chunks visible,
which is the failure `svoScout.h` records `notePageVisibility()` making once.

⚠️ **`DensityArena` ALREADY IMPLEMENTS RULES A AND B, MORE STRICTLY THAN SPECIFIED.**
`findEvictionVictim()` skips visible slots entirely rather than ranking them last. That was left
alone: making it evict visible chunks as a last resort would reintroduce the bake-evict loop the
working-set lock exists to stop, and Rule B as written is already satisfied.

⚠️ **RULE C CANNOT BE EXPRESSED INSIDE A `DensityArena`.** `CoarsePager` holds
`DensityArena m_arena[SVO_MAX_LODS]` — one arena per cascade — so every slot in a given arena is
the same LOD, and the cascades do not share a budget to compete over. Cross-cascade ordering would
need a coordinator that does not exist. Reported rather than written as a no-op loop that looks
like compliance.

`DensityArenaStats::refaults` is the measurement that was missing: chunks re-acquired within
`kRefaultWindowTicks` (8) of eviction. The lock stops the tight loop but not the slow cycle — a
lock expires, the chunk is evicted, the bake asks for it back — and no other counter distinguishes
that from an arena working correctly. **Not yet on the editor heartbeat.**

### 5. Comment budget, continued

Applied to the sector codec group: `sectorSpace.h` 290→247, `sectorCodec.h` 313→277,
`sectorBitstreamStore.h` 300→262. Banners became `// --- Name ---`, ⚠️ markers and archaeology
went. It corrected a stale claim that the sector key leaves **29** index bits — the layout is a tag
bit plus four cascade bits, so it leaves **27** (134 million sectors per cascade). Stale
`[SVO_MAX_LODS] = { 0, 0, 0 }` initialisers, which read as if the chain were still three deep,
became `{}`.

### What the next shift should look at

The artefact is a **scheduling** symptom, not a data one. `allocFail` climbed 198 → 1195 → 1996 →
3072 across one run with `dirty 11604 chunks` at the first heartbeat; that is the mesh pool
refusing allocations while the bake backlog grows. Start there and at `HOLES`, which the code's own
standard says should be zero always and which was non-zero in both runs.

Then: `refaults` on the editor heartbeat so a bake storm can be watched rather than inferred, and
a human flying around `Big.scene` in `Spike Holes` — the one thing no headless run can produce is a
camera turning towards cold geometry, which is the only way to see the view's SPIKE colour fire.

## §0.20 — REFUSALS BECOME nullptr, THE FEEDBACK BECOMES VISIBLE, AND `EditorApp` STOPS BEING A GOD OBJECT

Three pieces, in the order they landed. The first two are the shift's engineering; the third is a
maintenance pass the Lead Architect asked for on top of them and is the only part that changes no
behaviour at all.

### 1. An out-of-memory allocation is a `nullptr`, and every caller now checks

⚠️ **A REFUSED ALLOCATION USED TO COME BACK AS A LIVE-LOOKING OBJECT WITH NO D3D12 RESOURCE
INSIDE IT.** `renderTargetManager` discarded the `bool` from `createWithViews()` and pooled the
entry anyway, so every `if (!buffer)` in the engine let it through and the failure surfaced a long
way downstream: `->getSharedHandle()` yielded null, CUDA declined the import, and what got reported
was "raising the smooth pool budget crashes on boot". `acquire()`, `acquireBuffer()`,
`getPersistentTarget()` and `getPersistentBuffer()` now return `nullptr`, and their headers say so.
A failed *rebuild* also forgets the name, so the next call at a smaller size mints a fresh target
rather than re-failing forever against a poisoned pool entry.

⚠️ **AND THE GUARD RUNS BEFORE D3D12MA IS ASKED, FOR BUFFERS ONLY.** `allocationFits()` refuses a
request past the adapter's budget (less 256 MiB of headroom for the swap chain, the descriptor
heaps and everything else outside D3D12MA's accounting) instead of attempting it. Two different
reasons, and the asymmetry with render targets is the point:

* an attempt that *succeeds* by spilling into system memory is worse than a refusal — these pools
  are read by CUDA over PCIe, and a "successful" 8 GiB vertex pool on a 6 GiB card is a frame time
  nobody can diagnose from a counter;
* an attempt that fails hard can take the **device** with it, which no caller's `if (!buffer)` can
  fall back from.

Buffers are sized from a user setting and their callers have a smaller budget to fall back to.
Render targets are sized by the **viewport** — there is no smaller one to ask for, and refusing the
frame's G-buffer to avoid paging trades a slow frame for no frame. They are attempted, and their
failure is handled.

**`renderGraph::compile()` now returns `bool`.** False means a transient could not be allocated
even after `flushRetired(waitForGpu)` gave back everything the pool was holding — i.e. VRAM is
gone — and the honest answer is to **drop the frame**. Not to throw (nothing above catches, so it
is a terminate with a stack in the graph rather than at the allocation) and not to carry on (every
resource a pass reads would be a null dereference one call deeper). ⚠️ **`execute()` must not be
called on a false return and `clear()` still must be**, or the next frame declares its passes on
top of this one's. Both call sites — `dx12Renderer` and `EditorRenderer` — do exactly that; the
viewport keeps showing the previous frame's texture, which is the correct thing for it to show.

`ParticleSystemManager::create()` returns an entity with **neither** component when its buffers are
refused, which every consumer already reads as "not a particle system" because that is the state
between `create()` and the `emplace()`s.

### 2. `smoothPoolMB` gains a floor proportional to `meshPoolMB`

⚠️ **A 1024 MiB CACHE BEHIND A 32 MiB FRAME POOL IS NOT A COMPROMISE BETWEEN TWO SETTINGS — IT IS
ONE SETTING SILENTLY DECIDING THE OTHER.** Measured:

```
Engine config loaded: cache 1024 MB mesh ... smooth pool 32 MB
Smooth geometry over budget: 2344182 vertices requested, 522377 granted
Per-LOD grant: 0 / 277877 / 244500
```

**LOD0 was granted nothing.** `VramBudgetManager` is doing exactly what it is specified to do —
coarsen farthest-first until the frame fits — but a frame that has to shed 78% of its vertices
coarsens *every* chunk off LOD0, including the ones under the camera. The engine bakes LOD0, fills
the cache with it, and draws none of it: holes and scrambled LODs on screen, a cache working
perfectly in the counters.

`smoothPoolFloorFor(meshPoolMB)` = `meshPoolMB / 4`, clamped to the pool range, applied by
`EngineConfig::clamp()` **and** restated in `VoxelRenderManager::setVoxelMemoryBudget()` — a floor
enforced only on the load path would hold for the editor and not for `core::Engine` or any test,
which construct a budget directly. Calibrated rather than picked: at the shipped `meshPoolMB` of
384 it yields 96, below the shipped `smoothPoolMB` of 256, so a default installation is unchanged;
at the 1024 MiB cache above it yields exactly the 256 that was measured. Proportional so a
genuinely small card is not dragged upward — a 64 MiB cache floors the frame pool at 16 MiB, which
is what somebody running that configuration meant.

### 3. The PageID cascade view — the first direct evidence about what the pager asks for

`ViewportRenderMode::PageLod` paints each 8×8 feedback tile with one flat colour per cascade, no
chunk hash mixed in. It sits beside the existing `PageId` view and they answer different questions:
`PageId` hashes the chunk index into the hue, which shows where chunk **boundaries** fall and
deliberately makes neighbours unrelated colours — exactly what stops you seeing a cascade band.
This throws the identity away and keeps only the cascade, so a LOD boundary is a hard edge between
two named colours.

That is the question the paging loop has never had a direct answer to: every other signal is a
counter, and a counter cannot distinguish "the feedback is asking for the right cascades" from "the
feedback is asking for the wrong ones consistently".

⚠️ **A DEBUG VIEW THAT IS WRONG DOES NOT LOOK WRONG — IT LOOKS LIKE A FINDING.** Two failure modes,
both invisible on screen, both now pinned by `PageIdVisualiserTest` (`test_page_id_visualizer.cpp`):

1. **It classified a real request as "nothing".** `PageIdColour()` shipped with
   `if (lod >= 3u) return black`, a correct test of the no-page sentinel while the cascade chain
   was three deep and, the moment it was eleven deep, a statement that every request from LOD3
   outward was sky. The whole deep field rendered as "nothing was requested here" — precisely the
   conclusion somebody staring at it would be trying to reach. `pageIdFeedback.h` records the
   identical mistake being made and fixed in `pageIdIsValid()`; this is the third copy of that
   bound and the first one nothing could see going wrong.
2. **The legend disagreed with the picture.** The key is drawn by C++ and the picture is painted by
   HLSL, which cannot include the C++ header, so there are necessarily two copies of the palette.
   The test **parses the deployed `debug_view.hlsl`** and fails if `kCascadeColour` drifts from
   `core::kPageIdCascadeColour`. A drifted copy lets somebody read "the far field is at LOD4" off a
   band that is really LOD5, confidently, and go looking in the wrong cascade.

`SVO_MAX_LODS <= core::kPageIdPaletteCascades` is a `static_assert` in `svoManager.h`, so deepening
the chain again fails the build rather than painting the new cascades a fallback grey.

**`--view-mode <name>`** starts the editor in a viewport mode, matched against the combo's own
labels case-insensitively with spaces and separators stripped (`pagelods`, `pageids`, `albedo`,
`depth`). Added because these two views exist to be **looked at**, which meant nothing automated
could prove the pass still got added to the graph. A name that matches nothing logs a warning and
starts Lit.

⚠️ **THE `PageID:` HEARTBEAT SWINGS WILDLY BETWEEN RUNS OF THE SAME STATIC SCENE.** Measured 0, 1,
10, 21, 29, 62 and 82 unique requests on `Untitled.scene` with an identical command line. One
heartbeat is a single frame's snapshot of an 8×8-downsampled, Halton-jittered read that is also a
few frames stale, sampled once per 120 frames. **A low or zero sample is not evidence of a
regression**, and the L0/L1/L2 split moves just as much. This cost three runs chasing a "the debug
view suppresses the feedback it displays" bug that did not exist.

Also in this piece: `sectorSpace.cpp`'s key-width comment said "two bits" and "thirty" until the
cascade chain went from three deep to eleven. The numbers moved; the argument — refuse rather than
wrap, because a wrapped index files one sector's bytes under another's key at the same cascade and
what comes back out is valid geometry in the wrong cell — did not.

### 4. `EditorApp` stops being a god object

No behaviour change. Four things, all verified by re-running the fixtures below and diffing the log
lines.

**The voxelize state machine left `run()`.** `VoxelBakeService` (`src/editor/voxelBakeService.{h,cpp}`)
owns the whole sequence: the command-line arming latch, the estimate, the confirmation, minting the
baked uuid, and the completion callback that creates the baked entity and records the source
subtree's destruction as one undoable composite. `run()` calls `voxelBake.update(frameCount)` in one
line, just ahead of `voxelWorld.update()`, which is what carries a running migration forward.
`firstProceduralLayer()` moved with it. ⚠️ **The two-uuid discipline moved intact** and is the
reason this is a class rather than a free function — the engine's `VoxelLayer` is keyed by the
**baked** uuid and so is the entity the callback creates, which is what makes Ctrl+Z able to
unregister the layer through `syncVoxelLayers()`. Verified end to end on both fixtures: source
`7bf5bcbc570dbae7` → baked `ec74c1871b439a99` on `Untitled.scene`, `aa3069922055c826` →
`754cbdfafa77e488` on `Big.scene`, with no "has no entity in the scene any more" line on either.

**The unprojection left `processSculptInput()`.** `EditorCamera::screenPointToRay(ndcX, ndcY,
origin, direction)` is the whole of it; `EditorApp` no longer does linear algebra. `direction` is
returned **unnormalised** — `TerrainCanvas::raycast()` normalises, and stating it in the signature's
docs is what stops a future caller marching the entire depth range in one step. New suite
`EditorCameraRay` (5 tests, device-free) pins the centre ray against the view matrix's forward axis,
the origin on the **near** plane and in front of the eye (unprojecting `z = -1` instead puts it a
whole near plane behind the camera and flips the ray, which still marches and still hits things),
and the four NDC corners against the correct sides of the frustum. ⚠️ **The near/far span is
asserted to half a per cent, not to an epsilon**: reconstructing the far point means unprojecting
`z = 1`, where a 0.1 / 5000 float depth buffer has almost no resolution left — the measured error is
7.3 m in 5000, and that is the projection's precision rather than the function's.
`src/editor/editorCamera.cpp` joins `TEST_EDITOR_SOURCES` (DirectXMath and nothing else — no ImGui,
no engine header).

**The debug overlay left the viewport panel.** `editor::debug::drawCascadeLegend()` lives in
`src/editor/panels/debugOverlays.{h,cpp}`. The GPU half was already isolated — `DebugViewPass` is
only added to the graph by `HybridPipeline` — so the shipping render path carries no diagnostic
work either way; what this buys is that retiring a debug view takes its overlay with it rather than
leaving a dead branch in the editing surface.

**`updateCamera()` carries a `// TODO: Refactor into an expanded InputManager`.** Deliberately not
fixed this shift. The bindings read ImGui directly because the engine's input layer tracks one mouse
button and no wheel and cannot express these gestures at all.

**Comment cleanup.** The narrative comments, banners and justification essays are gone from the
three worst files; the docstrings that state a contract or a load-bearing ordering stayed.

| file | lines | comment lines |
|---|---|---|
| `editorApp.cpp` | 935 → 613 | 383 → 160 |
| `voxelRenderManager.cpp` | 2179 → 1964 | 831 → 615 |
| `voxelRenderManager.h` | 877 → 764 | 498 → 385 |

### Files

30 modified, 6 new. New: `src/editor/voxelBakeService.{h,cpp}`,
`src/editor/panels/debugOverlays.{h,cpp}`, `tests/suites/test_page_id_visualizer.cpp`,
`tests/suites/test_editor_camera_ray.cpp`.

### Verification

* Release build clean, zero `/W4` warnings.
* **49/49 ctest entries pass**, up from 47 — `PageIdVisualiser` and `EditorCameraRay` are new.
  ⚠️ Both are registered as their own `add_test()` entries: their fixtures are their own, no
  existing filter would have matched them, and a suite no `add_test()` names runs nowhere.
* Headless editor runs on **both** fixtures (`Untitled.scene` and `Big.scene`), 400 frames,
  `--voxelize-layer --voxelize-after 150`, plus `--view-mode pagelods` on the first. No errors, no
  warnings, the bake completing through the extracted service on both.

### What this shift did NOT do

1. **Nobody has looked at the `Page LODs` view.** It is wired end to end and its palette and
   classification are pinned by tests, but whether the colours *read* on a real frame is a question
   only a human in front of the editor can answer.
2. **The OOM guards have not been exercised by an actual out-of-memory condition.** They were built
   from a reproduced report and are covered by `EngineConfig`'s clamp tests; the `flushRetired` →
   retry → drop-the-frame path in `renderGraph::compile()` has never fired in anger.
3. **`InputManager` is untouched** — see the TODO above.
4. Everything §0.19 left open is still open: the 52 mesh-pool holes on `Big_Vox.scene` and
   `enforceBudget()` still being called only from tests (item 2 there), rule 3 requesting ancestors
   but never descendants (item 5), and `lod0MaxDistance`/`lod1MaxDistance` still consumed by
   nothing.

## §0.19 — THE WORLD BECOMES DISCOVERABLE, AND THE FALLBACK MOVES INTO THE MESHER

### The five rules this shift implements

1. a layer streams into L2 by radius and does **not** unpack into L1 by itself;
2. discovery answers about **existence**, not about residency;
3. a request carries its **ancestors**;
4. a chunk whose density is missing is **plugged from its parent, inside its own cells**;
5. the viewport can be asked **why** each chunk is drawn at the cascade it is drawn at.

> ⚠️ **COLD LOAD BLINDNESS WAS A TOPOLOGY BUG, AND EVERY STEP OF THE CHAIN WAS CORRECT.**
> `Big_Vox.scene` — a scene whose entire terrain is one baked `.voxel` — loaded to an empty
> viewport with every counter normal. Four correct steps:
>
> 1. `openFile()` reads a header and a directory and **stops**. That is the lazy load working.
> 2. So nothing writes the global page table, which `initialize()` filled with `SVO_PAGE_EMPTY`.
> 3. EMPTY does not mean "not resident", it means **there was never anything here** — so
>    `svo_scout.cu` takes the empty-space skip, the optimisation that makes a 32 km march
>    affordable, and jumps the page.
> 4. A ray that skips every page reports nothing. Nothing requested → nothing resident → nothing
>    drawn → the next frame's rays see the same empty world.
>
> It is a **fixed point**, not a transient: no amount of waiting, flying or re-baking moves it.
> `svoLayerTopology.h` transcribes a layer's sector directory — already a sparse hierarchical
> description of where it has geometry, at eleven resolutions — into the page tables, reading no
> payload. Measured on `Big_Vox.scene`: **11,102 pages stamped across cascades 0x7ff from 259
> sectors**, in microseconds, and the world stops being invisible.

> ⚠️ **AND THE STAMP WAS A NO-OP FOR ITS FIRST BUILD, BECAUSE OF `SVO_PAGE_FALLBACK`.**
> The first version wrote only over EMPTY, which is the right rule for every other state.
> `initGlobalCanvas()` marks **every cell of every column** FALLBACK, so a world with a terrain
> canvas — which is every editor world — has no EMPTY cells at all. Measured: cascades 1..10
> stamped, **all 9,427 fine cells reported "already claimed"**, and the near field exactly as
> invisible as before.
>
> FALLBACK is not a claim about the chunk. It is the canvas's blanket statement that the COLUMN
> has no 3D density, made before any layer was opened. A layer's directory is direct evidence to
> the contrary, and superseding it is the same promotion `mark_and_compact_2d_tiles_kernel`
> already performs — this only makes it happen one fault earlier, which is what discovery needs
> in order to ask for the fault at all. After the fix: **11,102 stamped, 0 already claimed.**

> ⚠️ **THE FAR FIELD WAS RESIDENT AND MADE OF AIR, WHICH IS WORSE THAN MISSING.**
> With the stamp in, the scout found the world and the near field appeared — and the distance
> stayed empty. `Coarse L1: 210 fills, 0 decoded`, and one chunk drawn.
>
> `CoarsePager::fillGroup()` evaluates the CSG stack. Voxelizing a layer **destroys its
> primitives**, so on a scene whose terrain is one baked `.voxel` there is no stack left and the
> evaluation writes nothing. `decodeGroup()` exists for exactly this and asks the **global**
> sector store — shift 22's tier; since shift 23 a layer's bytes live in the **layer's** store,
> which the global one has never heard of. So every group was paged, evaluated against nothing,
> and published resident-and-empty.
>
> A resident empty page is worse than a missing one: it **stops every scout ray that reaches it**,
> so the group is never asked for again. `CoarsePager::setLayerRegistry()` blends each covering
> layer's own coarse bitstream after the CSG fill, with the same `densityCsgCombine()` the fine
> compositor uses. Measured: **Coarse L1 190 blends of 198 fills**, and the picture went from 1
> cached chunk to 251.

> ⚠️ **RULE 4 WAS BUILT ON THE DRAW SIDE FIRST, AND IT IS THE PART TO READ.**
> The obvious repair for a missing mesh is to draw its coarse **parent** instead. It was built,
> reviewed, and reverted, and both reasons are worth keeping:
>
> * **GEOMETRICALLY.** A LOD1 block covers the volume of eight LOD0 chunks. With seven resident
>   and one missing, drawing the parent puts a second surface over all seven — two runs of
>   marching cubes over one volume at two scales, z-fighting across every face of the overlap. A
>   block is a contiguous vertex range in a pool; there is no way to draw part of one.
> * **AND AS A FEEDBACK LOOP**, which does not announce itself. Holding a region at its parent
>   means the fine chunks inside stop being DRAWN, so they stop being reported by the
>   screen-space feedback, so they stop being requested, so they never arrive. **Measured before
>   the revert: the picture stalled at 29 cached chunks and 4 draw commands and stayed there.**
>
> So the substitution moved into the **mesher**, where the cell list is already the chunk's own
> and nothing can spill outside it. `getVoxelDensityPlugged()` answers a sample in an unreadable
> chunk from the finest resident ancestor; the marching cubes then runs exactly where it always
> would and produces a blockier surface **in the right place at the right size**.
> `MesherPlugTest.AResidentParentPlugsTheChunkAndTheGeometryStaysInsideIt` asserts every vertex
> inside the missing chunk's AABB — the property the draw-side design could not have.

> ⚠️ **AND THE UNBOUNDED WALK SHIPPED FOR ONE BUILD AS CHUNK-SIZED PLATES.**
> Left to climb, the walk **always succeeds**: the deep cascades are one page each over the whole
> world (§0.17.2), so LOD7..LOD10 are permanently resident. Every pending chunk therefore found
> an "ancestor" — at LOD10, whose 32 voxels span kilometres. Sampling that inside a 32 m chunk is
> nearly constant, so the mesher emitted one flat quad where the iso happened to cross: chunk-sized
> plates and slabs at every angle through the near field. It reads as geometry in the wrong PLACE
> and it is geometry at the wrong SCALE.
>
> `SVO_MAX_PLUG_DEPTH` is 2. Past that the ancestor is not a coarser version of the chunk, it is a
> different object, and the right representation for the region is the coarse cascade's own mesh —
> which answering with the sentinel hands it back to.
> `MesherPlugTest.AnAncestorTooCoarseToMeanAnythingIsRefused` is the regression test.

> ⚠️ **`render.cu`'s PRIVATE COPY OF THE SAMPLER IS DELETED, AND IT HAD TO BE.**
> It was a second, int-typed transcription of the eight lines `svo_sampler.cuh` already carried —
> exactly the duplication the sentinel header opens by warning about, one level up. It survived
> four shifts of sentinel changes by luck. Rule 4 is where the luck ran out: the plug walk has to
> live in the sampler, and a file with its own sampler would have had the fallback in the kernels
> that were edited and not in the ones that were not.

> ⚠️ **`launchKernel()` IS VARIADIC AND TYPE-BLIND, SO EVERY CALL SITE WAS AUDITED.**
> It packs arguments into a `void*` array with no checking: a call two arguments short compiles,
> launches, and reads whatever is next on the stack as a pointer. Six sites (three in the engine,
> two in tests, one in the bake) pass `(CUdeviceptr)0, 0u` **explicitly** rather than omitting the
> chain — the legacy per-frame path and the exporter mesh out of the parallel per-chunk mip pools,
> which are a second VIEW of cascade 0 rather than cascades of their own.

> ⚠️ **A FIFTH SENTINEL, AND THE SCOUT WOULD HAVE READ IT AS A POOL INDEX.**
> `SVO_PAGE_L2_AVAILABLE` (0xFFFFFFFB) is what topology stamping writes; COMPRESSED stays the
> evictor's word about a cell it already owned. The scout's emit test named one sentinel by value,
> so the new one fell through every branch to the resident read — 0xFFFFFFFB × 32768, sixteen
> terabytes past the pool. `svoPageIsPending()` is the predicate now, which is also rule 2: the
> question a discovery pass is entitled to ask is about EXISTENCE, not about which cache is
> holding something this frame.

### Measured

| | `Untitled.scene` | `Big.scene` | `Big_Vox.scene` |
|---|---|---|---|
| cached chunks | 760 | 773 | 21–305 (see below) |
| draw cmds | L0:290 L1:96 | L0:386 L1:284 L2:1 | L0:64 L1:37 L2:23 L3:2 |
| vertices | 1,884,483 + 551,223 | 2,512,923 + 1,939,161 | ~1.57 M |
| `allocFail` | 0 | 2,372 | 0–2,626 |
| backlog | `dirty 0` | `dirty 0` | `dirty 0` |
| errors | none | none | none |

**`Untitled.scene` is byte-identical to §0.18's figures** — draw cmds 290/96 and vertices
1,884,483 + 551,223, both exact. That is the regression statement this shift is made against.
`Big.scene` matches §0.17's deep-cascade column within noise.

`Big_Vox.scene` went from **an empty viewport to a rendering world**: 11,102 pages stamped, 1,843
layer blends with 0 refusals, 190/198 coarse groups served from the layer's own bitstreams.

### What is NOT done, and what to look at first

1. ⚠️ **THE PLUG HAS NEVER FIRED IN A HEADLESS RUN, AND THAT IS CORRECT RATHER THAN
   SUSPICIOUS.** `plugged from a parent: 0` on all three fixtures. The bake makes a chunk resident
   before meshing it, so the plug is only reachable when residency acquisition FAILS — and on a
   static camera it never does (`refusals 0`). It is proven by `MesherPlugTest` (6 cases) and by
   nothing else. **It needs a human flying `Big_Vox.scene` with the Fallback panel open.**

2. ⚠️ **THE REMAINING HOLES ARE THE MESH POOL, NOT DENSITY, AND THIS WAS MEASURED THE
   HARD WAY.** `Draw resolution: ... 52 HOLES` persists on `Big_Vox.scene`. A hole is a record in a
   band whose group subdivided and which has no fine block. Turning each one into a bake request
   was built and reverted: **80,555 LOD0 bakes and climbing, `allocFail` 10,213 and climbing, and
   the same 52 holes** — the mesh pool refuses the block, so the chunk is asked for again the next
   frame. Work proportional to the failure. This is where §0.17's item 3 (`enforceBudget()` is
   still called only from tests) would be addressed; the counter now makes it visible.

3. ⚠️ **`Big_Vox.scene`'s HEADLESS NUMBERS SWING 10x BETWEEN RUNS, AND IT IS THE SCOUT'S
   RAY COUNT.** Runs alternate between `4590 rays` and `31455 rays` — the viewport aspect settling
   at the clamp floor (0.25) or near 1.7. §0.17.7 clamped the aspect and did not remove the
   dependence. **Any headless figure for that scene is only as good as which side of the coin it
   landed on**; the `Untitled`/`Big` figures above are stable and are the ones to regress against.

4. **The viewport debug view has not been looked at by a human.** It is wired end to end —
   `VoxelMeshDebugMode`, three ExecuteIndirects over label runs the tests pin, a tint in
   `PSMainMesh`/`PSMainMeshSolid` — and no headless run can say whether the colours read.

5. **Rule 3 requests ancestors, never descendants.** A group anchor whose own fine block was never
   requested has no LOD0 mesh, and if a sibling causes the group to subdivide it draws nothing.
   That is one identified source of item 2's holes and is not addressed.

6. Carried over from §0.17/§0.18: `lod0MaxDistance`/`lod1MaxDistance` are still consumed by
   nothing, and the coarse cascades of a layer are still served only where the bake produced
   sectors for them.

## §0.18 — THE BAKE MOVES OFF THE FRAME, AND THE COORDINATE BUG WAS ARITHMETIC

> ⚠️ **THE CHUNKS WERE FLYING OFF BECAUSE THE FOOTPRINT USED `getVoxelSizeY()`.** That is the
> whole of the reported bug's coordinate half, and it is four lines of division.
>
> `SvoWorldConfig` offers `getVoxelSizeX/Y/Z()` and they are **not equal in the shipping world**:
> `Untitled.scene` is 128x20x128 chunks over 2000 x 300 x 2000 m, so X and Z are 0.48828125 m
> and Y is 0.46875 m — 4% apart. Nothing that PLACES geometry uses the per-axis numbers.
> `csg_eval_chunk_kernel` takes ONE `voxelSize`; `csgChunkQueryBounds()` says so in its own
> comment and uses X's on all three axes; `coarseFillFor()` is handed X's. So a chunk `cy`
> really covers 15.625 m of world and the 15.0 m the per-axis size implies is a volume nothing
> occupies. `VoxelizeJob::plan()` derived its footprint per axis:
>
> | world Y | footprint said | the kernel wrote | |
> |---|---|---|---|
> | 0 m | cy 3 | cy 3 | agree |
> | **100 m** | **cy 10** | **cy 9** | **a row apart** |
> | **150 m** | **cy 13** | **cy 12** | **a row apart** |
> | 200 m | cy 16 | cy 16 | agree |
>
> A layer therefore claimed rows it never stored (which composite as air — **the holes**) and
> stored rows it never claimed (which the compositor skips, so the density sits a row from where
> its author put it — **the chunks flying off**). Nothing faults and every counter reads normal.
> `voxelizeFootprint.h` §0.18.1.
>
> ⚠️ **AND IT IS PINNED BY A TEST THAT WAS RUN AGAINST THE BUG.**
> `VoxelizeFootprintTest.TheFootprintAgreesWithTheKernelsOwnChunkMapping` walks the whole height
> of the shipping world in metre steps against `csgChunkQueryBounds()`. Reverting the fix was
> tried: it goes red from chunk row 1 upward. A regression test nobody has seen fail is a
> comment.

> ⚠️ **`VoxelizeJob` IS DELETED. THE BAKE IS SYNCHRONOUS, OFFLINE, AND ON SCRATCH NOBODY ELSE
> CAN SEE.** The cursor made each chunk resident in the GLOBAL density arena, let the compositor
> fill it, and encoded the page out of that arena — a producer running inside a consumer's
> cache, which loses three ways and lost all three:
>
>   * the arena is an LRU under the camera's control, so a chunk made resident and not yet
>     encoded is evictable the moment the viewer moves;
>   * `Forced` residency drives `flushDirtyForSpace()`, so a bake did not merely use the caches,
>     it **evicted the camera's working set to run**;
>   * the density it read was the **composite** — see the next block.
>
> `OfflineVoxelizer` owns one 2 MiB scratch pool (64 pages, one sector), its own `CsgEvaluator`,
> its own `SectorEncoder` and its own `CUstream`. It reads `SvoManager` for the world's
> dimensions and its canvas handle and writes to none of it. `DensityPager`, `DensityArena`,
> `CoarsePager` and the SVO page tables are not reachable from the file — there is no member that
> could reach them, and `OfflineVoxelizerTest.ABakeLeavesTheGlobalArenaUntouched` asserts the
> mandate directly: no regeneration, no eviction, no encode, nothing resident afterwards.

> ⚠️ **THE OLD PASS BAKED THE COMPOSITE, NOT THE LAYER, AND THAT IS A SECOND REAL BUG.**
> A baked `VoxelLayer` carries its ancestor's blend mode and is composited by `DensityCompositor`
> **after** the CSG stack. Reading its density out of the global arena means it contained the
> substrate and every other layer inside its box — invisible-looking under Union over static
> ground, and **destructive under Subtract**, where the frozen copy fills back in exactly what
> the subtraction removed.
>
> `compileCsgProgram()` grew an `onlyLayerUuid`: naming a procedural layer compiles that layer's
> CONTENT alone, against air, with no substrate beneath and **no stack join on top** — the fold's
> first-layer rule folds a lone Subtract to EMPTY, which is right for the world and discards
> exactly what a bake is asked for. `ABakeCapturesOneLayerAndNotTheStackAroundIt` is the test.
>
> This is also what makes the isolation possible at all: reproducing the substrate and the other
> layers in scratch would mean touching the layer caches, which is the thing the brief forbids.

> ⚠️ **`CsgTree` IS NOW A SELF-CONTAINED VALUE, AND THAT WAS A PREREQUISITE FOR THE THREAD.**
> `Compiler::fillLeafShape()` used to resolve every leaf through `m_tree.registry()` and
> `try_get<VoxelSphereComponent>(entity)`. That is safe on the tick that owns the registry and is
> **undefined behaviour anywhere else**: an `entt` pool reallocates when a component is added, so
> a background bake compiling a chunk's program while the user drops a rock into the scene reads
> a dangling pointer. Nothing about that failure points at the registry.
>
> `CsgShapeSnapshot` copies the authored scalars into each `CsgNode` at `rebuild()` time, and
> `isCanvasLayer` replaces the compiler's second registry lookup. A compile is now a pure function
> of the tree and the query box; `CsgTree::registry()` is diagnostic-only and says so.
> `TheBackgroundTaskProducesWhatTheSynchronousCoreDoes` edits the scene while the worker runs and
> compares the containers byte for byte. **The full-to-half size conversion still happens in
> `csgCompiler.cpp` and nowhere else** — the snapshot deliberately carries authored values.

> ⚠️ **THE RESULT CROSSES THE THREAD AS BYTES, NOT AS A STORE.** `bakeLayer()` fills an
> `OfflineBakeResult` with one finished container per sector; the main thread creates the
> `VoxelLayer` and calls `installBake()`. A store is a `BitstreamArena` plus a schema, both
> documented "not thread-safe", and a layer cannot be built without the `CudaManager` the tick
> owns. So nothing shared is ever written from two threads, and there is **no moment at which a
> half-built layer is registered** — which is also why `cancelVoxelize()` now costs nothing: it
> drops a vector, where the cursor left a half-populated layer plus whatever it had already
> forced through the global arena.

> ⚠️ **"VOXELIZE PROCEDURAL LAYER" HAS NOW BEEN PRESSED. `--voxelize-layer` PRESSES IT.**
> §0.13.6 named this item 1 for two shifts running and it stayed unpressed because there was no
> way to press it without a mouse. `EditorApp.exe --scene <s> --voxelize-layer [uuid]
> --voxelize-after <N>` arms the same `pendingVoxelize` the outliner's menu item sets and
> auto-confirms the modal — the production sequence with the hand taken out, not a second path.
> Measured, both fixtures, on a worker thread while the editor kept drawing:
>
> | | `Untitled.scene` | `Big.scene` |
> |---|---|---|
> | footprint | 3,156 pages | 17,706 pages |
> | baked | 74 sectors, 2,907 pages | 259 sectors, 11,035 pages |
> | | L0 2,475 · L1 384 · L2 48 | L0 9,427 · L1 1,416 · L2 192 |
> | air pages skipped | 225 | 6,604 |
> | L2 cost | **34.61 MiB** | **151.90 MiB** |
> | wall time | < 1 s | ~1 s |
> | layer survived the reconcile | yes | yes |
>
> No errors, no illegal address on `Big.scene`, and the bake backlog drains to `dirty 0` on both.

> ⚠️ **THE ESTIMATE THE USER AGREES TO WAS SIX TIMES LOW, AND THAT IS THE WORST DIRECTION.**
> The constant was §0.12.5's 1,970 B — a TERRAIN chunk banked out of the global arena, which is a
> **different population** from an isolated layer's field. `Big.scene` quoted **33.3 MiB** and
> spent **151.90 MiB**. Re-derived from the two bakes above, over the FOOTPRINT (which is what
> the estimate multiplies): 11,499 B/page and 8,996 B/page. At 11 KiB the dialog now quotes
> Untitled at 33.9 MiB against 34.61 actual and Big at **190.2 MiB against 151.90** — erring high,
> which is the only safe direction for a number whose job is to stop a 150-megabyte irreversible
> commitment being a surprise. §0.18.7.

> ⚠️ **A PRE-EXISTING BUFFER OVERRUN WAS FIXED IN PASSING, AND `/W4` HAD BEEN REPORTING IT.**
> `core::PageFeedbackMetrics::requestsByLod` has **three** buckets — the three the panel draws,
> with three colours — and `editorVoxelWorld.cpp`'s hook filled it with a `lod < SVO_MAX_LODS`
> loop. That was written when `SVO_MAX_LODS` was also three; §0.17 made it eleven, so it became
> eight `uint32_t`s written past the end of the array, over `totalRequests`, `visibleHits` and
> `visibleMisses` and off the end of the struct, **on every frame the Page Feedback panel was
> open**. C4789 was reporting it and the header above claimed zero `/W4` warnings. The loop bound
> is the destination's size now; the TOTAL still counts every cascade, because it is a count
> rather than a bucket. The C4456 `byLod` shadowing in the same file went with it.

### What is NOT done, and what to look at first

1. ⚠️ **THE PICTURE CHANGES WHEN THE BUTTON IS PRESSED, AND I HAVE NOT EXPLAINED IT.** On
   `Untitled.scene`, settled either side of the voxelize:

       before   Cache 760 chunks · draw cmds [L0:290 L1:96] · verts 1,884,483 + 551,223
       after    Cache 840 chunks · draw cmds [L0:840]       · verts 5,161,017

   **The density is provably not the cause.** `ACompositedBakeEqualsTheFieldItWasBakedFrom` walks
   a whole footprint and asserts that what a baked layer composites into a global page is
   **byte-identical** to what the same expression writes directly — encode, store, decode,
   composite and all. It passes. Vertices per drawn chunk are also unchanged (6,498 → 6,144), so
   the surfaces are the same shape; there are simply **2.2x more chunks drawing**, and the L1
   cascade stops drawing entirely.

   Ruled out: the explicit footprint repaint `finishVoxelize()` raises. A/B with it disabled gives
   840 draws against 839 — it is not the cause and is kept because a bake must not depend on the
   caller destroying the primitives to trigger its own repaint.

   Remaining suspects, in order: the mesh pool going over-subscribed (`allocFail` 0 → 23) and
   evicting the empty-chunk memos that made up the 374-chunk difference in `Cache:`; and the
   cascade assignment, since `L1:96 → L1:0` says the extraction stopped demoting anything.
   **This needs a human looking at the viewport before and after** — it may be that the
   pre-voxelize view was the incomplete one, which the numbers are equally consistent with.

2. **The moving-camera case is still unmeasured**, exactly as §0.17 left it. Everything above is
   a static headless view.

3. **`GlobalVoxelSettings::lod0MaxDistance` / `lod1MaxDistance` are still consumed by NOTHING**,
   and `enforceBudget()` is still only called from tests. Both carried over from §0.17.

4. **A voxelized layer is still not written to a `.voxel` by the bake path.** `saveVoxelLayers()`
   does it on save; until then the layer's sectors are `Voxelized` and the pool may never drop
   one — which for `Big.scene` is 151.90 MiB held for the session. See §0.16.0 on why the file is
   what makes them `Warm`.

## §0.17 — DEEP CASCADES, THE SCOUT PASS, AND A VOXELIZE THAT SURVIVES ITS OWN CALLBACK

> ⚠️ **THE VOXELIZE BUG WAS A PARAMETER NAME, AND IT COST THE WHOLE PASS.** "Voxelize Procedural
> Layer" mints TWO uuids — the source layer and the baked result — and `tickVoxelize()` handed the
> BAKED one to a completion callback whose parameter was named `sourceUuid`. Both are `uint64_t`,
> so it compiled and ran; the callback looked the baked uuid up in the scene, found nothing
> (creating that entity is the callback's own job), and returned before registering anything. One
> frame later `syncVoxelLayers()` collected a layer nothing claimed:
>
>     [Editor] Voxel layer <uuid> has no entity in the scene any more; unregistering it
>              and repainting its footprint.
>
> The reconcile was right. The claim it was given was wrong, and the log line for a total loss of
> the pass's output reads like a tidy-up. §0.17.1.
>
> ⚠️ **FIXED STRUCTURALLY, NOT BY SWAPPING THE ARGUMENT.** The callback now takes a
> `VoxelizeOutcome { sourceUuid, bakedUuid }`, so the mistake is unspellable rather than merely
> corrected — and the entity is registered FIRST and unconditionally, because every early return
> in front of that registration is a silent data loss.

> ⚠️ **THE CASCADE CHAIN IS ELEVEN DEEP AND THE COST IS 20.8 MiB.** `SVO_MAX_LODS` is 11; a LOD10
> page covers a 1024³ chunk group (32 km at 1 m voxels), so the chain now bottoms out at "the
> whole world, one page" for every grid rather than at a fixed 128 m. Measured on `Big.scene`:
>
>     LOD1 2048 pages · LOD2 1024 · LOD3 512 · LOD4 128 · LOD5 16 · LOD6 4 · LOD7..10 1 each
>     96.0 MiB (3 cascades)  ->  116.8 MiB (11 cascades)
>
> The tail is nearly free because `initializeCoarseCascade()` now clamps a cascade's pool to its
> GROUP COUNT, and a deep cascade over a real world has almost no groups. §0.17.2.
>
> ⚠️ **AND IT DID *NOT* FIX `allocFail` ON `Big.scene`. READ THIS BEFORE QUOTING THE SHIFT.**
> A/B, 900 frames, one build, one flag (`coarsePagesLod3..10`):
>
> | | shallow (LOD0-2) | deep (LOD0-10) |
> |---|---|---|
> | coarse pools | 96.0 MiB | 116.8 MiB |
> | bakes | L0 13920 / L1 1890 / L2 288 | **identical**, plus L3 70 · L4 16 · L5 9 · L6 4 · L7..L10 1 each |
> | cached chunks | 793 | 770 |
> | draw cmds | L0 410 / L1 282 / L2 1 | L0 382 / L1 284 / L2 1 |
> | L0 vertices | 2,670,999 | 2,465,439 (−8%) |
> | `allocFail` | **2104** | **2158** |
> | arena | 2048/2048, 12 refusals | 2048/2048, 12 refusals |
> | frame | 20.00 ms | 20.00 ms |
>
> `allocFail` is a COLD-START TRANSIENT, not steady-state exhaustion: it climbs during the bake
> storm (197 → 985 → 1737 → 2158) and is flat from the tick the backlog drains. The deep chain
> does not touch it because the pool is exhausted by NEAR-FIELD LOD0 baking, and the LOD0 band is
> unchanged. What the deep chain buys is a cheap representation for geometry that is far away —
> and in a static headless view of this scene, almost nothing IS far away: `draw cmds L2:1` says
> even the third cascade barely draws. §0.17.3.
>
> ⚠️ **`Untitled.scene` IS UNCHANGED, WHICH IS THE RESULT THAT MATTERS FOR REGRESSION.** Against
> this document's own shift-23 figures: bakes L0/L1/L2 **3277 / 506 / 81 — identical**, draw cmds
> **290 / 96 / 0 — identical**, `allocFail 0`, 20.00 ms, 760 cached chunks against 749. The eight
> new cascades cost 47 group bakes on that fixture and change nothing else.

> ⚠️ **THE BOOTSTRAP SHELL IS GONE AND A RAY MARCH REPLACED IT.** `l1BootstrapRadius` and
> `l1BootstrapMaxChunks` are deleted. `SvoScout` (`src/kernels/svo_scout.cu`, `svoScout.h`) casts
> one ray per 8×8 pixels at 1080p through the cascade chain and reports the first page along each
> ray that exists and is not resident, at the cascade the RAY CONE justifies.
>
> The shell could not scale for a reason that is arithmetic rather than tuning: whatever a metre
> radius names, it names FINE chunks near the viewer, and the thing a camera looking two
> kilometres down a valley needs is one LOD6 page out there. §0.17.4.
>
> ⚠️ **IT IS CUDA AND NOT HLSL, AND THAT IS THE ONE STRUCTURAL DECISION.** The cascade page tables
> and pools are `cuMemAlloc` allocations; a D3D12 shader cannot read a CUDA device pointer.
> Making it HLSL would mean mirroring eleven page tables into DX12 buffers every frame — a second
> source of truth about residency, kept in step with a pager that mutates it per chunk. It also
> means the scout needs no G-buffer, which is the property the shell was bought for.
>
> ⚠️ **AND IT FOUND A REAL BUG IN ITSELF, WHICH IS THE PART WORTH READING.** `samplingFor()`
> answers for cascades 1 and 2 even when no coarse pool was brought up — it hands back the LEGACY
> per-chunk mip layout, indexed by THE SAME SHARED CHUNK TABLE cascade 0 uses. That is a second
> VIEW of cascade 0, not a cascade. The cone widens monotonically, so once a ray reached the
> distance at which such a cascade was the ideal LOD it read that table from then on — and that
> table reports the FINE chunk's state. Measured: with a compressed band 512 m out, the band was
> reported from a camera at 400 m and **never reported at all** from 300 m, because every ray
> flipped to cascade 2's view of the chunk table at t=256 and saw EMPTY. A residency horizon that
> moves with the camera, with no counter attached to it. The fix is one line — `if (lod > 0 &&
> !s.coarse) continue;` — and `SvoScoutTest.EmptyPagesAreSkippedRatherThanWalked` is what caught
> it. §0.17.5.

> ⚠️ **WHAT A HEADLESS RUN PROVED AND WHAT IT CANNOT.** Both fixtures run clean — no illegal
> address on `Big.scene`, which is the scene that cost shift 23 a session, and the backlog drains
> to `dirty 0` on both. The scout served 8 fine requests on `Untitled.scene` and 60 on
> `Big.scene` during the cold start and then correctly reports nothing: in a fully baked static
> view every ray stops on resident geometry, so there is nothing missing to ask for.
>
> **The far field is therefore still unexercised.** Nothing here says whether the deep cascades
> fix the OOM under a MOVING camera, which is the case the brief describes and the one no
> headless run produces. That needs a human flying `Big.scene` with the `Scout:` and
> `Screen-space L1:` heartbeat lines open. §0.17.6.

> ⚠️ **A DEGENERATE VIEWPORT ASPECT SILENTLY COLLAPSED THE SCOUT, AND THE FIX IS A CLAMP.**
> Measured on `Big.scene` headless: the editor's scene target settled at an aspect of ~0.06, which
> turned a 240×135 ray grid into **8×135** — 32,400 rays down to 1,080, with no counter reading as
> an error. The ray grid is now a FIXED `rayRows` (135) with the aspect clamped to [0.25, 4.0],
> and deliberately does not follow the viewport at all: a residency policy that changes when you
> drag a window edge is not a policy. §0.17.7.

> ⚠️ **THREE THINGS THE DEEP CHAIN BROKE THAT WERE ALREADY BUGS.**
> 1. `PendingChunkMesh::lodMask` and the bake's `m_dirty` value were `uint8_t`. `(1u << 11) - 1`
>    truncates to `0xFF`, so cascades 8, 9 and 10 would have read as "nothing owed" the instant
>    they were marked. Both are `uint16_t` now, with a `static_assert` at 16.
> 2. `core::pageIdIsValid()` tested `lod < 3u` — the cascade count wearing a packing's clothes.
>    Every request from LOD3 outward would have been discarded as sky. The bound is the PACKING's
>    (15), and the four cascade bits never changed.
> 3. `planMeshBudget()`'s demotion stage could evict a chunk outright. The invariant "a ring never
>    produces a hole" was implicit while the deepest ring could only demand cascade 2 — which
>    every chunk with any blocks holds. At eleven cascades a chunk 5,000 units away is permitted
>    cascade 5 and typically holds nothing past 2, so the loop walked past every block it owned.
>    Guarded explicitly. §0.17.8.

> ⚠️ **`SVO_MAX_LODS` AND `SVO_LEGACY_LODS` ARE TWO DIFFERENT NUMBERS NOW.** The first is how deep
> the cascade chain goes (11); the second is how many cascades still have a PER-CHUNK MIP PAGE in
> the parallel pools (3, forever). Confusing them allocates eight more per-chunk mip pools, asks
> `generate_brick_mip_kernel` for a 0-dimension mip, and indexes `SVO_LOD_DIM` out of bounds. The
> per-frame smooth-mesh path is legacy-only and is clamped to it; the cached path is where the
> deep cascades pay. Reading `SVO_LOD_DIM[lod]` with a runtime `lod` is now `getLegacyLodDim()`,
> which answers 0 past the third rather than reading off the end. §0.17.9.

> ⚠️ **AND THE PER-CASCADE DRAW COMMAND BUFFERS GOT *CHEAPER* WITH ELEVEN CASCADES.** They were
> sized at the whole chunk grid EACH, on the argument that a chunk is only ever in one cascade's
> list — which is an argument for the SUM being bounded by the grid, not for each buffer being.
> Sizing each by that cascade's own group count: on the editor's world, 983,040 commands (3
> cascades) → 374,861 (11), i.e. 30.0 MiB → 11.4 MiB of mesh command buffers. §0.17.10.

### What is NOT done, and what to look at first

1. **The moving-camera case is unmeasured.** Everything above is a static headless view. Fly
   `Big.scene` and watch `Scout:` — if `coarse served` stays at 0 while the far field is visibly
   coarse or missing, the requests are arriving and the bake is not acting on them.
2. **`GlobalVoxelSettings::lod0MaxDistance` / `lod1MaxDistance` are authored, serialised, shown in
   the inspector, and consumed by NOTHING.** Pre-existing, found while generalising
   `MeshBudgetRings`: the effective bands are `VoxelRenderExtractionConfig`'s defaults. Either
   wire them or delete them; a slider that does nothing is worse than no slider.
3. **`enforceBudget()` is only called from tests.** The mesh pool is managed by the allocator and
   the bake's own eviction, so `MeshBudgetRings` — now generalised to a ring per cascade — is
   still policy nothing runs. That is where the `allocFail` transient would be addressed.
4. **The scout does not drive `CoarsePager` directly.** It publishes coarse requests and the
   editor's tick marks the group's anchor dirty (`VoxelBakePipeline::requestUnit`); the bake then
   acquires coarse residency itself. A runtime with no editor tick gets no coarse scouting.

> ⚠️ **A VOXELIZED LAYER NOW SURVIVES A RELOAD, AND THE FILE IT SURVIVES IN IS ALSO THE TIER
> BELOW L2.** `.voxel` carries a sector directory, so `openFile()` reads a header and stops and
> the containers arrive later by radius. That is what makes a layer's L2 entries `Warm` —
> droppable and re-readable — instead of `Voxelized`, which the pool may never drop. Streaming
> into a tier that cannot forget is loading with extra steps. §0.16.0.
>
> ⚠️ **AND THE RADIUS STREAMER NOW AIMS AT THAT TIER RATHER THAN AT L1.**
>
> | | before | now |
> |---|---|---|
> | radius targets | L1 density, 32 KiB a chunk | L2 sectors, ~2 KiB a chunk, **64 chunks a read** |
> | what fills L1 | the streamer, by distance | `PageIdFeedback`, by pixel |
>
> §0.16.2. A purely procedural world faults nothing here and that is correct — §0.12.10 measured
> banking live CSG and got 7 decodes out of 7,669.
>
> ⚠️ **THE ONE REAL BUG WAS A FOURTH CUDA STREAM, AND IT COST 270,000 LOG LINES OF SYMPTOM.**
> Serving the screen's requests from `DensityPager` on the async stream produced a
> `CUDA_ERROR_ILLEGAL_ADDRESS` on `Big.scene`. `CsgEvaluator` reuses one program buffer and one
> chunk list, safe because "every copy and every launch is on `stream`, and a stream serialises"
> — true, and true PER STREAM. The requests are now handed to `VoxelStreamer`, which already
> owns one. **The latent race is still there for the other three callers.** §0.16.5.
>
> ⚠️ **AND THE SHRINK THAT LOOKED FREE ON A FRAME COUNTER WAS NOT.** `meshPoolMB` at 256 keeps
> 20.00 ms and loses a third of the cached geometry (194 `allocFail`, seven chunks falling back
> to a LOD2 draw). Shipped at 384. The density arena took the same 4x cut for **two acquire
> refusals in 900 frames and identical bake counts**. §0.16.4.
>
> ⚠️ **READ §0.16.3 BEFORE TRUSTING ANY OF THIS SHIFT'S EVIDENCE ABOUT THE FEEDBACK LOOP.** In a
> fully baked, stationary headless view neither the screen-space path nor the bootstrap shell
> fills the arena — the BAKE does. A 534-chunk shell and an 82-chunk shell produce identical
> pictures. What the two new drivers bound is the cold start and the moving camera, and no
> headless run produces either.

> ⚠️ **THE PARADIGM SHIFT, IN ONE TABLE.** Shift 21 banked procedural density and §0.12.10
> measured it returning 7 decodes out of 7,669. Shift 22 stopped aiming the codec at that
> population and started aiming it at the one with no alternative:
>
> | | live CSG layer | voxelized layer / brush stroke |
> |---|---|---|
> | on eviction | **discarded**, no codec, no bytes | **banked**, 4x4x4 sectors, every cascade |
> | on fault-in | one `csg_eval_chunk_kernel` | one decode of **64 chunks** |
> | encoder cost | **zero** | one encode per 64 chunks |
>
> On `Untitled.scene`, 900 frames: **0 L2 entries and an idle encoder**, against shift 21's
> 413 entries and an encode every tick. §0.13.0.
>
> ⚠️ **AND THE BATCH IS WHAT MADE THE OTHER HALF AFFORDABLE.** §0.12.10 said batching was
> "the actual fix and is not a tuning change". Measured on a device: **one encode carried 8
> chunks at 1,950 B/chunk**, against §0.12.5's 1,970 B for a single chunk — so the 44-byte
> header and TOC amortise 64x and cost nothing per chunk. §0.13.1.
>
> ⚠️ **ONE REAL BUG, AND THE TEST THAT CAUGHT IT WAS AN ASSERTION THAT TWO THINGS DIFFERED.**
> Sector keys and macro indices share one pool, and the first key layout made sector 0 of
> LOD0 numerically equal to macro index 0 — so banking the world's first sector overwrote the
> world's first chunk's SAVE BYTES, silently, with `validate()` green on both sides. §0.13.3.
>
> ⚠️ **"Voxelize Procedural Layer" IS WIRED AND HAS NEVER BEEN PRESSED.** Everything under it
> is tested and the engine runs clean, but no human has driven the button. That is item 1
> next shift. §0.13.6.

⚠️ **`assets/scenes/Untitled.scene` IS DIRTY AND IT IS NOT SHIFT 21'S.** It arrived that way
and the change is semantic, not cosmetic: **the `Sphere` entity has been deleted.** Left
uncommitted deliberately, because this file is the fixture every measurement in §0.8–§0.12 was
taken against and tracking it is what made those numbers reproducible (end of shift 19).
Committing a silent fixture change inside a feature commit would invalidate every A/B in this
document without a line of the diff saying so. ⚠️ **Shift 21's own runs (§0.12.10) were taken
against the MODIFIED file** — valid, because both arms of the A/B used it, and not directly
comparable to §0.11's numbers for the same reason.

⚠️ **AND THE PREVIOUS HEADER'S "UNCOMMITTED" LIST WAS STALE — this one corrects it.** It named
the coarse heartbeat in `editorVoxelWorld.cpp` and the query-bounds half of
`test_coarse_page_space.cpp` as outstanding. `git show --stat 731ed23` has both: that commit is
112 insertions into `editorVoxelWorld.cpp` and its message says so. Shift 21 copied the claim
forward without checking it, which is the §0.11.0 mistake one layer along, and is recorded here
rather than quietly deleted.
`assets/scenes/Untitled.scene` **is now tracked** (developer's decision, end of shift 19). It
had been sitting untracked since before shift 17 and is the scene every measurement in §0.8,
§0.9 and §0.10 was taken against, so tracking it is what makes those numbers reproducible —
re-run them against this file before treating a change as a regression.

> ⚠️ **THE L1 → L2 → L1 LOOP WAS ALREADY BUILT AND ALREADY GREEN. WHAT WAS MISSING WAS THE
> POPULATION.** Shift 21's brief asked for a compression path on eviction and a decode-first
> recovery; both have existed since shift 16 and are tested byte-for-byte — **for sculpted
> chunks only**, because §0.4.2 deliberately refused to encode procedural density. So the work
> was not a kernel or a hook: it was giving the world's density a tier that is a **cache rather
> than a record** — `BitstreamArena`, bounded and allowed to FORGET, which is what makes banking
> it affordable. Measured **32,768 B → 1,970 B (6.01%)** in a 2,048 B block. §0.12.
>
> ⚠️ **AND COMPRESSING THE VICTIM AT EVICTION TIME CANNOT WORK, WHICH IS WHY THE FLAG IS A
> CANDIDATE POLICY.** A victim is chosen at the instant its slot is needed and `VoxelEncoder` is
> neither reentrant nor synchronous, so encoding there is a stall on the FAULT-IN path for a
> saving collected later. Banking runs ahead of eviction instead, on slots that are still
> resident — at which point the victim is simply CLEAN and the existing eviction path needs no
> edit at all. §0.12.2.
>
> ⚠️ **THE ONE REAL DEFECT WOULD HAVE SHIPPED AS "IT WORKS AND BUYS NOTHING".**
> `makeResident()` never marked a REGENERATED page as written, so a chunk rebuilt from the CSG
> stack is `clean` — which the arena reads as "its density is in the store", and which is false.
> Never dirty → never a candidate → never banked, and that is exactly the population the cache
> exists for. §0.12.3.
>
> ⚠️ **IT IS NOW WIRED AND ON, AND MEASURED NOT TO PAY: 7 DECODES OUT OF 7,669 RECOVERIES.**
> 0.09%, on `Untitled.scene` with a 512-slot arena, against 7,144 chunks discarded. The premise
> was never refuted — **it was never reached.** Eviction runs at thousands of chunks a second
> during a bake storm and banking runs at **one encode per tick**, because `VoxelEncoder` is not
> reentrant (design.md R4), so nearly every victim is taken before the background encoder gets
> to it. The chunks it does bank are the ones that sat resident longest, i.e. the coldest, which
> nothing asks for again. §0.12.10 — and the two fixes it points at are bank-under-pressure and
> batched encodes, neither of which is a tuning change.
>
> ⚠️ **AND AT THE SHIPPED 8,192 SLOTS THAT SCENE NEVER EVICTS AT ALL.** 3,264 of 8,192 slots
> used, `victim search 0.0 slots avg over 0 searches` across 900 frames. Anybody looking for L2
> recovery in the editor has to make the arena smaller or move the camera first, or they are
> watching a code path that is not running. §0.12.10.
>
> ⚠️ **BUT DO NOT INSTALL THE ARENA DIRECTLY TO GET THAT NUMBER. THE PAGER HAS ONE STORE SLOT
> AND THE SAVE FORMAT IS ALREADY IN IT.** `bringUpWaterfall()` installs
> `WaterfallBitstreamStore` whenever packet streaming is on, and `setStore()` migrates nothing —
> so the obvious one-line deployment orphans every sculpted chunk in the session. That is what
> `TieredBitstreamStore` is for, and its read order is durable-first for a reason that is not
> obvious. §0.12.9.

> ⚠️ **THE MIGRATION IS DONE, AND THE FAR FIELD NOW COSTS A THIRTY-SECOND OF WHAT IT DID.**
> A/B on `Untitled.scene` at 900 frames, one build, one flag (`coarsePagesLod1/2`):
>
> | | per-chunk cascades | uniform 32³ group pages |
> |---|---|---|
> | bakes L0 / L1 / L2 | 2622 / **2622** / **2622** | 2622 / **502** / **81** |
> | draw commands L0 / L1 / L2 | 274 / **404** / 15 | 287 / **94** / 0 |
> | LOD1 residency | n/a | **725 pages = 22.7 MiB** of 40,960 groups (1.28 GiB if full) |
>
> **LOD2 bakes fell 32×** and the backlog **drains to `dirty 0` and stays there through 3,000
> frames at 20.0 ms** — which §0.9.10 recorded as never having been observed under the
> shipping defaults. §0.11.
>
> ⚠️ **AND THE THING THAT MADE IT AFFORDABLE WAS NOT WRITING A NEW KERNEL OR A NEW ARENA.**
> `getVoxelDensityLOD()` is unchanged; only its ARGUMENTS move (§0.11.2). `DensityArena` is
> unchanged; there are simply three of them (§0.11.3). `csg_eval_chunk_kernel` is unchanged;
> it is a parameter substitution (§0.11.4). What actually cost the shift was the DRAW side,
> which §0.10.6 did not list at all — see §0.11.6, and the two ways it fails.

> ⚠️ **THE FAR FIELD CONVERGES, AND THE THING THAT WAS STOPPING IT WAS A THIRD TREADMILL.**
> A mesh job faults in its chunks' positive neighbours so the mesher can read `gx+1` across
> the seam — and every one of those fault-ins ANNOUNCED ITSELF AS NEWLY MESHABLE, so each of
> a job's chunks queued up to seven more, whose bakes queued seven of their own. On
> `Untitled.scene` at frame 900: **15,893 dirty pairs and climbing** with announcing, **0 and
> drained** without, and **658 chunks of cached geometry against 553**. §0.10.1 — and the
> half that stops the fix being holes in the world is the per-slot announcement DEBT, not the
> suppression.
>
> ⚠️ **BUT THE MIGRATION ITSELF IS NOT STARTED. READ §0.10.6 BEFORE PLANNING THE NEXT SHIFT.**
> Three of §0.8.5's items are now closed — and one of them (the CSG-at-scale fill) turned out
> to need **no kernel change at all**, just a parameter substitution. What is NOT closed, and
> was on nobody's list, is that **coarse pages need residency of their own**: `DensityArena`
> keys by `macroIdx` and a coarse page is (cascade, group), which is a different index space.
> §0.9.9's "DensityArena needs no change for this at all" is true of the SLOT and false of
> the KEY.
>
> ⚠️ **THE PER-JOB RESIDENCY SET WAS ALREADY BUILT AND WAS COLLAPSING 9%. THE SET WAS NEVER
> THE VARIABLE — THE JOB'S SHAPE WAS.** Rank order off a distance shell puts consecutive
> entries on a SPHERE, so a job's chunks were neighbours in distance and far apart in space.
> Seeding by rank and filling by proximity, out of a 2×-oversampled selection: 9% → 22% in
> the fixture, **2.80× in the editor**. §0.10.2 — and either half alone reads as a fix that
> barely works.
>
> ⚠️ **OBJECTIVE 2 WAS ALREADY DONE AND THE SIZE CLASSES ARE A DIFFERENT POOL.** `DensityArena`
> has had a free-list stack and an intrusive O(1) LRU since shift 18. `MeshBlockAllocator`'s
> size classes are the GEOMETRY pool, where blocks are genuinely variable-size and the 1.25×
> table is a measured 1.09× against a perfect allocator. §0.10.4.
>
> ⚠️ **AND THE TREE WAS INHERITED AT 34/35, NOT 35/35.** One red test, reported as two
> failures because `CudaAlgorithms` runs the binary unfiltered. §0.10.0.

> ⚠️ **THE BACKLOG STOPPED BEING MANUFACTURED, AND IT WAS THE MISSING HALF OF SHIFT 16'S OWN
> ASYMMETRY.** `markPageCompressed()` announced nothing on eviction — correct, and
> documented — but `setPageIndexForChunk()` announced UNCONDITIONALLY on the way back in, so
> a full arena's ordinary churn manufactured ~200 announcements a frame, each expanded into
> an eight-neighbour halo at three cascades, out of density that had not changed. §0.9.4.
> With it fixed, a stationary camera's backlog **peaks and drains to `dirty 0 chunks (0
> pairs), jobs 0/32`** — the first time §0.8.4's item has been seen to terminate.
>
> ⚠️ **BUT READ §0.9.10 BEFORE QUOTING THAT.** The run that reached zero was the one whose
> frame time was 84 ms. Under the per-tick CPU budget that fixed the frame rate, the drain
> rate is halved and a 12,000-frame run on the same scene ended at 170,000 dirty and still
> climbing — **convergence was not observed under the shipping defaults.** What is fixed and
> proven is the *manufacturing*; what remains is that draining a 327,680-chunk world at LOD2
> is genuinely a lot of work, and it is exactly the work the coarse-page migration exists to
> divide by 64.

> ⚠️ **AND `maxInFlightBakes` WAS BUYING NOTHING. `update()` ADVANCED ONE JOB PER TICK.** A
> job takes two stages and the loop `break`ed after dispatching the front job's meshing, so
> the queue depth sized the scratch, sized the residency pressure (11 arena slots per chunk,
> held longer) and produced exactly one job's worth of geometry per tick at 2 jobs and at 64.
> That is the CPU choke shift 17 saw when it pushed the knob. §0.9.2 — and the test asserts
> about ONE TICK, not about a rate, because a rate test passes on a faster GPU.

> ⚠️ **UNCAPPING IT DROPPED THE EDITOR TO 14 FPS, AND THE CAUSE WAS NOT THE PHASE THAT WAS
> UNCAPPED.** Four CPU timers, one per phase of `update()`, gave
> `retire 128 us | dispatch 5 us | select 1112 us | build 25855 us` — **the stage advance
> costs five microseconds and the job-BUILDING loop costs twenty-five milliseconds**, because
> building a job runs `acquireResidency()`, which is eleven arena acquires per chunk and each
> can fault a chunk in through the pager. A per-tick CPU budget around the whole of
> `update()` restores **20.0 ms flat**. §0.9.10 — and the readback everyone suspected first
> measures 16–26 µs and was never involved.

> ⚠️ **THE ARENA'S VICTIM SEARCH IS O(1) AND `refreshCounters()` WAS THE BIGGER COST.**
> Measured `8192 slots avg over 58,474 searches` in shift 17; measured **1.2 slots avg over
> 1,907,905 searches** now. The search was the one that got complained about; the full pass
> that ran after every acquire, pin, unpin and write to keep six integers up to date was
> larger and nobody had counted it. §0.9.1.

> ⚠️ **THE BAKE PIPELINE WAS SPENDING ITS THROUGHPUT RE-MEASURING AIR, AND NEITHER OF THE
> TWO THINGS SHIFT 17 WAS ASKED TO FIX WOULD HAVE STOPPED IT.** A chunk that bakes to
> nothing has its record erased, so under the pager the cache answers "no, I don't hold
> that" for every air and every solid chunk *forever*, and the priming pass re-queues each
> one every time the arena faults it back in. 45,656 LOD0 bakes produced 653 chunks of
> geometry. §0.8.3 — and raising the queue depth only makes that spin faster.

> ⚠️ **AND THE COARSE-FIRST DRAIN NEEDED A DISTANCE BOUND, WHICH SHIFT 16 PREDICTED IN ITS
> OWN TRADE-OFF NOTE.** Priority was strict, so ~48,000 distant LOD2 pairs outranked the
> LOD0 upgrade of the chunk under the camera indefinitely. §0.8.2 — and the fix is a
> comparator term about PLACE, not the per-tick quota §0.7.1 suggested, for the reason
> written there.

> ⚠️ **THE UNIFORM-PAGE MIGRATION IS UNBLOCKED AND ONLY ITS ALGEBRA IS LANDED.** Both of
> §0.8.5's decisions were taken by the developer in shift 18 — **separate** coarse page
> tables and pools, filled by **CSG re-evaluation at the scaled step**. §0.9.9 has what was
> built (`coarsePageSpace`, device-free, six tests, **called by nothing yet**) and why the
> consumers were deliberately not touched. §0.8.5 is still the consumer-by-consumer shape,
> and still states what the objectives actually amount to: the *steps* are already 1/2/4 m —
> what changes is that a coarse page must cover 8 or 64 chunks.

> ⚠️ **THE PAGEID CATCH-22 IS CLOSED, AND IT WAS A SCHEDULING BUG WEARING A
> VISIBILITY BUG'S CLOTHES.** The bake queue's unit of work was A CHUNK, meaning all three
> of its cascades at once, so nearest-first spent the entire mesh pool on the chunks closest
> to the camera at full detail and everything past that radius had **no geometry at all**.
> No geometry draws no pixels, no pixels means no PageID sample, no PageID sample means the
> arena ranks that chunk's density coldest and takes its slot first. §0.7.1 — and
> `StarvedMeshPoolTest` reproduces the old behaviour at **5 chunks out of 64**.

> ⚠️ **THERE IS NO MISSING VOXEL PADDING, AND THERE CANNOT BE ONE.** Objective 2 of this
> shift asked for a 34³ density margin per 32³ chunk. 32768 bytes is the shared constant of
> the arena slot, the codec's data block and the packet's chunk — but the overlap is already
> there and is a **cross-chunk read**, not storage. §0.7.3 has the proof and the two tests
> that pin it, and names the two things that really were putting walls on screen.

**The mesh draw path is wired. Both representations are now drawn from the cache, and the
per-frame smooth re-mesh is skipped whenever the cache has anything to show.** That was
shift 12's headline finding (§0.2) and it is now closed.

**The pager-to-waterfall unit mismatch is no longer a redesign.** §0.4.4 has the reason:
codec containers can be spliced by slot on the host, so the pager keeps encoding one chunk
at a time and the tiers keep storing whole packets. **That adapter is now built** — §0.5.2.

> ⚠️ **THE "VOXEL PHANTOM" WAS NOT A CACHE BUG AND NOT A DENSITY-RESET BUG.** Deleting a
> CSG node deleted one entity and left its operands in the registry, where a node nothing
> names is a ROOT and every root is composited. The leftover was a LIVE operand, which is
> why it blended. §0.5.1. A second, unrelated phantom generator was found in the same
> place and is fixed too.

> ⚠️ **READ §5 BEFORE YOUR FIRST BUILD.** Shift 13 hit a stale-PTX recurrence caused by
> `build_release.bat`, not by the CMake — shift 12 wrote that wrapper without the
> `deploy_ptx_*` targets. It is fixed in the wrapper, and the shape of the failure is worth
> knowing because it surfaces as a driver-side access violation with no stack.

---

## 0. Orientation

**The roadmap's vocabulary does not match the codebase.** Before searching for things
that are not there:

| Roadmap term | What it actually is |
|---|---|
| `VoxelMesher` | does not exist. Meshing is `MeshBuilder` + `VoxelBakePipeline` + `mc.cu` |
| "Density View" | the density arena — now implemented as `DensityArena` (§3b) |
| "Flood-Fill seed support" | **already implemented**, landed in `c972461` |

The authoritative plan is **`docs/virtualVoxelPaging/design.md`** (tiers in
`docs/packetStreaming/design.md`). The roadmap's 6 phases are a different slicing of the
same work; where they disagree, the design docs have measured numbers behind them.

### 0.1 ⚠️ The answer to open question §6.3, and what it changed

**A freeform sculpt brush IS planned. The compressed bitstream IS the save format.**
(Given by the developer at the start of shift 3.)

This is not a detail — it changes the *class* of the arena's eviction bug:

| | While the CSG registry was the authority | Now |
|---|---|---|
| Evicting an unencoded dirty page | costs a rebuild from the registry | **destroys user work, silently** |
| A missing bitstream | recoverable, never fatal | **is the data** |
| Eviction | a ranking problem | an **eligibility** problem |

So `DensityArena` treats a dirty slot as *ineligible*, not as a worse candidate, and
answers pressure with "encode first, ask again" (`AcquireStatus::Full`) rather than
spilling. Anything built on top of it must preserve that. The recovery path in design
§3.4 ("a missing or stale bitstream is never fatal") **is now false for brush-authored
density** and should be read as applying only to CSG-derived chunks.

> **Shift 13 made that last sentence structural rather than a caution.** The arena now
> tracks which chunks are brush-authored (`WriteSource`, §0.4.2), so "applies only to
> CSG-derived chunks" is a property the code can check instead of a rule a reader has to
> remember. A CSG-derived chunk is discarded and rebuilt; a brush-authored one is still
> never dropped unencoded.

### 0.2 THREE POOLS, AND WHICH ONE DECIDES WHAT APPEARS ON SCREEN

Shift 12 was asked to fix "large spheres fail to render because the cache is too small".
The cache was indeed too small and fixed in the source — and it was **not what a SmoothMesh
scene drew from**. Three different pools were being confused with one another, including
by this document:

| Pool | Sized by | What it is | Drawn from? |
|---|---|---|---|
| `VoxelMeshCache` mesh pool | `voxelMemory.meshPoolMB` | baked MC vertices, kept between frames | **Yes, since shift 13** |
| `VoxelMeshCache` shell pool | `voxelMemory.cubesPoolMB` | baked Cubes instances | Yes, in Cubes mode |
| Smooth pool (`m_dxSmoothVertexPool`) | `voxelMemory.smoothPoolMB` | re-meshed **every frame** by `extractSmoothMesh()` | Only as the fallback — §0.4.1 |

> **The row that used to say "No — nothing reads it yet" is what shift 13 fixed.** Until
> then `buildDrawLists()` filled `m_drawLists` every frame and nothing consumed them, so in
> Mesh mode the cache cost VRAM and contributed nothing to the image. See §0.4.1.

Which means the user's symptom was the **smooth pool**: it was fixed at `maxMcCells * 15`
= 983,040 vertices ≈ 60 MiB, a figure chosen when that budget was reserved *per LOD* and
never revisited after the pool became shared. Past it `VramBudgetManager` coarsens and then
culls chunks, so a large sphere loses its far chunks and looks **partly meshed rather than
broken** — there is nothing on screen that points at a budget.

All three are now settings (§0.3). The default smooth pool is 256 MB, a 4.3× raise.

### 0.3 Completed in shift 12 — exclusive caching, live budgets, the profiler

**1. ONE REPRESENTATION IS CACHED, NEVER BOTH.** `VoxelMeshCache::initialize()` now accepts
zero for *either* pool (both zero is refused). `VoxelRenderManager::cachePoolSizes()` is the
single place that decides, and it reads `m_renderMode`: Mesh mode allocates vertices only,
Cubes mode instances only. `VoxelBakePipeline` grew `meshEnabled()` mirroring
`cubesEnabled()`, and MeshBuilder, the per-slot MC scratch, the estimate launches, the
readback and the meshing dispatch all hang off it.

> **`SmoothMesh` is now the default render mode**, in `GlobalVoxelSettings`,
> `toVoxelRenderMode()` and `VoxelRenderManager`. Cubes is the diagnostic view.

**2. THE BUDGETS PERSIST AND APPLY LIVE.** New `core::EngineConfig` (`engineConfig.json`,
written beside `imgui.ini` in the content root) holding `core::VoxelMemoryBudget`:
`meshPoolMB` / `cubesPoolMB` / `smoothPoolMB`. The Geometry Cache panel edits a draft and
"Apply and save" writes the file *and* schedules the reallocation — there is no separate
Save to forget. Resize is by **re-allocation with no migration**, which is the developer's
decision from §4 carried out literally: destroy the pool, build a new one, let the bake
re-fill it.

**Rebuilds are DEFERRED to the top of `updateGeometryCache()`** and nowhere else. They free
DX12 buffers CUDA has imported and a recorded command list may still name; that function is
the one point in the frame with a fence pair in hand. `setRenderMode()` therefore only sets
a flag — it is called from inside the sim tick.

The cache and the smooth pool carry **separate pending flags**, because raising the smooth
budget must not drop every cached chunk (several visible seconds of re-baking for an
unrelated setting).

**3. THE WIZTREE PROFILER.** Squarified treemap in the Geometry Cache panel, area = a
block's reserved VRAM, with the solid band showing what the bake asked for so the
size-class round-up is visible to scale. Grouped two-level by chunk, four colour modes,
freeze, per-block tooltip (chunk coords, LOD, representation, bytes, state, generation).
`src/editor/treemapLayout.{h,cpp}` is deliberately ImGui-free so the test binary can compile
it — `TreemapLayout` asserts area proportionality, non-overlap, containment, and aspect
ratio against a slice-and-dice reference.

> **⚠️ Colour is NOT procedural-layer attribution, and cannot be yet.** Nothing between a
> layer and a cached block records which layer contributed it: `ProceduralLayerComponent`
> composites into the terrain canvas, the canvas becomes density, and a chunk's density is
> the composite of the whole stack — for most chunks the honest answer is "several". The one
> available signal (which layers' `BakeRect`s cover the column) answers a different question
> and a map presenting it as attribution would be confidently wrong. Real attribution needs
> a layer id carried through the bake.

#### Two bugs found by building it, both of which would have eaten the win

1. **`getPersistentBuffer()` matched on the NAME and ignored the description.** Requesting a
   resized pool under an existing name returned the *old* buffer, which the caller then
   imports into CUDA for the number of bytes it asked for — a mapping past the end of the
   allocation, corrupting whatever D3D12 put next. Fixed to retire and rebuild on a desc
   mismatch, mirroring `getPersistentTarget()`. `PersistentBufferTest` covers both
   directions.
2. **A persistent buffer is never released, so "stop asking for it" is a leak.** Switching
   Mesh→Cubes simply stops looking up `VoxelMeshCachePool`, leaving 512 MiB allocated under
   a name nobody queries again — invisible from inside the cache, whose every counter reads
   zero. New `releasePersistentBuffer(name)`; `VoxelMeshCache::destroy()` calls it (CUDA
   import first, then the buffer). `CacheRebuildTest.SwitchingRepresentationsReleasesTheOtherPool`
   is the guard.

Also fixed in passing: a dropped bake job discarded its mesh blocks but not its **shell**
blocks — a per-session leak that was invisible while the shell pool was 32 MiB of slack.

#### New tests (3 ctest entries, +12 cases)

```
EngineConfig     device-free   missing/malformed file, partial keys, clamp on load AND save
ExclusiveCache   GPU           MeshOnly/CubesOnly bake correctly; cubes match the per-frame
                               oracle with no vertex pool; pool handoff and resize; both-zero refused
ViewportResize   D3D12         + PersistentBufferTest (the two bugs above)
```

#### ⚠️ What shift 12 did NOT verify

**The live rebuild has never been driven through the UI.** Startup is verified end to end
against a real editor run (config file → 320 MB cache / 512 MB smooth pool in the log, no
Cubes pool in Mesh mode). The *rebuild* path is covered only at the resource level by
`CacheRebuildTest`; nothing has pressed "Apply and save" in a running editor, and nothing
has switched render mode with the cache up. Both go through the same two functions, so the
risk is concentrated: **do that first next shift.** Expect a visible re-bake, and note that
`VoxelBakePipeline::destroy()` drains its stream — the rebuild costs one synchronous stall.

#### Files touched this shift

```
src/core/engineConfig.{h,cpp}            NEW — the persisted budget, device-free
src/compute/svo/voxelMeshCache.{h,cpp}   either pool optional; pools handed back on destroy
src/compute/svo/voxelBakePipeline.{h,cpp} meshEnabled(); shell blocks freed on the drop path
src/compute/svo/voxelRenderManager.{h,cpp} bringUp/tearDown/rebuild x2, budget, exclusivity
src/rhi/memory/renderTargetManager.{h,cpp} desc-aware persistent buffers; releasePersistentBuffer
src/compute/simulationEngine.{h,cpp}     budget + initial render mode threaded through
src/core/engineContext.h                 GeometryCacheBlock, budget query/apply hooks
src/scene/sceneComponents.h              SmoothMesh is the default render mode
src/editor/treemapLayout.{h,cpp}         NEW — squarified layout, ImGui-free
src/editor/editorUI.{h,cpp}              budget controls + the treemap
src/editor/editorVoxelWorld.{h,cpp}      config load/save, the hooks, startup sizing
tests/suites/test_engine_config.cpp      NEW
tests/suites/test_treemap_layout.cpp     NEW
tests/suites/test_mesh_cache.cpp         exclusivity + rebuild fixtures
tests/suites/test_viewport_resize.cpp    PersistentBufferTest
CMakeLists.txt, cmake/ProjectSources.cmake  registrations, 3 new ctest entries
build_release.bat, run_tests.bat         NEW — the vcvars wrappers §5 describes
```

**Committed as `a2e8a7d`:** `feat(voxel): cache one representation, size the pools from a config, map them`

---

## 0.4 Completed in shift 13 — the mesh draws, density gets a source, containers splice

Four items. The first is the one with a picture attached; the last is the one that unblocks
the roadmap.

### 0.4.1 THE MESH DRAW PATH IS WIRED, AND THE PER-FRAME RE-MESH IS SKIPPED

The mesh half of step 3, three shifts after the Cubes half. `VoxelRenderManager` grew a
second set of per-chunk indirect command buffers (`m_dxMeshCmds`, multi-buffered per frame
slot exactly like the shell ones) and `buildCachedMeshCommands()` packs the cache's mesh
draw lists into them. `IndirectVoxelPass` issues **one `ExecuteIndirect` per LOD** over the
whole mesh pool bound as a single vertex buffer.

**It needed no root constant and no new command signature, and the reason is worth keeping:**
a cached mesh block is drawn NON-INDEXED, so `StartVertexLocation` reaches the input
assembler and a plain `D3D12_DRAW_ARGUMENTS` selects a chunk's block. The Cubes path needs
`cmdSigShellChunk` only because its instances come from a StructuredBuffer, where nothing in
the draw arguments can address a sub-range. The existing `cmdSigDrawInstanced` — which had
been created and never used — is exactly right here.

**The deprecation of the SmoothPool is a SKIP, not a deletion, and that is deliberate.**
`extractRenderData()` now runs `extractSmoothMesh()` only when `hasCachedMesh()` is false:

* A world that is not changing is meshed once and drawn from memory instead of being
  re-meshed from density 60 times a second. That is the whole point of the cache, and it
  also removes a per-frame `cuStreamSynchronize` — `extractSmoothMesh` stalls the extract
  stream to read its cost estimate back.
* The kept code covers the two cases the cache cannot serve: a **cold or disabled cache**
  (so a freshly loaded world draws while the pool fills rather than showing nothing), and
  the **A/B toggle**, which §4a is explicit must not be taken away.

**Never both in one frame.** Two independent runs of the same marching-cubes pass produce
coplanar triangles, so drawing both is not a doubled cost with a correct picture — it is
z-fighting across every surface in the world. `hasCachedMesh()` is therefore computed once
per frame, after the commands are packed, and both the skip and the draw branch read it.

> ⚠️ **The A/B toggle means something different for each representation now.** Off →
> Cubes draw *nothing* (their per-frame path was deleted in `6bb31e1`); the mesh falls back
> to the SmoothPool. So for a SmoothMesh scene the checkbox really is a comparison again,
> and it is the only runtime one the cached draw path has. The panel's tooltip says this.

**Not verified: the picture.** Nothing in the suite renders — the same caveat §4 recorded
for the Cubes rewire applies unchanged. What IS asserted (4 new tests in
`VoxelBakePipelineTest`) is the draw list the commands are packed from: every item lies
inside the pool, every item is some record's block at its own vertex count, a chunk appears
at exactly one LOD, and `drawnVertices` matches. If the picture is wrong and those pass,
the bug is in the pass.

> One of those tests was initially vacuous and was fixed rather than kept:
> `AChunkIsListedAtOneLodOnly` used wide bands, under which every chunk lands in LOD0 and
> the claim holds because only one list has anything in it. It now uses bands that split
> this world across three cascades and **asserts that they did** before testing anything.

### 0.4.2 SOURCE TAGGING — PROCEDURAL DENSITY IS NOT USER DATA

`DensityArena` gained `WriteSource { Procedural, UserEdit }` and a sticky `edited` flag per
slot. The arena's one rule is narrowed to the set it was always meant to cover:

|  | before | now |
|---|---|---|
| dirty + edited | ineligible for eviction | ineligible (unchanged) |
| dirty + procedural | ineligible | **discarded**: density thrown away, no encode, no bytes |
| clean | evictable | evictable (preferred first — see below) |

**Dirty and edited are different axes.** Dirty asks "does this differ from its stored
bitstream", and decides whether an encode is *owed*. Edited asks "is any of this
irreproducible from the scene", and decides whether the chunk is worth *storing at all*.
Nearly all of the world's density is the evaluated CSG stack, which the scene file already
describes exactly.

`findEvictionVictim()` is now **two passes**: clean slots first, procedural ones discarded
only when there is nothing cheaper. Taking a clean slot costs a decode of a bitstream that
exists; discarding costs a CSG re-evaluation. A single pass would have the round-robin
cursor throw away rebuildable chunks while clean ones sat next to them.

Three polarity decisions, all in the same direction:

1. **`UserEdit` is the DEFAULT** of `markWritten()`. A caller that forgets pays bytes;
   the opposite default silently discards a brush stroke.
2. **`edited` is STICKY.** A procedural write over a chunk that already holds a sculpt
   stroke does not make it discardable — the stroke is in those voxels, mixed into the same
   bytes, with nothing left to separate them.
3. **A `Procedural` tag is not believed without a regenerator.** `DensityPager::markWritten`
   upgrades it to `UserEdit` when none is installed, so a build that wires the tags first and
   the rebuild later behaves exactly as it did before either existed.

**Discarding is only safe because something can put the chunk back**, so the two are one
call: `DensityPager::setRegenerator()`, and `allowsDiscard()` is *defined* as "a regenerator
is installed" rather than being a second flag that could disagree. A chunk made resident
with no bitstream is now rebuilt through it (new `ResidencyStatus::Regenerated`), with
`regenerateMips()` run afterwards for the same reason a decode needs it.

`RockModifierSystem::rebuildAndRestamp` tags its writes `Procedural` — `restoreBaseField()`
re-evaluates the substrate and canvas and `stampPlacementsInto()` re-stamps registry
placements, so re-running that sequence on that chunk reproduces those voxels exactly.

> ⚠️ **THE REGENERATOR IS NOT WIRED IN THE APP, because the pager is not either.** The seam
> exists and is tested against a fake; installing a real one means handing it
> `RockModifierSystem`'s stamp path. Until then `allowsDiscard()` is false everywhere
> outside the tests and the behaviour is byte-for-byte what it was.
>
> ⚠️ **AND TODAY EVERY WRITE IS PROCEDURAL.** The current sculpt brush is a 2.5D canvas
> layer (`PersistentSculptLayer`), captured into the scene as `SculptLayerData` — not
> freeform density. So with the pager on and a regenerator installed, *nothing* would be
> encoded and the save would be empty. That is exactly what was asked for ("save file size
> determined strictly by manual sculpt edits") and it is also worth stating plainly: the
> encode path becomes runtime-dead until a freeform 3D brush lands, and when it does, its
> writes must reach `markWritten()` **without a source argument**.

### 0.4.3 THE 64-BIT OCCUPANCY MASK — THE HEADER IS NOW 24 BYTES

`VoxelBitstreamHeader` grew from 16 to 24 bytes: `chunkCount`, `totalSizeBytes`, the tag,
one free word, and a `uint64_t` occupancy split into two uint32 words. Bit *slot* set means
the container carries that slot of a 64-chunk macro-block, and container index *i* is the
*i*-th **set bit** — the rank-among-set-bits rule `packetDecodePlan.h` already documented,
now recoverable from the container itself instead of only from external bookkeeping.

* Held as two uint32 because the packer kernels index the header word by word; one spelling
  on each side of the same 24 bytes.
* `kVoxelStreamVersion` is **2**, and `isVoxelStreamTagValid()` now enforces a *minimum*
  as well as a maximum. A version-1 stream is not old, it is a **different layout** — its
  16-byte header puts every TOC offset eight bytes from where a reader now looks, and
  reading it anyway yields plausible garbage. Nothing persisted needed migrating
  (`cache/voxelPackets/` was empty; the packet cache is derived).
* Zero means "dense" in `encodeVolumetric()`, so every pre-existing caller keeps working and
  still produces a self-describing container. A **non-zero mask whose population disagrees
  with `chunkCount` is refused** — such a container pairs chunks with other chunks' pages on
  every decode, which is real geometry in the wrong cells and not a detectable fault.
* `buildPacketDecodePlan()` gained `OccupancyMismatch`, comparing the packet index's mask
  against the container's own. **Popcount is a weak check** — any two masks of the same
  population pass it — and the new test uses two three-bit masks naming different slots,
  which the old code would have accepted.

`packetSpace.cpp` static_asserts `kChunksPerPacket == kVoxelMaxChunksPerContainer`, since
`voxelCodec.h` is compiled by nvcc and cannot include the packet headers.

### 0.4.4 ⚠️ ITEM 4 IS NO LONGER A REDESIGN — CONTAINERS SPLICE

This is the useful part of the shift for whoever picks up the waterfall.

§4a said hooking the pager's store into the waterfall "cannot be done as an
`IBitstreamStore` adapter", because the pager encodes one chunk and the waterfall moves 64,
and the only ways out were one packet per chunk (wasting 63/64 of every packet) or a
per-packet encode redesign of the edit path. **There is a third option, and it is bytes.**

A container is a header, a TOC and a run of **independent** per-chunk data blocks. Nothing
in a block refers to any other block or to its own position: seeds are chunk-local voxel
indices, and the only absolute number in the structure is `dataOffset`, which lives in the
TOC. So two containers merge by concatenating blocks and recomputing offsets — **no decode,
no re-encode, no device**. `src/compute/streaming/packetContainer.{h,cpp}`:

```
readContainer / buildContainer      parse and emit, by slot
mergeContainers                     incoming wins on a shared slot
extractChunk / removeChunk          the inverse
```

The pager keeps its granularity as an implementation detail; each one-chunk result is
spliced into the packet's container in host RAM; the tiers store whole packets. Both sides
get the unit they were designed for.

**What makes it possible is the occupancy word.** Before it, "replace slot 17's chunk" was
not a question the format could answer.

**The one assumption underneath it is that a block is `2*seeds + 2*payloads + 4*volumes`
bytes**, laid out seeds/masks/densities/volumes. That is a claim about what
`pack_bitstream_kernel_optimized` writes, so it is checked with a device:
`DecoderScatter.ContainersSplicedByTheHostStillDecodeOnTheDevice` takes a real GPU
container apart by slot, reassembles it **in the opposite order**, asserts the result is
byte-identical to the original, and decodes it. Reassembling in the original order would
produce identical bytes from a consistently wrong offset calculation.

#### What still remains of item 4

A `WaterfallBitstreamStore : IBitstreamStore` over `RamStagingCache`, which is a contained
piece of work rather than a design change:

* `put(macroIdx, ...)` → `PacketSpace` gives the packet index and the slot; `peek()` the
  packet's current payload, `mergeContainers()`, `insert()` it back. `RamStagingCache::insert`
  **already takes an occupancy argument**, which is where the merged mask goes.
* `get(macroIdx)` → `peek()` + `extractChunk()`, since `VoxelDecoder` wants a container.
* The pin discipline is the part to think about, not the plumbing: a payload being spliced
  must not be evicted underneath the splice.

Only after that does `SvoManager` get initialised with `slotCount` pages instead of
`maxPages`, which is the 1.14 GiB.

### New tests this shift (1 new ctest entry, +28 cases)

```
PacketContainer  device-free  NEW ENTRY. 12 cases: build/read correspondence, merge adds
                              and replaces without disturbing neighbours, 64 single-chunk
                              merges filling a packet with a full check EVERY iteration,
                              extract/remove, and eight distinct rejection reasons
DensityArena     device-free  +8: procedural writes, the default polarity, discard vs
                              refuse, clean-before-discard ordering, stickiness, recycling
DensityPager     GPU          +6: nothing procedural reaches the codec, a procedural world
                              never exhausts the arena, discarded chunks are rebuilt (LODs
                              included), an edited chunk still round-trips, no regenerator
                              means no discarding
VoxelBake        GPU          +4: the mesh draw list's three invariants and its counter
CodecDensitySource GPU        +4: sparse macro-block round trip through the container's own
                              occupancy, dense self-description, refusal, the splice
```

### Files touched this shift

```
src/compute/cuda/voxelCodec.h              header 16 -> 24 bytes, occupancy helpers, version 2
src/compute/cuda/voxelEncoder.{h,cpp}      encodeVolumetric takes an occupancy and validates it
src/kernels/voxel_encoder.cu               both packers write it; the header size is a constant now
src/compute/svo/densityArena.{h,cpp}       WriteSource, edited, two-pass victim search, stats
src/compute/svo/densityPager.{h,cpp}       Regenerator seam, Regenerated status, discard accounting
src/compute/svo/rockModifierSystem.cpp     tags its writes Procedural; handles Regenerated
src/compute/svo/voxelRenderManager.{h,cpp} mesh command buffers, hasCachedMesh, the extraction skip
src/renderer/passes/indirectVoxelPass.cpp  the cached-mesh ExecuteIndirect branch
src/compute/streaming/packetContainer.{h,cpp} NEW — the splice
src/compute/streaming/packetDecodePlan.{h,cpp} OccupancyMismatch
src/compute/streaming/packetSpace.cpp      static_assert against the codec's slot count
src/core/engineContext.h, src/editor/editorUI.cpp  mesh draw counters, corrected tooltip
tests/reference/cpu_voxel_{encoder,transcoder}.h   the reference writes the occupancy too
tests/suites/test_packet_container.cpp     NEW
tests/suites/test_{density_arena,density_pager,mesh_cache,volumetric_prep,packet_space,robustness}.cpp
cmake/ProjectSources.cmake, CMakeLists.txt registrations + the PacketContainer entry
build_release.bat                          THE DEPLOY TARGETS -- see §5
```

**Committed as `6eaad3e`** (message confirmed with the developer):

```
feat(voxel): draw the cached mesh, tell procedural density from edits, splice containers
```

---

## 0.5 Completed in shift 14 — the phantoms, the store, the regenerator

Three items. The first was reported as a bug and turned out to be two bugs; the second and
third are the two things §0.4.4 and §0.4.2 named as standing between here and the 1.14 GiB.
**The pager is still not on, and §0.5.4 is the honest reason.**

### 0.5.1 ⚠️ THE VOXEL PHANTOMS — A LIVE OPERAND, NOT A STALE CACHE

The developer's observation is what cracked it: a deleted shape does not merely persist,
it **CSG-blends with a live sphere dragged near it**. That is not something stale geometry
can do. A smooth-union layer filleting against it means it is *in the expression being
evaluated this frame*.

**Root cause: deleting a CSG node deleted ONE ENTITY.** A node's operands are separate
entities named by UUID out of the parent's slots, and `CsgTree` derives parentage from the
slots — so a node nothing names is a **ROOT**, roots go into `layerStack()`, and the layer
stack is what the evaluator composites by an implicit Union. Deleting "Layer: Sphere" left
the Sphere behind, still authoring density, still blending. Creation makes the pair
(`recordCreateWrapped`, one history entry); deletion took one of them.

| | before | now |
|---|---|---|
| delete a layer | its content becomes a root and keeps writing | the subtree goes with it |
| delete a wrapped node | an empty compositor is left in the outliner | the wrapper goes too |
| delete an operand | the parent's slot still names a dead UUID | the slot is cleared |
| delete an operator | both operands become roots — a Subtract's two halves UNIONED | both go |

`EditorScene::planCsgDeletion()` is the query (pure, testable), `destroyEntityTree()`
carries it out, and `EditorUndo::recordDestroyTree()` performs *and* records it as one
composite — so a Ctrl+Z brings the whole expression back, slot reference included.
Only the **layer** wrapper is folded into the delete, never an operator: an operator with
one full slot is a half-built expression the user can see.

> The walk is bounded by ids already visited rather than by trusting the slots to be a
> tree. They come from a `.scene` file, which is user-editable text, and a cycle there
> would otherwise be an infinite loop inside a keypress.

**...and a second, independent phantom generator, found while looking.**
`RockModifierSystem::stampPlacementsInto()` fed the AST evaluator its own
**`m_chunkParams` member** — the *last edit's* chunk list. Correct when the edit calls it,
arbitrary when `VoxelStreamer` does, and the streamer calls it every tick. Two failure
modes, both looking like something else:

* sizes differ → `evaluateInto` refuses and the chunk streams in as **air**;
* sizes agree → every chunk in the tick gets **another chunk's field**, which is real
  geometry standing where nothing was authored — and no node's dirty rect will ever
  repaint it, because no node is there.

The signature now takes the host params explicitly, `materialise()` returns the refs that
actually got pages (`m_chunkRefs`) so a dropped chunk cannot shift every later entry by
one, and the streamer sorts **both** of its lists together instead of sorting a copy of the
refs.

> **Verified by running the tests against the broken code**, per §4a's lesson. Reinstating
> the `m_chunkParams` read fails `AnEvictedCsgNodeComesBackIdentical` on both halves.
> Reinstating the permutation does *not* fail it — in the test world the load queue is
> already in macro order — and the test says so rather than claiming coverage it has not
> got.

**What was NOT the cause, checked before changing anything:** `CsgTree::rebuild()` already
emits a dirty rect for a removed node (`ADeletedNodeLeavesItsOldBoxDirty`), `CsgEvaluator`
rebuilds every program per dispatch so there is no stale AST cache, and `restoreBaseField()`
zeroes the page before the re-evaluation. The density reset was never broken; the node was
never deleted.

### 0.5.2 `WaterfallBitstreamStore` — item 4 of §0.4.4, closed

`src/compute/streaming/waterfallBitstreamStore.{h,cpp}`, device-free.

```
put(macroIdx)  -> retagSingleChunk() to the chunk's packet SLOT
               -> peek() the packet -> mergeContainers() -> insert()
get(macroIdx)  -> peek() -> extractChunk(), which is what VoxelDecoder takes
```

`retagSingleChunk()` is new in `packetContainer` and is the piece that is easy to leave
out: the pager hands `encodeVolumetric` one chunk and an occupancy of zero, zero means
*dense*, so **every container the pager produces declares slot 0**. Without the retag every
edit in the world piles into slot 0 of its packet — and a single-chunk round trip still
passes.

`IBitstreamStore` moved to its own header (`compute/svo/bitstreamStore.h`) so the adapter
depends on the interface and not on CUDA.

> ⚠️ **THE PIN DISCIPLINE, which §0.4.4 flagged as the part to think about.** `get()` has
> two answers — bytes, or null meaning *never encoded* — and the pager acts on null by
> clearing the page or regenerating. There is no "on disk, ask again". So every packet the
> store holds a chunk in is **pinned**. That is bounded by what the user has sculpted, not
> by the world, because procedural density is discarded rather than encoded (§0.4.2) — and
> it is still strictly better than `HostBitstreamStore`: one allocation per *packet*, bytes
> counted against a budget and visible in Streaming Metrics, and a write-back path to disk.
>
> **Lifting the pin is not a change to that file.** It needs `get()` to be able to answer
> "pending", i.e. a new `ResidencyStatus` and a retry inside `makeResident()` — including
> teaching `ResidencyMode::Forced` to wait on disk. That is the pager's state machine.

### 0.5.3 THE REGENERATOR IS REAL — `RockModifierSystem::regenerateChunk()`

§0.4.2's seam had only ever been driven by a fake. The real one restores the base field and
stamps everything reaching into one chunk — the same two steps an edit takes, which is what
makes "re-running this reproduces those voxels" true rather than nearly true.

> ⚠️ **IT HAS ITS OWN SCRATCH, and that is not tidiness.** It is called from inside
> `DensityPager::makeResident()`, which the edit path calls from inside `materialise()`,
> which is inside `rebuildAndRestamp()` **holding `m_chunkParams` and `m_dChunkList` for the
> edit in progress**. Sharing them would have a page fault-in rewrite the edit's own chunk
> list mid-edit — the same shape of bug as §0.5.1's second one.

`RegeneratedEditTest.ADiscardedChunkIsRebuiltByteForByte` is the claim source tagging rests
on: discard, re-acquire, compare the **whole page**. Probe points would pass against a
regenerator that filled the chunk instead of stamping it.

> The first version of that test was **vacuous and said so on its first run**: `evict()`
> made unrelated chunks resident without dirtying them, and `findEvictionVictim()`'s two
> passes take a CLEAN slot before discarding a dirty procedural one — so it recycled its own
> clean slots forever and never touched the rock. The helper now marks each acquire written,
> which is also the honest simulation: real pressure comes from other chunks being
> *evaluated*.

### 0.5.4 ⚠️ WHY THE PAGER IS STILL NOT ON

Both blockers this shift was asked to remove **are removed** — there is a real store and a
real regenerator. What remains is not wiring, it is **two design decisions the last three
shifts deferred**, and §1's warning applies unchanged: a half-migrated page table is the one
state nothing else can proceed from.

1. **`VoxelStreamer` and the pager cannot both own the page pool.** `voxelStreamer.cpp:291`
   calls `getPage()`/`allocPage()` directly, and the arena reserves one page per slot for
   life. Either the streamer's materialisation routes through the pager, or the streamer is
   turned off when the pager is on — the arena *is* density residency management, so the
   second is probably right, and it is a behaviour change nothing headless can check.
   (`getPage()` has only three call sites — streamer, voxeliser, `materialise()` — which is
   better than §4a's note suggests. The voxeliser's is dormant; terrain is the canvas now.)
2. **A single edit still cannot exceed `slotCount`** (§4a item 2, still undecided). Forced
   eviction cannot help, because the chunks it would evict are the ones *this* edit pinned.
   Today the surplus is dropped with a `LOG_ERROR`; with the pager on and a real brush that
   stops being an exceptional path.

Turning it on before those are settled buys the VRAM and pays with a world that silently
loses chunks of a large edit and a streamer fighting the arena for pages.

**Also noted rather than fixed:** the pager calls `regenerateMips()` after the regenerator
returns, and `stampPlacementsInto()` has already run it — one redundant, idempotent mip
pass per fault-in. And regeneration under `ResidencyMode::Forced` is pure waste: that mode
*is* the edit path, which zeroes and re-stamps the chunk microseconds later. Skipping it
there is a real win and a change to the pager's policy, so it is written down instead.

### 0.5.5 A ctest entry that was matching one fixture out of five

`add_test(EditorRockWorld ... --gtest_filter=EditorRockWorld*)` matched `EditorRockWorldTest`
and nothing else. `EmptyVoxelWorldTest`, `PagedEditTest`, `VoxelStreamerTest` and
`TerrainCanvas*` — the empty-world write path, the paged edit path, the streamer round trip
— had been **dark under `ctest --preset correctness` since the day they were written**, and
ran only when somebody launched the binary with no filter. The entry now names every
fixture in the file. Worth checking the other entries against their files.

### New tests this shift (2 new ctest entries, +25 cases)

```
CsgDeletion       device-free  NEW ENTRY. 12 cases: the layer/content pair in both
                               directions, operators and operands, the deepest-first plan,
                               non-CSG entities, cycles and self-reference -- plus one that
                               PINS THE MECHANISM (an orphan really is a composited root),
                               without which the other eleven would pass against a build
                               that merely stopped compositing orphans
WaterfallStore    device-free  NEW ENTRY. 9 cases: the retag, accumulation checked after
                               EVERY one of 64 insertions, replacement, absent vs empty,
                               out-of-world refusal, the pin against a 16-byte budget,
                               clear(), and the 63-headers-saved arithmetic
EditorRockWorld   GPU          +3: the regenerator byte-for-byte, an edit whose chunks
                               fault in during it, and a CSG node's streamer round trip
```

### Files touched this shift

```
src/editor/editorScene.{h,cpp}             planCsgDeletion, destroyEntityTree, slot clearing
src/editor/commands/editorUndo.{h,cpp}     recordDestroyTree; recordDestroy removed
src/editor/panels/sceneHierarchy.cpp       Delete goes through the tree-aware path
src/compute/svo/rockModifierSystem.{h,cpp} stampPlacementsInto takes the params; materialise
                                           returns the kept refs; regenerateChunk + scratch
src/compute/svo/voxelStreamer.cpp          both tick lists sorted together
src/compute/svo/bitstreamStore.h           NEW -- IBitstreamStore, out of densityPager.h
src/compute/svo/densityPager.h             includes it
src/compute/streaming/packetContainer.{h,cpp}  retagSingleChunk
src/compute/streaming/waterfallBitstreamStore.{h,cpp}  NEW -- the adapter
tests/suites/test_csg_deletion.cpp         NEW
tests/suites/test_waterfall_store.cpp      NEW
tests/suites/test_editor_rock_world.cpp    RegeneratedEditTest + the CSG streamer round trip
cmake/ProjectSources.cmake, CMakeLists.txt registrations, 2 entries, the widened filter
```

Build clean at `/W4`; **30/30 ctest entries pass.**

### ⚠️ Do this first next shift *(written at the end of shift 14 — see §0.7's list, which
supersedes items 1 and 3; item 2 is still outstanding after two more shifts)*

1. ~~**Look at a SmoothMesh scene, and delete a layer while a live sphere sits near it.**~~
   Shift 15 did look at a SmoothMesh scene, which is how the hole/wall report that became
   shift 16 arrived. The phantom was not mentioned again.
2. **Drive the live rebuild through the UI** — press "Apply and save" in the Geometry Cache
   panel and switch render mode with the cache up. Flagged by shift 12; **still not done by
   13, 14, 15 or 16.** Both paths go through the same two functions, so the risk is
   concentrated, and shift 16 gave `rebuildGeometryCache()` a new obligation
   (`requestDensityRescan()`, §0.7.2) that has never been exercised.
3. ~~**Settle §0.5.4's two decisions before writing any pager wiring.**~~ Shift 15 settled
   both and turned the pager on — see §0.6.

---

## 0.6 Shift 15 — INHERITED UNCOMMITTED AND UNWRITTEN-UP

Shift 15 left no handoff entry. What follows is read out of the working tree rather than
reported by its author, so treat it as a map and not as a claim about intent.

**It turned the pager on.** `SimulationEngine::initializeSvo()` takes `densityArenaSlots`;
non-zero sizes the page pool by the arena instead of by `maxPages` — 8192 slots, 256 MiB,
against 32768 pages — and wires the pager into `RockModifierSystem`, `VoxelStreamer` and
`VoxelBakePipeline`. That is §0.5.4's blocker list, decided rather than removed:

* **The streamer stopped owning pages** and became a prefetcher. Under a pager it never
  calls `allocPage`/`retirePage` and **never evicts by distance** — capacity evicts, and
  what it takes is the coldest chunk. `SvoManager` now refuses `allocPage`/`freePage`/
  `retirePage` outright once a page has been reserved (`isPoolArenaOwned()`), so a consumer
  that was missed fails loudly instead of writing another chunk's 32 KiB.
* **A screen-space PageID readback** (`PageIdFeedbackPass`, `pageid_feedback.hlsl`) resolves
  the G-buffer's world position to a macro index over 8×8 tiles with a Halton jitter, and
  feeds `DensityArena::noteVisible()`. Visibility is a heat source, never an eviction
  trigger.
* **A WORKING SET LOCK** on top of the heat ranking: a chunk seen within
  `workingSetLockTicks` is not a candidate at all, so an arena smaller than the view refuses
  (`AcquireStatus::Full`) instead of entering a bake-evict loop. The edit path is allowed
  past it.
* **`flushTableToGPU` copies a dirty SPAN**, not the whole 1.3 MiB table, because the pager
  flushes once per chunk made resident.
* **Two teardown crashes** fixed: the pager must be destroyed AFTER its consumers (the
  bake's `drain()` unpins through it), and `DensityPager::destroy()` now drains the device
  itself rather than assuming its caller did.

**Left behind, and what shift 16 found:** four `DensityArenaTest` cases were RED in the
tree as inherited — see §0.7.4, which is a one-line sentinel collision and not a
misunderstanding of the lock.

---

## 0.7 Completed in shift 16 — the catch-22, the scan, the seams, the fade

Four objectives, of which the first is the one with the picture attached and the third is
the one whose answer is "the premise is wrong, here is what is actually happening".

### 0.7.1 ⚠️ RULE 4: COARSE BEFORE FINE. THE UNIT OF WORK WAS THE BUG

The bake pipeline's three rules are joined by a fourth: **the queue drains by LOD
DESCENDING first and by distance second**, so every chunk in the world has a LOD2 mesh
before any chunk gets a LOD1 one.

The reported symptom was a world full of holes that never filled, and the reported diagnosis
was a feedback loop through the PageID buffer. Both are right, but the loop is not where it
can be broken — this is where:

| | before | now |
|---|---|---|
| a queue entry | a chunk, meaning all three cascades | a **(chunk, LOD) pair** |
| a job | a chunk's whole pyramid | one chunk-set at **one cascade** |
| a publication | replaced the record's blocks wholesale | replaces **only its own LOD's** |
| drain order | nearest first | **coarsest first**, then nearest |

**Why the unit mattered more than the order.** LOD0 is 64× the cells of LOD2 and, measured,
~7,700 vertices against a couple of hundred. A 320 MiB pool holds a few hundred chunks at
LOD0 and tens of thousands at LOD2. So nearest-first with a chunk-sized unit spent the whole
pool on the near shell at full detail and left everything behind it with **no geometry at
any level** — and a chunk with no geometry draws no pixel, reports no PageID sample, and is
ranked by the arena as the coldest thing it holds. Nothing in that loop ever pushes towards
resolving.

Coarse-first breaks it where a cheap change has leverage: the complete LOD2 shell *fits*,
and the moment it is drawn every chunk in it starts reporting itself visible, so the finer
passes are aimed by measurement instead of by guesswork.

Three pieces, and the second is the one that would have made the other two pointless:

1. **`m_dirty` is a map, `macroIdx -> owed LOD mask`.** "Every chunk's LOD2 before any
   chunk's LOD1" is not expressible over a queue whose entries are chunks.
2. **`PendingChunkMesh::lodMask`**, and `publish()` leaves the LODs outside it alone.
   Without it each finer pass would have *dismantled* the baseline the coarser one built,
   chunk by chunk — the same holes arriving in a different order.
3. **`coarsestOwed()` offers only each chunk's coarsest owed cascade** as a candidate, so
   one chunk cannot fill a tick's whole selection with its own pyramid.

> ⚠️ **THE FIRST VERSION OF THE ORDERING TEST WAS VACUOUS AND DID NOT LOOK IT.** Flipping
> the selection COMPARATOR to finest-first left it passing — because the candidate set only
> ever holds each chunk's coarsest owed cascade, so the comparator never sees a mixed one.
> `coarsestOwed()` is the real mechanism; flipping *that* fails
> `CoarseLodsAreNeverBehindFineOnes` at tick 4 and drops `StarvedMeshPoolTest` to **5 chunks
> out of 64 with any geometry, 1 with a LOD2 block**. That is the reported symptom
> reproduced in a fixture, and it is what those tests are worth.

> ⚠️ **THE TRADE-OFF, STATED BECAUSE IT IS A REAL ONE.** Priority is STRICT. In a world that
> is continuously streaming, new chunks keep arriving owing LOD2, so LOD0 can be starved for
> as long as the camera keeps moving into new territory — the near field stays coarse while
> you walk and sharpens when you stop. That is the behaviour this shift was asked for and it
> is the right default for the failure being fixed, but if it reads as mushy up close, the
> refinement is a per-tick QUOTA (reserve k of the 64 slots for the finest owed cascade)
> rather than a change to the ordering. Deliberately not added: it is a second knob, and the
> guarantee is easier to reason about without it.

### 0.7.2 THE PRIMING SCAN NO LONGER WALKS THE WORLD

`VoxelRenderManager` re-derived "which chunks can produce geometry" by walking the entire
grid whenever `SvoManager::getTableVersion()` moved. That was right while the version meant
"a page was allocated or freed". Under the pager it also means "a chunk entered or left an
arena slot", which is dozens of times per frame — **so the scan ran every frame over
327,680 entries** (the editor's live grid; the figure is out of a real run).

Replaced by `SvoManager::drainChunksWithNewDensity()`, and the property that makes it work
is an **asymmetry**, not a filter:

```
allocPage / setPageIndexForChunk / markPageSolid  -> announce the chunk
markPageCompressed / freePage / retirePage        -> announce NOTHING
```

A chunk leaving an arena slot has not changed what it contains: it comes back decoded from
its own bitstream or regenerated byte for byte, so its cached geometry is still correct and
re-baking it produces identical vertices. `EvictingAChunkAnnouncesNothing` is the guard, and
it checks the table version really did move first, so it cannot pass by doing nothing.

**Overflow and world wipes fall back to one full scan**, reported by the drain's return
value rather than a flag to query — a consumer that ignores it silently misses chunks, which
is a hole.

> ⚠️ **AND THE CONSUMER MUST NOT RE-ANNOUNCE WHAT IT HAS ALREADY ACTED ON.**
> `invalidateChunk()` bumps the generation and therefore SUPERSEDES work in flight (rule 2).
> Announcing a chunk that is already queued or already in a job does not waste a lookup, it
> throws away the bake that was about to finish. Under a full arena, where a chunk can be
> faulted in every few frames, that is a chunk perpetually one tick from having geometry.
> Hence `isChunkQueued()` / `isChunkInFlight()` and the three skips in
> `primeCacheFromNewDensity()`.

### 0.7.3 ⚠️ THE +1 VOXEL OVERLAP EXISTS. IT IS A READ, NOT A BUFFER

The objective asked for a 34³ density margin per 32³ chunk. That change would have to go
through `DensityArena`'s slot stride, `voxelCodec`'s data block and `PacketSpace`'s chunk —
32768 bytes is the same constant in all three, and it is the save format. It is also
unnecessary:

* **`getVoxelDensityLOD()` (`svo_sampler.cuh`) takes GLOBAL voxel coordinates** and resolves
  the chunk itself, so a Marching Cubes cell at a chunk's upper face reading `gx+1` lands in
  the neighbour's page. The overlap is already there.
* **`csg_eval_chunk_kernel` evaluates density as a pure function of world position** —
  `wx = worldMin + gx * voxelSize`, with no chunk term anywhere in it — so the two sides of
  a border agree *exactly* rather than to within a tolerance. There is no seam to stitch.

The overlap is therefore a **residency** requirement, which is exactly what
`VoxelBakePipeline::acquireResidency()` already satisfies (N and its POSITIVE neighbours —
not the halo's negative ones). New `ChunkBoundaryPaddingTest` states both halves: a chunk at
the world origin in a uniformly solid 2×2×2 world bakes to **zero vertices**, and the same
chunk with its +X neighbour marked `COMPRESSED` bakes to more than zero. Without the second
case the first passes against a mesher that produces nothing at all.

**So what was actually putting walls on screen.** Two things, and neither is padding:

1. **A misclassification, now fixed.** `refreshCandidateChunks()`'s `uniformClass` lambda
   sorted page states into air / solid / "a resident page, must always be visited" — and
   `SVO_PAGE_COMPRESSED` fell through the bottom into the third. It is not a resident page;
   `svoSentinelDensity()` answers **0** for it, exactly as for `EMPTY`. So every compressed
   chunk became a per-frame meshing candidate, the extraction kernel took its uniform fast
   path, read its own density as air and its solid neighbour's as rock, and **meshed the
   boundary between them**. A chunk-sized box face standing in mid-air at the edge of
   whatever the arena happened to be holding — and it moved as the arena churned, which is
   what made it read as a mesher bug.
2. **The per-frame fallback path has no residency guarantee at all**, and cannot easily be
   given one: `extractSmoothMesh()` meshes resident chunks near the camera without going
   through the pager, so a chunk whose positive neighbour is compressed grows a wall on that
   face. **Left as-is, deliberately.** That path only runs while `hasCachedMesh()` is false,
   which §0.7.1 turns from "the whole session" into "the first second", and the alternative
   — skipping such chunks — trades a wrong face for a missing chunk, which is a call for the
   developer and not for a shift. **If walls survive this shift, that is where they are.**

### 0.7.4 THE WORKING SET LOCK WAS INERT AT TICK ZERO

Four `DensityArenaTest` cases were red in the tree as inherited. `lastVisibleTick` uses 0 as
"never reported on screen" — and the arena's clock also *started* at 0, so `noteVisible()`
during the first tick wrote the sentinel and a chunk that had just been reported visible
read back as one that never had been.

In a running editor that is one frame. In anything that drives the arena without a frame
loop — every device-free test, and any tool that acquires a batch and inspects it — it is
the whole session, and the lock silently does not exist. The clock now starts at
`kFirstTick = 1`, which makes the invariant the field's own comment already claimed true
rather than nearly true. One line; four tests green.

### 0.7.5 THE DITHERED LOD CROSS-FADE

`PSMainMesh` in `voxel_shell.hlsl`: a 4×4 ordered Bayer threshold and a `discard`, so a
chunk changing cascade dissolves into its replacement instead of snapping.

**Screen-door, not alpha blending, and the reason is the G-buffer.** These draws fill
albedo, normal, world position and velocity. Blending two surfaces produces a fourth that is
neither — a half-and-half world position resolves to a point in mid-air and the deferred
pass lights it there. Every written pixel stays a real sample of a real surface, and TAA
turns the pattern into a fade for free.

**The complement is the whole trick, and the grouping is what makes it safe.**

> ⚠️ **THE OBVIOUS DESIGN IS WRONG AND THE WAY IT IS WRONG IS A HOLE.** Deriving the fade
> from the pixel's distance and the band table needs no grouping at all — and
> `buildDrawLists()` deliberately breaks the distance-to-LOD mapping whenever a chunk's
> block for its own band was never baked or has been dropped. Such a chunk is drawn at a LOD
> its distance does not imply, a distance-derived fade clips it to nothing, and it
> disappears: precisely the case the coarsening fallback exists to rescue.

So a LOD's command buffer is ordered **`[SOLID | FADING OUT | FADING IN]`** with two counts
saying where the seams are, and the pass issues up to three `ExecuteIndirect`s over the same
buffer at three offsets — no PSO change, no rebinding, no second buffer, and one call in the
common case where nothing is fading. A chunk is only ever emitted as a *pair*, so every
clipped draw has a partner clipping the complementary pixels;
`EveryFadingDrawHasItsComplementaryPartner` asserts exactly that, per cascade.

The shader reads **view depth (`currPos.w`)**, not radial distance: the camera position
lives in `b3`, which this pass does not bind, and a per-chunk root constant is what the
cached mesh path exists to avoid. It reads shorter at the screen edges than the radial
distance the CPU grouped by, which cannot open a hole — both draws of a pair evaluate the
same expression on the same pixel, so whatever it comes to they still keep complementary
halves of it.

`lodBlendVoxels` defaults to 24 (against a 256-voxel first band). Zero restores the hard
switch, and `WithNoBlendEveryDrawIsSolid` pins that the grouping collapses with it.

### New tests this shift (2 new ctest entries, +11 cases)

```
StarvedMeshPool      GPU  NEW ENTRY. A mesh pool that cannot hold the world at LOD0.
                          Every chunk with a surface still gets a LOD2 block -- with a
                          VACUITY GUARD on allocFailures, so a pool that turned out to
                          be big enough fails the test instead of flattering it
ChunkBoundaryPadding GPU  NEW ENTRY. 2 cases: a uniform solid field bakes to nothing
                          across a chunk border, and does NOT once the neighbour reads
                          as air. The second is what makes the first mean something
VoxelBake            GPU  +7: the coarse-first order asserted EVERY TICK; a finer pass
                          keeping the coarse blocks; the new-density queue's asymmetry
                          (announce on gain, silence on eviction); the wipe's one-shot
                          rescan; queued/in-flight recognition; the fade grouping and
                          its pairing
```

### Files touched this shift

```
src/compute/svo/voxelBakePipeline.{h,cpp}  rule 4: the owed-LOD map, per-cascade jobs,
                                           selectScheduleOrder, isChunkQueued/InFlight
src/compute/svo/voxelMeshCache.{h,cpp}     PendingChunkMesh::lodMask + partial publish;
                                           the three draw groups and MeshLodBlend
src/compute/svo/voxelRenderManager.{h,cpp} primeCacheFromNewDensity replaces the grid
                                           walk; COMPRESSED is air; the blend params
src/compute/svo/svoManager.{h,cpp}         drainChunksWithNewDensity, requestDensityRescan
src/compute/svo/densityArena.{h,cpp}       kFirstTick -- the lock's tick-zero collision
src/renderer/passes/indirectVoxelPass.cpp  PSMainMesh; three grouped ExecuteIndirects
src/shaders/voxel_shell.hlsl               ShadeVoxelSurface + PSMainMesh + Bayer
tests/suites/test_mesh_cache.cpp           the 11 cases above + 2 fixtures
CMakeLists.txt                             2 new ctest entries
run_tests_filtered.bat                     NEW -- run_tests.bat with a -R passed through
```

### ⚠️ What shift 16 did NOT verify

**Nothing here was checked against a picture.** The editor was launched and comes up clean
— PSOs created (so `PSMainMesh` compiles against the global root signature), pager on at
8192 slots, PageID pass up, no errors — but it was started on an **empty world**, so no
chunk was ever baked and no LOD was ever drawn, faded or otherwise. The suite does not
render, which is the same caveat every shift since 13 has recorded.

So the three things a machine cannot check here, in the order they will bite:

1. **Do the holes actually close?** Load a scene with terrain in it and watch
   `bakedAtLod[2]` reach the chunk count before `bakedAtLod[0]` leaves zero. If it does and
   holes remain, the bug is downstream of the scheduler.
2. **Does the cross-fade cover?** A dither with a partner missing shows as a chunk
   *sparkling* or thinning at a band edge rather than as a pop. If that appears, the
   grouping is right (the tests say so per cascade) and the shader's keep/discard sense is
   the thing to check.
3. **Do walls survive?** §0.7.3 names exactly where they would be coming from if so.

---

## 0.8 Completed in shift 17 — throughput, the near field, and the treadmill under both

**This is the first shift whose findings come out of a running editor on a real scene
rather than out of a fixture**, which §1 has been asking for since shift 14. Two of the
five objectives are built and verified; a third defect that neither of them would have
fixed was found by the verification run and is fixed too; and **objectives 3–5 are NOT
done** — §0.8.5 is the honest reason and the design the next shift should execute.

### 0.8.1 THE BAKE QUEUE DEPTH IS A SETTING, AND 2 WAS NOT A THROTTLE

`maxJobsInFlight` was hardcoded at 2 and is now `core::VoxelMemoryBudget::maxInFlightBakes`,
persisted in `engineConfig.json`, edited in the Geometry Cache panel and changeable on a
running pipeline. **Default 16.**

> ⚠️ **THE UI SAID "in flight: 2" AND THAT WAS READ AS "TWO CHUNKS PER FRAME".** It was two
> *jobs*, each carrying up to `maxChunksPerJob` = 32 chunk-LOD pairs — so the real figure
> was ~32 pairs a frame, not 2. The panel now prints `jobs in flight: n / max` beside the
> pair count and says what a job is worth in its tooltip, because a number that invites the
> wrong reading is a defect in the number.

Three things this needed that are not the setting:

1. **Slot scratch is allocated per job**, so the depth could not be changed after
   `initialize()`. `allocateJobSlot`/`freeJobSlot`/`resizeJobSlots` split it out, and
   `setMaxJobsInFlight()` drains first — **always, including when growing**. Growing moves
   every `JobSlot` in the vector and shrinking destroys the ones outstanding jobs are
   indexing by slot number; one rule is cheaper to be right about than two, and a settings
   apply can afford one stall.
2. **It must NOT schedule a cache rebuild.** It goes through the same
   `setVoxelMemoryBudget()` as the pool sizes, and routing it through
   `m_cacheRebuildPending` would drop every cached chunk *because the user asked for the
   world to be baked faster*. The panel's "applying REALLOCATES the pool" line is now
   conditioned on the pool fields alone, for the same reason.
3. **The ceiling is the arena, not the queue**, and it is now said out loud
   (`warnIfArenaCannotFeedTheQueue`). N jobs of k chunks pin up to 11·N·k slots.

**Measured, editor, `assets/scenes/Untitled.scene`, 128×20×128 chunks:** at 32 jobs the
arena runs 8192/8192 slots with **~3,900 pinned — 48% of it held by the queue**, and
`acquireFailures` stays 0. That is the number that says where this knob stops buying
throughput. 16 is the default because it is half of that.

### 0.8.2 RULE 4 IS NOW BOUNDED BY DISTANCE

Shift 16's coarse-first drain closed the catch-22 and predicted its own failure mode
(§0.7.1's trade-off note): priority is strict, so a world that keeps streaming keeps
adding distant LOD2 pairs and the near field never gets refined. That is exactly what the
scene did — ~48,000 distant pairs owed against the LOD0 upgrade of the chunk under the
camera.

`VoxelBakeConfig::nearFieldRadius`, set every frame by `VoxelRenderManager` from
**`lodMaxDist[1]` — the same band table `buildDrawLists()` was just built from**. The
comparator gains one term ahead of the cascade:

```
near before far  ->  coarser before finer  ->  nearer before farther
```

> **A QUOTA WAS THE OBVIOUS FIX AND IS THE WRONG ONE.** §0.7.1 suggested reserving k of the
> tick's slots for the finest owed cascade. A quota is a *rate*, so it guarantees that fine
> work happens at some rate — it cannot say WHICH fine work, and with 48,000 distant pairs
> owed it spends its reservation on whichever of them the distance key surfaces. The
> failure calls for a statement about PLACE: inside the radius the bands will draw at LOD0
> or LOD1, near beats coarse. One comparator term, no tuning against the backlog's size,
> and it degenerates to shift 16's order exactly when there is no near field.

**Coarse-first still governs INSIDE the near field**, which is what keeps the catch-22 shut
where it matters: a near chunk still gets its cheap LOD2 block first and starts reporting
itself visible within a tick or two of becoming near.

**Tied to the band table on purpose.** A second, independently-tuned radius could disagree
with the bands, and the way it would disagree is the failure it exists to fix — chunks
drawn at a cascade nothing is baking.

### 0.8.3 ⚠️ THE TREADMILL: 45,656 LOD0 BAKES FOR 653 CHUNKS OF GEOMETRY

**Found by running the thing.** Neither objective would have fixed it and it dominated
everything both of them did.

`VoxelMeshCache::publish()` erases the record of a chunk that produced no blocks — right,
and documented, because an empty record per chunk a modifier was ever dragged through is a
leak. Under the pager it has a consequence nothing had looked for: *"does the cache already
hold this chunk"* then answers **no for every air and every solid chunk in the world,
forever** — and that is the question `primeCacheFromNewDensity()` asks about every chunk
the arena faults back in. The arena churns its 8,192 slots, each re-entry announces such a
chunk, each announcement drags its seven-neighbour halo in behind it, and the pipeline
spends its throughput re-measuring air.

| 5,000 frames on the same scene | before | after |
|---|---|---|
| LOD0 bakes | 45,656 | 12,572 |
| chunks of geometry they produced | 653 | 653 |
| near-field backlog | 11,038 and rising | drains to **0** |
| `cmds L0/L1/L2` (chunks drawn per cascade) | 142/424/158 after ~90 s | 142/424/158 after **~30 s** |

**Raising `maxInFlightBakes` makes that treadmill spin faster, not shorter**, which is why
it belongs in this shift and not in a later one.

The fix is a memo, not a kept record: `m_emptyChunks`, macroIdx → **the generation at
which it baked to nothing**. Keyed on the generation so it cannot answer for a chunk an
edit has changed since — a chunk that was air and has become rock is re-baked. 12 bytes per
empty chunk, bounded by the grid (3.9 MiB for the editor's world) against the ~96 bytes a
kept record would cost, and deliberately **not** in `m_records`: everything that walks that
map — the draw lists, the treemap, `residentChunks()` — would otherwise have to filter
blockless entries, and one that forgot would issue a zero-vertex draw per air chunk.

Retracted by `publish()` when geometry appears, by `evict()`, and by `clear()`. All three
are covered, because each is a way for a memo to outlive the thing it describes.

### 0.8.4 WHAT THE RUN ACTUALLY SHOWED — including one thing still wrong

Editor, `--scene assets/scenes/Untitled.scene --voxel-smooth`, 5,000 frames, 32 jobs:

```
t+30s  Cache: 557 chunks, drawing cached mesh | cmds L0/L1/L2 142/424/62
       Bake: near field 1394 -> 0, draining LOD 0, baked L0/L1/L2 9952/12338/17623
t+95s  Cache: 653 chunks | cmds L0/L1/L2 142/424/158
       Arena: 8192/8192 slots, 3988 pinned, refusals 0 (working set 0)
```

**Objective 2's acceptance criterion is met: chunks near the camera render as LOD0 and
LOD1** — 142 LOD0 draws and 424 LOD1 draws, held steady, with the near-field backlog at
zero. The coarse pass then continues outward in the background, which is the intended
shape.

> ~~⚠️ **STILL WRONG, AND NOT INTRODUCED HERE: THE FAR-FIELD BACKLOG DOES NOT CONVERGE WITH A
> STATIONARY CAMERA.**~~ **CLOSED IN SHIFT 18 — §0.9.4, and the cause was neither the
> streamer's prefetch radius (the guess below) nor the bake.** It was
> `setPageIndexForChunk()` announcing every fault-in, so a full arena's churn manufactured
> ~200 announcements a frame out of density that had not changed. The original text follows
> because the measurement in it is right and only the attribution was wrong:
>
> After the near field empties, `dirtyChunks` climbs steadily —
> 4,000 → 25,000 → 59,000 over ninety seconds — while LOD2 bakes at ~1,200/s. The camera
> never moved, so this is the streamer walking outward through a 327,680-chunk world rather
> than the treadmill (which is fixed: LOD0 bakes stop at 12,572 and stay there). It would
> terminate eventually because the world is finite, but a stationary camera should reach a
> steady state in seconds, not work through the map. **`VoxelStreamer`'s prefetch radius is
> the first thing to look at**, not the bake.

Second observation, now measured rather than suspected: `DensityArena::findEvictionVictim()`
is a **linear scan of every slot**, and the editor reports `victim search 8192 slots avg
over 58,474 searches` — ~1,000 searches a second, 8.2M slot visits a second. Counted, not
optimised: see §0.8.5's list.

### 0.8.5 ⚠️ OBJECTIVES 3, 4 AND 5 WERE NOT ATTEMPTED. HERE IS WHY, AND THE DESIGN

**They are one change, not three, and it is a page-table migration.** §1 has warned since
shift 4 that a half-migrated page table is the one state nothing else can proceed from, and
this is that migration.

**What the objectives actually ask for, stated precisely.** The steps in objective 4
(1.0 / 2.0 / 4.0 m) are *already what the engine has*: LOD1 is 16³ over a 32 m chunk = 2 m,
LOD2 is 8³ = 4 m. So "32³ everywhere at those steps" is not a change of resolution at all —
it is the statement that **a coarse page must cover more world**: a LOD1 page covers a
2×2×2 chunk group (64 m), a LOD2 page a 4×4×4 group (128 m). That is the only reading under
which objective 5 ("bounding boxes … for the 2× and 4× larger physical volumes") means
anything, and it is worth having: **64× fewer LOD2 pages and 64× fewer LOD2 draws for the
same coverage**, which is the real prize for the far field §0.8.4 cannot keep up with.

**Why it cannot be a contained change.** Every LOD today is per-chunk and indexed by the
SAME page index in a parallel pool (`m_lodPools[lod]`, stride `SVO_LOD_DIM[lod]³`).
Strided coarse pages break that identity in every consumer at once:

| | today | after |
|---|---|---|
| who owns a LOD-l page | every chunk | only chunks at multiples of 2^l |
| `getVoxelDensityLOD` | `chunk = g / lodDim` | must resolve the GROUP ANCHOR (`svo_sampler.cuh` **and** `render.cu`'s second copy) |
| coarse pages built by | `generate_brick_mip_kernel`, page-local | a downsample across 8 chunks — which under the pager needs all 8 resident, or a re-evaluation of the CSG at 2 m step |
| a bake job | one chunk at one cascade | one GROUP at one cascade; the halo and the residency set both change shape |
| `VoxelMeshCache` records | keyed by chunk | a coarse block belongs to a group, so `buildDrawLists()` must emit one draw per group and not per chunk |
| pool VRAM | 32768+4096+512 per page | 3×32768 unless the coarse pools get their own allocator |

That last row is the decision that has to be taken FIRST and is not a detail: keeping the
"one page index addresses all three pools" identity triples density VRAM (292 MiB → 768 MiB
at 8,192 slots) to hold coarse pages that are 7/8 and 63/64 unused. **Sizing the coarse
pools independently means a second and third allocator and a second and third page table**
— which is the honest shape of the work and is a shift of its own before any of the above
can be written.

**Three decisions to take before writing any code**, in this order:

1. **Do the coarse levels get their own page tables and pools, or do they share the LOD0
   page index?** Sharing is one line and costs 476 MiB of mostly-unused VRAM; separate is
   correct and is the whole migration. *Recommended: separate — the shared form spends the
   paging work's entire reclaim to buy the thing paging was for.*
2. **How is a coarse page produced under the pager?** Downsampling needs its 8 (or 64)
   children resident at once, which the arena cannot promise for a single fault-in.
   Evaluating `csg_eval_chunk_kernel` directly at 2 m / 4 m step is a pure function of world
   position (§0.7.3) and needs nothing resident — but it **does not see freeform sculpt
   edits**, so distant geometry would show the procedural world and the near field the
   edited one. *That is a visible behaviour decision and belongs to the developer.*
3. **What is a bake job's unit at a coarse cascade?** A group, presumably — but
   `expandHalo()`, `acquireResidency()` and `VoxelMeshCache`'s per-chunk records all encode
   "chunk" today, and `PendingChunkMesh` publishes per chunk per LOD.

**Do not start this without deciding 1 and 2.** Everything else follows from them, and
nothing else in the engine can move while it is half done.

### 0.8.6 Also considered and deliberately NOT done

* ~~**`findEvictionVictim()` in O(1).**~~ **DONE IN SHIFT 18 — §0.9.1**, and the measurement
  this entry asked for is what justified it (`8192 slots avg` → `1.2 slots avg`). The
  equal-tick tie-break an LRU list "does not express" is preserved by a bounded 32-node scan
  along the equal-heat run. The note below is kept because its reasoning is what shaped the
  fix. `lastSeenTick` is only ever assigned the CURRENT tick,
  so an intrusive LRU list stays sorted by it for free and the search becomes "walk from the
  cold end until something is eligible". It is a real ~8M-visits-per-second cost (§0.8.4)
  and it is also the victim search of the one component whose single rule is that it never
  drops unencoded user work — including the equal-tick tie-break that prefers a clean slot
  over a discardable one, which an LRU list does not express. **Measured instead**
  (`evictionSearches` / `evictionScanSteps`, printed by the editor every two seconds) so the
  next shift decides on evidence rather than on suspicion.
* **`VoxelMeshCache::enforceBudget()` is still called by nothing.** The VRAM governor exists,
  is tested, and no code path in the engine invokes it. Noted here rather than wired,
  because with the mesh pool at 18% occupancy it would have had nothing to do and switching
  a governor on is not a thing to do untested at the end of a shift.

### New tests this shift (1 new ctest entry, +10 cases)

```
MeshCacheEmptyMemo  device-free  NEW ENTRY. 4 cases: the memo is taken when a bake
                                 produces nothing, it does NOT answer for a later
                                 generation (an edited chunk must be re-baked), it is
                                 retracted by a bake that produces geometry, and both
                                 evict() and clear() drop it
VoxelBake           GPU          +2, AND THEY ARE A PAIR. The near field reaching all
                                 three cascades while sixty-three distant chunks have no
                                 LOD0 block between them -- and the SAME world at radius
                                 zero, where the old strict coarse-first order still
                                 holds. Neither means anything alone
EngineConfig        device-free  +2: the queue depth's clamp (zero is a pipeline that
                                 ticks, reports nothing and dispatches nothing) and its
                                 round trip
```

> **The near-field test was verified against the feature disabled**, per §4a's lesson:
> setting its radius to zero fails it with *"7 distant chunks were baked at LOD0 before the
> chunk at the camera finished"* — seven being exactly one job's worth, which is what says
> the number is coming from the scheduler and not from noise.

### Files touched this shift

```
src/core/engineConfig.{h,cpp}              maxInFlightBakes + its clamp bounds
src/compute/svo/voxelBakePipeline.{h,cpp}  slot alloc/free split out, setMaxJobsInFlight,
                                           nearFieldRadius + the comparator term,
                                           generationOf, nearFieldChunks, the arena warning
src/compute/svo/voxelMeshCache.{h,cpp}     m_emptyChunks: the "it baked to nothing" memo
src/compute/svo/voxelRenderManager.cpp     queue depth applied live, near-field radius from
                                           the band table, priming skip 4, the new metrics
src/compute/svo/densityArena.{h,cpp}       evictionSearches / evictionScanSteps
src/core/engineContext.h                   the four bake numbers the panel was missing
src/editor/editorUI.cpp                    the Bakes-in-flight slider, honest apply text,
                                           near field / draining LOD / jobs n-of-max
src/editor/editorVoxelWorld.cpp            the cache, bake and arena heartbeat -- WITHOUT
                                           WHICH NONE OF §0.8.3 OR §0.8.4 IS VISIBLE
tests/suites/test_mesh_cache.cpp           MeshCacheEmptyMemo + the near-field pair
tests/suites/test_engine_config.cpp        the queue depth
CMakeLists.txt                             the MeshCacheEmptyMemo entry
```

Build clean at `/W4`; **33/33 ctest entries pass.**

**Committed as `0cc3f7b`** (message confirmed with the developer):

```
feat(voxel): make bake throughput a setting, bake the near field first, stop re-baking air
```

### ⚠️ Do this first next shift

1. **Take decisions 1 and 2 of §0.8.5 with the developer**, then do the migration. Nothing
   else in the far-field story moves until the coarse pages cover more world.
2. **Look at `VoxelStreamer`'s prefetch radius** (§0.8.4). A stationary camera whose dirty
   set climbs to 59,000 is streaming the map, and that is upstream of everything the bake
   scheduler can do.
3. **Drive the live rebuild through the UI.** Flagged by shift 12; still not done by 13, 14,
   15, 16 or 17. It has now gained a second obligation: the Bakes-in-flight slider takes the
   `setMaxJobsInFlight()` drain path, which is exercised by nothing headless.

---

## 0.9 Completed in shift 18 — the O(1) arena, the throughput that was not there, and the far field converging

Nine items. Three of them together turned a diverging system into one that reaches steady
state, and **the largest of the three was not on the objective list** — it was found the
same way shift 17 found its treadmill, by running the editor on a real scene and reading
the log.

### 0.9.1 THE ARENA IS O(1), AND THE VICTIM SEARCH WAS NOT THE EXPENSIVE PART

Objective: *"findEvictionVictim() is doing thousands of 8192-slot linear scans per frame.
Rewrite the DensityArena LRU eviction to O(1)."* Done — and three other full passes were
hiding in the same class, one of which cost more than the search did:

| | ran when | cost |
|---|---|---|
| `findEvictionVictim()` | per acquire that missed | O(slots) — the one that was measured |
| `findFreeSlot()` | per acquire | O(slots) |
| `hasEvictableSlot()` | per `flushDirtyForSpace()` probe | O(slots) |
| **`refreshCounters()`** | **per acquire, pin, unpin, write, encode edge** | **O(slots), and nobody had counted it** |

A bake pinning and unpinning 32 chunks a job paid **two full passes over 8,192 slots per
chunk** to keep six integers up to date. All four are now constant time:

* **an intrusive doubly-linked LRU list over the EVICTABLE slots only.** Membership is
  exactly `Slot::evictable()`, so pinned slots, encoding slots and slots holding the only
  copy of user data are not ranked last — they are not in the list and the walk never sees
  one. `AnArenaWithNothingEvictableRefusesWithoutTouchingTheLists` asserts a fully pinned
  1,024-slot arena is refused in **zero** scan steps.
* **a free-slot stack**, filled in reverse so acquires still take slots 0, 1, 2… — which is
  what every existing test and every log line reads as the obvious behaviour.
* **an index of the (Resident, dirty, edited) slots**, which is the whole of
  `collectEncodeCandidates()`'s filter bar the pin and the debounce. In a world nobody has
  sculpted it is **empty**, so the per-tick sweep costs nothing instead of 8,192 visits to
  discover the same thing.
* **incremental counters**, adjusted by a `SlotEdit` scope guard that every mutation site
  goes through.

> **⚠️ THE ROUND-ROBIN CURSOR IS GONE AND THE LIST DOES ITS JOB BETTER.** The cursor existed
> so equal-heat slots were taken in rotation rather than the lowest-numbered one forever —
> the degenerate case being a headless run, where every slot carries the tick it was
> acquired on. A list gives that structurally: the victim comes off the HEAD and its slot
> re-enters at the TAIL, so it cannot be chosen again until everything else has had a turn.
> `WithNoVisibilitySignalVictimsStillRotate`, written for the cursor, now covers this.
>
> **The one place that needs an explicit `lruUnlink()` is `acquire()`**, and it is not
> tidiness: `SlotEdit` only moves an existing member when its `lastSeenTick` CHANGED, and a
> chunk evicted and re-acquired inside one tick does not change it — so the victim would
> keep its place at the head and be chosen again on the very next acquire. That is exactly
> the one-slot recycling the test exists to catch.

**Two things the list cannot express by itself**, and how each is handled rather than
dropped:

1. **The working-set lock** removes candidates the list still holds, so the walk skips
   them. They cluster at the hot end (`noteVisible()` refreshes `lastSeenTick` and moves the
   slot to the tail), so a cold-end walk passes almost none — and when EVERY member is
   locked the walk is a full pass, which is the "arena smaller than the view" case where the
   answer has to be a refusal and cannot be a guess.
2. **The clean-before-discard tie-break** (§0.4.2) is a preference among slots of EQUAL
   heat, which a list does not order. Resolved by looking a **bounded 32 nodes** further
   along the equal-heat run for a clean slot and giving up rather than scanning past it. A
   tie-break that could cost a full pass is not a tie-break.
   `CleanSlotsAreTakenBeforeProceduralOnesAreDiscarded` still passes unchanged.

> **⚠️ `dirtyEvictionsRefused` IS NOW A MAINTAINED COUNT, NOT A SCAN RESULT.** The old code
> charged it per search by counting, in a full pass, every slot the ONE RULE stood in front
> of. Those slots are not in the list any more, so the count is maintained instead
> (`m_onlyCopyUnpinned`) and charged the same way. The figure it reports is the same one.

**⚠️ THE COUNTERS STOPPED BEING DERIVED, SO `validateIndices()` EXISTS.** A missed
adjustment does not crash or return a bad victim — the numbers merely drift, and the first
symptom is a metrics panel disagreeing with itself some minutes into a session. The
brute-force recount is kept as a checkable oracle, and
`EveryMutationKeepsTheCountersAndTheListsExact` drives 4,000 interleaved mutations against a
16-slot arena and checks it after every one. **Verified against the feature disabled**:
removing the `SlotEdit` from `markWritten()` fails it at step 36 with five named drifts.

**Measured, editor, `Untitled.scene`:** `victim search 8192 slots avg over 58,474 searches`
(shift 17) → **`victim search 1.2 slots avg over 1,907,905 searches`**. Thirty times the
searches, one seven-thousandth of the work each.

### 0.9.2 ⚠️ THE QUEUE DEPTH WAS BUYING RESIDENCY PRESSURE AND NOT THROUGHPUT

Objective: *"Ensure setMaxJobsInFlight() actually resizes internal scratch buffers."* **It
already did** — shift 17 built `allocateJobSlot`/`freeJobSlot`/`resizeJobSlots` and the
drain-first rule, and the per-slot scratch really is sized for 64 jobs. The cap was
somewhere else entirely, and it was in `update()`:

```
while (!m_jobs.empty()) {
    ...
    if (job.stage == Stage::Estimating) { dispatchMeshing(job); break; }   // <-- here
    finish(job); pop;
}
```

A job takes two stages, and only the FRONT one could be advanced from Estimating to Meshing
per tick. **Exactly one job left the pipeline per tick whatever `maxJobsInFlight` said.**
Raising it from 16 to 64 bought four times the residency pressure — 11 arena slots per
chunk, held longer — and not one extra chunk of geometry per second. That is precisely the
shape shift 17 saw when it pushed the setting and got a CPU choke instead of throughput.

Retiring and advancing are now **two passes**. `finish()` must pop from the front, so pass 1
walks only the completed prefix; advancing a job's stage does not move it in the deque, so
pass 2 walks as far as the in-order stream has got. A failed event query is left alone in
pass 2 and handled by pass 1 once the job reaches the front — two places that can destroy a
job is one more than is worth having.

New `meshingDispatches` / `updateTicks` stats: their ratio is the number that says whether
the depth is doing anything. **1.0 is a serialised pipeline.**

> ⚠️ **AS FIRST WRITTEN THIS ADVANCED EVERY READY JOB AND COLLAPSED THE EDITOR TO ~14 FPS.**
> The `break` it removed was a bad throughput cap and the only thing bounding the tick's CPU
> cost. It is now bounded by a per-tick budget — **§0.9.10**, which is also where the
> measurement lives, and which found that the phase this section changed was not the
> expensive one.

> **`ManyJobsAdvanceInOneTickRatherThanOne` asserts about ONE TICK, not about a rate**, and
> that is deliberate: a rate test passes against a pipeline that merely had a faster GPU
> under it. **Verified against the feature disabled** — reinstating the `break` fails it with
> *"only 1 of 8 ready jobs advanced from measuring to meshing in one tick"*.

**Measured:** LOD2 bakes went from ~1,200/s (shift 17) to ~6,400/s on the same scene —
**and that figure is from the unbounded version.** With §0.9.10's budget it settles at
2 jobs a tick rather than 16, which is still twice the old ceiling and fits in 5 ms of a
20 ms frame instead of overrunning it by 120 ms.

### 0.9.3 THE STREAMER'S PRIMING RAMP — A BOUND ON THE QUEUE, NOT ON ITS RATE

`maxChunkOpsPerTick` has always bounded how fast the load queue is **served**. It says
nothing about how big the queue may **get**, and the first `rebuildDesiredSet()` enumerated
the whole load sphere in one tick — at the editor's 512 m radius and 15.7 m chunks that is a
33-chunk radius, tens of thousands of candidates, filtered and sorted inside one `update()`
on tick zero.

`m_activeLoadRadius` now ramps: it starts at `primingStartRadius` (96 m) and grows by
`primingGrowthPerTick` (64 m) only when **both** conditions hold:

* **the queue is empty**, so a shell is complete before the next is asked for. This is what
  "near field first" means concretely, and it is stronger than sorting the queue by distance
  — a *sorted* queue of 60,000 entries is still 60,000 entries in the bake's dirty map.
* **the arena is not refusing** (`deferredThisTick == 0`). This is what makes the ramp
  CONVERGE rather than merely start slowly: a world whose load radius wants more chunks than
  the arena holds stops growing at the radius the arena can serve.

Plus a hard **cap on the desired set** — `maxDesiredChunks`, defaulting under a pager to
three quarters of the arena's slot count. A desired set larger than the arena is not a slow
load, it is a treadmill: the chunk at the back of the queue can only become resident by
evicting one from the front, and the next rebuild asks for the evicted one again. The cap is
applied **after** the nearest-first sort, so what is dropped is the furthest chunks.

Three claims, three tests: the ramp takes more than one tick and does reach full radius;
**crossing a chunk boundary does not restart it** (a walking camera would otherwise be stuck
at the priming radius forever); and the cap bounds the set at the nearest chunks.

> ⚠️ **HONEST ABOUT WHAT THIS DID AND DID NOT DO ON THE REAL SCENE.** The ramp is in and
> tested at the unit level. On `Untitled.scene` the backlog still peaks around 190,000
> before draining, because the dominant driver there was §0.9.4 and not the streamer's
> desired set — every chunk's FIRST residency is a legitimate announcement, and the world
> has 327,680 chunks. The ramp bounds the rate at which that happens; it cannot make the
> world smaller.

### 0.9.4 ⚠️ THE ONE THAT WAS NOT ON THE LIST: A FAULT-IN IS A RETURN, NOT A GAIN

**Found by running the editor**, exactly as §0.8.3 was. §0.7.2 established an asymmetry and
stated it in prose:

```
allocPage / setPageIndexForChunk / markPageSolid  -> announce the chunk
markPageCompressed / freePage / retirePage        -> announce NOTHING
```

with the reasoning: *"a chunk leaving an arena slot has not changed what it contains: it
comes back decoded from its own bitstream or regenerated byte for byte, so its cached
geometry is still correct."* **That reasoning applies just as exactly to the chunk coming
BACK, and the code only implemented the first half.** A chunk was silent on the way out and
loud on the way in.

`COMPRESSED` means "real density exists for this chunk and it is elsewhere". A page arriving
over it is that same density coming home — decoded, or regenerated byte for byte, which is
what `RegeneratedEditTest` asserts. Anything that genuinely *changes* such a chunk is an
edit, which invalidates through the edit callback on a different path entirely.

So `setPageIndexForChunk()` now announces only when the previous table state was **not**
`SVO_PAGE_COMPRESSED`. One condition.

**What it was costing.** `primeCacheFromNewDensity()` expands each announcement into the
chunk's eight-neighbour halo at every cascade. Measured on `Untitled.scene`:

```
[VoxelRenderManager] Geometry cache primed: 183 newly meshable chunks, 269955 dirty after the halo
[VoxelRenderManager] Geometry cache primed:  58 newly meshable chunks, 270084 dirty after the halo
[VoxelRenderManager] Geometry cache primed: 219 newly meshable chunks, 270472 dirty after the halo
```

~200 announcements a frame, forever, out of density that had not changed. **This is what
§0.8.4's non-converging far field actually was.**

| 3,000 frames, stationary camera | shift 17 | shift 18 |
|---|---|---|
| `dirtyChunks` trajectory | 4,000 → 25,000 → 59,000, rising | peaks ~190,000, **drains to 0** |
| at the end of the run | still climbing | `dirty 0 chunks (0 pairs), draining LOD 3, jobs 0/32` |
| LOD2 bakes | ~1,200/s | ~6,400/s |

> ⚠️ **THAT COLUMN IS FROM THE RUN THAT WAS AT 12 FPS.** It is the right measurement of
> *this* fix — it isolates the announcement change by draining fast enough to finish — and
> it is NOT what the shipping defaults do. §0.9.10 bounds the per-tick CPU, which halves the
> drain rate; a 12,000-frame run under it ended at 170,000 dirty and still climbing at
> ~840 chunks/s net. **Convergence has been observed, but not under the defaults.** The
> distinction matters because the two fixes pull in opposite directions and only one of them
> is about correctness: the backlog is no longer *manufactured*, and what is left is the real
> cost of taking a 327,680-chunk world to LOD2 one 32³ page at a time.

Two tests, and **they are a pair**: `AChunkFaultingBackInAnnouncesNothing`, and
`AChunkGainingDensityForTheFirstTimeIsStillAnnounced` — without the second, the first passes
against a build that announces nothing at all, which would leave a streamed-in chunk with no
geometry and no signal that it needs any.

### 0.9.5 THE DITHER — AND THERE IS NO SHADOW PASS

Objective: *"Disable the clip() dither discard during the shadow pass, or add a depth bias
to the coarser LOD during cross-fade."*

> ⚠️ **THIS RENDERER HAS NO SHADOW PASS.** `grep -i shadow` over `src/` matches
> `svoManager`'s *shadow page table* and one string in `editorUI`. The lighting is a single
> deferred resolve with a directional light and no shadow map, so the first half of the
> objective has nothing to disable. Said plainly rather than quietly skipped.

The second half is built, and the *intent* of the first half is applied where it does exist:

**The cached mesh is now drawn by THREE pipelines rather than one**, over the same command
buffer that was already grouped `[SOLID | FADING OUT | FADING IN]`:

| group | pipeline | why |
|---|---|---|
| SOLID | new `PSMainMeshSolid` — **no discard in it at all** | a PS that *can* discard forces late depth-stencil for the whole PSO, and the solid group is essentially the whole frame |
| FADING OUT | `PSMainMesh`, unbiased | the FINER cascade of a pair; the depth reference |
| FADING IN | `PSMainMesh` + `RenderStateDesc::OpaqueDepthBiased` | the COARSER cascade |

The bias (64 units, 1.5 slope-scaled, against a D32_FLOAT buffer) is a **tie-break, not a
cover for the whole disagreement**, and the header says so: where the two cascades genuinely
differ they differ by up to half a coarse voxel — metres at LOD2 — which no rasteriser bias
reaches. What it fixes is the near-coplanar case, where which surface wins the depth test
flips as the camera moves a fraction of a pixel and the dither pattern crawls.

Splitting out `PSMainMeshSolid` also closes a live hazard §0.7.5 had flagged and left
standing: b0 is whatever the previous stage pushed, and the tile stage writes an SRV index
into `vbIdx`. That was harmless *because the tile stage leaves `materialId` at zero and a
zero half-width disables the clip* — a correctness argument resting on a field somebody else
did not set. The per-frame smooth-pool path took the same shared shader and now takes the
solid pipeline too. **A pipeline with no discard instruction in it cannot be made to clip.**

Verified only as far as a machine can: the four new PSOs are created against the global root
signature in a real editor run. **Nothing here was checked against a picture** — the same
caveat every shift since 13 has recorded.

### 0.9.6 PAGEID 2.0 — A REQUEST IS NOW A (CHUNK, CASCADE) PAIR

`(lod << 28) | macroIdx`. 28 bits of chunk is 268 million against the editor world's
327,680 and a 32,768-page pool; the cascade nibble takes 0..2 and **0xF is the invalid
cascade, which is what makes the pre-existing `kNoPage == 0xFFFFFFFF` sentinel keep working
unchanged** — it decodes to the invalid chunk at the invalid cascade, so no reader has to
learn a second sentinel.

`src/core/pageIdFeedback.h` is the host side; `pageid_feedback.hlsl` carries matching
literals, the same arrangement `svo_page_state.cuh` uses and for the same reason.

**Where the cascade comes from.** The feedback pass is a compute pass over the G-buffer's
world position — it has no chunk id from the draw and cannot cheaply be given one (see the
header of `pageid_feedback.hlsl`). So it evaluates the **desired** cascade from the pixel's
radial distance and the band table, which are published by `extractRenderData()` as
`VoxelRenderManager::PageFeedbackBands` and reach the shader through two new fields on the
b4 block.

> Published **unconditionally**, and NOT inside the `m_cacheEnabled` block where
> `m_meshLodBlend` is filled — the feedback pass runs whenever a pager is attached, which is
> not the same condition, and a pass reading zeroed bands would report every visible chunk
> as LOD0 and the histogram would be a single bar that always looked right.

> **DESIRED rather than currently-drawn, and that is the useful one.** A chunk drawn coarse
> because its fine block was never baked should report that it *wants* the fine one, or the
> feedback loop would confirm the very state it exists to correct.

### 0.9.7 GPU DEDUPLICATION — 32,400 TILES IN, ~100 REQUESTS OUT

At 1080p the raw feedback buffer is 240×135 = 32,400 entries, 127 KiB copied to host memory
every frame, overwhelmingly duplicates: a 32 m chunk covers hundreds of tiles and the sky
covers most of the rest. `DensityArena::noteVisible()` then paid a hash lookup for every
one.

Two new compute entry points in the same shader, dispatched from the same graph pass:
`CSDedupClear` zeroes an 8,192-slot open-addressed probe table and the output count;
`CSDedup` folds every tile into it with one `InterlockedCompareExchange` per probe, and the
thread that **wins** a slot is the one that appends to the compact list.

Three dispatches in one pass rather than three passes, because the graph's unit of
synchronisation is a pass and these are strictly ordered on the same resources — it would
schedule exactly this with more bookkeeping. The barriers between them are spelled out, and
they are **UAV barriers, not transitions**: every buffer stays in `UNORDERED_ACCESS`, what
has to be waited for is the writes, and a transition between two identical states is a no-op
the debug layer will happily let past.

> ⚠️ **THE OUTPUT IS ALLOWED TO OVERFLOW, AND THE COUNT IS TAKEN BEFORE THE BOUND.** A frame
> naming more than 4,096 unique pairs keeps the first 4,096 and drops the rest — growing the
> buffer mid-frame is not available, and refusing outright would blind the arena. Dropping
> is safe in the direction that matters (an unreported chunk is merely not refreshed), and
> counting first is what lets the host say *the buffer is too small* rather than silently
> believing a truncated frame. Warned once, not per frame.

The readback is now a **fixed 16 KiB whatever the viewport**, which also deleted a real
hazard: `ringTileCount` existed because a slot written before a resize held a different
number of entries than the current frame's, and reading it with the new count walked off the
end of the meaningful data. That is gone with the per-tile copy.

**Measured, editor, `Untitled.scene`:**

```
[Editor] PageID: 101 unique requests last frame -- L0/L1/L2 75/26/0 | arena hits 66713 misses 16981
[Editor] PageID:  79 unique requests last frame -- L0/L1/L2 66/13/0 | arena hits 71435 misses 23638
```

The whole chain, end to end, on a real scene: packed, deduplicated, split by cascade, and
80% of requests naming chunks the arena is actually holding.

### 0.9.8 THE DEBUG VIEW AND THE HISTOGRAM

**A `Page IDs` viewport mode** (`ViewportRenderMode::PageId`, served by `DebugViewPass`):
one flat colour per 8×8 tile — the buffer's own granularity, because shown at pixel
resolution it would be an interpolated smear of two unrelated chunk indices, which is worse
than useless because it looks plausible. **Hue from a Wang hash of the chunk** (neighbouring
chunks must not read as neighbouring colours or a boundary in the wrong place is invisible),
**value from the cascade**, floored at 0.35 so LOD2 is never mistaken for the black that
means *no page*.

> ⚠️ `renderGraph::getBuffer()` **throws** on a name no pass declared, and
> `PageIdFeedbackPass` does not run unconditionally. So `DebugViewPass` takes the voxel
> manager and resolves `wantsPageIds` **once, before either lambda** — the setup must not
> ask for a buffer nobody created and the execute must not read a handle the setup did not
> declare. Same discipline `IndirectVoxelPass` applies to `hasCachedMesh()`. Zero tiles is
> the shader's "the pass did not run" and draws dark blue, which is deliberately *not* the
> magenta that means "a mode was plumbed through without a branch".

**An ImGui histogram** in the Geometry Cache panel: unique requests per cascade, scaled to
the largest bucket rather than the total so a frame that is 95% one cascade still shows the
other two, plus the arena's cumulative hit rate. What it is FOR, stated in its own comment:
it should **move as the camera does** — a histogram that is stable while the camera flies is
a readback that has stopped arriving, which every other counter reports as a quiet frame.

The same numbers go into the editor's two-second heartbeat, so a headless run can be read
for them (`[Editor] PageID: ...` above).

### 0.9.9 THE SVO MIGRATION — THE ALGEBRA IS LANDED, THE CONSUMERS ARE NOT

**Part 1 of shift 18's objectives is NOT done, and this is the honest accounting.** What is
built is `src/compute/svo/coarsePageSpace.{h,cpp}` — device-free, six tests, **called by
nothing in the engine**.

**Why that and not more.** §0.8.5 warned that a half-migrated page table is the one state
nothing else can proceed from, and it named the consumer list: `svo_sampler.cuh` *and*
`render.cu`'s second copy of it, `mc.cu`, `VoxelBakePipeline`'s job unit / `expandHalo()` /
`acquireResidency()`, `VoxelMeshCache`'s per-chunk records, `buildDrawLists()`,
`SvoManager`'s pools and tables, and a new CSG-at-scale fill path. That is a shift's work on
its own, and starting it and not finishing it is the one outcome that blocks everything
else. Shift 18 spent its budget on the four Part-2 defects and the three Part-3 features,
all of which are finished and measured.

**What the module encodes** — the developer's decisions, made arithmetic:

| cascade | page | chunks covered | world span | AST step |
|---|---|---|---|---|
| LOD0 | 32³ | 1×1×1 | 32 m | 1× voxel |
| LOD1 | 32³ | 2×2×2 | 64 m | **2× voxel** |
| LOD2 | 32³ | 4×4×4 | 128 m | **4× voxel** |

`coarseGroupSpan()` is the **only** place the multiplier is written down; every span, table
dimension and step is derived from it, so a fourth cascade costs one constant and not a
search. `kCoarsePageBytes == 32768` at every cascade, which is why **`DensityArena` needs no
change for this at all** — one slot serves any cascade.

Four things the tests pin, each of which is a silent failure if wrong:

1. **Ceil division.** A 129-chunk axis at LOD2 needs 33 groups, not 32. Flooring loses the
   final chunks — a strip of world at the grid's maximum corner with coarse geometry nowhere
   and no way to page it in. The test uses an axis where it is *not* exact, because the
   editor's Y axis (20) divides evenly by 4 and would pass against the broken form.
2. **LOD0 is the identity**, and its group index IS the macro index the page table already
   uses. Anything else makes the fine cascade a special case.
3. **The anchor round trip**, in both directions — every chunk of a group resolves to it,
   and the group's anchor resolves back. A plausible off-by-one satisfies one half.
4. **The 476 MiB.** `coarsePoolComparison()` makes §0.8.5's figure arithmetic:
   768 MiB shared (8,192 slots × 3 pools × 32 KiB, of which the LOD1 page is unused for 7
   slots in 8 and the LOD2 page for 63 in 64) against 292 MiB separate. The test asserts the
   difference is exactly 476 MiB, so a later change that quietly made sharing look cheap has
   to argue with a test.

**Explicitly NOT decided in this module:** how a coarse page is *filled*. The developer's
answer is CSG re-evaluation at `coarseWorldStep()`, which needs nothing resident and is a
pure function of world position (§0.7.3) — but **it does not see freeform sculpt edits**, so
distant geometry would show the procedural world and the near field the edited one. That is
a visible behaviour trade and it belongs in the kernel that does the filling.

### 0.9.10 ⚠️ THE 14 FPS REGRESSION — AND IT WAS NOT WHERE ANY OF US LOOKED

§0.9.2 uncapped how many jobs may advance per tick. On the next real editor run the frame
rate collapsed to **~14 FPS**, and the obvious suspect was the new GPU work: a
deduplication pass and a readback landed in the same shift.

**It was none of that, and the way the answer was found is the useful part.** Four CPU
timers went in *before* anything was changed — one per phase of `update()` — plus a
wall-clock frame time in the heartbeat and a timer around the readback map. One run:

```
[Editor] Frame: 84.03 ms (11.9 fps) averaged over the last 120 frames
[Editor] Bake CPU: update 141570 us (peak 158065 us) | 15.98 jobs advanced per tick
[PageIdFeedback] drain 26 us (peak 67 us) for 64 unique requests
```

* **The readback is not a stall and never was.** 16–26 µs, peak 67 µs — three hundredths of
  one percent of an 84 ms frame. `drainReadback()` maps the ring slot that is about to be
  OVERWRITTEN, whose fence the renderer waited on before it let anything record into it, and
  `gpuBuffer::mapForRead()` is a plain `Map()` with a read range and no wait. The dedup pass
  also made the copy **eight times smaller** (127 KiB → 16 KiB) and its two dispatches are
  128 and ~507 thread groups. **The GPU-driven path is exonerated by measurement, not by
  argument, and none of it was changed.**

* **`update()` WAS the frame.** 141 ms of CPU inside a function called once per tick, with
  the GPU able to be idle throughout, against an 84 ms average frame.

Splitting that 141 ms four ways is what actually located it:

```
retire 128 us | dispatch 5 us | select 1112 us | build 25855 us
```

> ⚠️ **THE PHASE §0.9.2 UNCAPPED COSTS FIVE MICROSECONDS. THE PHASE NOBODY HAD
> INSTRUMENTED COSTS TWENTY-FIVE MILLISECONDS.** `dispatchMeshing()` issues launches, which
> are cheap to *queue*. Building a job runs `acquireResidency()` — **eleven arena acquires
> per chunk**, each of which can fault a chunk in through the pager, decode or re-evaluate
> it and flush a page-table span. Four jobs of 32 chunks is ~1,400 `makeResident()` calls
> inside one frame, and after a drain the loop is free to build the WHOLE queue depth.
>
> Bounding only the phase that was suspected took the editor from 12 to 50 FPS and left the
> real cost untouched at 25 ms. Had the timers not been split, that would have read as a fix.

**The fix: a per-tick CPU budget around the whole of `update()`.**
`VoxelBakeConfig::updateCpuBudgetMicros` (4 ms) and `maxMeshingDispatchesPerTick` (4), both
consulted at every job boundary in **both** loops.

`maxJobsInFlight` says how much work may be RESIDENT; the budget says how much one tick may
ISSUE. Those are different questions, and the `break` §0.9.2 removed had been silently
answering both — badly for throughput (one job per tick whatever the depth said) and, it
turns out, adequately for pacing.

> **WALL CLOCK, NOT A JOB COUNT.** The cost of building a job is a property of the machine
> and of how much of its residency has to be faulted in; measured on this scene it moves
> between 1.5 ms and 6 ms during a single run. A count tuned against either figure is wrong
> against the other.
>
> ⚠️ **EVERY LOOP ALWAYS DOES AT LEAST ONE.** Checking the budget before the first item
> would let a machine slower than the budget stall the pipeline outright — no job built,
> none advanced, nothing published, and a world that never meshes with no error anywhere.
> Degrading to one-per-tick is the FLOOR, and it is exactly what shipped before this shift.

| `Untitled.scene`, stationary camera | uncapped (§0.9.2 as first written) | with the budget |
|---|---|---|
| frame time | 84 ms, **degrading** through the run | **20.0 ms, flat** |
| `update()` CPU | 141 ms, peak 158 ms | 5–6 ms, peak bounded |
| of which `build` | 25.9 ms | 4.2 ms |
| of which `dispatch` | 5 µs | 2–3 µs |
| jobs advanced per tick | 16 | 2 |

**The honest trade, stated because it is a real one:** the budget halves the drain rate on
this machine — two jobs a tick instead of sixteen. The far field still converges, because
§0.9.4 stopped the backlog being *manufactured*, but it takes proportionally longer in wall
time. Frame pacing over raw drain rate is the right default for an editor, and the budget is
a setting rather than a constant so a batch bake can raise it.

**Two things this left standing, both now visible in the heartbeat rather than suspected:**

1. **`selectScheduleOrder()` is one pass over the whole backlog, every tick** — 0.9 ms at
   40,000 dirty chunks and growing with it. Pre-existing (shift 16), bounded by the same
   budget only in the sense that it runs before the loops do; it is not itself interruptible.
   The bounded max-heap is already O(n log k); what is O(n) is the pass that feeds it.
2. **`acquireResidency()` is 11 arena acquires per chunk and is the pipeline's dominant CPU
   cost.** That is the number to attack next if the drain rate matters: it is the same
   eleven chunks every time for neighbouring chunks in the same job, so a per-job residency
   set instead of a per-chunk one would collapse most of it.

**Instrumentation added, and worth keeping:** `[Editor] Frame:` (wall-clock ms and fps over
120 frames), `[Editor] Bake CPU:` (the four-way split and jobs-advanced-per-tick), and
`[PageIdFeedback] drain` (µs, so "is the readback stalling" is answerable in one grep).
Every number in this section came out of a headless run and a `Select-String`.

> **The lesson, which is the same one shift 17 and shift 18 both paid for twice: a counter
> that has gone UP is indistinguishable from progress until you know what it cost.** §0.9.2
> raised bake throughput fivefold and nothing already in the heartbeat would have said the
> editor was at 14 FPS.

### New tests this shift (2 new ctest entries, +19 cases)

```
PageIdFeedback   device-free  NEW ENTRY. 5 cases: the round trip over each field's whole
                              range, the fields not bleeding into one another, the
                              no-page sentinel surviving the packing, headroom against
                              any grid the page table can express, and the compact
                              list's sizing against the probe table that feeds it
CoarsePageSpace  device-free  NEW ENTRY. 6 cases: the 1/2/4 multipliers and the 32/64/128 m
                              spans, ceil division on an axis that is NOT a multiple,
                              the chunk->group->anchor round trip in both directions,
                              groups partitioning the grid with no overlap or gaps,
                              out-of-grid refusal (signed, before the divide), and the
                              476 MiB the separate-pool decision saves
DensityArena     device-free  +4: the victim walk is a few nodes and not 4,096; a fully
                              pinned arena is refused in ZERO scan steps; 4,000
                              interleaved mutations against a brute-force oracle after
                              EVERY step; reset() leaves no stale index
VoxelBake        GPU          +3: many jobs advance in one tick (asserted about a TICK,
                              not a rate); a fault-in from COMPRESSED announces nothing;
                              and its PAIR -- a chunk gaining density where there was
                              none is still announced
VoxelStreamer    GPU          +3: the ramp takes more than one tick and reaches full
                              radius; a boundary crossing does NOT restart it; the
                              desired set is capped at the nearest chunks it may hold
```

**Both new behavioural claims were verified against the feature disabled**, per §4a's
lesson: reinstating `update()`'s `break` fails the throughput test with *"only 1 of 8 ready
jobs advanced"*, and removing one `SlotEdit` fails the arena oracle at step 36 with five
named drifts.

### Files touched this shift

```
src/compute/svo/densityArena.{h,cpp}       free stack, intrusive LRU, encode index,
                                           incremental counters, SlotEdit, validateIndices
src/compute/svo/voxelBakePipeline.{h,cpp}  update() split into retire + advance passes;
                                           the per-tick CPU budget and its four-way timing
                                           split (0.9.10); meshingDispatches/updateTicks;
                                           stream() accessor
src/renderer/passes/pageIdFeedbackPass.cpp the drain timer -- how "is the readback
                                           stalling" became answerable in one grep
src/compute/svo/voxelStreamer.{h,cpp}      the priming ramp, desiredChunkCap, two new stats
src/compute/svo/svoManager.{h,cpp}         setPageIndexForChunk is conditional on the
                                           previous state -- 0.9.4, the big one
src/compute/svo/densityPager.{h,cpp}       packed ids, visibleByLod
src/compute/svo/voxelRenderManager.{h,cpp} PageFeedbackBands, published unconditionally
src/compute/svo/coarsePageSpace.{h,cpp}    NEW -- the coarse-page algebra, called by nothing
src/core/pageIdFeedback.h                  NEW -- the packing, device-free
src/core/renderContracts.h                 b4 gains the camera + bands; DebugViewData gains
                                           the PageId fields; ViewportRenderMode::PageId
src/core/engineContext.h                   PageFeedbackMetrics + its query hook
src/shaders/common.hlsli                   the b4 additions
src/shaders/pageid_feedback.hlsl           the packing, DesiredLodFor, CSDedupClear, CSDedup
src/shaders/debug_view.hlsl                MODE_PAGEID and its hashed palette
src/shaders/voxel_shell.hlsl               PSMainMeshSolid -- no discard
src/renderer/passes/pageIdFeedbackPass.{h,cpp}  the dedup dispatches, fixed-size readback
src/renderer/passes/debugViewPass.{h,cpp}  the PageId mode and its resolve-once guard
src/renderer/passes/indirectVoxelPass.{h,cpp}   three pipelines for three groups
src/renderer/passes/hybridPipeline.h       DebugViewPass takes the voxel manager
src/rhi/pipeline/renderState.h, psoSystem.cpp   OpaqueDepthBiased + the fade's constants
src/editor/editorUI.{h,cpp}                drawPageFeedbackHistogram
src/editor/editorVoxelWorld.cpp            the PageID heartbeat + the metrics hook
tests/suites/test_page_id_feedback.cpp     NEW
tests/suites/test_coarse_page_space.cpp    NEW
tests/suites/test_{density_arena,mesh_cache,editor_rock_world}.cpp
cmake/ProjectSources.cmake, CMakeLists.txt registrations + 2 ctest entries
```

Build clean at `/W4`; **35/35 ctest entries pass.**

### ⚠️ Do this first next shift

1. **The coarse-page migration, consumer by consumer**, against
   `coarsePageSpace.h`. The algebra is landed and tested; what remains is pointing
   `svo_sampler.cuh` **and `render.cu`'s second copy of it** at `coarseGroupOf()` /
   `coarseGroupAnchor()`, giving `SvoManager` a table and pool per coarse cascade, changing
   the bake job's unit to a GROUP at a coarse cascade, and writing the CSG-at-scale fill.
   §0.9.9 has the list and §0.8.5 has the per-consumer shape. **Take the fill-path trade
   (procedural far field vs. edited near field) to the developer before writing the kernel.**
2. **Look at a picture.** Four things this shift changed are visual and none was checked
   against one: the three-pipeline mesh draw, the coarse cascade's depth bias, the
   `Page IDs` viewport mode, and the histogram. The PageID mode is the cheap one to check
   and it validates the other two — if the tiles are a stable hashed mosaic that shifts
   brightness with distance, the packing and the bands are both right.
3. **Drive the live rebuild through the UI.** Flagged by shift 12; still not done by 13, 14,
   15, 16, 17 or 18. It has now gained a third obligation: the Geometry Cache panel grew the
   feedback histogram, which calls `queryPageFeedbackMetrics` every frame it is open.
4. **`acquireResidency()` is the bake's dominant CPU cost** — eleven arena acquires per
   chunk, ~4 ms a tick even under the budget, and the reason the drain rate is now bounded
   by the CPU rather than by the GPU. Neighbouring chunks in the same job share almost all
   of those eleven, so a per-JOB residency set instead of a per-chunk one should collapse
   most of it. §0.9.10. **This is the highest-value performance work left in the pipeline.**
5. **`selectScheduleOrder()` is one pass over the whole backlog every tick** — 0.9–3 ms at
   40,000 dirty chunks, growing with it. Pre-existing (shift 16) and now visible in the
   heartbeat. The heap is already O(n log k); it is the pass that feeds it that is O(n).
6. **`VoxelMeshCache::enforceBudget()` is still called by nothing** (§0.8.6, unchanged).

---

## 0.10 Completed in shift 19 — the ghost neighbours, compact jobs, the two maps

Four of the five objectives are done and measured. The fifth — the uniform-page migration
itself — is **not started**, deliberately, and §0.10.6 is the honest accounting plus the
blocker neither §0.8.5 nor §0.9.9 had identified.

### 0.10.0 ⚠️ THE TREE WAS INHERITED WITH ONE RED TEST, NOT 35/35

§0.9 records "35/35 ctest entries pass". The working tree as handed over failed
`VoxelBakePagedTest.AJobAsksTheArenaOnlyForPagesItHasNotAlreadyPinned` — reported as **two**
failures because `CudaAlgorithms` runs the whole binary unfiltered and hits the same case.
That test is shift 19's objective 4, left red with its implementation half-built. It is green
now (§0.10.2). Nothing else differed.

### 0.10.1 ⚠️ THE GHOST NEIGHBOUR — RESIDENCY IS NOT BAKEABILITY

**The largest result of the shift, and it closes §0.9's non-converging far field.**

Meshing chunk N samples `gx+1` in each axis, so `acquireResidency()` faults in N's positive
neighbours — the overlap §0.7.3 proved is a READ and not a buffer. A fault-in announced the
chunk as newly meshable, unconditionally. So each of a job's chunks queued up to seven MORE
chunks for meshing, each of which faulted in seven of its own on being baked, and the bake
queue advanced as a wavefront over density nobody had asked to see. Work proportional to the
halo of the halo — the same shape as shift 17's air treadmill and shift 18's fault-in storm,
arriving by a third route.

`DensityPager::ResidencyPurpose` splits the two decisions:

```
Requested       the streamer's desired set, an edit, a PageID request  -> announces
BoundarySample  a mesh job's neighbourhood                             -> announces nothing
```

`SvoManager::setPageIndexForChunk()` takes an `announceNewDensity` flag, **ANDed with** the
existing `previous != COMPRESSED` test rather than replacing it — the two exemptions are
independent ("this density is not new" / "nobody asked to see this chunk"), a boundary sample
is usually both, and either alone is sufficient.

> ⚠️ **SUPPRESSING THE ANNOUNCEMENT IS NOT ENOUGH ON ITS OWN, and getting only that half is
> how this becomes HOLES IN THE WORLD rather than a saving.** A chunk faulted in as a
> neighbour is `AlreadyResident` when its real owner asks for it, and an already-resident
> chunk writes no page-table entry — so the announcement would never happen at all and the
> chunk would hold density for the rest of the session without ever being meshed.
> `DensityPager::m_slotOwesAnnounce` (one byte per slot) carries the debt across that gap and
> `SvoManager::announceChunkMeshable()` pays it late. **Per SLOT and not per chunk**: the debt
> belongs to one occupancy, and a map keyed by macro index would carry a stale debt across an
> eviction and re-announce a chunk whose geometry is already cached — which is precisely the
> §0.9.4 storm.

**Measured on `assets/scenes/Untitled.scene`, 900 frames, same build, one argument apart:**

| at frame 900 | announcing (pre-shift-19) | suppressed |
|---|---|---|
| bake backlog | **15,893 pairs, still climbing** | **0 pairs, drained** |
| chunk-bakes spent | 31,333 | 7,995 |
| arena residency requests | 301,884 | 63,960 |
| chunks with cached geometry | 553 | **658** |
| frame time | 20.0 ms | 20.0 ms |

That backlog is the one §0.9's own header calls out as *"convergence was not observed under
the shipping defaults."* **It converges now**, and with more geometry on screen, because the
suppressed work was overwhelmingly bakes of chunks that produce nothing.

> **Verified against the feature disabled**, per §4a's lesson: reinstating `Requested` at the
> one call site reproduces the left-hand column, and each of the four new pager tests fails
> with its own named diagnostic.

**⚠️ `deferredAnnouncements` is 0 on this run and that is expected, not a warning.** A
stationary camera never asks for a chunk it first met as a neighbour: the streamer's desired
set is resident before the bake reaches its edge, so the ghosts are exactly the shell one step
beyond the streaming radius. The debt path is covered by
`AChunkFirstMetAsANeighbourIsAnnouncedWhenItIsFinallyWanted`; **a moving camera is what would
exercise it in situ, and nobody has done that yet.**

### 0.10.2 THE PER-JOB RESIDENCY SET WAS BUILT AND COLLAPSING NOTHING

The stamp array (`m_residencyStamp` / `m_residencyEpoch`) was already in the tree and already
sound — `ASharedNeighbourIsPinnedExactlyOncePerJob` passed throughout. It collapsed 9%.

**The set is not the variable. The job's SHAPE is.** Two chunks adjacent along an axis share
four of their eight forward neighbours; two chunks at opposite ends of a distance shell share
none. And consuming `m_scheduleOrder` in rank order produces the second case, because the
ordering key is (near field, cascade, distance from the eye) and **equal-distance chunks lie on
a sphere** — so consecutive entries are neighbours in distance and far apart in space. A set
over a job like that is a hash table that never hits.

Two changes, and either alone reads as a fix that barely works:

1. **A job takes its SEED in rank order and fills by proximity.** Rule 4, coarse-before-fine
   and the near-field term are all decided by the seed and are therefore exact. The near-field
   tier is a **hard fence** on the fill, not a preference — letting proximity pull a far chunk
   into a near job would spend near-field throughput on the work that tier exists to outrank,
   invisibly, because the job still looks compact.
2. **The selection is over-sampled 2×.** Selecting exactly what the tick can dispatch leaves
   the fill with nothing nearer to choose, so "nearest to the seed" degenerates to "next in
   rank". The surplus is not work that gets done — an entry leaves `m_dirty` only when a job
   actually takes it — so whatever is unused is simply selected again next tick.

```
set only, jobs filled in rank order      332 / 366   ( 9%)
+ jobs filled by locality                310 / 367   (16%)
+ the selection over-sampled 2x          267 / 343   (22%)     <- and 343 is the
                                                                  single-pass total,
                                                                  i.e. no retries
editor, 32-chunk jobs                    22,840 / 63,960  -- 2.80x collapsed
```

The third row's REQUEST count is the other half of the result: 343 is exactly the fixture
world's single-pass total (7³), so no chunk is attempted twice. **Compact jobs fit the arena,
and a job that fits does not roll back and retry next tick** — which is where the earlier
rows' extra requests were coming from.

### 0.10.3 THE TWO MAPS ARE THEIR OWN WINDOWS

`Geometry Cache Treemap` and `Density Cache`, both in the Window menu and both reachable from
buttons at the foot of the Geometry Cache panel. **Both default OFF**, and that is a fix and
not a preference: the panel that hosted the treemap carries the A/B control, so it is open
essentially always, so the treemap's whole-cache snapshot was being taken on every frame of
every session.

**The Density Cache is a uniform GRID and deliberately not a treemap.** A treemap encodes size
as area, which is exactly right for the geometry pool — its blocks run from hundreds of bytes
to tens of kilobytes and the size-class round-up is a real pathology only area can reveal.
Every density slot is the same 32768 bytes at every cascade, so area would encode a constant
and a squarified layout over equal weights degenerates into a grid anyway, with a layout pass
and the false suggestion that the sizes mean something.

One cell per slot in slot order, three colour modes:

* **Status** — Free / Resident / **Ghost neighbour** / Encoding. The ghost colour is §0.10.1
  made visible: a thin rind around whatever is baking is correct, a field of it is the cascade
  coming back.
* **Age** — ticks since last use, on a ramp saturating at 240. Normalising to the oldest slot
  instead would re-scale every frame, so the same colour would mean a different age from one
  frame to the next.
* **Hold** — *why* a slot cannot be taken: pinned, working-set locked, or holding unencoded
  user data. **An arena that is nominally full but entirely locked is a SIZING problem; one
  full of pins is a caller leaking them, and the two have identical occupancy figures.**

New plumbing: `DensityArena::collectSlots()` (a `SlotView` per slot, free slots included —
where the holes are is half of what the view shows), `core::DensityArenaSlot` /
`DensityArenaMetrics`, and two `EngineContext` hooks. The metrics hook is cheap and separate
from the O(slots) one, so a window showing only numbers does not pay for the grid.

Also added to the two-second heartbeat, so this is answerable from a log with no UI at all:

```
[Editor] Arena ghosts: 974 slots held for boundary sampling only |
         974 announcements suppressed, 0 of them later paid
```

> **Both windows were verified in a headless editor run** (defaults flipped on for the run,
> then flipped back): they draw, the 8,192-slot query runs every frame, and the frame time
> does not move off 20.0 ms.

### 0.10.4 OBJECTIVE 2 WAS ALREADY DONE, AND THE SIZE CLASSES ARE A DIFFERENT POOL

The objective asked to rip out size classes and block splitting and put in a free list plus an
O(1) LRU. **`DensityArena` has had exactly that since shift 18** (§0.9.1): `m_freeSlots` is a
vector used as a stack (`pop_back`), and `m_lruPrev` / `m_lruNext` / `m_inLru` are an intrusive
doubly-linked list over the evictable slots, coldest at the head. `SvoManager`'s page pool is a
bump allocator plus a free stack, also O(1). Verified, not rebuilt.

**The size classes are `compute::memory::MeshBlockAllocator` — the GEOMETRY pool.** That is not
the same pool and the design is not legacy: a mesh block is a chunk's vertex run, which varies
from a few hundred bytes to tens of kilobytes, so blocks die leaving differently-sized holes and
a uniform free list is not expressible. Its 1.25× / 45-class table is a **measured** choice
(`test_mesh_cache_sizing.cpp`: 1.48× power-of-two, 1.22× at 1.5×, **1.09×** at 1.25×). Making
it uniform would mean fixed-size mesh blocks, which is a different and much larger design
question. Left alone.

### 0.10.5 THE COARSE ALGEBRA GAINED ITS VOXEL HALF — AND THE FILL NEEDS NO KERNEL

`coarsePageSpace` had chunk→group→anchor. The migration's consumers need two more things and
both are where invisible mistakes live, so both are now device-free arithmetic with tests.

**1. The voxel-space mapping (`coarseVoxelGrid`, `coarseSampleAt`).** The load-bearing fact,
now asserted rather than assumed:

> **THE GLOBAL VOXEL GRID DOES NOT CHANGE UNDER THE MIGRATION.** At cascade *l* the world is
> `gridX * (32/2^l)` voxels across today and `ceil(gridX/2^l) * 32` afterwards, and those are
> the same number — same span, same step. So every caller that already computes a global voxel
> coordinate keeps computing the same one, and **nothing about the sample positions moves.**

```
today   page = pageTable[ v / lodDim ]   local = v % lodDim   (lodDim = 32/2^l)
after   page = coarse[l][ v / 32 ]       local = v % 32       (always 32)
```

Which makes the migrated sampler **simpler** than the one it replaces: the stride is a
constant 32 at every cascade and the per-cascade variation moves entirely into which table and
which pool it is handed.

`TheVoxelRouteAndTheChunkRouteNameTheSameGroup` walks a ragged 5×3×7 world exhaustively at all
three cascades and asserts the two independent routes agree. That is the cross-check the module
exists for: consumers will pick one route or the other, and a disagreement is another chunk's
geometry standing in this chunk's place.

**2. ⚠️ THE FILL NEEDS NO CUDA CHANGE AT ALL, and §0.8.5 assumed it would.** Reading
`csg_eval_chunk_kernel`:

```
wx = worldMinX + (chunk.cx * lodDim + lx) * voxelSize
```

There is no chunk term beyond the multiply — density is a pure function of world position
(§0.7.3). So `lodDim = 32`, `voxelSize = baseVoxelSize * span`, and a `ChunkParams` whose
`cx/cy/cz` are the **GROUP's** coordinates produces exactly the coarse page. `coarseFillFor()`
is that substitution.

> ⚠️ **THE ONE SUBSTITUTION WITH A PLAUSIBLE WRONG ANSWER.** The kernel multiplies
> `ChunkParams::c{x,y,z}` by `lodDim`, so it wants the **group index**. Passing the group's
> ANCHOR CHUNK — which is `group * span`, and is what every other function in the module hands
> out — puts the page `span` times too far from the origin. At LOD2 group 0 is right, group 1
> is three pages out, and the error grows with distance, which reads exactly like a broken LOD
> transition. `TheFillsWorldOriginMatchesTheAnchorChunks` derives the origin **both ways** and
> requires them equal.

> **Both new claims verified against a broken implementation:** spelling `coarseSampleAt` with
> the pre-migration stride fails the cross-check at *"cascade 1, voxel (16,0,0) resolves to
> group 1, but the chunk it lies in (1,0,0) is in group 0"*, and passing the anchor in
> `coarseFillFor` fails the fill test at group 1 of every cascade.

### 0.10.6 ⚠️ THE MIGRATION IS NOT STARTED, AND HERE IS THE BLOCKER NOBODY HAD NAMED

§0.8.5 and §0.9.9 both warn that **a half-migrated page table is the one state nothing else can
proceed from**. That judgement is unchanged and is why the consumers were not touched. What
this shift adds is a concrete reading of what remains, and one item that is **not on either of
those lists and has to be decided first**.

**⚠️ COARSE PAGES NEED RESIDENCY OF THEIR OWN, AND `DensityArena` KEYS BY `macroIdx`.**
§0.9.9 says "`DensityArena` needs no change for this at all" because `kCoarsePageBytes` is
32768 at every cascade. That is true of the SLOT and false of the KEY: a coarse page is
identified by (cascade, groupIndex), which is a different index space from the LOD0 macro
index, and one arena cannot hold two chunks whose keys collide. The pools cannot be sized for
full residency either — LOD1 over the editor's grid is 64×10×64 groups = **1.28 GiB**.

The shape that falls out of the rest of this section, offered as a starting point rather than a
decision:

* **Three `DensityArena` instances, one per cascade, each with its own pool and its own page
  table.** The arena is key-agnostic — it maps a `uint32` to a slot — so this needs no change to
  it at all, which is the sense in which §0.9.9's claim is right.
* **The coarse cascades need no codec.** A coarse page is CSG re-evaluated at the scaled step,
  so there is nothing to encode, no bitstream, no debounce and no `WriteSource` question. The
  coarse pager is `acquire slot -> launch the fill -> point the table at the page`, which is a
  small fraction of what `DensityPager` does. **This is much less work than the fine path and
  the objective's framing hides that.**
* The developer's fill trade still stands and is still visible: a coarse page re-evaluated from
  the CSG stack **does not see freeform sculpt density**, so the far field shows the procedural
  world and the near field the edited one. At a 4 m step a stroke is mostly below the sampling
  resolution, which is why it is acceptable — but it is a behaviour, not a detail.

**What then remains, consumer by consumer** (§0.8.5's list, with what this shift settled struck
through):

1. ~~the coarse addressing algebra~~ — done, shift 18.
2. ~~the voxel-space mapping the sampler needs~~ — done, §0.10.5.
3. ~~a CSG-at-scale fill kernel~~ — **not needed**; it is a parameter substitution, §0.10.5.
4. **Coarse residency** — the item above. Decide before anything else moves.
5. `SvoManager`: a page table and a pool per coarse cascade.
6. `svo_sampler.cuh` **and `render.cu`'s second copy of it** — the simpler form in §0.10.5.
7. `mc.cu` / `MeshBuilder`: the three sites passing `SVO_LOD_DIM[lod]`.
8. **The bake job's unit becomes a GROUP at a coarse cascade** — and this is the one that
   ripples: `expandHalo()`, `acquireResidency()`, `VoxelMeshCache`'s per-chunk records,
   `publish()`, `buildDrawLists()` and the indirect draw path all encode "chunk" today. This is
   the bulk of the remaining work and it is where a half-migration would strand the engine.
9. Frustum/bounding-box math for the 64 m and 128 m volumes, and the PageID bands.

### New tests this shift (+16 cases, 0 new ctest entries)

```
DensityPager     GPU          +4, A NEW FIXTURE (DensityPagerAnnounceTest, and the ctest
                              entry's filter was widened to name it -- see 0.5.5): a
                              boundary sample announces nothing; a Requested fault-in
                              still does; a chunk first met as a neighbour IS announced
                              when it is finally wanted, and only ONCE; and a chunk
                              merely coming home from COMPRESSED owes nothing either way
CoarsePageSpace  device-free  +6: the global voxel grid is unchanged by the migration
                              (on a ragged axis, because 20 divides by 2 and 4); the
                              voxel route and the chunk route name the same group, walked
                              exhaustively over a 5x3x7 world at all three cascades; a
                              group's voxels fill its page exactly once; negatives refused
                              before the divide; the fill's world origin derived both ways;
                              out-of-table refusal
VoxelBakePaged   GPU          the INHERITED RED test is green -- 267/343 against a 0.85
                              bound, and its comment now records all three measurements
                              and why the middle one is the instructive row
```

### Files touched this shift

```
src/compute/svo/svoManager.{h,cpp}         setPageIndexForChunk takes announceNewDensity;
                                           announceChunkMeshable -- 0.10.1
src/compute/svo/densityPager.{h,cpp}       ResidencyPurpose, m_slotOwesAnnounce,
                                           slotIsGhostNeighbour, two stats
src/compute/svo/voxelBakePipeline.{h,cpp}  the job's locality fill + the near-field fence,
                                           the 2x selection over-sample, ScheduleEntry
                                           carries chunk coords, m_scheduleTaken
src/compute/svo/densityArena.{h,cpp}       collectSlots + SlotView, for the grid view
src/compute/svo/coarsePageSpace.{h,cpp}    coarseVoxelGrid, coarseSampleAt, coarseFillFor,
                                           coarsePageWorldOrigin -- still called by nothing
src/core/engineContext.h                   DensitySlotKind, DensityArenaSlot,
                                           DensityArenaMetrics + two query hooks
src/editor/editorUI.{h,cpp}                the two windows, the density grid, the buttons
src/editor/editorVoxelWorld.{h,cpp}        the two hooks, the arena-slot scratch, the
                                           ghost line in the heartbeat
tests/suites/test_density_pager.cpp        DensityPagerAnnounceTest
tests/suites/test_coarse_page_space.cpp    the voxel half and the fill substitution
tests/suites/test_mesh_cache.cpp           the measurements, in the red test's comment
CMakeLists.txt                             the DensityPager filter widened
```

Build clean at `/W4`; **35/35 ctest entries pass** (from 34/35 as inherited — see §0.10.0).

### ⚠️ Do this first next shift

1. **Take the coarse-residency decision in §0.10.6 with the developer**, then do the
   migration. Items 1–3 of that list are closed and item 3 turned out to be free; item 4 is
   the gate and item 8 is the bulk.
2. **Drive the live rebuild through the UI.** Flagged by shift 12; still not done by 13–18.
   It has now gained a fourth obligation: the Geometry Cache panel's two new buttons and the
   Density Cache window's per-frame slot query.
3. **Fly the camera.** §0.10.1's deferred-announcement path is unit-tested and has never been
   exercised in situ, because a stationary camera never asks for a chunk it first met as a
   neighbour. A moving camera is the case that would, and if the debt were ever NOT paid the
   symptom is a hole in the world one chunk beyond the streaming radius.
4. **`selectScheduleOrder()` is still one pass over the whole backlog every tick** (§0.9's
   item 5, unchanged). It now also allocates a 2×-larger heap, which is nothing, and the O(n)
   pass that feeds it is still the cost.
5. **`VoxelMeshCache::enforceBudget()` is still called by nothing** (§0.8.6, unchanged).

---

## 0.11 Completed in shift 20 — THE UNIFORM-PAGE MIGRATION, END TO END

One objective, and it is the one three shifts have deferred. §0.10.6's list of nine items is
closed: items 1–3 were already done, item 4 (coarse residency) was the gate, and items 5–9
are this shift.

### 0.11.0 ⚠️ ABOUT `f5e444d` — READ THIS BEFORE TRUSTING ITS MESSAGE

The developer committed the working tree mid-shift as `f5e444d`. **The contents are this
shift's work and are correct; the MESSAGE attributes several of shift 19's items to it**, and
a later reader tracing a change to the commit that introduced it will be sent to the wrong
shift. Specifically, that message claims:

| the message says | actually |
|---|---|
| "Decouple density residency from geometry baking via `ResidencyPurpose`" | **shift 19**, §0.10.1 |
| "Re-order job selection by spatial proximity … 3.6× collapse" | **shift 19**, §0.10.2. Measured **2.76×** on this shift's runs |
| "Extract standalone ImGui debug windows" | **shift 19**, §0.10.3 |
| "35/35 ctest suite pass" | **36/36** — the commit itself adds the `CoarseDraw` entry |
| "active L0/L1/L2 PageID streaming" | L2 requests are **0** in every run of this scene; the bands put nothing past 512 voxels |

Nothing is wrong with the code because of this. It is recorded because §0 opens by warning
that the roadmap's vocabulary does not match the codebase, and a commit message that
misattributes work is the same class of problem one layer down.

**Two things are NOT in that commit**, both written after it was taken: the `Coarse L1/L2`
heartbeat lines in `editorVoxelWorld.cpp`, and the query-bounds half of
`test_coarse_page_space.cpp` (+5 cases).

### 0.11.1 WHAT THE MIGRATION COST, AND WHY IT WAS NOT WHERE §0.10.6 SAID

§0.10.6 named item 8 — the bake job's unit becoming a group — as "the bulk of the remaining
work and where a half-migration would strand the engine". It was not the bulk. **Four of the
nine items turned out to need no new code at all**, and the item that actually cost the shift
is not on that list:

| §0.10.6 item | what it turned out to be |
|---|---|
| 5. a page table and pool per cascade | ~200 lines in `SvoManager`, dormant until asked for |
| 6. `svo_sampler.cuh` **and `render.cu`'s copy** | **ZERO LINES.** Neither file changed — §0.11.2 |
| 7. `mc.cu` / `MeshBuilder`'s three `SVO_LOD_DIM` sites | one struct passed instead of `(svo, lod)` |
| 8. the job's unit becomes a GROUP | ~120 lines, because the backlog never left chunk space — §0.11.5 |
| 9. frustum / bounding boxes / PageID bands | **there is no frustum culling on this path** — §0.11.7 |
| — **the DRAW side** | **the real work, and unlisted** — §0.11.6 |

### 0.11.2 ⚠️ THE SAMPLER DID NOT CHANGE. NEITHER COPY OF IT

`svo_sampler.cuh` and `render.cu`'s duplicate of `getVoxelDensityLOD()` are **byte for byte
what they were**, and that is the single most load-bearing fact of the shift. The function
already took everything it needs as arguments:

```
getVoxelDensityLOD(gx, gy, gz, pageTable, lodPool, gridX, gridY, gridZ, lodDim)
```

Hand it the cascade's own table, the cascade's own pool, the grid measured in **groups**, and
a `lodDim` of 32, and it resolves a coarse page correctly with no edit. `cx = gx / 32` is
then the group coordinate, the macro index it computes is the group index, and the pool
offset is `pageState * 32768`.

So the migration reduces, at every one of the eight launch sites, to **which four arguments
get passed** — which is `SvoManager::samplingFor(lod)`, one accessor:

```cpp
struct LodSampling { CUdeviceptr pageTable, pool; uint32_t gridX, gridY, gridZ, dim; bool coarse; };
```

⚠️ **AND IT ANSWERS THE LEGACY LAYOUT FOR A DORMANT CASCADE.** That is what made the
migration landable a piece at a time rather than in one pass: with the coarse pager off,
`samplingFor()` hands back the shared table, the parallel `m_lodPools[lod]` and
`SVO_LOD_DIM[lod]`, so every site is byte-identical to the code it replaced. §0.8.5's warning
that a half-migrated page table is the one state nothing can proceed from is answered not by
landing it all at once but by making "not migrated" a value the same code path returns.

**One accessor and not eight resolutions**, because a site that works out its own arguments
is a site that can disagree with the others — which `coarsePageSpace.h` opens by naming as
the worst failure this codebase has.

### 0.11.3 COARSE RESIDENCY — §0.10.6's GATE, AND IT IS THE SMALL HALF

`src/compute/svo/coarsePager.{h,cpp}`. §0.10.6 said `DensityArena` "keys by `macroIdx`, and a
coarse page is (cascade, groupIndex), which is a different index space". True, and the fix
needs **no change to the arena at all**: it maps a `uint32` to a slot and does not care what
the `uint32` means, so there is simply **one arena instance per coarse cascade**.

What the objective's framing hides is how much SMALLER the coarse path is. A coarse page is
CSG re-evaluated, so there is:

* no codec, no bitstream, no store
* no encode, and therefore no debounce and no two-hop readback
* no `WriteSource`, because no coarse write can ever be irreproducible
* **no eviction-eligibility question at all** — a coarse slot is always evictable

`makeResident()` is *acquire a slot → mark the displaced group COMPRESSED → zero the page →
launch the fill → point the table at it*. Against `DensityPager`'s encode state machine and
pinned staging buffers, it is a fraction of the code.

**VRAM, measured rather than argued.** LOD1 over the editor's grid is 40,960 groups = 1.28
GiB fully resident. The pool is 2,048 pages (64 MiB) and the run **settled at 725 resident =
22.7 MiB, with 0 evictions and 0 refusals**. LOD2: 5,120 groups, 1,024 pages, **156
resident**. Demand-based, never prefetched, and there is deliberately no "fill the LOD2 shell
at startup" pass — that is full residency wearing a different hat.

> ⚠️ **THE WORKING SET LOCK IS CONFIGURED OFF ON THESE ARENAS, AND THAT IS STATED RATHER THAN
> DEFAULTED.** The lock is fed by `noteVisible()` from the PageID readback, and nothing
> reports coarse GROUPS visible, so every slot would read as never-seen and the lock would be
> inert anyway. Setting `workingSetLockTicks = 0` says that, instead of leaving a protection
> that looks active and is not.

> ⚠️ **THE EVICTED GROUP IS MARKED COMPRESSED, NEVER EMPTY**, and the coarse table is
> INITIALISED to COMPRESSED. EMPTY means "there is nothing here and never was", which for a
> coarse group is always a lie — its density is the CSG stack over that volume and can be
> produced whenever anybody wants it. EMPTY would make the sampler answer air for a group
> that is merely not resident, which is a hole in the far field nothing ever asks to fill.

### 0.11.4 THE FILL — A PARAMETER BLOCK, AND ONE TRAP WITH A PLAUSIBLE WRONG ANSWER

§0.10.5 predicted this and it held: **no CUDA changed.** `CsgEvaluator::evaluateInto()` gained
a `CsgFillTarget { pool, pageDim, voxelStep, lod }`, defaulted to the fine cascade so every
pre-existing caller is unchanged, and the coarse fill is that struct.

Two things were NOT free and are worth having in one place:

1. **The query box needed a coarse twin.** `csgCoarseQueryBounds()`, beside
   `csgChunkQueryBounds()`. ⚠️ **The dilation scales with the cascade.** The Marching Cubes
   stencil is one voxel wide *in voxels*, so at LOD2 it is 4 m, and dilating a 128 m box by a
   1 m LOD0 voxel prunes the nodes the group's own seam is reconstructed from — a crack
   exactly on the group boundaries, 128 m apart, that reads as a mesher precision bug.
   `TheQueryDilationIsOneVoxelOfItsOwnCascade` fails against the fixed-dilation spelling.

2. **`isBaseOnly` had to be re-read, not re-used.** The evaluator skips a chunk whose program
   folded to base-only, on the grounds that "the chunk already holds what the program would
   write" — which is true of the fine path because the restore pass ran first. It sounds
   fatal for a coarse page nothing has restored. It is not: under the *absolute* expression
   `isBaseOnly` now means "nothing the tree produces reaches here", i.e. **air**, and the
   coarse page is zeroed before the fill. The skip is correct at both cascades and for the
   same reason. Worth checking rather than assuming — the opposite reading would have made
   every open-terrain coarse page empty.

**Invalidation is a generation, not a set.** `CoarsePager::setCsgTree()` is called beside
`RockModifierSystem::setCsgTree()` each frame; when `CsgTree::version()` moves, one counter is
bumped and every resident coarse page stops being believed. Pages are **not dropped** — their
residency and pins survive, only the claim that their contents are current is withdrawn — and
a stale page nobody looks at costs nothing, because a page is only re-filled when somebody
asks. Deriving it from the tree's own version means there is no edit path that can forget.

> ⚠️ **THE COARSE PAGER OWNS ITS OWN `CsgEvaluator` AND DOES NOT BORROW
> `RockModifierSystem`'s.** That is correctness, not layering. `CsgEvaluator` holds one device
> chunk list and one program blob and reuses them across a dispatch's groups — safe only
> because one stream serialises. The coarse fill runs on the BAKE's stream and the edit path
> on the main one, so sharing would have two callers interleaving inside the same scratch.
> The symptom is one chunk's shape appearing in another chunk, minutes later. What must be
> shared is the SCENE, and it is shared by being re-derived — three linear passes over tens
> of nodes, which is why the fine path already does it unconditionally every frame.

### 0.11.5 THE JOB'S UNIT BECAME A GROUP WITHOUT THE BOOKKEEPING LEAVING CHUNK SPACE

§0.10.6 expected item 8 to ripple through `expandHalo`, `acquireResidency`,
`VoxelMeshCache`'s records, `publish()` and `buildDrawLists()`. It did not, because of one
restatement:

> **"the unit at cascade *l* is a group" and "only a group's ANCHOR CHUNK owes cascade *l*"
> are the same statement**, and the second is expressible in the data structures that already
> exist.

So `m_dirty`, `m_generation` and the cache's records stay keyed by **macro index** throughout,
and a group is named by the chunk at its minimum corner. `JobChunk` gained a second identity —
`unitIdx`/`ux,uy,uz`, the cascade's own space — and only the kernel arguments and the
residency pager read it.

⚠️ **THE TWO IDENTITIES ARE BOTH A `uint32` AND A COORDINATE TRIPLE AND THE COMPILER CANNOT
TELL THEM APART.** Handing a kernel the anchor's `cx` at a coarse cascade multiplies
`group * span` by 32 and puts the page `span` times too far out — LOD2 group 0 right, group 1
three pages away, error growing with distance, reading exactly like a broken LOD transition.
The same trap `coarseFillFor()` was written to close, arriving by a second route.

Three places where the group reading is not the obvious one:

* **The halo.** Mapping each of the eight halo CHUNKS to its group is wrong: a group whose
  mesh reads *across into* the edited group is not itself touched, so it is missed and the far
  field keeps a stale band along every group seam — 4 m wide at LOD2. The right form is the
  edited chunk's group and one step negative **in groups**.
* **The residency set.** Same correction in the forward direction, and the same 64 m seam if
  it is chunk neighbours that get pinned.
* **`releasePins()` needed the LOD.** The stored indices are group indices at a coarse
  cascade, and decoding one over the chunk grid unpins a stranger (freeing a slot a live job
  is reading) *and* leaks the real pin. Neither fails an assert.

**One bug found by writing this, in the Cubes scratch.** `dShellMarks` was laid out from the
static `SVO_LOD_DIM` table, so a coarse cascade's region was 16² or 8² columns where a uniform
page needs 32². A launch sized for the page would have written 1,024 columns into a 256-column
region and run into the next cascade's marks; one sized for the region would have marked a
corner of the group. Now 32² at every cascade — 12 KiB per chunk of a job against 5.25 KiB,
against a slot that is already ~450 KiB.

### 0.11.6 ⚠️ THE DRAW SIDE WAS THE REAL WORK, AND IT IS ON NOBODY'S LIST

§0.8.5, §0.9.9 and §0.10.6 all list `buildDrawLists()` as one consumer among nine. It is the
only part of the migration that needed a **new algorithm**, and the reason is that a block
stopped being one-to-one with a chunk.

The old rule — every record picks one cascade by its own distance and draws its own block —
fails in **both** directions at once once a LOD1 block covers 8 chunks and a LOD2 block 64:

| | what happens |
|---|---|
| **HOLES** | an anchor near enough to want LOD0 draws its LOD0 block, so its group's LOD1 block is never issued — and the other seven members have no LOD1 block of their own to fall back to. Seven eighths of a group drawing nothing. |
| **DOUBLES** | an anchor far enough to want LOD1 draws the group block over all eight, while a nearer member draws its own LOD0 block on top. Two Marching Cubes runs over one volume at two scales — z-fighting across every surface in the overlap. |

Neither is a crash, a refusal, or visible in a vertex count.

**The fix is a region descent, coarsest first**: a group draws at cascade *l* exactly when
nothing inside it both *wants* a finer cascade and *has a block* there; otherwise the region
subdivides. That is a partition by construction — every chunk's volume covered exactly once —
which is the property the per-chunk rule got for free by having one block per chunk. Three
passes over the records, so it is O(records) and not O(groups × members).

> ⚠️ **THE OBVIOUS SAFETY CHECK IS THE CATCH-22 OF §0.7.1 REOPENING, AND IT WAS WRITTEN AND
> REMOVED.** "Only let cascade *l* cover a record whose band asks for *l*" reads like the
> missing guard against drawing far-field geometry under the camera. Coarse-first baking means
> the LOD2 shell lands FIRST, so for the opening seconds of every scene each near chunk is
> exactly the case such a test rejects: it wants LOD0 and has only its group's LOD2 block.
> Refusing to draw it leaves a hole → no pixel → no PageID sample → the arena ranks it coldest.
> That is §0.7.1's loop, arriving on the draw side. **The bands govern through AVAILABILITY
> instead**, which is also the per-chunk path's "coarsen until something is cached" fallback
> restated as a property of the region. Two tests fail against the band-test spelling.

> ⚠️ **THE CROSS-FADE IS OFF UNDER THIS PATH AND THAT IS A DECISION, NOT AN OMISSION.** The
> dither pairs two draws of ONE VOLUME on complementary halves of a Bayer threshold. A chunk's
> coarse partner is now its GROUP's block, covering up to 64 chunks — so fading one member
> against it would issue the group's whole geometry once per fading member, and the members
> that are not fading would be overdrawn rather than paired. Making it work needs the coarse
> draw clipped to the fine chunk's volume, which nothing in the shader can express. **A hard
> switch pops; a wrong fade is z-fighting or a hole.** This is the one visible feature the
> migration costs, and it is the first thing to look at if the far field reads as poppy.

### 0.11.7 THE PAGEID ENTRY IS NOW A PAGE, AND ITEM 9 WAS MOSTLY NOT THERE

**There is no frustum culling on the cached mesh path** — one `ExecuteIndirect` per LOD over
the whole pool, with `design.md §1.5` deferring per-chunk culling to a GPU pass that does not
exist. So item 9's "frustum culling must respect the 64 m and 128 m volumes" had nothing to
correct. What *is* position-dependent is the band selection (§0.11.6) and the PageID bands.

The feedback shader now emits a **group index** at a coarse cascade, because "chunk 4,102
wants LOD2" names an index that cascade's table does not have. Carried on
`VoxelWorldData::coarseCascadeMask`, which takes one of the two reserved pad words so nothing
above it moves and both existing `offsetof` asserts still stand.

⚠️ **AND THE HOST HAD TO STOP CONSUMING THOSE ENTRIES.** `DensityPager::notePageVisibility()`
fed every entry to the fine arena with a note saying the cascade was "recorded and not yet
acted on" — true while one page served all three cascades. It is now **actively wrong**: a
group index is indistinguishable from a macro index, so group 5 of LOD2 would refresh CHUNK 5,
holding a chunk on the other side of the world resident because something far away was on
screen. Restricted to cascade 0, which loses no signal — a pixel drawn coarse comes from a
coarse page and needs no fine density at all.

### 0.11.8 What this shift did NOT do

* **The picture is still unverified.** Nothing in the suite renders (§0.4.1's caveat,
  unchanged). What is asserted is the draw LIST — that a group block is issued once, that a
  subdivided group issues none, and that a coarse block on a non-anchor is unreachable. **If
  the picture is wrong and those pass, the bug is in the pass, not in the selection.** Total
  drawn vertices moved +1% across the A/B (2,407,086 → 2,432,142), which is consistent with
  the same surface at a slightly different cascade assignment and is *not* proof of coverage.
* **`enforceBudget()` uses the ANCHOR's distance for a group's coarse block**, which is up to
  48 m off at LOD2 against ring radii in the hundreds. Noise, and it is still called by
  nothing (§0.8.6), so it was left alone rather than restructured.
* **`m_lodPools[1]` and `[2]` are still allocated and still written** by `regenerateMips()` on
  every fine fault-in, and with the coarse cascades on **nothing reads them**. That is two
  redundant mip launches per fault-in and ~4.5 KiB of pool per page. Removing it is a real win
  and touches `RockModifierSystem`; deliberately not smuggled into this shift.
* **The camera never moved.** Every measurement here is a stationary camera, so the coarse
  arenas were never under eviction pressure (`evictions 0`, `full 0`) — the demand-based
  residency is proven to SETTLE and is not proven to CHURN gracefully. §0.10.6's "fly the
  camera" item is now doubly owed.

### New tests this shift (1 new ctest entry, +13 cases)

```
CoarseDraw       device-free  NEW ENTRY. 8 cases over a hand-built record table: a group
                              block issued ONCE for its whole group; 64 records sharing a
                              LOD2 block issuing one draw; a group with a finer member
                              SUBDIVIDED rather than overdrawn; a member that wants finer
                              but cannot BE finer not forcing subdivision; the near region
                              drawing its coarse block until a finer one exists (the
                              catch-22 guard); a coarse block on a NON-anchor being
                              unreachable; the ragged final group still drawing; and the
                              dormant path still choosing per chunk
CoarsePageSpace  device-free  +5: the coarse query box IS the chunk query box at LOD0; it
                              starts where coarseFillFor() does, over every group of every
                              cascade; the dilation is one voxel OF ITS OWN CASCADE (and
                              LOD2's is 4x LOD0's); a group's box contains every chunk it
                              covers, on a 9x5x9 grid ragged on all three axes
```

> **Verified against a broken implementation**, per §4a's lesson: spelling `canBeFiner` as an
> unconditional `true` — the natural simplification — fails
> `AMemberThatWantsFinerButHasNoFineBlockDoesNotSubdivide` **and**
> `ANearRegionDrawsItsCoarseBlockUntilAFinerOneExists`, and passes the other six. The band-test
> spelling of the descent fails the same two.

### Files touched this shift

```
src/compute/svo/svoManager.{h,cpp}         coarse tables + pools per cascade, samplingFor(),
                                           reserve/set/markCompressed/flush, clearAll's half
src/compute/svo/coarsePager.{h,cpp}        NEW -- residency + fill, one arena per cascade
src/compute/svo/csgEvaluator.{h,cpp}       CsgFillTarget; the pool/dim/step/lod substitution
src/compute/svo/csgCompiler.{h,cpp}        csgCoarseQueryBounds -- cascade-scaled dilation
src/compute/svo/voxelBakePipeline.{h,cpp}  group units, the group halo, coarse residency,
                                           per-cascade sampling, the 32^2 shell scratch
src/compute/svo/meshBuilder.{h,cpp}        generateMeshAsync takes LodSampling, not (svo,lod)
src/compute/svo/voxelMeshCache.{h,cpp}     CoarseDrawGrid + the region descent
src/compute/svo/voxelRenderManager.{h,cpp} the coarse grid into buildDrawLists; the mask
                                           published with the PageID bands
src/compute/svo/densityPager.{h,cpp}       setCoarseKeyed; coarse entries no longer consumed
src/compute/simulationEngine.{h,cpp}       owns the CoarsePager; tick, wipe, teardown order
src/core/engineConfig.{h,cpp}              coarsePagesLod1/2, clamped, loaded and saved
src/core/renderContracts.h                 coarseCascadeMask in a reserved pad word
src/shaders/common.hlsli                   ...and its cbuffer half
src/shaders/pageid_feedback.hlsl           a coarse entry names a GROUP
src/renderer/passes/pageIdFeedbackPass.cpp the mask, from the bands
src/editor/editorVoxelWorld.cpp            brings the cascades up; the coarse tree; the
                                           Coarse L1/L2 heartbeat
tests/suites/test_coarse_draw.cpp          NEW
tests/suites/test_coarse_page_space.cpp    the query-bounds half
CMakeLists.txt, cmake/ProjectSources.cmake registrations + the CoarseDraw entry
```

**Committed as `f5e444d`** (by the developer, mid-shift — see §0.11.0 about its message).

### ⚠️ Do this first next shift

1. **Look at it.** The migration's draw-list invariants are unit-tested and the PICTURE has
   never been seen. Load `Untitled.scene` in Mesh mode and walk from the near field to the far
   one: what to watch for is a seam on 64 m and 128 m boundaries (the coarse halo or the query
   dilation), and geometry doubling as a group hands over (the descent).
2. **Fly the camera** — now owed twice over. It is §0.10.1's unexercised deferred-announcement
   path AND the only way to put the coarse arenas under eviction pressure. `evictions 0` and
   `full 0` in every run so far means the residency policy has settled but never churned.
3. **Delete the LOD1/LOD2 mip pools' remaining work** (§0.11.8). With the cascades on nothing
   reads them and `regenerateMips()` still runs two launches per fault-in.
4. **Drive the live rebuild through the UI.** Flagged by shift 12; still not done by 13–19,
   and not by 20.
5. **The cross-fade at coarse cascades** (§0.11.6) — the one visible thing the migration cost.

---

## 0.12 Completed in shift 21 — THE L2 WARM CACHE, AND THE POPULATION THAT NEVER REACHED IT

One objective: prove the L1 → L2 → L1 eviction and recovery pipeline. It is proved, and the
first thing to record is that **most of the pipeline the brief describes was already built and
already green** — for a population of chunks that is not the one the brief is about.

### 0.12.0 ⚠️ OBJECTIVES 2 AND 3 EXISTED SINCE SHIFT 16. THE GAP WAS *WHICH CHUNKS* USED THEM

`DensityPager` has encoded evicted density on the GPU and decoded it back on demand since
shift 16, and `DensityPagerTest.DensitySurvivesBeingPagedOutAndBackIn` has asserted the round
trip byte-for-byte since then. There was no missing hook in the eviction logic and no missing
decompressor call. What there was:

| the brief's objective | what was already there |
|---|---|
| 2. hook eviction, compress the victim | `beginEncodeAsync` → `VoxelEncoder` → `IBitstreamStore::put`, two-hop pipelined readback, one encode in flight (design.md R4) |
| 3. check L2 before regenerating | `decodeInto()` runs **before** the regenerator in `makeResident()`, and returns `Decoded` |
| 4. a forced-eviction byte-exact test | for a **sculpted** chunk, since shift 16 |

⚠️ **AND THE REASON IT LOOKED ABSENT IS THAT §0.4.2 DELIBERATELY EXCLUDED THE WORLD FROM IT.**
`collectEncodeCandidates()` refused unedited chunks outright, so procedural density — which is
nearly all of the world — was never encoded, never stored, and on eviction was **discarded**.
That decision is still correct about what it was about: those bytes must never reach the save
file, because the scene describes them exactly and storing them would grow the save with how
far the user flew.

It is silent about what a fault-in *costs*, and there the order reverses:

```
re-acquire a procedural chunk  ->  csg_eval_chunk_kernel over 32^3   (the regenerator)
re-acquire a stored chunk      ->  the 4x4x4 decompressor
```

So the shift's actual work was not a compression path. It was **giving procedural density a
place to live that is a cache rather than a record** — bounded, RAM-only, never written to
disk, and free to forget anything, because a forgotten chunk falls back to exactly the
re-evaluation that would have happened anyway.

### 0.12.1 WHAT WAS BUILT

* **`BitstreamArena`** (`src/compute/svo/bitstreamArena.h/.cpp`, device-free) — the L2 tier.
  Nine size classes, 512 B to 128 KiB, blocks carved from segments held through `unique_ptr`
  so growing the segment list never moves a live block. Allocation is a free-list pop, release
  is a push, and **there is no fragmentation to compact** because blocks within a class are
  interchangeable. Same shape as `MeshBlockAllocator`'s classes, which §0.10.4 measured at
  1.09× against a perfect allocator.
* **`BitstreamClass`** on the `IBitstreamStore` seam — `Warm` (may be forgotten) or `Durable`
  (never). Added as a **defaulted** fourth-argument `put()`, so `HostBitstreamStore` and
  `WaterfallBitstreamStore` are byte-for-byte unchanged and keep everything, which is safe and
  costs bytes.
* **`DensityArenaConfig::bankProceduralBitstreams`** — makes cold procedural slots encode
  candidates. **The whole of the L1 → L2 direction is this one flag**; the encoder, the
  eviction path and the page-table transition needed no edits at all.
* **The routing**, one line in `pollEncode()`: `m_arena.isEdited()` decides Durable vs Warm.
  It is one line because the question was already answered — `edited` has decided since shift
  18 whether a chunk is worth *storing*, and it turns out to be the same question as whether
  the store may *forget* it.
* **`TieredBitstreamStore`** — the routing, and §0.12.9 is why it turned out to be required
  rather than tidy.
* **`DensityPagerStats::warmBanked`**, and **24 new tests** (12 + 7 device-free, 5 CUDA) in a
  new `BitstreamL2` ctest entry.

### 0.12.2 ⚠️ COMPRESSING THE VICTIM *AT EVICTION TIME* CANNOT WORK, AND THAT SHAPES EVERYTHING

The brief says "when a slot is chosen as a victim, dispatch a compression kernel". A victim is
chosen inside `DensityArena::acquire()`, at the instant some other chunk needs that slot, and
the page is memset and refilled on the same stream immediately afterwards. Encoding there
would have to be **synchronous**, because the bytes must land before the page is overwritten —
and `VoxelEncoder` is neither reentrant nor synchronous (one bitstream buffer, one scratch set,
a two-hop readback). That puts the pipeline's most expensive stage on the *fault-in* path, to
buy a saving that is only ever collected later, and §0.9.10 already measured what a stall
there does: `build 25855 us` against `dispatch 5 us`.

**So banking happens BEFORE the eviction, not during it.** The background encoder — one chunk
a tick, exactly as it already ran — works on cold procedural slots *while they are still
resident*. By the time such a slot is taken, its bytes are already in L2 and **the slot is
CLEAN**, which is a state the existing eviction path handles perfectly without knowing any of
this exists: clean victim → `markPageCompressed` → next `makeResident` finds a bitstream →
`Decoded`.

That is why this is a *candidate policy* and not a hook in `acquire()`, and it is why the L1
→ L2 direction cost one config flag instead of a new state machine.

### 0.12.3 ⚠️ THE REGENERATOR GAP — WITHOUT THIS THE CACHE STAYS EMPTY FOREVER

The one non-obvious defect, and it would have shipped as "the feature works and buys nothing".

`makeResident()` calls the regenerator and **never marks the chunk written**. So a page filled
from the CSG stack is *clean* by the arena's reckoning. The arena reads clean as "this slot's
density is in the store" — the eviction path's own comment says so — and for a regenerated page
that is **false**: it was rebuilt from the scene and there are no bytes anywhere.

Benign while procedural chunks were only ever discarded, because the answer on the way back in
was a re-evaluation either way. Not benign with an L2 to bank into:

> a chunk that arrives by the regenerator is never dirty → never a candidate → never banked.

And that is *precisely the population the cache exists for*. The bake stamps CSG and calls
`markWritten(Procedural)` (`rockModifierSystem.cpp:1060`, `voxelStreamer.cpp:693`), so the
first pass through a region banks fine — but after the first eviction, every subsequent
fault-in goes through the regenerator, and would have re-run the CSG forever with the cache
sitting empty behind it. The fix is three lines: a successful regeneration marks the chunk
written as `Procedural`.

⚠️ **GATED ON THE CACHE FLAG, AND NOT BECAUSE IT WOULD BE WRONG OTHERWISE.** It would be
strictly *more* truthful with the cache off too, and it would sharpen
`findEvictionVictim()`'s cost tie-break, which currently reads a regenerated slot as
bitstream-backed and prefers evicting it on the strength of a decode that is not available.
That is a real improvement and it is deliberately **not** this shift's: it moves `dirtySlots`,
`uneditedDiscards` and the victim choice in a build where nothing else changed, and those are
the numbers every measurement in §0.9 and §0.11 was taken against.

### 0.12.4 THE PROOF, AND WHY A STATUS ENUM WAS NOT ENOUGH FOR IT

`ForcedEvictionTest.AProceduralChunkRoundTripsThroughL2ByteForByte` — generate in L1 through
the "CSG", bank to L2 with the GPU encoder, force the eviction with **real memory pressure**
(a two-slot arena and two more chunks; there is no test-only eviction hook, deliberately),
then demand it back.

⚠️ **THE REGENERATOR IS POISONED BEFORE THE RECOVERY.** Asserting `ResidencyStatus::Decoded`
proves which *branch* ran, which is not the same as proving the bytes came out of the
decompressor — a decode into a page some earlier pass already filled correctly passes that
assertion without meaning it. So from the eviction onwards the fixture's CSG path writes
`0x5A` everywhere, and the byte-for-byte comparison against the original is a comparison
against **two live candidates**. Equality can be reached exactly one way.

And `WithoutTheCacheTheSameChunkIsRebuiltInstead` runs the identical sequence with the flag
off and asserts the poison **does** appear — which is what says the poison is reachable and the
proof above is not vacuous. Without that control the headline test would pass just as happily
against a build where the poison never lands.

Three more: a dropped warm entry falls back to the CSG path *with the right density*
(the property that buys the right to bound the cache); a sculpted chunk in the same arena
stays `Durable` and survives 300 warm strangers arriving into a one-segment budget; and
`flushAllDirty()` — the save — still writes **nothing** with two banked procedural chunks
resident, which is §0.4.2's guarantee intact.

### 0.12.5 THE NUMBERS

```
chunk 0: 32768 B of density -> 1970 B container (6.01%), occupying a 2048 B block
```

Printed by the deliverable test rather than asserted as a bound nobody chose. **16.6×**, and
the size-class overhead on this chunk is **1.04×** (2048/1970) — comparable to the geometry
pool's measured 1.09×. Against the default 64 MiB budget that is on the order of **32,000
banked chunks**, versus 8,192 L1 slots; a chunk landing just past a class boundary pays up to
2× instead, which is why `storedBytes` and `heldBytes` are both reported and neither is
described in a comment as small.

Eviction priority, measured by the device-free half: 200 warm entries into a 128-block budget
leave exactly 128 held, `warmEvictions > 0`, `budgetOverruns == 0`, coldest gone and newest
kept. 200 **durable** entries into a 64-block budget leave all 200 held, `warmEvictions == 0`
and `budgetOverruns > 0` — the pool grows past its own budget rather than drop save-format
bytes, and says so in a counter. Same polarity as the arena's one rule, one tier down.

### 0.12.6 THE POLICY DEFAULT, AND WHAT IT DEPENDS ON

`DensityArenaConfig::bankProceduralBitstreams` defaults to **false** — the class-level default
is still the conservative one, so every fixture and any other consumer gets the pre-shift-21
behaviour byte for byte. `SimulationEngine::initializeSvo()` turns it **on** for the engine
(§0.12.10 is what that measured).

⚠️ **THE FLAG IS SET AFTER THE CACHE IS BUILT, ON PURPOSE, AND THAT ORDER IS THE SAFETY
PROPERTY.** Banking into a store that keeps everything — the pager's own `HostBitstreamStore` —
is unbounded host RAM proportional to how far the camera flew, which is *strictly worse* than
the discard it replaces. The arena config is fixed at `initialize()`, so a cache built
afterwards and found wanting could not retract the permission. Built first, the permission
cannot outlive the thing that justifies it. Same one-decision-one-call discipline as
`setRegenerator()`.

The economic premise remains:

> a 4×4×4 decode is cheaper than `csg_eval_chunk_kernel` over 32³

**Still not verified, and §0.12.10 explains why it could not be from these runs: the decode path
was reached 7 times.** The cost is certain and lands on the stage §0.9.2 identified as the choke.
The deciding figure is `decodes` against `regenerations`, and `warmBanked` climbing while
`regenerations` does not fall is a cache paying for entries nothing asks for again — which is
exactly what was observed.

**Two known costs, both bounded, neither measured in the editor:**

1. **An encoding slot is not evictable** (`Slot::evictable()` requires `Resident`), so banking
   holds one slot out of eviction while its encode is in flight — 1 of 8,192, and it cannot
   livelock: `NonBlocking` callers get `ArenaFull` and retry, `flushDirtyForSpace` drives the
   encode to completion. In the two-slot test arenas it is 1 of 2, which is why those tests
   pump encodes to quiescence before applying pressure.
2. **Retained free blocks.** A released block returns to its class's free list, not the heap,
   so an idle class keeps its segments — bounded by `9 × segmentBytes` = 2.25 MiB at the
   default, and visible as `pooledBytes` against `heldBytes`.

### 0.12.7 ⚠️ AND THE SAVE MUST NOT QUEUE BEHIND THE CACHE

With the flag on, the candidate set gains every cold procedural slot in the arena — in a world
nobody has sculpted, all of them — while `maxEncodesPerTick` stays 1 because the encoder is not
reentrant. A single unordered pass would then let the **one** chunk holding the only copy of a
brush stroke wait behind an arbitrary number of cache fills, for as long as the arena keeps
finding procedural work.

`collectEncodeCandidates()` is therefore **two passes, edited first**. Order *within* a pass is
arbitrary and always was (the index is swap-erased); order *between* them is a data-safety
property, and `DensityArenaTest.AnEditedChunksEncodeOutranksBankingTheCache` asserts both
halves — the stroke goes first, and the backlog gets its turn once the stroke is clean, because
a deferral that never expires is an exclusion.

Also factored out: the encode index's membership predicate, which was spelled at two mutation
sites. Survivable while it was a fixed three-way test; not now that it reads a config flag, so
it is `DensityArena::owesEncode()` in one place.

### 0.12.9 ⚠️ THE PAGER HAS ONE STORE SLOT, AND THE SAVE FORMAT IS ALREADY IN IT

Found while writing this section up, and it invalidates the obvious way to deploy the tier.
`DensityPager` holds exactly one `IBitstreamStore*`, and `EditorVoxelWorld::bringUpWaterfall()`
(`editorVoxelWorld.cpp:719`) installs `WaterfallBitstreamStore` into it **whenever packet
streaming is on**. So "install a `BitstreamArena` and measure" would not have added a tier —
it would have **displaced the save format**, and `DensityPager::setStore()`'s own contract says
nothing is migrated and whatever the old store held is orphaned. Every sculpted chunk of the
session, silently.

Hence `TieredBitstreamStore`: `put()` dispatches on `BitstreamClass`, `get()` reads **durable
first**. Two things about it are less obvious than the routing:

* **The read order is about STALENESS, and the sequence that produces it is ordinary.** The bake
  banks a region; the user then sculpts one of its chunks. The warm copy is now *the density
  from before the stroke* — a perfectly valid container holding the wrong answer, which is the
  worst kind of wrong. Reading warm first would hand it back and the stroke would vanish on the
  next fault-in with nothing reporting an error.
* **A durable put also ERASES the warm copy**, so the stale container does not exist to be
  found rather than existing and being outranked. That is why the warm side is typed as a
  concrete `BitstreamArena*` while the durable side is the interface: forgetting is not
  something `IBitstreamStore` can do, deliberately, so the tier that CAN forget is named by the
  type that can.

It owns neither tier. The waterfall store's teardown order is documented at
`editorVoxelWorld.cpp:756` — the pager's pointer is detached *before* the RAM tier it pins
into — and reproducing that discipline in a second place is a second place to get it wrong.

**Still not installed anywhere.** The class exists and is tested; nothing constructs it in the
editor, because doing so is the engine wiring this shift was told not to touch.

### 0.12.10 ⚠️ WIRED, RUN, AND MEASURED NOT TO PAY — 7 DECODES OUT OF 7,669

The tier is installed in the engine and the editor, banking is on, and it was run headless on
`Untitled.scene` for 900 frames. **The verdict is negative and the reason is not a defect.**

**At the shipped 8,192 slots, that scene never evicts once:**

```
Arena: 3264/8192 slots used | refusals 0 | victim search 0.0 slots avg over 0 searches
L2 recovery: 0 decoded vs 3264 re-evaluated -- 0.0% | 413 banked, 0 discarded
L2 cache: 413 entries | 113 B avg per entry of 32768 B of density | pooled 1.00 MiB of 64 MiB
```

The working set is 3,264 chunks and the arena holds 8,192, so `findEvictionVictim()` is not
called at all — 900 frames, zero searches. Anybody looking for L2 recovery here is watching a
code path that is not running. Note the entry size: **113 bytes.** The cache is full of air.

**A/B with a 512-slot arena, same scene, same 900 frames, one build apart:**

| | banking OFF | banking ON |
|---|---|---|
| decoded / re-evaluated | 0 / 8,320 | **7 / 7,662** |
| banked | 0 | 354 |
| discarded | 2,264 | **7,144** |
| dirty slots | **0** | 164–265 |
| victim search | 9.7 slots avg over 7,816 | **26.8 slots avg over 7,165** |
| frame time | 20.00 ms | 20.00 ms |

⚠️ **THE PREMISE WAS NOT REFUTED. IT WAS NEVER REACHED.** Eviction runs at thousands of chunks
a second during the bake storm; banking runs at **one encode per tick**, because `VoxelEncoder`
is not reentrant (design.md R4) and `maxEncodesPerTick` is 1 for that reason. So 7,144 victims
were taken before the background encoder could get to them, and the 354 it did bank are the
slots that sat resident longest — the coldest, which by construction are what nothing asks for
again. §0.12.2's "bank ahead of eviction" is the right shape and it is **two orders of magnitude
too slow** to fill a cache against a bake storm.

**Three further readings, and two of them are costs of this shift:**

* **The victim search got 2.8× dearer** (9.7 → 26.8 slots), same slot count and scene, so it is
  attributable. Banking leaves slots dirty for longer, and `findEvictionVictim()`'s cost
  tie-break scans up to `kTieBreakScanLimit` further looking for a clean victim. Bounded, and
  real. Nowhere near §0.9.1's 1.2-slot figure, which was measured at 8,192 slots.
* **The discard jump (2,264 → 7,144) is mostly §0.12.3 TELLING THE TRUTH.** Look at the dirty
  count: with banking off it is **0**, so the arena believed all 512 slots were bitstream-backed
  when not one of them was. Those evictions were "clean" and uncounted while genuinely throwing
  density away. This is the accuracy improvement §0.12.3 deliberately gated, seen unmasked — and
  it means the pre-shift-21 `discards` figure understates real discarding by roughly 3×.
* **Frame time is 20.00 ms in both arms, and that proves nothing.** §0.9.10's per-tick CPU budget
  clamps it there by construction, so it cannot detect the added encoder load. The bake still
  drained to `dirty 0` with `baked L0/L1/L2 2622/506/81`, so nothing was starved.

**And one metric was removed for lying.** The heartbeat first reported an aggregate compression
ratio, `entries * 32768 / storedBytes`. It read **290× and climbing** on the run whose cache was
doing nothing whatsoever — because the world is mostly air, air encodes to ~113 bytes, and the
figure therefore *improves the more useless work is done*. Replaced by **average bytes per
entry**, which has no such property: ~113 B says the cache is holding air, ~2 KB says terrain.
A metric that flatters itself in exactly the failure case it should expose is worse than none.

### 0.12.11 THE WIRING, AND THE BUG FOUND WHILE DOING IT

`SimulationEngine` owns both tiers, because the pager's one slot is its to fill (§0.12.9):

* the `BitstreamArena` is built **before** `bankProceduralBitstreams` is set — see §0.12.6;
* `m_pagerOwnedStore` captures the pager's own `HostBitstreamStore` before the tiered store
  displaces it, as the durable tier's fallback;
* **`setDensityBitstreamStore()` now sets the DURABLE TIER, not the whole slot.** Its contract
  changed and the header says so. `nullptr` restores the pager's own store instead of emptying
  the slot, and the warm tier stays attached — without which `shutdownWaterfall()`'s detach
  would drop the cache while banking was still on, sending every later procedural encode into
  the unbounded host store;
* teardown drops the store **after** the pager, because `DensityPager::destroy()` drives the
  in-flight encode to completion and therefore *writes through the store during teardown*.

⚠️ **AND `clearVoxelWorld()` HAD TO CLEAR THE WARM TIER — THIS WAS A REAL BUG, NOT A TIDY-UP.**
It resets the arena's residency because every macro index it holds has stopped meaning anything;
warm entries are keyed by *the same macro index* and a wipe falsifies them just as completely.
Left in place, chunk 4,102 of the new world faults in and is handed **the old world's chunk
4,102** — a valid container, decoded perfectly, into the wrong cell. That is the failure
`packetDecodePlan.h` calls the silent one. The **warm tier only**: durable bytes are somebody's
save file and a wipe of the voxel pools has no business touching them.

### 0.12.8 Files

| file | what |
|---|---|
| `src/compute/svo/bitstreamArena.h/.cpp` | **new.** The L2 tier: pooled, budgeted, forgettable |
| `src/compute/svo/tieredBitstreamStore.h/.cpp` | **new.** The routing — §0.12.9. Not installed anywhere |
| `src/compute/svo/bitstreamStore.h` | `BitstreamClass`, and the defaulted four-arg `put()` |
| `src/compute/svo/densityArena.h/.cpp` | `bankProceduralBitstreams`, `owesEncode()`, two-pass candidates |
| `src/compute/svo/densityPager.h/.cpp` | class routing in `pollEncode()`, the regenerator gap, `warmBanked` |
| `src/compute/simulationEngine.h/.cpp` | owns both tiers, turns banking on, clears the warm tier on a wipe — §0.12.11 |
| `src/editor/editorVoxelWorld.cpp` | the L2 heartbeat, and two comments whose semantics §0.12.11 changed |
| `tests/suites/test_bitstream_l2.cpp` | **new.** 19 device-free + 5 CUDA |
| `tests/suites/test_density_arena.cpp` | +2: the candidate policy and its priority |
| `CMakeLists.txt`, `cmake/ProjectSources.cmake` | the `BitstreamL2` entry, all three fixtures named per §0.5.5 |

**Build:** clean, zero `/W4` warnings (verified by forcing all five changed TUs to recompile).
**Tests:** **37/37** ctest entries pass — the 36 inherited, unchanged, plus `BitstreamL2`.
**Uncommitted.** Nothing is committed; the tree also still carries §0.11's two uncommitted
items and the modified `assets/scenes/Untitled.scene`.

### ⚠️ Do this first next shift

**The measurement that used to be item 1 is done — §0.12.10. It came back negative, so the
decision now is whether to fix the banking RATE or delete the flag.** In order:

1. **Bank under PRESSURE, not continuously.** The cheapest change and the one §0.12.10 points
   straight at. Right now every cold procedural slot is a candidate forever, so at 8,192 slots
   the encoder grinds through 2,971 dirty slots that *cannot* be evicted (the arena is half
   empty) while at 512 slots it cannot keep up at all. Gating candidacy on the arena being near
   full spends the encoder only when an eviction is actually coming. ⚠️ It does not fix the
   throughput mismatch, it only stops paying when there is nothing to win.
2. **Then batch the encodes, which is the actual fix and is not a tuning change.**
   `maxEncodesPerTick` is 1 because `VoxelEncoder` has one bitstream buffer and one scratch set
   (design.md R4). `densityPager.h`'s own header already names the answer — "the right
   granularity is the PACKET: 64 chunks, one container" — and says it needs the arena to hold a
   packet's worth of chunks and the debounce to be per-packet. Until that exists, banking cannot
   outrun a bake storm and §0.12.10's 0.09% is the ceiling, not the floor.
3. **Or delete the flag.** A defensible outcome: the tier costs an encode per entry and a 2.8×
   victim search (§0.12.10) and returned 7 decodes. `BitstreamArena`, `TieredBitstreamStore` and
   the class routing are worth keeping regardless — the *save* path uses the routing, and §0.12.3
   and §0.12.11 are bug fixes independent of the policy.
4. **Fly the camera** — the same item §0.11 asked for, now owed a third time, and now with a
   second reason: a stationary camera never revisits a region, which is the only case a warm
   cache can win. Every §0.12.10 number is a bake storm, not a revisit.
5. **The DDC still comes after this, not before.** A transient disk cache under a warm cache
   whose measured hit rate is 0.09% is a third tier under a second one that is not yet earning.
6. **Decide on `Untitled.scene`'s deleted `Sphere`** (see the header). Either commit it and
   re-baseline §0.8–§0.12's numbers against it, or revert it. Leaving it dirty is what makes
   every A/B in this document quietly non-reproducible.
7. Everything in §0.11's list is still open, item by item.

---

## 0.13 Completed in shift 22 — THE HYBRID, AND THE BATCH THAT MADE IT AFFORDABLE

Four objectives, and the first one is a deletion. §0.12.10 measured shift 21's warm cache
returning **7 decodes out of 7,669 recoveries** and this shift did not try to make that
number better — it concluded the cache was aimed at the wrong population and re-aimed it.

### 0.13.0 ⚠️ THE FLAG IS GONE, AND THAT IS THE HEADLINE RATHER THAN A TIDY-UP

`DensityArenaConfig::bankProceduralBitstreams` does not exist any more. The engine no
longer has a configuration in which procedural density is compressed, because the question
it was a flag for turned out not to be a question:

```
live CSG        DISCARDED on eviction. One csg_eval_chunk_kernel to get back, which
                §0.12.10 measured beating the codec. No encode, no L2, no bytes.
voxelized/edit  BANKED, always. Nothing can rebuild it, so the codec is not an
                optimisation for it -- it is the only thing holding the data.
```

`owesEncode()` is now `dirty && irreproducible()` and reads no config at all. The two
halves are no longer the same question with a knob between them, so there is no knob.

⚠️ **MEASURED, ON THE SHIPPING SCENE.** 900 headless frames on `Untitled.scene`:

| | shift 21 (banking on) | shift 22 |
|---|---|---|
| L2 entries | 413 | **0** |
| chunks banked | 354 | **0** |
| encoder | busy every tick | **completely idle** |
| re-evaluated | 3,264 | 3,264 |

The encoder — §0.9.2's measured choke, the pipeline's most expensive stage — does no work
at all in a world nobody has voxelized. That is the paradigm shift as a number.

### 0.13.1 THE SECTOR: ONE ENCODE CARRIES 64 CHUNKS

§0.12.10's item 2 said the actual fix was batching and "is not a tuning change".
`maxEncodesPerTick` is still 1 and still cannot be raised — `VoxelEncoder` has one bitstream
buffer and one scratch set (design.md R4). What changed is what one encode CARRIES.

* **`sectorSpace.h/.cpp`** — the 4x4x4 unit, one `SectorSpace` per cascade over THAT
  cascade's page grid (chunks at LOD0, `coarseGridFor()` groups at LOD1/2), plus the packed
  key. Device-free.
* **`sectorBitstreamStore.h/.cpp`** — L2's schema over `BitstreamArena`'s pool: one entry
  per (cascade, sector), spliced by `mergeContainers()` so a partial sector accumulates
  rather than replacing. Device-free.
* **`sectorCodec.h/.cpp`** — the device half. `SectorEncoder` gathers 64 pages into a 2 MiB
  contiguous scratch and encodes them as one container; `SectorDecoder` scatters one
  container into 64 pages in one launch.
* **`DensityArena::collectSectorEncodeCandidates()`** — the batch, grouped by (sector, class).

**Measured by the deliverable test, on a device:**

```
one encode carried 8 chunks into 15604 B (1950.5 B/chunk against 32768 B raw)
```

1,950 B/chunk against §0.12.5's 1,970 B for a single chunk — so the batch costs nothing per
chunk and amortises the 44-byte header/TOC 64x. `sectorChunks / sectorEncodes` is the
figure; 1.0 is shift 21's behaviour and 64 is the batch working.

### 0.13.2 ⚠️ THE BATCH IS (SECTOR, CLASS), NOT JUST SECTOR

A sector can hold both a brush stroke and voxelized bulk, and those bytes go to **different
tiers** — the stroke to the save (per chunk, pinned in the waterfall), the bulk to the
sector cache. One `put()` cannot file both. So the first eligible candidate SEEDS the batch
with its sector *and* its class and only matching chunks join it; a mixed sector takes two
encodes, which is correct and rare.

⚠️ **AND EDITED STILL SEEDS FIRST**, for exactly §0.12.7's reason one population along: a
voxelize pass produces thousands of dirty voxelized chunks at once while a stroke produces a
handful, so an unordered seed would leave the only copy of somebody's stroke queued behind
an arbitrary number of bulk encodes.

### 0.13.3 ⚠️ A REAL BUG THE TESTS CAUGHT: THE TWO KEY SPACES OVERLAPPED

Both tiers share one `BitstreamArena` pool, so sector keys and macro indices are **one flat
uint32 space**. The first version packed the cascade into the top two bits, which makes
sector 0 of LOD0 the key `0` — and so is macro index 0.

> Banking the world's first sector overwrote the world's first chunk's SAVE BYTES, and vice
> versa, with every counter reading normal and `validate()` agreeing on both sides.

Found by an assertion that the two were distinct (`EXPECT_FALSE(l2.has(0))`), which failed.
Fixed with a TAG BIT: bit 31 marks a sector key, and no macro index can carry it because
2^31 chunks is 68 billion cubic metres of world. It is the exact "same uint32, two meanings"
failure `sectorSpace.h`'s own header warns about, reached from inside the file that warns
about it — which is why the warning is still there and now has a test under it.

### 0.13.4 THE ASYMMETRIC FAULT-IN — ONE REQUEST, 64 CHUNKS

`DensityPager::makeResident()` now asks three questions in an order that is about staleness
rather than preference:

```
1. the chunk-keyed store   a SCULPTED chunk    one container, one chunk
2. the sector-keyed store  a VOXELIZED chunk   one container, SIXTY-FOUR chunks
3. the regenerator         a LIVE CSG chunk    one kernel, one chunk
```

⚠️ **1 BEFORE 2 BECAUSE A SCULPTED CHUNK'S SECTOR COPY IS PRE-STROKE** — a valid container
holding the wrong answer, §0.12.9's argument exactly. `erasePage()` is the belt to that
braces: the stale slot is dropped as well as outranked.

`faultInSector()` unpacks the whole sector because the bytes are already in one container
and the decoder scatters a batch in one launch — decoding one chunk out of it costs a
host-side `extractChunk()` and the SAME launch, so the 63 siblings are very nearly free.

⚠️ **THE SIBLINGS ARE NOT ANNOUNCED AS MESHABLE**, which is §0.10.1 applied rather than
relearned: announcing 64 chunks per fault-in would queue 64 mesh jobs for density nobody
asked to see, each faulting in its own halo — the spreading wavefront that took a shift to
find. They are taken exactly as `ResidencyPurpose::BoundarySample` takes a neighbour, with
the announcement DEBT left on the slot.

Best effort, and bounded: the prefetch acquires with the working-set lock ON and stops at
the first refusal, so a full arena degrades to the single chunk that was asked for.
`sectorPartials` counts that.

### 0.13.5 OBJECTIVE 3 — A COARSE REQUEST IS A LOOKUP, NEVER A DOWNSAMPLE

`CoarsePager::makeResident()` gained one branch: if L2 holds the group, decode **that
cascade's own packet**; otherwise CSG-evaluate as before. The cascade is IN the key, which
is what lets one tier serve all three, and it is why objective 3 fell out of the addressing
rather than needing a mechanism.

⚠️ **A DECODED COARSE PAGE CARRIES `kVoxelizedFillGen`**, a generation the fill counter can
never reach. `invalidateFills()` declares every resident coarse page stale when the CSG tree
moves — correct for a snapshot of the CSG stack, and catastrophic for a voxelized page,
which would be "re-filled" by evaluating primitives that no longer exist. i.e. with air.

⚠️ **ONE GROUP, NOT THE SECTOR'S 64, AND THAT IS A DELIBERATE ASYMMETRY.** A LOD2 sector
covers 4x4x4 groups = 16x16x16 chunks = half a kilometre, out of a pool a quarter the size
of the fine arena. `decodeGroup()` is the one function to change if the far field is ever
measured re-faulting the same sectors, and `faultInSector()` is the shape to copy.

### 0.13.6 OBJECTIVE 4 — "VOXELIZE PROCEDURAL LAYER", AS A CURSOR

`voxelizeJob.h/.cpp`, plus the editor half. The old `Freeze to Static Layer...` item —
disabled since shift 6 — is now `Voxelize Procedural Layer...`, enabled on roots.

⚠️ **THE OLD ITEM WAS UNAFFORDABLE FOR A REASON THAT STOPPED BEING TRUE.** Its plan was to
evaluate a subtree into A LAYER'S OWN PAGE POOL — a second permanent VRAM allocation per
frozen layer, which is why its TODO called it the largest single memory commitment in the
engine and why it was never built. The migration writes into the L1 arena that already
exists and lets pressure compress it, so a voxelized layer costs ~2 KB of host RAM per chunk
instead of 32 KiB of VRAM per chunk held forever. **The action that could not be afforded
became the action the streaming architecture is for.**

**⚠️ THE PASS COMPRESSES NOTHING ITSELF, AND THAT IS THE DESIGN:**

```
1. makeResident(Forced) fills the chunk from the CSG stack
2. markWritten(Voxelized) makes it dirty AND irreproducible
3. L1 fills -> the next acquire drives flushDirtyForSpace() -> A WHOLE SECTOR is encoded
4. those slots are clean, the eviction proceeds, the sector is in L2
```

Step 3 is why the batch had to exist first: at one chunk per encode the pass would run at
the encoder's latency for every chunk it wrote. It is also why the cursor walks in **sector
order** — the dirty chunks in the arena then belong to one or two sectors, so the batch
finds 64 siblings instead of one.

The coarse cascades take the other route (`runCoarseSector()`): pin a sector's groups,
evaluate, `encodeSectorNow()`, unpin. They have **no edit path at all**, so giving
`CoarsePager` a dirty-tracking encode machine to serve a producer that runs once would be
more machinery than the thing it drives.

### 0.13.7 ⚠️ VISUAL STABILITY IS A PROPERTY OF THE ORDER, NOT A CROSSFADE

While the pass runs the primitives are STILL ALIVE. A migrated chunk is served from L2; an
unmigrated one is evaluated from the CSG stack. **Those produce the same density** — the
migration wrote exactly what the evaluation would have — so the boundary between them is
invisible and there is no moment at which half the world is missing.

The primitives are destroyed only once every page has migrated, which is the first instant
at which nothing needs them. Doing it earlier leaves every unmigrated chunk evaluating to
air.

**That is asserted at the byte level rather than looked at**:
`AVoxelizedChunkRoundTripsThroughL2ByteForByte` compares the decoded page against the CSG's
own output with the CSG path POISONED from the eviction onwards, so equality can be reached
exactly one way. A screenshot would be weaker.

### 0.13.8 The size classes moved, and the first attempt had a bug

An L2 entry is a 64-chunk container now, so the worst case went from 65,580 bytes to
4,195,608 and the top class from 128 KiB to 8 MiB (15 classes).

⚠️ **THE FIRST VERSION FLOORED `segmentBytes` AT THE LARGEST BLOCK**, which was harmless at
128 KiB and made every class allocate 8 MiB segments at 8 MiB — a single 512-byte entry
reserving 8 MiB. Caught by `EntriesSharePooledBlocksInsteadOfHeapAllocations`. The floor was
never needed: `blocksPerSegment` already clamps to 1 for an oversized class and `growClass()`
sizes the allocation from it, so a large class allocates exactly one block and the segment
granularity only ever governs the small ones.

Real sectors land nowhere near the top: **1,950 B/chunk measured**, so a dense sector is
~126 KiB and an air one ~7 KiB.

### 0.13.9 Files

| file | what |
|---|---|
| `src/compute/svo/sectorSpace.h/.cpp` | **new.** The 4x4x4 addressing per cascade, and the tagged key |
| `src/compute/svo/sectorBitstreamStore.h/.cpp` | **new.** L2's schema: one entry per (cascade, sector) |
| `src/compute/svo/sectorCodec.h/.cpp` | **new.** 64 pages in one encode, one container into 64 pages |
| `src/compute/svo/voxelizeJob.h/.cpp` | **new.** The migration, as a cursor over ticks |
| `src/compute/svo/densityArena.h/.cpp` | the hybrid rule, `WriteSource::Voxelized`, the sector batch |
| `src/compute/svo/densityPager.h/.cpp` | sector banking, the asymmetric fault-in, `encodeSectorNow()` |
| `src/compute/svo/coarsePager.h/.cpp` | decode-from-L2, and `kVoxelizedFillGen` |
| `src/compute/svo/bitstreamArena.h/.cpp` | 15 size classes, `Voxelized` entries, the segment-floor fix |
| `src/compute/svo/bitstreamStore.h` | `BitstreamClass::Voxelized`, and why `Warm` is kept |
| `src/compute/svo/tieredBitstreamStore.cpp` | the third route |
| `src/compute/simulationEngine.h/.cpp` | owns the sector space and store; wires both pagers |
| `src/editor/panels/sceneHierarchy.h/.cpp` | the renamed item, on roots only |
| `src/editor/editorUI.h/.cpp` | the confirmation modal and its estimate |
| `src/editor/editorVoxelWorld.h/.cpp` | `estimateVoxelize`/`beginVoxelize`, the per-tick step, the heartbeat |
| `src/editor/editorApp.cpp` | drains the request, destroys the subtree on completion |
| `tests/suites/test_sector_space.cpp` | **new.** 14 cases, device-free |
| `tests/suites/test_bitstream_l2.cpp` | the CUDA half retargeted at the voxelized population, +3 |
| `tests/suites/test_density_arena.cpp` | the hybrid rule and the batch, +5 |

**Build:** clean, zero `/W4` warnings. **Tests: 38/38** — the 37 inherited plus `SectorSpace`.

### ⚠️ Do this first next shift

1. **DRIVE THE VOXELIZE TOOL THROUGH THE UI.** Everything under it is proved by tests and by
   a headless run, and **nothing has pressed the button**. The pass, the modal, the
   completion callback and the subtree destruction are wired and have never run end to end
   in a live editor. Expect it to work and check three things: that the picture does not
   change while it runs (§0.13.7), that `sectorChunks / sectorEncodes` climbs towards 64,
   and that the far field still draws after the primitives go.
2. **Then fly the camera** — owed for the fourth shift running, and now with a reason that
   is finally sharp: a voxelized layer is the first population for which revisiting a region
   is a DECODE rather than a re-evaluation, so it is the first time the fault-in path has
   anything to measure.
3. **`sectorPartials` against `sectorFaultIns`** is the number that says whether 8,192 slots
   is enough for a 64-page prefetch. If it stays near 1:1, `sectorPrefetchPages` is the knob
   and it exists for exactly this.
4. **The coarse prefetch (§0.13.5)** — one group at a time today, deliberately. Measure
   before changing it.
5. **Decide on `Untitled.scene`'s deleted `Sphere`** — still dirty, still not this shift's,
   and still what makes every A/B in this document quietly non-reproducible.
6. Everything in §0.11's and §0.12's lists that is still open.

---

## 0.14 Completed in shift 23 — "NO AST" IS NOT "NO WORLD"

§0.13's list said *drive the voxelize tool through the UI, nothing has pressed the button*.
The button was pressed. The coroutine ran perfectly and the layer vanished, with the two
editor windows disagreeing in a way that named the bug:

```
Density Cache    4,313 slots resident, ghost neighbours populated
Geometry Cache   0 blocks, 0 bytes
```

Everything under the migration was proved by tests. What no test touched was the engine
AROUND it, which had one assumption wired into four different places: **the CSG stack is
the only thing that can put density in a chunk.** That was true for twenty-two shifts. The
voxelize tool is the feature that makes it false — it migrates a layer onto the codec's
rails and then DESTROYS the primitives (§0.13.6) — and every place still holding the
assumption read "no AST" as "no world".

### 0.14.1 ⚠️ THE FOUR PLACES, IN THE ORDER THE PICTURE DIES

None of these is in the bake. `VoxelBakePagedTest` has no CSG tree, no evaluator and no
regenerator, and it has been meshing bitstreams green since shift 18 — the bake was already
AST-free. What broke was everything that decides a chunk is worth meshing.

| # | where | what it did | consequence |
|---|---|---|---|
| 1 | `RockModifierSystem::applyCsgEdits` | repainted the deleted layer's influence box | **the density was zeroed and the air banked over its own L2 sector** |
| 2 | `chunksCoveredByPlacements` | filtered candidates to tree coverage + placements | the desired set went EMPTY; nothing was ever asked for again |
| 3 | `DensityPager::makeResident` | a decode over COMPRESSED announced nothing | density resident, geometry absent, nobody with a reason to ask |
| 4 | `CoarsePager::makeResident` refill | `clearCoarsePage` + `fillGroup`, no L2 lookup | the far field went to air one group at a time |

**#1 is the one that made it unrecoverable, and it is worth reading twice.** Deleting a node
pushes its last influence box as a dirty rect — `csgTree.cpp` says why, and the reasoning is
right for live CSG: *its old box is still holding density that nothing will write over
otherwise*. For a voxelized layer something already did:

```
restoreBaseField()     the voxelized density becomes air
stampPlacementsInto()  the AST is gone; nothing is written
markWritten()          the air is dirty, so the encoder banks it -- over the only copy
```

So the geometry cache did not merely fail to fill. It emptied *correctly*, by re-baking
chunks that had genuinely become air.

### 0.14.2 THE PAGE TABLE IS THE THIRD SOURCE OF COVERAGE

`chunksCoveredByPlacements()` asked two questions, and both were "does the SCENE describe
this chunk". It now asks the page table first, which is the authority the other two are not:

```
svoPageIsResident   density is in a slot right now
SVO_PAGE_SOLID      uniform rock
SVO_PAGE_COMPRESSED real density exists and is not resident   <-- a voxelized chunk lives here
SVO_PAGE_EMPTY      there was never anything here             <-- still filtered, and this is the point
```

One array lookup ahead of a binary search and a linear scan, so it is also the cheapest of
the three. `DoesNotMaterialisePagesForEmptySpace` is the guard that says the filter still
filters: EMPTY is the only state this widens nothing for, and it is the state that keeps the
page pool sized by the streaming radius rather than by the scene.

### 0.14.3 ⚠️ THE REPAINT GUARD IS `voxelized`, NOT `irreproducible()`

The obvious predicate is `Slot::irreproducible()` — densityArena.h even says to read that
one anywhere the question is "may this be thrown away", and a repaint is a throw-away. It is
too wide, and the failure is invisible in the shipping build:

> `irreproducible()` is `edited || voxelized`, and `edited` is set by EVERY write in a build
> with **no regenerator** — `markWritten()` upgrades an unbacked `Procedural` tag to
> `UserEdit`, because a promise nothing can keep must not be believed. Keying the repaint on
> it would mean that in such a build the first CSG edit makes every chunk it touches
> permanently unrepaintable, and moving a node would stop updating the world.

`DensityPager::isVoxelizedChunk()` is therefore the narrow flag plus an L2 probe. Both halves
are load-bearing: the arena's flag covers the window between being written and being banked
(which is exactly when the primitives are destroyed), and the sector lookup covers the chunk
that has since been evicted and has no slot left to carry a flag.

`DeletingALayerDoesNotEraseVoxelizedDensity` is an A/B inside one call: two spheres, one
declared voxelized and one left live, both deleted in the same frame out of the same dirty
set. The live one **must** still be repainted to air, and that assertion is what keeps the
guard from quietly becoming "CSG deletion no longer deletes anything".

### 0.14.4 A DECODE IS BAKEABILITY, AND §0.9.4 WAS ONLY HALF RIGHT

"Coming home over COMPRESSED owes nobody an announcement" is justified by a claim about the
GEOMETRY cache, not about the density: the chunk returns with the density it left with, so
its cached mesh is still correct. True — while the mesh is still cached. Two things drop one
(`enforceBudget()` under VRAM pressure, and a pool rebuild), and after either the chunk is
COMPRESSED, comes back by a decode, and is announced by nobody. **In a voxelized world that
is the whole layer, because a voxelized chunk's only route back into a slot IS the decode.**

So `announceNow` is now `(gainedDensity || decoded) && purpose == Requested`.

* ⚠️ **A REGENERATED chunk deliberately does not qualify.** That is the live CSG population,
  it comes home over COMPRESSED constantly as the far field churns, and re-announcing it is
  exactly the treadmill §0.9.4 measured — ~200 announcements a frame and a backlog past
  247,000.
* ⚠️ **It is not a weakening of §0.10.1.** That is about which PURPOSE may announce, and this
  is still `Requested`-only. `ABoundarySampleFaultInStillAnnouncesNothing` pins both halves:
  a neighbour announces nothing, and the debt it leaves is paid when somebody asks properly.
* ⚠️ **The announcement had to be made through `announceChunkMeshable()`.** Passing
  `announceNow` to `setPageIndexForChunk()` is not enough — it ANDs that with its own
  `previous != COMPRESSED` test, which is precisely the coming-home case. That test is right
  where it is, so this asks through the door built for the question rather than widening it.
* The 63 sector siblings now take the announcement debt **unconditionally** rather than
  `gained ? 1 : 0`. Every one of them arrived by a decode, so the coming-home exemption
  cannot apply to any of them. Still nothing is announced there: 64 announcements per
  fault-in is §0.13.4's spreading wavefront.

It costs nothing when the mesh is intact. `VoxelRenderManager::primeCacheFromNewDensity()`
drops an announcement for a chunk whose record is Resident or Baking **before** it reaches
`invalidateChunk()` and its halo — the announcement is a question, and the render manager is
the only thing that can see the answer.

### 0.14.5 The coarse refill — and it is the one thing here with no test

`kVoxelizedFillGen` (§0.13.5) protects a coarse page that was DECODED on acquire. It does
not protect the page the CSG filled **before** the layer was voxelized: that page carries an
ordinary fill generation, and destroying the primitives is itself what makes it stale
(`setCsgTree()` sees the version move and calls `invalidateFills()`). The first revisit then
landed in the `AlreadyResident`-and-stale branch, which cleared the page and called a
`fillGroup()` that returns false with no AST — leaving it zeroed.

The refill branch now tries `decodeGroup()` first, exactly as the acquire branch four lines
above it does.

⚠️ **UNASSERTED, and stated here rather than buried.** There is no live `CoarsePager` fixture
in the suite — building one needs the coarse cascades, a CSG evaluator, a sector store and
the encoder — and this shift did not build one. The safety argument is that the change is
gated on `m_sectorStore && hasPage(lod, group)`: a purely procedural world has no sector
store, `decodeGroup()` returns false on its first line, and the path is byte-identical to
before. **A coarse pager fixture is the first thing to build next shift.**

### 0.14.6 The tests, and what each one fails against

Every one was run against the un-fixed code and observed to fail. That is the only reason to
believe them — three of these four bugs are silent, and a test written after the fix that has
never seen the bug is a test of the fix's own reflection.

| test | fails against | with |
|---|---|---|
| `VoxelStreamerTest::AChunkWithDensityAndNoCsgIsStillDesired` | #2 | `desiredChunks 0 vs 0` |
| `VoxelizedLayerTest::DeletingALayerDoesNotEraseVoxelizedDensity` | #1 | the chunk reads air |
| `VoxelizedGeometryTest::AChunkFaultedInFromItsBitstreamAsksToBeMeshed` | #3 | never announced |
| `VoxelizedGeometryTest::ABoundarySampleFaultInStillAnnouncesNothing` | #3 | the debt is never paid |

`VoxelizedGeometryTest` is the deliverable the shift was asked for: a chunk with **no AST
behind it at all** — no tree, no evaluator, no regenerator, nothing but the bytes it was
compressed into — faults in, announces itself, and ends up holding a block in the geometry
cache. Nothing in it names the chunk to `invalidateChunk()`; the announcement is the only
thing that puts it there. Its `primeFromAnnouncements()` is a deliberate COPY of the render
manager's four skips rather than a call into it (which would need a graphics device), and
keeping the skips is what makes it prove the announcement is *affordable* as well as present.

`VoxelizedLayerTest` is `RegeneratedEditTest` plus an L2 sector tier. The parent has a
regenerator and no sector store, which is the purely procedural engine and cannot hold a
voxelized chunk at all: the pager logs *"bytes of density nothing can rebuild are being
dropped"* and the chunk is gone on the next eviction. Finding that was worth the detour —
**it is a live hazard in any build that wires a pager without a sector store.**

⚠️ `VoxelizedGeometryTest` needed its own `add_test` entry; `VoxelBakePagedTest*` does not
match it. `VoxelizedLayerTest*` was added to the `EditorRockWorld` entry's filter list. Both
checked against the file, per the trap in §5.

### 0.14.7 Files

| file | what |
|---|---|
| `src/compute/svo/rockModifierSystem.h/.cpp` | the page table as coverage; the voxelized repaint guard |
| `src/compute/svo/densityPager.h/.cpp` | `isVoxelizedChunk()`; announce on decode; the siblings' debt |
| `src/compute/svo/coarsePager.cpp` | L2 before the CSG in the stale-refill branch |
| `tests/suites/test_mesh_cache.cpp` | **`VoxelizedGeometryTest`**, +2 |
| `tests/suites/test_editor_rock_world.cpp` | `VoxelizedLayerTest`, +2; the AST helpers hoisted to the base fixture |
| `CMakeLists.txt` | the `VoxelizedGeometry` entry, and `VoxelizedLayerTest*` in `EditorRockWorld`'s filter |

**Build:** clean, zero `/W4` warnings. **Tests: 39/39** — the 38 inherited plus
`VoxelizedGeometry`.

### ⚠️ Do this first next shift

1. **PRESS THE BUTTON AGAIN.** Everything above is proved headlessly and *the UI has not been
   driven since the fix*. Expect the layer to survive the destruction of its primitives, and
   check the three things §0.13 asked for and one more: that the Geometry Cache is no longer
   at zero blocks.
2. **BUILD A COARSE PAGER FIXTURE**, and put §0.14.5 under it. It is the only change in this
   shift resting on an argument rather than on a measurement.
3. **A build that wires a pager with no sector store loses voxelized density silently** —
   found in §0.14.6 and currently only a LOG_ERROR. Decide whether `setSectorStore` should be
   a precondition of the voxelize tool rather than a thing the pass hopes for.
4. **Then fly the camera** — owed for the fifth shift running, and now for the reason §0.13
   sharpened plus this one: the announce-on-decode path (§0.14.4) has never been measured
   under real churn, and `deferredAnnouncements` against `boundarySampleFaults` is the pair
   that says whether it is costing anything.
5. **Decide on `Untitled.scene`'s deleted `Sphere`** — still dirty, still not this shift's,
   and still what makes every A/B in this document quietly non-reproducible.
6. Everything in §0.11's, §0.12's and §0.13's lists that is still open.

---

## 0.15 Completed in shift 23b — THE COMPOSITING PIPELINE, AND THE FOUR GUARDS IT DELETED

§0.14 fixed the disappearing layer by teaching four call sites that "no AST" is not
"no world". Every one of those fixes was correct and every one was a workaround, and the
review that said so was right:

> **Invalidating the global cache when AST nodes are deleted is the CORRECT behaviour.**
> The real problem is that we lack a compositing pipeline and a standalone `VoxelLayer`.

That is exactly it. §0.14's guards were all consequences of one missing idea.

### 0.15.1 THE IDEA: A GLOBAL PAGE IS OUTPUT, NOT STORAGE

Before this, a global density page had one producer -- the CSG stack -- and the arena's
central invariant was true by accident: everything could be rebuilt, so anything could be
discarded. "Voxelize Procedural Layer" broke the *invariant* rather than the code. It put
density in the arena and destroyed the expression that produced it, so those pages became
irreproducible, and an arena holding irreproducible data needs:

```
an encode before every eviction    ...a tier to encode INTO
a guard on every repaint path      ...a special case in the streamer's coverage filter
```

Shift 22 built all four. Under the compositing pipeline the layer owns its density and the
page is composited output:

```
zero  ->  substrate  ->  CSG stack  ->  blend each VoxelLayer
```

Every input outlives the primitives, so the output is reproducible again and the four
special cases are **deleted rather than maintained**.

### 0.15.2 ⚠️ THE ARENA NO LONGER HOLDS ANYTHING IRREPRODUCIBLE, AND THAT IS THE HEADLINE

`CompositorTest::ALayerOnlyChunkIsCompositedRebuiltAndCompositedAgain` asserts a property
that could not previously be *stated*, because the two halves did not exist apart:

```
EXPECT_FALSE(pager.arena().isIrreproducible(macroOf(1, 0, 0)));
forceOut(1, 0, 0);                       // the arena is FREE to throw it away
... makeResident() ...                   // and the composite reproduces it byte for byte
```

The fixture passes `nullptr` for `RockModifierSystem`. No CSG stack, no evaluator, nothing
in the scene at all -- which is exactly the world the voxelize tool leaves behind.

### 0.15.3 Files, and what each one owns

| file | what |
|---|---|
| `src/compute/svo/voxelLayer.h/.cpp` | **new.** The asset: its own `BitstreamArena`, its own `SectorSpace` and store, its blend/order/footprint. Plus `VoxelLayerRegistry`, sorted by (order, uuid). |
| `src/compute/svo/voxelLayerCache.h/.cpp` | **new.** The layer's own small unpack cache: its own page pool, its own `DensityArena`, its own `SectorDecoder`. |
| `src/compute/svo/densityCompositor.h/.cpp` | **new.** The pass. `regenerate()` is the pager's regenerator; `compositeLayers()` is the edit path's half. |
| `src/kernels/composite.cu` | **new.** `composite_layer_kernel`, blending through `densityCsgCombine()` so it cannot drift from `csg_eval.cu`. |
| `src/compute/svo/voxelizeJob.h/.cpp` | LOD0 is now sector-at-a-time like the coarse path, filing into the LAYER's store. `plan()` split out for the dialog's estimate. |
| `src/compute/svo/densityPager.h/.cpp` | `encodeSectorNow()` takes a destination store. `isVoxelizedChunk()` **deleted**. |
| `src/compute/svo/rockModifierSystem.h/.cpp` | the repaint guard **deleted**; coverage now asks the layer footprint; the edit path composites. |
| `src/compute/simulationEngine.h/.cpp` | owns the registry and the compositor; installs it as the regenerator. |
| `src/editor/editorVoxelWorld.h/.cpp` | creates the layer before the pass, carrying the authored name and blend. |
| `tests/suites/test_compositor.cpp` | **new.** 5 cases. |

### 0.15.4 ⚠️ THE GUARD COULD ONLY BE REMOVED SECOND, AND THAT IS WORTH REMEMBERING

Deleting §0.14's repaint guard *first* does not restore the bug -- it produces a subtler one.
`applyCsgEdits()` repaints RESIDENT chunks in place and never touches the pager, so the
compositor's fault-in path cannot see them. The chunk goes air and **stays air until
something happens to evict it**, at which point the fault-in composites it correctly.

A chunk that is wrong until you fly away and come back reads as a streaming bug. It is a
missing pass. So `rebuildAndRestamp()` now ends with `compositeLayers()`, and
`VoxelizedLayerTest::DeletingALayerRepaintsAndTheCompositorPutsItBack` asserts it with
**nothing evicted** -- the fixture's arena is sized so the repaint displaces nothing, which
is what makes it a test of the edit path rather than a second test of the fault-in.

### 0.15.5b THE TWO UUIDS, AND WHY UNDO NEEDED BOTH

The first wiring keyed the engine's `VoxelLayer` by the uuid of the layer being
voxelized, while the completion callback created a NEW entity for the result. The two were
therefore unrelated, and the consequence is not a cosmetic outliner problem:

> Ctrl+Z revives the CSG primitives. The engine layer stays registered because nothing in
> the scene names it. The region is now described **twice** -- once by the restored
> expression and once by the layer -- which for a Union is invisible and for a Subtract
> removes what it should have kept.

Two live authorities over one volume, which is the same class of bug as the phantom CSG
orphan of §0.4. The fix is two lines of plumbing and one pass:

1. **The baked uuid is minted in `editorApp.cpp` BEFORE the pass starts** and handed to
   `beginVoxelize(registry, sourceUuid, bakedUuid, ...)`. The engine layer and the entity
   the callback creates are then one object under two views. `beginVoxelize` refuses a zero
   rather than producing a layer nothing can ever name.

2. **`EditorVoxelWorld::syncVoxelLayers()`** drops any engine layer no live entity claims.
   A RECONCILE and not an `entt::on_destroy` hook, for the reason `syncRocks()` reconciles:
   the undo stack, the Play/Stop snapshot and a scene load all replace entities wholesale,
   and the signal fires for each in ways that are hard to tell apart from a real delete.

⚠️ **AND THE FOOTPRINT IS REPAINTED, WHICH IS THE HALF THAT IS EASY TO MISS.** Removing a
layer is exactly as much a change as moving a node, and the CSG tree has no way to notice
because nothing in it ever referred to the layer. So `syncVoxelLayers()` raises the removed
layer's box through the new `CsgTree::markRegionDirty()` -- **after** the removal, because
`applyCsgEdits()` ends by compositing every REGISTERED layer back over the chunks it
repainted, so a rect raised while the layer was still in the registry would be undone by
the same pass that serviced it.

⚠️ **A CANCELLED VOXELIZE NOW DROPS ITS PARTIAL LAYER**, which is a behaviour change from
§0.13.6 and a correction rather than a regression: the completion callback never runs, so
no entity ever claims the layer, and the reconcile collects it. The picture does not change
because the primitives were never destroyed.

⚠️ **REDO IS NOT FREE.** Undo unregisters the layer and its `BitstreamArena` goes with it,
so redoing the voxelize re-runs the pass rather than re-attaching bytes. Correct, and worth
knowing before someone measures it: a redo costs a full migration.

### 0.15.5 What this landing deliberately does NOT do

1. **LAYERS COMPOSITE AFTER THE WHOLE CSG STACK.** They are ordered among themselves, but a
   voxelized layer at order 1 lands above a live procedural layer at order 2. For Union that
   is invisible; for a live Subtract over a voxelized layer it is not. The destination is
   `CSG_OP_PUSH_LAYER` (== 7, reserved in `csgContracts.h` since the tree was written): a
   layer becomes a LEAF and the compiler's existing stack ordering handles it for free, with
   no separate pass. **This is the largest open item.**
2. **GRID-ALIGNED.** A layer's chunk k is the global grid's chunk k, so sampling is a page
   lookup. Making a layer movable means an inverse affine and a trilinear fetch inside
   `composite_layer_kernel` -- and nothing else in the pipeline changes.
3. **IN MEMORY.** `VoxelLayerDesc` carries the fields a `.vxl` header would and `store()`
   hands out the containers, but nothing writes a file. **A voxelized layer is still lost on
   reload.**
4. **The coarse cascades still bank in the GLOBAL sector tier.** `CoarsePager` was not moved
   onto the layer, so §0.14.5's unasserted refill fix is still load-bearing and still
   unasserted.

**Build:** clean, zero `/W4` warnings. **Tests: 40/40**, including six `CompositorTest` cases.

### ⚠️ Do this first next shift

1. **DRIVE THE VOXELIZE TOOL THROUGH THE UI.** Owed since §0.13 and now owed against a
   different architecture. Check that the layer survives the deletion of its primitives on
   the same frame, and that `layerOnlyChunks` climbs.
2. **`CSG_OP_PUSH_LAYER`** -- §0.15.5's item 1. It is the difference between a layer that
   composites and a layer that composites *correctly*.
3. **A coarse pager fixture**, still. Two shifts running.
4. **Persistence**, once the ordering is right: a layer that is lost on reload is a feature
   users will not trust.
5. Everything in §0.11's, §0.12's, §0.13's and §0.14's lists that is still open.

---

## 0.16 Completed in shift 24 — PERSISTENCE, THE RADIUS RE-AIMED AT L2, AND A FOURTH STREAM

§0.15.5's item 3 said "a voxelized layer is still lost on reload" and item 4 of its next-shift
list called that "a feature users will not trust". Fixing it turned out to be the smaller half
of what a `.voxel` file buys, and the shift's most expensive finding had nothing to do with
files at all — see §0.16.5.

### 0.16.0 ⚠️ THE FILE IS NOT ONLY THE SAVE — IT IS THE TIER BELOW L2

The obvious persistence is: write the layer's containers out, read them all back on load. That
fixes reload and makes a second problem permanent. A layer covering a real region of the
editor's 128x20x128 world is hundreds of megabytes of compressed sectors, and loading a scene
would page every byte of it into RAM before the first frame.

So `.voxel` carries a **sector directory** — `(lod, sectorIndex, occupancy, offset, bytes)` —
and `VoxelLayer::openFile()` reads the header and that directory and **stops**. Which makes the
file also the thing a radius streamer can fault sectors out of:

```
radius streaming  ->  read sector from .voxel  ->  L2 (BitstreamArena)
screen-space L1   ->  decode sector            ->  the layer's unpack cache
```

⚠️ **AND THAT IS WHAT MAKES L2 EVICTABLE AT ALL, WHICH IS THE HEADLINE.** A layer with no file
behind it files its sectors as `Voxelized`, which the arena is **forbidden** to drop, because
dropping them destroys the only copy. Streaming into a tier that cannot forget is not streaming
— it is loading with extra steps, and the residency would grow to the whole layer. A saved
layer's sectors are re-readable, so they are filed `Warm` and the budget can bite.

`VoxelLayer::saveTo()` therefore does two things and the second is not a side effect:

| | before the save | after |
|---|---|---|
| class | `Voxelized` | `Warm` |
| the pool may drop one | **no** | **yes** |
| a miss costs | nothing can produce it | one seek and one read |

Both polarities are asserted — `AnUnsavedLayerIsNeverDropped` and
`AnEvictedSectorIsStillHeldAndComesBackFromDisk` — because either alone passes against a build
with the polarity backwards.

### 0.16.1 ⚠️ ONCE L2 IS BOUNDED, "RESIDENT" AND "COVERED" STOP BEING THE SAME STATEMENT

This is the way the persistence work could have been got wrong and stayed green everywhere
else. `SectorBitstreamStore` mirrors each sector's occupancy so `hasPage()` costs eight bytes
instead of a 126 KiB container copy. That mirror was correct for as long as nothing left the
pool behind its back — true while every entry was `Voxelized`.

Three things had to be added **together**, and leaving out any one produces *a hole in the world
minutes after the eviction that caused it*:

1. `BitstreamArena::setEvictionCallback()` → `SectorBitstreamStore::notePoolEvicted()`, or
   `hasPage()` lies high and the decoder is handed a slot the pool no longer has.
2. `VoxelLayer::holds()` asks the **file's directory** as well as the store, or the compositor
   skips every sector the budget dropped and composites the chunk to air.
3. `VoxelLayerCache::setSectorFaultHandler()`, so an acquire that misses L2 can go *below* it.

Item 2 is the one that reads as a streaming bug rather than as a missing question: a chunk that
is correct until you fly away and come back.

### 0.16.2 THE RADIUS NOW AIMS AT L2, AND CHUNKS NO LAYER COVERS COST NOTHING

| | before | now |
|---|---|---|
| radius streaming targets | L1 `DensityArena`, 32 KiB a chunk | L2 sectors, ~2 KiB a chunk, **64 chunks a read** |
| what fills L1 | the streamer, by distance | `PageIdFeedback`, by pixel |
| what meshes | whatever the streamer made resident | whatever gained density |

`VoxelStreamingConfig::target` is the switch and `BitstreamL2` is the default. The budget in
`streamSectorsL2()` counts **reads, not queue entries** — a sector holds 64 chunks, so 64
consecutive entries normally cost one read and 63 hash lookups, and budgeting by entries would
spend a whole tick's allowance faulting a single sector. It also gets its own knob
(`maxSectorReadsPerTick`) rather than a share of `maxChunkOpsPerTick`, because the two bound
different resources — disk I/O against arena slots — and do not compete.

⚠️ **A PURELY PROCEDURAL WORLD STREAMS NOTHING HERE, AND THAT IS CORRECT.** Live CSG has no
compressed form worth keeping — §0.12.10 measured banking it and got 7 decodes out of 7,669 —
so its fault-in is a kernel, not a decode. On both fixture scenes the L2 path is a complete
no-op (`L2 sectors 0 asked` in the heartbeat) and the world is served entirely by the drivers
below.

⚠️ **AND THE COVERAGE FILTER NEEDED A SECOND SOURCE.** `chunksCoveredByPlacements()` answers
from the CSG registry, and a voxelized layer is exactly what is not in it — its primitives were
destroyed when it was baked. A layer-only region would have been filtered out of the desired set
and its sectors never asked for: §0.14's disappearing layer, reached from the streamer instead
of from the compositor.

### 0.16.3 SCREEN-SPACE L1, AND WHY IT CANNOT START ITSELF

`PageIdFeedbackPass` derives its requests from the **G-buffer**: it reads the world position of
visible surfaces and turns each into a chunk id. So it can only ever ask for chunks that are
already being drawn. If nothing is drawn, nothing is asked for, nothing becomes resident,
nothing is meshed, and nothing is drawn. **A screen-space-only L1 has "empty world" as a fixed
point**, and the engine would come up black with every counter reading zero.

`VoxelStreamingConfig::l1BootstrapRadius` is what breaks that — a small shell around the camera,
served into L1 exactly as the old radius was, and also the "coarse fallback for a fast rotation"
a camera that spins faster than the feedback's few-frame latency needs.

⚠️ **IT IS BOUNDED BY A COUNT AS WELL AS A RADIUS, AND THAT IS NOT BELT-AND-BRACES.** A metre
radius names wildly different numbers of chunks in different worlds. The editor's default world
is 2,000 m over 128 chunks — **15.6 m a chunk**, not the 32 m the first draft assumed — so 96 m
reaches six chunks out and **measured 534 chunks, a quarter of a 2,048-slot arena**. The same
96 m in a 32 m-chunk world is ~110. `l1BootstrapMaxChunks` (192) is the real bound; the radius
says where and the count says how much, and the set is sorted nearest-first before the cap.

The asking half is new: `DensityPager::notePageVisibility()` records the
visible-and-not-resident set and hands it out per tick, announcing every chunk it gains density
for as `Requested` — **the entire mechanism by which the screen now drives meshing**. The
pending set is rebuilt from each readback rather than queued, so a refusal is self-correcting
and a fast camera cannot accumulate a queue of chunks nobody can see any more.

⚠️ **AND HERE IS THE HONEST CAVEAT, MEASURED RATHER THAN GUESSED.** On `Untitled.scene` at 900
frames, a **534-chunk shell and an 82-chunk shell produce identical pictures** — 749 cached
chunks, `cmds L0/L1/L2 290/96/0`, the same vertex counts, `allocFail 0`. So in a fully baked,
stationary view *neither* the shell nor the screen-space path is filling the arena: **the bake
is**, through its own residency acquires and their ghost halo. What the two new drivers bound is
the cold start and the moving camera, and **no headless run produces either**. The new
`Screen-space L1:` heartbeat line exists so that a human flying around can see whether the loop
closes; nothing in this shift's automated evidence can.

### 0.16.4 THE BUDGETS — MEASURED, AND ONE OF THE TWO CUTS WAS TOO DEEP

A/B on `Untitled.scene`, 900 frames, one build:

| | 8192 slots | 2048 slots |
|---|---|---|
| frame | 20.00 ms | 20.00 ms |
| bake backlog | dirty 0, drained | dirty 0, drained |
| bakes L0/L1/L2 | 3277 / 506 / 81 | **identical** |
| arena | 4016 of 8192 used | 2048 of 2048 used |
| acquire refusals | 0 | **2**, over 900 frames |
| victim walk | never searched | ~22 slots avg |

**The bake counts being identical is the reading that matters:** shrinking the arena 4x changed
nothing about what the world meshes, because what the world meshes is no longer a function of
the arena's size.

⚠️ **THE GEOMETRY POOL DID NOT SURVIVE THE SAME CUT, AND A FRAME COUNTER WOULD NOT HAVE SAID SO:**

| `meshPoolMB` | cached chunks | draw cmds L0/L1/L2 | `allocFail` | frame |
|---|---|---|---|---|
| 512 (before) | 749 | 211 / 115 / 0 | 0 | 20.00 ms |
| **256** | **577** | **118 / 112 / 7** | **194** | 20.00 ms |
| 384 (shipped) | 749 | 290 / 96 / 0 | 0 | 20.00 ms |

The 256 row is what running out looks like: a third of the cached geometry gone and seven chunks
falling back to a LOD2 draw because their LOD0 mesh could not be stored. **The cost is picture,
not milliseconds** — which is exactly the kind of regression a frame counter does not show.

⚠️ **`Big.scene` OVERFLOWS THE GEOMETRY POOL AT EVERY BUDGET TESTED**, including the old 512 MiB
default (`allocFail 1788` at 512, `2104` at 384; 1,060 cached chunks against 793). It is the
scene to size that pool against next, and it was never run before this shift.

Shipped defaults: `densityArenaSlots` 2048, `meshPoolMB` 384, `cubesPoolMB` 32.

### 0.16.5 ⚠️ THE ONE REAL BUG, AND IT WAS A FOURTH CUDA STREAM

The first wiring put the screen-space fault-ins where they obviously belong — in `DensityPager`,
which receives the readback and owns `makeResident()` — driven from `tickDensityPaging()` on the
**async stream**. It produced a **`CUDA_ERROR_ILLEGAL_ADDRESS` on `Big.scene` within a few
hundred frames**, and then 270,000 sticky-error log lines behind it.

The cause is not in `densityPager.cpp`. A fault-in that has to rebuild a chunk runs the
regenerator, which reaches `CsgEvaluator::evaluateChunks()` — and that reuses **one** device
program buffer and **one** device chunk list across every group, on an argument its own comment
states plainly:

> "Safe to reuse the one buffer across groups: every copy and every launch is on `stream`, and
> a stream serialises."

That is exactly true, and it is true **per stream**. The bake, the streamer and the edit path
were already three drivers of that code on three streams; a fourth at up to 192 chunks a tick
tips a latent race into a reproducible fault — one stream's `cuMemcpyHtoDAsync` landing inside
another's kernel, and `ensureProgramCapacity()` free-and-reallocating a buffer a queued launch
already names. The second is an illegal address by construction.

**The fix is architectural, not a lock.** `DensityPager::takeVisibilityRequests()` hands the
pending set *out*; `VoxelStreamer` faults them in — on the stream it already owns, inside the
pin scope it already has, from the tick it already runs. The feedback becomes another SOURCE of
what to ask for, which is what a prefetcher is for.

⚠️ **HOW IT WAS FOUND IS WORTH KEEPING.** Three runs: the change on `Big.scene` (faults), the
change with only that one call commented out (clean), and `HEAD` built in a throwaway worktree
(clean). Nothing smaller than the third run could have told a regression from a scene that had
simply never been driven — `Big.scene` was added by the previous commit and this shift is the
first time anything ran it.

⚠️ **AND THE LATENT RACE IS STILL THERE FOR THE OTHER THREE.** Nothing about this fix makes
`CsgEvaluator` safe for concurrent streams; it removes the fourth caller. **Do not add a fifth**
without either giving the evaluator per-stream scratch or serialising the callers.

### 0.16.6 Files

| file | what |
|---|---|
| `src/compute/svo/voxelLayerFile.h/.cpp` | **new.** The `.voxel`: header, sector directory, atomic write, lazy read. Every directory offset checked against the real file length before it is trusted. |
| `src/compute/svo/voxelLayer.h/.cpp` | `openFile()`, `saveTo()`, `ensureSectorResident()`, `holds()` from two sources, the two callback wires, `pool()`. Pool config is now a whole `BitstreamArenaConfig` — `segmentBytes` is what makes eviction reachable at all. |
| `src/compute/svo/bitstreamArena.h/.cpp` | `setEvictionCallback()`, `setClass()`, `bytesOf()`. |
| `src/compute/svo/sectorBitstreamStore.h/.cpp` | `notePoolEvicted()`, `reclassify()`, `collectSectors()`, `hasSector()`. |
| `src/compute/svo/voxelLayerCache.h/.cpp` | `setSectorFaultHandler()` — the tier below L2, as one function. |
| `src/compute/svo/voxelStreamer.h/.cpp` | `StreamTarget`, the bootstrap shell (radius **and** count), `streamSectorsL2()`, `rebuildVisibleQueue()`, layer coverage in the desired set. |
| `src/compute/svo/densityPager.h/.cpp` | `VisibilityResidencyConfig`, `takeVisibilityRequests()` — and read its comment before moving it back. |
| `src/editor/editorScene.h/.cpp` | post-save / post-load hooks, for state that lives *beside* the document rather than in it. |
| `src/editor/editorVoxelWorld.h/.cpp` | `saveVoxelLayers()` / `loadVoxelLayers()` — `<scene stem>.layers/<uuid>.voxel` — the L2 query hook, and the `Screen-space L1:` heartbeat. |
| `src/editor/editorUI.h/.cpp` | the **Bitstream Cache (L2)** window: a treemap of resident sectors, coloured by distance from the camera against the load radius. |
| `src/core/engineConfig.h` | the two shrunk budgets, with the A/B tables in the comments. |
| `tests/suites/test_voxel_layer_io.cpp` | **new.** 6 cases, own ctest entry `VoxelLayerIo`. |

### 0.16.7 What this landing deliberately does NOT do

1. **THE VOXELIZE TOOL IS STILL UNPRESSED BY A HUMAN.** Owed since §0.13.6 and now owed against
   a third architecture. Everything under it is tested and both fixtures run clean, but a real
   baked layer has never been saved, reloaded and streamed through the UI — and §0.16.3 says why
   no headless run can stand in for that.
2. **COARSE CASCADES ARE STILL SERVED BY THE GLOBAL TIER.** A `.voxel` has room for LOD1/LOD2
   sectors in its directory and `VoxelizeJob` only files LOD0 into the layer, so a file-backed
   layer's coarse pages still come from `CoarsePager` out of the global sector store. §0.14.5's
   unasserted refill fix is still load-bearing.
3. **NOTHING REQUESTS COARSE PAGES BY VISIBILITY.** `notePageVisibility()` drops LOD1/LOD2
   entries when the pager is coarse-keyed (they carry group indices, not macro indices), so the
   screen drives the fine arena only.
4. **`CSG_OP_PUSH_LAYER` IS STILL OPEN** — §0.15.5's item 1, and still the largest one.

### ⚠️ Do this first next shift

1. **DRIVE THE VOXELIZE TOOL THROUGH THE UI**, then save, quit, reload, and fly at the layer
   with the **Bitstream Cache (L2)** window open. That single manual pass exercises every line
   this shift added and is the only thing that can — see §0.16.3.
2. **SIZE `meshPoolMB` AGAINST `Big.scene`**, which overflows it at every budget tested.
3. **`CSG_OP_PUSH_LAYER`.**
4. **A coarse pager fixture.** Three shifts running.
5. Everything in §0.11–§0.15's lists that is still open.

---

## 1. Status

| # | Phase | Status |
|---|---|---|
| 1 | Zero-VRAM freeze & on-the-fly decoding | **The pager is ON** (shift 15, §0.6) and **the loop around it no longer manufactures its own backlog** (shift 18, §0.9.4): 8192 arena slots, O(1) residency policy, streamer demoted to a prefetcher with a priming ramp, a screen-space PageID feed reporting (chunk, cascade) pairs deduplicated on the GPU, and a per-tick CPU budget holding the editor at 50 fps (§0.9.10). The 1.14 GiB is collected. What remains: verification against a picture, and a far-field drain rate that is now CPU-bound on `acquireResidency()` |
| 2 | Frustum culling for procedural primitives | Not started |
| 3 | Hybrid mesher (heightmap + voxels) | Not started |
| 4 | Data-driven live icons & UI scaling | Not started |
| 5 | "WizTree-style" geometry cache profiler | **Done** (shift 12). Layer attribution deliberately not attempted — §0.3 |
| 6 | Per-LOD geometry cache configuration | **Per-REPRESENTATION done** (shift 12): live, persisted, resize-by-reallocate. Per-LOD *budgets* still not started — but the bake now schedules per LOD (§0.7.1) and its queue depth is a live setting (§0.8.1), so the queue side of it exists |
| — | Virtual voxel mips (uniform 32³ pages, 2×/4× coverage per cascade) | **DONE** (shift 20, §0.11). Every consumer §0.8.5 named has moved: coarse page tables and pools per cascade, one `DensityArena` per coarse cascade keyed by (cascade, group), demand-based residency filled by CSG re-evaluation at the scaled step, group-unit bake jobs, and a region descent on the draw side. Measured on `Untitled.scene`: **LOD2 bakes 2622 → 81, LOD1 2622 → 502**, LOD1 residency 22.7 MiB of a possible 1.28 GiB, backlog draining to zero and holding for 3,000 frames at 20.0 ms. **Unverified against a picture** — §0.11.8 |

**Scope reality, so the next shift plans against it rather than discovering it:** the
cross-cutting change earlier shifts warned about — `SvoManager`, `RockModifierSystem`,
`VoxelBakePipeline` and `VoxelRenderManager` all moving together — **landed in shift 15**,
and shift 16 was the first shift spent on what turning it on exposed rather than on
mechanism.

**Shift 17 is the first one to have actually watched a real scene run**, which §1 had been
asking for since shift 14, and it paid immediately: the biggest defect it fixed (§0.8.3)
was not on its objective list and was invisible to every fixture in the suite, because a
fixture never runs long enough for the arena to churn.

**Shift 18 did the same thing and it paid the same way, twice.** Its largest fix (§0.9.4,
the fault-in announcement) was not on the objective list either, and it is what §0.8.4's
"stationary camera whose backlog climbs to 59,000" actually was. Its largest MISTAKE
(§0.9.10, a 14 FPS regression) was also invisible to the whole suite, and the phase everyone
suspected turned out to cost five microseconds while the phase nobody had instrumented cost
twenty-five milliseconds. Two shifts running, the biggest thing found was something no
fixture could see and an editor log showed in ninety seconds.

**So the pattern is worth naming: run the editor on a real scene BEFORE and AFTER, and read
the heartbeat.** `editorVoxelWorld.cpp` prints cache / bake / arena / PageID lines every two
seconds, so `EditorApp --scene <path> --voxel-smooth --exit-after-frame N` produces a log a
shift can read its own effect out of. Both of shift 18's headline numbers — the victim
search at 1.2 slots and the backlog reaching zero — came straight out of it. Use it before
changing anything, and again after.

**Shift 20 turned that into an A/B rather than a before/after, and it is the better form.**
The migration is behind two config numbers (`coarsePagesLod1/2`), so *the same build* was run
against the same scene with the cascades off and on, ninety seconds each. That is what makes
§0.11's table a comparison instead of two measurements taken a day apart with a rebuild in
between — and it is worth designing for deliberately: **a change that can be switched off is
a change whose effect can be measured.** The dormant path was kept working for correctness
(§0.11.2) and paid for itself again here.

---

## 2. Completed in shift 2 (committed, `e52ab5e`)

- **`VoxelDecoder` per-call stream** and **page indirection** — `decodeBatchAsync(..., pageIndices = 0, stream = nullptr)`; the kernel scatters chunk *i* to `page_indices[i]`, null keeps the dense layout.
- **X↔Z axis convention pinned** by `CodecAxisConvention.*`. The codec indexes `y*1024 + x*32 + z`, the pool `y*1024 + z*32 + x`; the round trip is lossless because the CA is symmetric under the swap, **which is why every other test is blind to it**.
- **`PacketDecodePlan`** — container index *i* is the *i*-th **set bit** of occupancy (a rank, not a slot number). §3.3.5's host packer was deliberately **not** built: a packet payload already *is* a codec batch container.
- **`VoxelEncoder` per-call stream** via `m_activeStream`.
- **Contract found:** the decoder never clears its destination. Air is absence, not a write.

---

## 3. Completed in shift 3 (IN THE WORKING TREE, NOT COMMITTED)

### 3a. `SVO_PAGE_COMPRESSED` — the fourth page-table state

`0xFFFFFFFC`, meaning *"real density exists but is not resident"*. Distinct from `EMPTY`,
and the distinction is load-bearing: `EMPTY` tells every later pass there was never
anything there, so nothing ever asks for it back.

**The dangerous part was not adding the state — it was the idiom already in the tree.**
Four sites spelled "this is a real page index" as
`state != EMPTY && state != SOLID && state != FALLBACK`. That is correct for exactly the
sentinels that existed when it was written, and a fourth falls straight through it, gets
multiplied by the page stride, and reads megabytes past the end of the pool. Nothing
faults — the pool is a big allocation — so the symptom is geometry from an unrelated
chunk, not a crash.

Fixed structurally, not site by site:

- New **`src/kernels/svo_page_state.cuh`** holds the sentinels and the only sanctioned
  predicates, `svoPageIsResident()` / `svoPageIsSentinel()` / `svoSentinelDensity()`.
  Sentinels are allocated **downward** from `0xFFFFFFFF`, so the test is one unsigned
  compare and a fifth state costs one line.
- **`render.cu` no longer carries its own copy of the constants** — it had duplicated them
  rather than including the sampler, which is precisely how a fourth state gets handled in
  one place and missed in another.
- Values pinned by matching literal `static_assert`s in *both* `svo_page_state.cuh` and
  `svoManager.h`. They cannot include each other (different compilers; the macro names
  collide with the namespaced constants), so drift now takes two deliberate edits.
- `SvoManager::markPageCompressed()` added — documented as *not* releasing the page index,
  because the encode that captures the page may still be reading it.

**One judgement call worth revisiting:** in `find_fallback_columns`, a `COMPRESSED` chunk
counts as *promoted* (the 3D mesher owns the column). Treating it as absent would hand the
column back to the heightmap and draw the 2.5D surface through the 3D geometry. This is
right, but it is the kind of decision that deserves a picture once the draw path is live.

### 3b. `DensityArena` — residency, pinning, dirty tracking, debounced encode

`src/compute/svo/densityArena.{h,cpp}`. **Device-free by design** — the CUDA half is a
single contiguous allocation the caller owns; `slotOffsetBytes()` is the only coupling.
Same discipline that lets three of the four packet suites run without a GPU.

- **Layout is the encoder's input format**: slots are 32768 B, contiguous, in slot order,
  so a run of slots feeds `encodeVolumetric()` with no gather and a decode targets them
  densely with no page-index array. Design §3.2 calls this free now, expensive later.
- **Dirty is `generation != encodedGeneration`**, the idiom `VoxelPacket` already uses. A
  bool cleared on completion gets one case wrong and it is the case that loses a brush
  stroke: an edit landing *while* the encode is in flight is captured by neither.
- **Pins are refcounted** — an edit and a bake can both hold one.
- **Debounce**: encode fires on `encodeDebounceTicks` (15 ≈ 250 ms) of no writes, or under
  pressure. Every write restarts it, so a 2-second drag costs **one** encode, not eight.
  **Pressure overrides the debounce; nothing overrides a pin.**
- **`maxEncodesPerTick = 1`** is not throughput tuning — `VoxelEncoder` has one bitstream
  buffer and one scratch set, so two concurrent encodes corrupt each other and surface as
  a decode failure in a *different chunk, minutes later* (design §R4).
- **`dirtyEvictionsRefused`** is counted, because a safety rule that never visibly fires is
  indistinguishable from one that is not there.

**20 device-free tests**, most of them about what the arena *refuses* to do. Two of them
were wrong on the first run and the arena was right — worth knowing, because both
mistakes were "I assumed a slot was protected when it was merely clean."

### 3c. Files touched this shift

```
src/kernels/svo_page_state.cuh          NEW — sentinels + the residency predicate
src/kernels/svo_sampler.cuh             includes it; one sentinel test, not three
src/kernels/render.cu                   dropped its duplicate constants; 4 sites fixed
src/kernels/mc.cu                       isUniformChunk now covers COMPRESSED
src/compute/svo/svoManager.{h,cpp}      COMPRESSED, predicates, asserts, markPageCompressed
src/compute/svo/densityArena.{h,cpp}    NEW — the arena's bookkeeping and policy
tests/suites/test_density_arena.cpp     NEW — 20 tests
cmake/ProjectSources.cmake              registers arena + its test
CMakeLists.txt                          NEW ctest entry: DensityArena
```

**Proposed commit message** (unconfirmed — `CLAUDE.md` requires developer sign-off):

```
feat(voxel): give density a transient arena and a state for being away
```

---

## 3b. Completed in shift 4 (IN THE WORKING TREE, NOT COMMITTED)

**The Zero-VRAM loop closes and is proven on a device.**

### `DensityPager` — the arena's device half

`src/compute/svo/densityPager.{h,cpp}`.

```
acquire -> decode bitstream into the slot's page -> page table = pageIndex
evict   -> encode the page into a bitstream      -> page table = COMPRESSED
```

- **Slots own pages for life.** One `reservePageIndex()` per slot at startup, never given
  back; chunks move *through* slots and the page table is re-pointed. This deletes the
  early-page-reuse hazard (§R3) by construction rather than re-implementing
  `VoxelStreamer`'s four-tick delay list.
- Two new `SvoManager` primitives: **`reservePageIndex()`** (a page bound to no chunk —
  `allocPage()` couples "give me a page" to "this chunk owns it", which is exactly the
  coupling an arena must break) and **`setPageIndexForChunk()`**, which *rejects sentinels*
  because a sentinel written as an index sends the sampler off to multiply `0xFFFFFFFC` by
  the page stride.
- **`IBitstreamStore`** is the seam; `HostBitstreamStore` is a knowingly-dumb placeholder
  (one `vector` per chunk — §3.1 says that is a non-starter at world scale). Swapping it
  for `WaterfallStreamer` is a contained change.
- **A lossy encode is refused, not stored.** Seed/payload/volume overflow leaves the chunk
  dirty rather than writing a bitstream that looks successful and quietly differs from what
  the user made.
- **`flushAllDirty()`** is what makes quitting safe. Deliberately *one pass* — "loop until
  clean" hangs forever on a chunk that cannot encode, and there is no concurrent writer.

**8 GPU tests**, headed by `DensitySurvivesBeingPagedOutAndBackIn`: stamp → encode → evict
→ assert the table says `COMPRESSED` → decode → **byte-identical**. With the bitstream as
the save format, anything less than exact is a corrupted save, not an artefact.

### `VoxelBakePipeline` wiring — opt-in, default off

`setDensityPager()`; null keeps today's behaviour exactly, which is why all 23 suites still
pass unchanged.

> **The residency set is not the halo, and they point opposite ways.**
> `expandHalo()` answers *whose mesh is now invalid* — N and its seven **negative**
> neighbours, because their cells sample forwards into N. Residency answers *whose density
> gets read* — N and its seven **positive** neighbours, because meshing N samples
> `gx..gx+1`. Using the halo for residency leaves every job's far faces reading a compressed
> neighbour as air, closing the surface off along exactly the boundaries just edited.

A job of *k* chunks therefore needs up to **8k** slots; `initialize()` warns when the arena
is smaller, because the failure mode is silent (acquires refuse, chunks return to the dirty
set, bakes just never happen). Pins are released on every exit path — publish, supersede,
dispatch failure and dropped job — since a leaked pin strands a slot permanently.

### ⚠️ Two things to fix before the pager is switched on for real

1. **`DensityPager::update()` blocks the calling thread.** `VoxelEncoder::getCompressedSizeBytes()`
   and `copyBitstreamToHost()` both `cuStreamSynchronize`, so every encode drains the bake
   stream from the CPU. That breaks the "never synchronise on the editor thread" discipline
   the whole pipeline is built on. Design §2.4 already lists the fix — a pipelined size
   readback — and it should land *before* this path is enabled by default.
2. **The bake wiring has no test with a pager attached.** The pager has 8 GPU tests and the
   bake path is compile-verified and default-off, but nothing exercises the two together.
   `VoxelBakePipelineTest`'s fixture pre-allocates every page via `allocPage()`, so a
   pager-attached variant needs an arena-sized pool and bitstream-sourced density — a
   different fixture, not a new case. **This is the first job of shift 5.**

### Files touched this shift

```
src/compute/svo/densityPager.{h,cpp}     NEW — decode/encode, page-table flipping
src/compute/svo/svoManager.{h,cpp}       reservePageIndex, setPageIndexForChunk
src/compute/svo/voxelBakePipeline.{h,cpp} optional pager, residency set, pin release
tests/suites/test_density_pager.cpp      NEW — 8 GPU tests
cmake/ProjectSources.cmake, CMakeLists.txt  registrations + DensityPager ctest entry
```

**Proposed commit message** (unconfirmed — `CLAUDE.md` requires developer sign-off):

```
feat(voxel): page density in and out through the arena
```

---

## 3c. Completed in shift 5 (IN THE WORKING TREE, NOT COMMITTED)

**Both of shift 4's blockers are resolved.** Phase 1's remaining work is now the Cubes
representation and the switch-on, nothing else.

### The paged bake fixture — the coverage gap is closed

`VoxelBakePagedTest` in `test_mesh_cache.cpp`: the *same* pipeline, against a pool that
**cannot hold the world** — **24 arena slots for 64 chunks**, the other 40 living only as
bitstreams and marked `SVO_PAGE_COMPRESSED`.

Four tests, and the headline one asserts that a bake driven entirely off compressed density
produces **the same vertex count the mesher produces for that chunk**. That is the claim
the whole arena rests on. The others cover: every chunk is authored despite the pool being
3× too small; a job the arena refuses is *deferred, never dropped*; and the idle pipeline
holds **no pins** — a leaked pin is a slot the arena can never reuse, and the symptom is
bakes that stop happening some minutes later.

`maxChunksPerJob = 2` because a *k*-chunk job reads up to *8k* chunks. **LOD0 only**,
deliberately: nothing regenerates the mips of a decoded page yet, so baking LOD1/LOD2 here
would assert against pools the fixture knowingly leaves stale — testing the gap rather than
the pipeline.

### The encode no longer blocks the caller

`VoxelEncoder` gained three **pipelined readbacks** that never synchronise, and
`DensityPager` drives them as an event-polled state machine:

```
Idle -> ReadingHeader  : kernels + header/counter copies issued, event recorded
     -> ReadingPayload : size now known, payload copy issued
     -> Idle           : bytes in the store, arena told
```

The payload's **size is itself a device-side result**, which is why the readback cannot be
one hop — the header has to land before anyone knows how many bytes to ask for. Each arrow
is taken only on a successful `cuEventQuery`, so an encode costs **two extra ticks of
latency and zero CPU stall**. Encodes are background work; latency is free there and a
stall is not.

Destinations are **pinned** (`cuMemAllocHost`) — a device-to-host copy into pageable memory
is staged through a driver bounce buffer and is not truly async, which would quietly put
back the stall this removes.

**Asserted from the side**, because "did it complete" and "did it complete without waiting"
are different claims and only the second is hard: `UpdateStartsAnEncodeWithoutWaitingForIt`
checks the encode is **still in flight when `update()` returns**. The failure this guards
against is invisible — a `cuStreamSynchronize` there yields correct results, correct stats,
and a frame-time regression no test fails on. `OnlyOneEncodeIsEverInFlight` pins §R4.

`flushAllDirty()` **is** still allowed to block, and now says so explicitly: it is a save or
a teardown, not a tick, and quitting with density only in the arena loses it outright.

### Files touched this shift

```
src/compute/cuda/voxelEncoder.{h,cpp}    3 pipelined readbacks; blocking ones kept for tests
src/compute/svo/densityPager.{h,cpp}     event-polled encode state machine, pinned staging
tests/suites/test_density_pager.cpp      pumpEncodes(); +2 tests (non-blocking, single-flight)
tests/suites/test_mesh_cache.cpp         NEW VoxelBakePagedTest fixture + 4 tests
CMakeLists.txt                           NEW ctest entry: VoxelBakePaged
```

**Proposed commit message** (unconfirmed — `CLAUDE.md` requires developer sign-off):

```
feat(voxel): pipeline the encode readback and bake from compressed density
```

---

## 4a. Shifts 7–9 — THE CUBES REFACTOR, AS BUILT

§4 below is the shift-6 *plan*. It is kept because its reasoning still holds, but three of
its assumptions were wrong and the corrections are the useful part of this section.

### Committed

| Commit | What |
|---|---|
| `e246028` | Shell pool in `VoxelMeshCache`, cubes stage in the bake, 3 verification tests, cache instantiated in the app behind `r_voxelCachedGeometry` |
| `ee7cb20` | Per-edit invalidation, `ExecuteIndirect` draw path, cvar defaulted on |
| `7975cab` | Crash fix: `mark_shell_voxels_kernel` indexing a page that does not exist |
| `59e371d` | Geometry Cache debug panel + live A/B toggle |
| `fd8a583` | `regenerateMips()` after a decode — the coarse-LOD gap, closed |
| `7e80692` | The per-frame Cubes extraction deleted, both halves (−380 lines) |

### What §4's plan got wrong

1. **"Delete the per-frame graph" is only half the Cubes path.** `buildScanGraph(2)` is
   hardcoded; LOD0 and LOD1 go through `extract_shell_voxels_lod_kernel`
   (`voxelRenderManager.cpp` ~493). Both read the pool every frame and both must go.
2. **`VoxelMeshCache` and `VoxelBakePipeline` had never been instantiated outside the
   tests.** Step 2c presupposed an app-side cache that did not exist; wiring it was most of
   shift 7's second half.
3. **`mark_shell_voxels_kernel` requires `blockDim == lodDim`.** It assigns one thread per
   column and does not stride. The old graph only ever ran it at LOD2 (8×8), where the
   meshing block size of 16 was accidentally sufficient. At LOD0 with 16 it marks a quarter
   of each chunk. **Caught by the verification test on its first run** — this is the whole
   argument for having written that test first.

### Two more hazards found by building it

- **Shell marking reads *negative* face neighbours** (`gx-1`, `gy-1`, `gz-1`), which the
  residency set never pinned. Under the pager a compressed neighbour answers "air", so every
  boundary voxel looks exposed and the chunk grows a wall of cubes along its lower faces.
  Residency is now 11 chunks per chunk: the 8 forward ones the mesh reads plus the 3 backward
  **face** neighbours. Not the diagonals — the marking never samples those.
- **The kernels assume every chunk in a job has a page.** The bake feeds them the job's
  chunks directly, and a job legitimately contains chunks with no density. The editor's world
  comes up EMPTY, so priming queued the whole grid and it faulted on the first tick. Fixed in
  the kernel (residency test) *and* in priming (scan the host page table, queue only chunks
  with density, keyed on `getTableVersion()` so streamed-in and voxelised chunks are caught —
  the edit callback only announces what `RockModifierSystem` rewrote).

### Shift 11 — the pager's edit path is safe; the store is not yet real

| Commit | What |
|---|---|
| `0d49ce3` | `ResidencyMode::Forced` — encode-then-evict for the edit path, +2 tests |
| `35769a7` | `materialise()` routed through the pager, `markWritten()`, pin scope guard, +3 tests |

**Forced residency forces the ENCODE, never the eviction.** A dirty slot holds the only copy
of somebody's density and a pinned one is being read right now; neither is ever taken by force.
`flushDirtyForSpace()` drives dirty slots through the encoder synchronously and asks again —
the accepted micro-stutter, nothing lost. It stops at the *first* slot it frees, which is what
separates it from `flushAllDirty()`.

**Three things found by building it, all of which will bite the next person:**

1. **`SvoManager::getPage()` is an incomplete view of residency under the pager.** There are two
   parallel structures: `allocPage()` inserts into the page **map** that `getPage()` reads,
   while the pager only ever re-points the page **table**. Anything resolving residency through
   `getPage()` reads *air* for a paged world regardless of what is in the pool. This cost most
   of a debugging session — two wrong hypotheses about the write path before the read path was
   suspected. `PagedEditTest::pagedDensityAt()` shows the correct form.
2. **A single edit still cannot exceed `slotCount`.** Forced eviction cannot help, because the
   chunks it would evict are the ones *this* edit already pinned. Either the arena is sized
   ≥ the largest possible brush footprint (a constraint to assert at startup), or
   `rebuildAndRestamp` learns to stamp in batches of `slotCount` with an encode between them.
   **Not yet decided, and not yet enforced** — today the surplus chunks are dropped with a
   `LOG_ERROR`.
3. **`releaseEmptiedChunks` must not run under the pager.** `freePage()` would hand back a page
   an arena slot owns for life. Currently harmless only because `freePage` resolves through the
   page map the pager never populates — an accident, not a property.

### ~~⚠️ ITEM 4 IS BLOCKED BY A UNIT MISMATCH, NOT BY EFFORT~~ — RESOLVED IN SHIFT 13

> **This section's conclusion is wrong and §0.4.4 replaces it.** The reasoning below is
> correct as far as it goes — the two units really do disagree — but it missed that a
> container's per-chunk blocks are independent, so the two granularities can be reconciled
> by splicing bytes on the host rather than by changing either side. Kept because the
> statement of the problem is still the clearest one in this document.

Hooking the pager's store into the waterfall **cannot be done as an `IBitstreamStore` adapter**,
and this should be settled before anyone starts writing one:

* The pager encodes **one chunk at a time** into a single-chunk container (`maxEncodesPerTick`
  is 1 because `VoxelEncoder` is not reentrant — R4).
* The waterfall stores and moves **packets**: 4×4×4 = 64 chunks in *one* container. Its whole
  value is packet-granular I/O.

A per-chunk store cannot be expressed in a per-packet pipeline without either one packet per
chunk — wasting 63/64 of every packet and defeating the point of the tier — or the per-packet
encode redesign `densityPager.h` already describes: the arena must hold a whole packet at once
and the debounce must become per-packet. **That is the real shape of item 4**, and it is a
design change rather than an adapter.

Until it is done, `HostBitstreamStore` is still the store, so **turning the pager on trades VRAM
for unbounded host RAM**. That is why item 1 (instantiating the pager in the app) is also not
done: it is gated on having a store worth shipping, not on the wiring.

### ⚠️ WHAT STANDS BETWEEN HERE AND THE 1.14 GiB

The per-frame extraction is now deleted (`7e80692`). What remains is **not a flag flip**, and
shift 10 established why by looking rather than assuming:

**`DensityPager` is not instantiated anywhere in `src/`.** `setDensityPager()` is never called.
This is the same shape as the `VoxelMeshCache` discovery in shift 7 — the mechanism is built
and tested, and has never run in the application. Turning it on means:

1. **An owner and a lifetime for the pager**, as `VoxelRenderManager` now has for the cache,
   plus the `setDensityPager()` call into `VoxelBakePipeline`.
2. **Route `RockModifierSystem`'s writes through it** — `makeResident()` → `pin()` → stamp →
   **`markWritten()`** → `unpin()`. Migration step 3, and the one that is not housekeeping: a
   density write the arena does not know about is dropped on eviction, and per §0.1 the
   bitstream is the save format, so that is **user work destroyed silently**.
   - `materialise()` currently calls `SvoManager::allocPage()` directly. With the arena owning
     slots for life that is a second allocator over one pool, so this is a rewrite of
     `materialise()`, not an added call.
   - **Open design question:** an edit is synchronous and all-or-nothing, but the arena is
     bounded. A brush whose footprint exceeds `slotCount` cannot be made fully resident. The
     current code drops chunks it cannot materialise with a warning; under the pager that
     stops being an exceptional path. Decide this before writing the code.
3. **`HostBitstreamStore` must go first, or the reclaim is a lie.** It is one
   `std::vector<uint8_t>` per chunk in a hash map — §3.1's "non-starter at world scale". With
   it behind `IBitstreamStore`, every evicted chunk's bitstream moves to an unbounded host
   heap: VRAM traded for RAM, not saved. `WaterfallStreamer` is what belongs there, and
   `IBitstreamStore` is the seam it goes through.

Only then: `SvoManager` initialised with `slotCount` pages instead of `maxPages`.

### The coarse-LOD blocker is gone

Was item 1 of this list at end of shift 9; closed in `fd8a583`. See below.

### The coarse-LOD gap is closed

`regenerateMips()` runs inside `DensityPager::decodeInto()` now, on the caller's stream. It
was documented as the caller's job because the mip kernel lives in `RockModifierSystem`; that
was true of the kernel and false of the work, and none of that class is needed to launch it.
`CoarseLodsAreRebuiltWhenAChunkIsPagedBackIn` covers it and **is verified in both directions**
(561 LOD1 mismatches with the call removed).

### A note on the tests, worth keeping

Two of this refactor's tests were initially green for the wrong reason, and both times the
*reference* was the problem rather than the assertion:

- Every bake fixture allocates a page for every chunk, so the bake had **never** been handed a
  chunk without one. That is why the startup crash reached the editor.
- The mip test's first reference read LOD1 before eviction — which is zeros, because the
  pager fixture's `stamp()` writes LOD0 only. It would have passed against a build that never
  generated mips at all.

**Check what a new test compares against, not just what it asserts.**

And a third instance of the same lesson, from shift 10: deleting
`extract_shell_voxels_lod_kernel` broke both Cubes verification tests at once. It is their
**oracle** — the cached path reuses mark/scan/pack, so a test written against those compares
an implementation with itself. The kernel is therefore kept despite nothing in the engine
calling it, and its header says so. Do not finish the job.

### ⚠️ Do not delete the Geometry Cache panel's default-on

`EditorUI::showGeometryCache` defaults true and carries the `r_voxelCachedGeometry` checkbox.
It is the only runtime comparison the cached draw path has, and since shift 13 it means
something different for each representation:

* **Cubes:** off draws *nothing*. Their per-frame extraction was deleted in `6bb31e1`, so
  the toggle selects "cubes or no cubes" and is diagnostic rather than comparative.
* **Mesh:** off falls back to the per-frame SmoothPool, which is still there. So for a
  SmoothMesh scene this **is** the A/B — and it is the only way to see the cached draw
  path's output next to the path it replaced.

The panel's tooltip states both. The headless comparisons remain the Cubes ones above.

---

## 4. Where shift 7 picks up — THE CUBES REFACTOR (the shift-6 plan; see §4a)

**Start a fresh shift for this.** Shift 6 surveyed it, got the developer's decision (below)
and stopped without cutting into it, because the change is only correct in one piece and a
half-finished draw path is the one state nothing else can proceed from.

### ⚠️ Decision already taken — do not re-ask

Shift 6 raised that caching Cubes forces the **step 2c draw rewire**, whose correctness is
"does the picture look right" and which no test in this repo can answer. The design
deliberately sequenced 2c last for exactly that reason:

> Wiring it in the same pass as the pieces underneath it would mean a visual bug and a
> logic bug arriving together with no way to tell them apart. — design.md §5

**The developer chose to proceed anyway, with the whole refactor in one pass, accepting
that the draw path lands unverified.** That is a legitimate call — the alternative stalls
Phase 1 indefinitely — but it changes what "done" means here: **tests passing will NOT mean
this works.** Nothing in the suite renders. Budget real time for a visual pass afterwards,
and expect any regression to look like missing or duplicated geometry that is not
attributable to a single change.

### The change, in dependency order

1. **A `ShellInstance` cache pool.** `MeshBlockAllocator` counts *elements*, not bytes, so
   it is reusable as-is with an 8-byte element. Its own pool, not the vertex one — different
   element size. A `ShellInstance` is 8 bytes against a 60-byte vertex, so caching one per
   loaded chunk is cheap; §R2 says this can be afforded for *every* loaded chunk.
2. **A cubes stage in `VoxelBakePipeline`.** Extract the chunk's shell instances while its
   density page is still resident — mark → scan → pack for **one chunk**, using the existing
   `render.ptx` kernels — and publish the block alongside the three mesh LODs. This is §R2's
   actual resolution: stop treating Cubes as a second pipeline and make it *a fourth thing
   the bake produces*.
3. **Per-chunk `ExecuteIndirect` (step 2c).** `IndirectVoxelPass` currently issues one draw
   over a packed per-frame list; it becomes one `ExecuteIndirect` per LOD over the record
   table, because each LOD needs its own `getWorldMatrix(lod)`. `cmdSigDrawInstanced` already
   exists and `cache.buildDrawLists()` already produces the items — design.md §5 has the
   loop written out.
4. **Delete the per-frame graph.** `voxelRenderManager.cpp` ~line 1000: memset →
   `find_active_chunks` → `mark_shell_voxels` → scan → `pack_shell_voxels`, plus
   `m_scanGraph`/`m_scanGraphExec`/`m_findChunksNode` and the double-buffered
   `m_dShellInstances`. §R2 notes this graph is the most expensive thing in the Cubes path,
   so it going away is a win in its own right. `clearInactiveRepresentation()` goes too —
   with one allocator and one publication protocol there is no second representation to
   clear.
5. **Enable and shrink.** Pager attached by default; `SvoManager` initialised with
   `slotCount` pages instead of `maxPages`. **This is the payoff and none of it has been
   collected yet** — every shift so far has built mechanism.

### The one thing that *is* headless-provable, and is worth doing first

Before the draw rewire, assert the **cached** shell instances for a chunk match what the
**current per-frame graph** produces for that same chunk. That test is cheap, it is the only
part of this refactor a machine can check, and it is what makes the eventual switch
attributable: if the picture is wrong afterwards and this test passes, the bug is in the
draw path and nowhere else.

### Also still outstanding from earlier shifts

3. **Route `RockModifierSystem`'s writes through the pager**: `makeResident()` → `pin()` →
   stamp → `markWritten()` → `unpin()`. This is where §3.4's hot-chunk pinning pays off, and
   it is what makes a gizmo drag cost one encode instead of 120. **`markWritten()` is not
   optional** — a density write the arena does not know about is dropped on eviction.
4. **Then** the packet-granularity encode described under the gaps below.

### Phases 2–6 — not started, and one decision already made

Nothing on the roadmap past Phase 1 has been touched. One design answer is already given
and should be honoured rather than re-litigated:

> **Phase 6 (live per-LOD budgets): resize by re-allocating.** The developer confirmed that
> changing a cache budget on the fly should allocate a new VRAM pool, destroy the old one,
> and let the streamer re-populate naturally. **No data migration between pools.** For a
> transient cache that is the safest and most robust option, and it avoids an online
> compactor's worth of complexity for a control the user touches rarely.

### Known gaps deliberately left

- **Encodes are one chunk at a time**, so each pays 44 bytes of container overhead for
  ~2.7 KiB of payload — and `packetSpace.h` opens by explaining that per-chunk encoding is
  close to the worst thing you can do with this codec. ~~Getting to packet granularity needs
  the arena to hold a whole packet and the debounce to be per-packet — a design change.~~
  **Superseded by §0.4.4:** the per-chunk containers are spliced into a packet container on
  the host, so the pager's granularity stays a detail of the pager. The overhead per encode
  is unchanged and now transient — it disappears at the splice.
- **`HostBitstreamStore` is a placeholder** — one allocation per chunk, which §3.1 says
  does not scale. `IBitstreamStore` is the seam to `WaterfallStreamer`, and §0.4.4 lists
  what the adapter through it now needs.
- **LOD1/LOD2 are not regenerated after a decode.** The decoder reconstructs 32³ only, so a
  decoded chunk is correct at LOD0 and stale at the coarser levels until `regenerateMips()`
  runs on it. The mip kernel lives in `RockModifierSystem`, which is why this waits for
  step 3.
- **`VoxelStreamer::fenceAgainst()` is not called** by the pager. It matters once the
  streamer and the pager can write the same pages, which is step 3 (design §R5).
- **Nothing outside the pager sets `SVO_PAGE_COMPRESSED`.** With the pager unattached — the
  default — the state is inert and the density path is byte-for-byte what it was.

---

## 5. Environment notes

- **Builds need vcvars.** The shell has no MSVC environment. Write a `.bat` calling VS
  **18** Community's `vcvars64.bat` and run that — inline `cmd /c "...vcvars64.bat" && cmake`
  from Git Bash gets its quoting mangled.
- **⚠️ NAMING TARGETS SKIPS THE PTX DEPLOY. Fixed in `build_release.bat`; the lesson
  applies to any other by-name build.** `PostBuild.cmake` deploys compiled PTX
  through dedicated `deploy_ptx_*` targets rather than a `POST_BUILD` step, because editing
  a kernel relinks nothing and a `POST_BUILD` copy would never fire — its comment explains
  this at length. Those targets are in `ALL`. But `cmake --build --target CudaAlgoTests
  EditorApp` **does not build `ALL`**, so the wrapper skipped them and reintroduced exactly
  the staleness the CMake was written to prevent.

  The symptom: `ptx_intermediate/voxel_encoder.ptx` two minutes old, `shaders/voxel_encoder.ptx`
  a **day** old, and `CudaAlgoTests` faulting with `0xC0000005` and no stack, because it
  launched a kernel whose signature had gained two arguments in source only. Nothing about
  that points at the build. **If a kernel change appears to do nothing, or a test faults
  inside the driver, compare those two timestamps first.**
- **`ctest` alone does not reconfigure.** A new `add_test` is invisible until a build has
  run. Build, *then* test, or the new entry silently does not run. **And check it actually
  ran**: a new entry that reports `Passed` in 0.01 s has matched no fixture at all, which
  looks exactly like a fast test. Shift 16 lost a cycle to that.
- **Run the `.bat` wrappers through PowerShell, not through Git Bash's `cmd /c`.** The Bash
  tool mangles `cmd /c <file>.bat` often enough to be untrustworthy — it drops into an
  interactive prompt and the command silently does not run, which reads as a build with no
  output rather than as a build that never happened. `cmd.exe /c "<absolute path>.bat"` from
  PowerShell is reliable. Anchor the cwd first (see the note above).
- **The shell's working directory persists between commands.** `cmake --preset release`
  resolves `CMakePresets.json` relative to the cwd, so a build launched after a command
  that `cd`-ed into the build directory fails with "Could not read presets" — which reads
  like a broken preset file and is not. Anchor the cwd in every build invocation.
- **Validate against Release, not Debug** — `-G` in Debug PTX blows the register budget.
- A **CMake deprecation warning** from the vendored `d3d12memoryallocator` appears on
  reconfigure. Pre-existing, not a compiler warning, not ours.
- Presets: `ctest --preset correctness` (excludes `*Benchmark*`), `--preset benchmarks`.
