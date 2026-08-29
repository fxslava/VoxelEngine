# 11 — Currency audit of the existing documentation

Every pre-existing design document checked against the code at `develop` @ `d04448a`.
The question asked of each was narrow: **would a reader acting on this today be wrong?**

> **Status: all findings below have been applied.** Each document was either corrected in
> place or given a banner marking what it no longer describes. This page is kept as the
> record of *what* drifted and *why*, which is the part a future audit needs. Nothing in
> `src/` was changed — the one code-side item is flagged at the end.

## Verdicts

| document | last commit | audited against | verdict | fix applied |
|---|---|---|---|---|
| `docs/virtualGeometry/virtual-geometry-pipeline.md` | 2026-08-27 | `f7de4f6` (**39 commits behind**) | ⚠️ **mostly current, §4 and §10 materially wrong** | §2.4, §4.1, §4.2, §9, §10 rewritten; re-stamped `d04448a` |
| `docs/virtualGeometry/global-page-manager-proposal.md` | 2026-08-23 | `f7de4f6` | ✅ **superseded — it was implemented.** Status line said "no source changed yet" | status → IMPLEMENTED, with a then/now table |
| `ARCHITECTURE_ROADMAP.md` | 2026-08-26 | — | ⚠️ **current in intent, three "Completed" entries stale** | three entries corrected; *Next* item 2 marked landed |
| `docs/packetStreaming/design.md` | 2026-08-14 | `6a6c1db` | ⚠️ **§7 wholly stale; header size wrong** | §7 rewritten; §0 byte counts corrected |
| `docs/virtualVoxelPaging/design.md` | 2026-08-14 | `6a6c1db` | ❌ **describes a superseded architecture** (`VoxelMeshCache`, `VoxelBakePipeline`, a job queue) | HISTORICAL banner + name-map table |
| `docs/astCsg/design.md` | 2026-08-14 | `6a6c1db` | ⚠️ **status line contradicts its own landed table** | status corrected; landed-since and retired-opcode notes added |
| `docs/voxelEncoder/waveca_audit.md` | 2026-08-14 | `35c0691` | ⚠️ **accurate except the header size correction, which is itself now stale** | second correction note added (16 → 24 B) |
| `docs/voxelEncoder/article.md` | 2026-08-14 | — | ✅ **current** — a paper on the codec's motivation, not an API description | none needed |
| `docs/renderGraph/spec.md` | **2026-04-05** | v1.1, April | ❌ **API incomplete; references a file that does not exist** | → v1.2: missing intents, `compile()`'s contract, GPU zones; `tech_debt.md` refs removed |
| `src/compute/design.md` | **2026-04-04** | April | ❌ **obsolete** — wrong paths, wrong type names, SVO listed as future work | HISTORICAL banner + corrections table |
| `docs/api_spec.md` | 2026-08-13 | v0.10.0, April content | ❌ **obsolete** — the changelog stops at April; 38 kLOC of `engine_compute` is absent | FROZEN banner + known-wrong-specifics table; changelog preserved |

---

## `virtual-geometry-pipeline.md` — mostly excellent, two sections wrong

This is the strongest existing document and overlaps heavily with this pack. Its §0–§3,
§5–§8 read true against the current code. **But its audited revision `f7de4f6` is 39
commits behind HEAD**, and one of those commits is
`57f21fe refactor(voxel): one ledger over the whole density pool, nothing reserved` —
which invalidates §4.1 head to foot.

### §4.1 "Density VRAM — statically partitioned" — **false**

| claim | reality |
|---|---|
| `SvoManager::initialize()` claims `maxPages` into `m_lod0Reserve` | **`m_lod0Reserve` does not exist.** Grep: no match anywhere in `src/`. |
| `initializeCoarseCascade(lod, n)` claims `n` pages into `m_coarseReserve[lod]` | signature is `initializeCoarseCascade(uint32_t lod)` — one parameter (`svoManager.h:231`). `m_coarseReserve` does not exist. |
| `CoarsePagerConfig::pagesPerCascade` default `{0, 2048, 1024, …}` | `CoarsePagerConfig` has exactly one field, `cascadeCount` (`coarsePager.h:22-24`). |
| `CoarsePager` owns `DensityArena m_arena[SVO_MAX_LODS]` — ten LRUs | **`CoarsePager` has no `DensityArena` at all.** The only two in the engine are `DensityPager::m_arena` and `VoxelLayerCache::m_arena`. |
| "no page moves between cascades" | every cascade registers with the one `GlobalPageManager` (`coarsePager.cpp:71`) and `CoarsePager::makeResident` **never allocates** — it reads `m_pages->pageOf(key)` and returns `ArenaFull` if the shared ledger has none (`coarsePager.cpp:233-240`). Allocation is Phase 3's `planResidency`. |

The verdict line should now read: *one physical pool, one ledger, no partition, no
per-cascade LRU.*

### §4.2 — two stale mechanisms

- "when `deadFraction ≥ 0.35` … `compactAndSwap()`" — **there is no threshold.**
  Compaction is unconditional every frame (`pingPongMeshCache.cpp:437`, and commit
  `da054e7` "the buffer is compacted every frame, and no threshold decides it").
  `deadFraction()` survives as a statistic only.
- "`enforceBudget()` runs `planMeshBudget()` over distance-sorted candidates … demoting to
  a coarser LOD before evicting" — **capacity is now the only input.** Distance only
  orders the sweep once the ceiling is already breached (`voxelRenderManager.cpp:476-504`;
  commit `2cf8536` "capacity-only eviction").

### §10 open items — two resolved

- **#3 "Static per-cascade page partition"** — resolved, see above.
- **#4 "The GPU mesh indirection table is published but unread"** — still true; draw args
  are still built on the CPU each frame (`buildCachedMeshCommands`,
  `voxelRenderManager.cpp:691`).

### §9's cross-doc note needs one nuance

It says `packetStreaming/design.md` §7's "not yet consumed by the density path" still
holds. Half true now: `WaterfallBitstreamStore` **is** installed as the
`TieredBitstreamStore`'s durable tier (`editorVoxelWorld.cpp:914-923`) — but nothing ever
calls `put` on it in production, so no density flows through it either way. See
[09](09-risks-and-debt.md) C2.

**Recommended fix:** update §4.1, §4.2 and §10, and re-stamp the audited revision.
Everything else survives.

---

## `global-page-manager-proposal.md` — the proposal shipped

Status line reads **"structure for review. No source changed yet."** All four brief items
have since landed, and the document's own recommendation ("promote the existing
coordinator … §4 offers `GlobalPageManager` as a thin facade") is exactly what was built:
`GlobalPageManager` holds a `CascadeBudgetCoordinator` plus one `CascadePageOwner` per
cascade and adds no second ledger.

| proposal item | status then | status now |
|---|---|---|
| 1. Remove cascade-local LRUs | "Not done — `CoarsePager::m_arena[SVO_MAX_LODS]`" | **done** — no `DensityArena` in `CoarsePager` |
| 2. Global allocator across all LODs | "Exists, strangled — `config.maxLod = 1`" | **done** — `budget.maxLod = SVO_MAX_LODS` (`simulationEngine.cpp:141`) |
| 3. Global priority over local LRU | "hard order, not a score" | unchanged, and deliberately so (invariant I8) |
| 4. PTE invalidation callback | "socket exists, plugged into nothing" | **done** — `CoordinatorResidency::onPageRevoked` has a body (`coordinatorResidency.cpp:114-125`) |

**Recommended fix:** change the status to "implemented", or fold the §4 facade description
into `virtual-geometry-pipeline.md` and archive the rest.

---

## `ARCHITECTURE_ROADMAP.md` — three stale "Completed" entries

The governing rules and the *Next* section read true. Three entries in **Completed** do not:

1. **"`CascadeBudgetCoordinator` … Wired for LOD0."** — wired for all eleven now.
2. **"`PingPongMeshCache`'s threshold-driven compaction … being superseded"** — already
   superseded; there is no threshold.
3. **The bolded paragraph "A pager that owns its ledger spans only the cascade it
   registers. `DensityPager`'s private `GlobalPageManager` is built with `maxLod = 1` …
   `CoarsePager` and every `VoxelLayerCache` keep the built-in LRU."**
   This describes the **fallback** path as if it were production. `m_ownedPages` is
   constructed only when no manager was injected (`densityPager.cpp:53-68`); the wired
   path injects the shared one before `initialize`. And `CoarsePager` keeps no LRU —
   only `VoxelLayerCache` does.

Also worth noting for *Next* item 2 ("Migrate the coarse cascades"): **substantially
landed** — every cascade is registered with the one ledger and the coarse pager allocates
nothing. What remains of that item is wording about `requestPage()` as a chain operation.

---

## `packetStreaming/design.md` — §7 is entirely stale

**"§7 What this does not do yet — It does not decode."** All three stated blockers are gone:

| blocker as written | reality |
|---|---|
| "`mega_cellular_decoder_kernel_256` writes to `chunkIdx * 32768` with no page indirection" | `decodeBatchAsync` takes `d_pageIndices` **and** a `chunkMask`; the kernel ranks its own bit to find its destination page (`voxelDecoder.h:20-30`) |
| "`VoxelDecoder::decodeBatchAsync` uses a fixed `m_stream`" | it takes `CUstream stream = nullptr` and honours it |
| "the X↔Z transpose … is a trap" | unchanged, still worth the warning |
| "`VoxelStreamer` remains what fills the page pool" | **false** — Phase 3 of the geometry frame is what fills it; `VoxelStreamer` is a radial prefetch and a ticket-queue servicer |

**§0 numeric drift:** "a 16-byte header and a 20-byte TOC entry", "36 bytes of container
overhead per chunk". `VoxelBitstreamHeader` is now **24 bytes**
(`static_assert(sizeof(VoxelBitstreamHeader) == 24)`, `voxelCodec.h`) — the occupancy
`lo`/`hi` words were added. Overhead is 44 bytes, not 36.

The rest — packet geometry, tier design, the I/O pool, the eviction model — reads true.

---

## `virtualVoxelPaging/design.md` — describes a superseded architecture

It is the ancestor of the current pipeline and its §0–§4 reasoning is still worth reading,
but its concrete nouns are gone:

| document says | code has |
|---|---|
| `VoxelMeshCache` | `PingPongMeshCache` |
| `VoxelBakePipeline` + job queue | `VirtualGeometryManager`, four phases, no queue (commit `0d82243` "the job queue is gone") |
| `MeshBudgetRings::budgetVertices` | `MeshBudgetCeiling::budgetVertices` (`meshBudget.h:16`) |
| `voxelRenderManager.cpp:809` = `extractSmoothMesh` | line **2262** |
| `rockModifierSystem.cpp:697` = `cuStreamSynchronize` | line **692** |
| `MeshBlockAllocator` backs the mesh cache | it backs `VramPacketManager` only (`vramPacketManager.h:165`) — the doc's own §5 already noted this |

Its §5 status table is the one `virtual-geometry-pipeline.md` §9 already corrected.

**Recommended fix:** mark it *historical — superseded by
`docs/architecture/04-virtual-geometry.md`* and keep it for the sizing measurements, which
are still the derivation of the mesh pool's size classes.

---

## `astCsg/design.md` — internally contradictory

The **status line** says *"everything from the compiler (§3) onward is still design only."*
The **second table immediately below it** lists the compiler, the ISA, the SDFs, the
interpreter, the evaluator and the scene migration as landed — and they are:
`compileCsgProgram`, `csgContracts.h`, `csg_eval.cu`, `CsgEvaluator` all exist and run
every frame.

The status line was not updated when revision 2 landed. Everything else in the document
checks out, including the two "knowing departures".

One addition it does not know about: `compileCsgPageProgram` — the query-box subdivision
that makes an overflowing box split rather than read as empty (`csgCompiler.h:53-79`).
That is load-bearing enough to deserve a §3 subsection.

---

## `waveca_audit.md` — accurate, except its own correction

The audit body reads true. The **"Correction (post-implementation)"** note at the top says
the fully-solid figure "omitted the 16-byte stream header" and settles on **65 574 B**.
The header is now **24 bytes**, so the figure is 65 582 B. The constant `65574` is still
hardcoded as a printed baseline in `tests/suites/test_volumetric_prep.cpp:494`.

Cosmetic — it is a printed ratio, not an assertion — but it is exactly the kind of number
a later reader would trust.

---

## `renderGraph/spec.md` — incomplete API, dangling reference

Structurally still correct: virtual resources, the three resource classes, the linear
barrier list, the limitations. What has drifted:

| gap | evidence |
|---|---|
| **`readIndirect` is undocumented** — not in §4's API list, not in §3.2's state table | `rgBuilder.h:36`; maps to `INDIRECT_ARGUMENT` (`renderGraph.cpp:193`). It is what `IndirectVoxelPass` uses for every `ExecuteIndirect` buffer. |
| **`setShaderResourceState` is undocumented** | `rgBuilder.h:33`; `shaderResourceOuts` → `PIXEL_SHADER_RESOURCE` (`renderGraph.cpp:190`) |
| `writeDepthStencil(handle)` signature | actually `writeDepthStencil(handle, bool clear = true)` |
| **`compile()` returns `bool`** and can drop the frame | `[[nodiscard]] bool compile()`; on allocation failure it flushes retired transients and retries once, then returns false rather than recording against a missing resource (`renderGraph.cpp:120-155`). §3.2 documents none of this. |
| **GPU timestamp integration** | `setGpuProfiler()`; `execute()` opens one zone per pass, bracketing the pass's commands but *not* its barriers (`renderGraph.cpp:252-260`) |
| **`tech_debt.md` does not exist** | referenced five times (§1, §3.2, §4, §7). Nothing at `tech_debt.md` or `docs/tech_debt.md`. |

The five §7 limitations are all still true.

---

## `src/compute/design.md` — obsolete

April 2026, and it describes a particle-simulation engine with the SVO as future work.

| document says | reality |
|---|---|
| `src/compute/graph/nodes/emitterNode.h`, `forcesNode.h`, `collisionNode.h` | nine PascalCase nodes; **there is no `ForcesNode`** — `KinematicsNode` took that role |
| `src/scene/components/simComponents.h` | `src/scene/simComponents.h` |
| `ParticleSoA` | `ParticleSlice` (`simContracts.h:19`) |
| `LagrangianSimulationComponent` "owns DX12 resources and `CUexternalMemory`" | it is `{ graphId, SimDataBundle, isGraphBaked }` — three fields. Particle memory comes from `CudaParticlePool`, a bump allocator inside `SimulationEngine`. |
| `simEngine.update(registry, dt)` | `update(registry, dt, waitValue, signalValue)` |
| §5 lists "Sparse Voxel Octree (SVO)" as a **planned extension** | `src/compute/svo/` is 38 kLOC and is the engine |
| §5 lists "Heightmap Interop" as planned | heightmaps are purged engine-wide (`svoManager.cpp:813`) |

**Recommended fix:** delete, or reduce to a one-page note on the `SimGraph` / `iSimNode`
particle subsystem, which is the only part it still describes.

---

## `api_spec.md` — obsolete

Header says `v0.10.0`, April 2026. The changelog's newest entry is April; nothing after it
is recorded.

- **The `HybridPipeline` pass table lists 6 passes. There are 12.** Missing:
  `IndirectVoxelPass`, `PageIdFeedbackPass`, `WorldPosProbePass`, `DebugViewPass`,
  `GridPass`, `CursorBoxPass` (`hybridPipeline.h:17-40`).
- **`renderer::vertex` is documented as 48 bytes** with four fields. It has **five** —
  `tangent` was added — so it is **60 bytes**, which is also `PingPongMeshCache::kVertexStride`
  and the stride the shell shader's input layout declares.
- `SimulationEngine::update(entt::registry&, float dt)` with *"DX12 fence sync and ECS
  iteration currently stubbed"* — neither is stubbed, and the signature has four parameters.
- `ParticleSoA` / `EnvironmentPayload` field lists no longer match `simContracts.h`.
- `CollisionNode` listed **Planned**; it is implemented (`src/kernels/collision.cu`).
  `ForcesNode` listed Planned; it does not exist.
- No mention of `EditorApp`, which is the actual application.

**Recommended fix:** this one is worth either a real refresh or deletion. As a
"specification" it is currently the most likely document to mislead, because its form
promises completeness.

---

## What was done

All eleven documents were brought into line. Two treatments were used:

**Corrected in place** — where the document still describes the right subsystem and only its
facts had drifted: `virtual-geometry-pipeline.md`, `ARCHITECTURE_ROADMAP.md`,
`packetStreaming/design.md`, `astCsg/design.md`, `renderGraph/spec.md`, `waveca_audit.md`,
`global-page-manager-proposal.md`.

**Bannered rather than rewritten** — where the document describes an architecture that is
genuinely gone, and rewriting it would mean deleting a historical record that still has value:
`virtualVoxelPaging/design.md` (HISTORICAL), `src/compute/design.md` (HISTORICAL),
`api_spec.md` (FROZEN). Each banner names what is still true in the document, points at this
pack, and tabulates the specific claims a reader would otherwise act on.

Nothing was deleted. `api_spec.md`'s changelog and `virtualVoxelPaging`'s measured vertex
distribution are both still the best record of their subjects.

### One code-side item, not applied

`tests/suites/test_volumetric_prep.cpp:494` prints `65574` as a hardcoded baseline for the
fully-solid chunk size. `VoxelBitstreamHeader` grew from 16 to 24 bytes, so the figure is now
65 582. It is a **printed display constant, not an assertion** — nothing fails — but it emits a
stale number that a later reader would reasonably trust. Left alone because this pass was scoped
to documentation; it is a one-line change whenever you want it.

## The recurring failure mode

Worth naming, because it is not neglect. Four of these documents carry an **"Audited revision"**
header, which is exactly the right practice — and three of them then drifted anyway, because a
later `docs:` commit edited the file without re-reading it against the code and left the hash
where it was. A stale audit that advertises a recent hash is worse than one that admits its age.

`virtual-geometry-pipeline.md` now carries an explicit re-stamping rule in its header for this
reason. The same rule is worth applying to any document that names a revision:

> **If you edit a doc without re-verifying it, do not move its hash.**
