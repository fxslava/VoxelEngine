# Architecture Context Pack

A description of the engine **as implemented**, written so a future session can reason
about it without re-reading the tree. Traced from entry points through actual call and
data flow, not from names or directory layout.

[0.8.3 native DX12 terrain defaults and queue ownership](04-virtual-geometry.md) · [Open integration risks](09-risks-and-debt.md)

[0.6.3 Vista ordering, CUDA residency and known viewport fallback](17-vista-and-cuda-residency.md)

## Relationship to the other documents

| document | what it is |
|---|---|
| `ARCHITECTURE_ROADMAP.md` (repo root) | **normative** — the laws the engine is being rebuilt around, and what is still to come. A blueprint. |
| `docs/architecture/*` (this pack) | **descriptive** — what the code does today, including where it diverges from the blueprint. |
| `docs/virtualGeometry/`, `docs/packetStreaming/`, `docs/astCsg/`, `docs/voxelEncoder/`, `docs/virtualVoxelPaging/` | per-subsystem design notes, some predating the current shape. |

Where the two disagree, this pack records the divergence explicitly rather than
silently siding with either. See [09-risks-and-debt.md](09-risks-and-debt.md).

**Before trusting any of the per-subsystem docs, read
[11-doc-audit.md](11-doc-audit.md).** Several were audited against revisions now dozens of
commits behind, and three describe an architecture that no longer exists.

## Reading order

1. [00-overview.md](00-overview.md) — targets, entry points, the frame at a glance
2. [01-data-flow.md](01-data-flow.md) — primitives → voxels → mesh → pixels, end to end
3. [02-generation-and-codec.md](02-generation-and-codec.md) — CSG, voxelization, WaveCA compression
4. [03-streaming-and-residency.md](03-streaming-and-residency.md) — the storage tiers, caches and eviction
5. [04-virtual-geometry.md](04-virtual-geometry.md) — the four-phase geometry frame and the mesher
6. [05-execution-and-sync.md](05-execution-and-sync.md) — threads, CUDA streams, DX12 queue, fences
7. [06-ownership-and-lifetime.md](06-ownership-and-lifetime.md) — who owns what, and when it may be reused
8. [07-module-map.md](07-module-map.md) — modules, classes, dependency direction
9. [08-invariants.md](08-invariants.md) — what must stay true
10. [09-risks-and-debt.md](09-risks-and-debt.md) — correctness, concurrency, scalability, performance
11. [10-open-questions.md](10-open-questions.md) — what to decide next
12. [11-doc-audit.md](11-doc-audit.md) — **which existing docs are still true**, and where each one drifted
13. [12-sector-io-migration.md](12-sector-io-migration.md) — measured frame baseline, and the proposal that answers Q3
14. [13-unified-sector-pager.md](13-unified-sector-pager.md) — sector-granularity streaming: the index pool and the two sort keys (landed), the pager merge (proposal)
15. [14-editor-commands.md](14-editor-commands.md) — editor input, keymap profiles and sculpt interactions
16. [15-clay-and-masks.md](15-clay-and-masks.md) — Clay Build, masks and projection
17. [16-sculpt-stability.md](16-sculpt-stability.md) — input ownership, smoothing, geometry and evaluation

## Evidence labels

Every non-obvious claim in this pack carries one of:

- **[confirmed]** — read directly in the source; a file:line is given.
- **[inference]** — not stated anywhere, but follows from code that was read. Strong.
- **[hypothesis]** — a plausible reading that was not verified. Treat as a question.
- **[unknown]** — named because its absence matters, not because an answer exists.

Nothing here is invented. Where behaviour could not be established from the code it is
labelled `[unknown]` rather than guessed at.

## Provenance

Written against `develop` at `d04448a`, from a full trace of `src/` (≈82 kLOC across
395 files). Runtime numbers quoted in the source comments are reproduced with their
attribution and **were not re-measured** for this pack.

**Exception:** [13-unified-sector-pager.md](13-unified-sector-pager.md) is likewise partly
normative: its Phases 2 and 3 describe code that has landed with tests, its Phase 1 and the
pager merge describe code that does not exist, and it says which is which per section.

**Exception:** [12-sector-io-migration.md](12-sector-io-migration.md) is measured. Every
number in its Part 1 comes from a profiler dump taken for it, with the command given. Where
it disagrees with a figure quoted elsewhere in the pack, it says so and the measured value
wins. It is also the one document here that is partly **normative** — its Part 2 is a
proposal for code that does not exist.
