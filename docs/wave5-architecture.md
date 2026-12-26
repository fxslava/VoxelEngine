# Wave 5 virtual geometry contract

The [before diagram and violation inventory](wave5-audit.md) describe 226a1cc. This contract describes the adaptive editor in 57f1024. See the [measurements and decisions](wave5.md) for what has passed. A diagram edge means data dependence. It does not imply a host wait.

## After integration

```mermaid
flowchart TD
    C[Camera and scene configuration] --> V[Vista nested cubes and occupied roots]
    G[GBuffer] --> P[PageID unique list and epoch]
    P --> F[Desired cascade keys and camera cut]
    V --> A[AdaptiveResidency • headroom and family refinement]
    F --> A
    B[Measured pressure and floor] --> A
    A --> N[Logical leaves and ancestor closure]
    N --> Q[VirtualGeometryFrame • rank additions and leaf victims]
    Q --> U[CUDA mesh plan and GlobalPageManager]
    Q --> D[DX12 Residency plan]
    U --> H[Density owners • halo and page tables]
    D --> S[Staged sources • padded slots]
    H --> K[GPU estimate • completion event • extract and compact]
    S --> T[GPU count • prefix • emit and cap]
    K --> L[Ready meshes and measured empty answers]
    T --> L
    L --> O[AdaptiveResidency selectCover]
    N --> O
    O --> M[Selected keys • heat their resident mirrors]
    M --> Q
    O --> R[Backend draw packet and graphics fence]
    R --> G
    R --> B
    E[EditorApp • shared Sculpt panel] --> W[Private sampler and brush GPU worker]
    W --> X[TerrainStore transaction • immutable preview]
    X --> I[World bounds and generation at each LOD]
    I --> J[Deduplicated retained replacements • focus first]
    J --> K
    J --> T
    X --> Z[Commit journal or withdraw]
    Z --> I
```

### Ownership and order

1. **Camera admission.** The renderer supplies the eye, projection and feedback epoch. The first editor tick can bootstrap before a focal length is available. A pager receiving a viewer position for sorting alone keeps its explicit pull requests. A cut resets feedback history. In the adaptive path, a delayed observation is consumed once. Desired feedback authorizes split candidates. Occupancy, budget and stable family history decide whether to fund them.
2. **Logical identity.** At the policy boundary `(lod,x,y,z)` uses coordinates of that cascade. CUDA run anchors convert at the boundary. Reserve required ancestors, rank guarantees and coarse parents before detail, protect the needed closure and age only the selected run at its actual cascade. A fallback is disjoint from its children. The same key may have a persistent mesh and no density mirror on CUDA. A missing mirror requires a camera request.
3. **Budget.** The scene mesh setting funds both ping-pong buffers together. The shared per-step ceilings are 24 camera mesh admissions and eight retained replacements. Device limits can reduce either. Authoring does not consume an admission. CUDA may acquire additional owners for halos. Its allocator protects needed dependencies and retires cold leaves through the registered owner so the page table and ledger stay coherent. DX couples geometry and padded density lifetimes. `AdaptiveResidency` prices split families, applies the cut test, computes headroom and provides the warm retention and floor recovery rules.
4. **Publication.** Backend commands stay behind the existing geometry phase, residency, sampler and dispatch interfaces. CUDA orders streaming, estimate completion, compaction and graphics with events and imported fences. DX uses its compute ring, staged table flips and graphics waits. The editor avoids an unconditional CUDA graphics drain each Present. Resource rebuild and shutdown still require completion. CUDA no longer builds the otherwise unused record-wide draw list during ordinary cached rendering. Diagnostics may request extra work.
5. **Editor.** One ImGui implementation owns both modes, eight entries each, keyboard modifiers, tooltips, contextual options, presets and session recall. The active input clock supplies elapsed seconds. Linear tools use rate times elapsed seconds. Blend tools use `1 − exp(−rate × seconds)`. Spatial subdivisions share the frame interval. A stamp remains a discrete gesture. Misses break interpolation. Stationary valid input supplies one ray each frame without a movement threshold.
6. **Authoring.** One worker takes the current ray from a single slot, resolves hits, runs the private device brush, rebuilds touched ancestors, then publishes one regional preview per valid continuous sample, including quantized no-ops. EditorApp can perform camera and editor work in parallel. Before geometry planning it joins that sample only. Worker exit, misses and exceptions wake the frame too. Release and persistence are independent. The join prevents a backlog at the cost of longer frames on slow GPU jobs or cold storage. A 64-brick picking window checks page revisions. A second 64-brick window caches unmasked voxel input only for the open transaction. The new mask can only grow and the worker resolves it before every brush or filtering read. Each window holds at most 2 MiB of sample data.
7. **Invalidation.** The sparse terrain index clips world support at each cascade. The neighborhood includes negative sampling owners, gradient support and affected ancestors. Seven negative neighbors have a dedicated count. Gradient and cascade counters describe additional invalidations. Affected keys are deduplicated and carry their revision forward even when nonresident. Retained work reuses its slot and LOD. CUDA uses an immutable snapshot across estimation and publication with same-stroke supersession checks. The next update schedules the latest outstanding version. Cancellation withdraws the preview. Commit writes final page versions once and preserves history.
8. **Limits.** The input guard is 8,192 rays and 65,536 spatial dabs per stroke. An interactive root caps staged payload at 32 MiB. Retained immutable views can coexist. Each journal checks append space against 128 GiB. Larger preexisting files are preserved. The limits exclude object overhead, other scenes, backups, history indices, archived snapshots and smoothing scratch. Aggregate process and disk bounds remain unproven. There is no new whole-world height allocation, destructive layer conversion or automatic software brush fallback. Tests have explicit reference paths.

## Audit disposition

| Findings | Implemented | Remaining evidence or difference |
|---|---|---|
| 01–04 | Camera bootstrap, shared cut threshold, single-use CUDA observations, normalized trace keys | Independent occupancy adapters, distance configuration and picker readback remain. Verify zero-hit and grouped edge cases across the GPU paths. |
| 05–07 | Selected-key heat per cascade, protected frontier, corrected feedback and physical occupancy counters | Selected keys precede actual raster coverage. An absent mirror cannot be heated. |
| 08–10 | Shared headroom, family refinement, fallback selection, ancestor expansion, admission ceilings and cold retirement | Different physical dependency sets and in-flight work still produce different demand histories. |
| 11–13 | Scene mesh-pair accounting and shared scheduling | CUDA uses a governor and live mask. DX uses delayed capacity counters and a shader cutoff. A shared floor decision still needs a comparable pressure signal. |
| 14–18 | Retained dependency checks, reduced duplicate list work, accelerated occupancy lookup, revised frame pacing | CUDA estimate readbacks and compaction remain. The DX cap path has no identical CUDA counterpart. Check slope pixels. |
| 19–21 | One input owner, GPU-only interactive dispatch, regional per-sample preview and grouped focus, one palette | Refresh and draw can lag publication. Presets are session-local. |
| 22–23 | Independent ledgers, isolated GPU runs, decision traces, raw images, Present correlation and paired GPU timelines | Actual visible pixels per revision and full GPU parity remain unresolved. |
| 24 | Bounded staged payload and journal append checks | Reclamation, concurrent snapshots and aggregate storage still need long-run gates. |

Keep standalone requests, diagnostics and the explicit adaptive-off path until their replacements pass the corresponding regressions. The shared controller does not subsume physical owners, execution queues or mesh formats.
