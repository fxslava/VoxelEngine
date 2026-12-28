# Wave 8.3 · Native DX12 page batching

The Wave 8.2.1 baseline already dispatches eight independent pages together. The scheduling question is **how many jobs pass admission, staging and revision checks in time for a given tick?** Width experiments hold that set fixed. A wave of 64 requires at least 64 ready jobs and enough scratch. A width of 64 alone cannot create more work.

## What actually runs

Source reference is `54a3777` with handoff `f8accb4`. Let N be incoming pages (ready additions and refreshes), S surviving pages and L = N + S. Dimensions are groups, with Z = 1. This diagram shows ordering inside the native geometry queue. It excludes private brush and collision submissions.

~~~text
CPU    regional invalidation → Vista dependencies → grants → immutable snapshots
       → revision recheck → ledger flip → one list with N jobs + S survivors
                              │
GPU    wait graphics(t−2) ────┘
       Generate(281,N)                       128 lanes/group
           ↓ density UAV
       Count(128,N) → ScanPages(N,1)         256 lanes/group
           ↓ each arrow orders scratch
       [CountCaps(L,1)] → Preflight(1,1) → CountFallbackCaps(L,1)
           ↓ scratch
       Compact(1,1) → slot table + indirect draws
           ↓ table and scratch UAVs
       Emit(128,N)     EmitCaps(L,1)     CopySurvivors(S,1)
           └───────────── disjoint ranges ─────────┘
       diagnostics → signal ready(t) → graphics wait → draw → consumed(t)
~~~

Zero incoming pages skip Generate, Count, ScanPages and Emit. CountCaps requires a visible cross-LOD face. With L > 0 the fallback pass is dispatched even when the kernel exits uniformly. Matching stable destinations can skip cap emission and survivor copies. The density timing marker may exist even when N = 0. See [manager](../src/dxcompute/virtualGeometry.cpp), [density recording](../src/dxcompute/density.cpp) and [mesh recording](../src/dxcompute/mesh.cpp).

### Twelve audit answers

1. **Eight pages in one dispatch** — Yes. At N = 8 the control calls Generate(281,8,1) once. A single compute submission also contains several different dispatches.
2. **Work exposure** — All 2,248 groups are in the same dispatch domain. The [shader](../src/shaders/computeDensity.hlsl) maps SV_DispatchThreadID.y to a job and X to a sample in XZY order. Each job has 35,937 valid lanes and 31 tail lanes. The driver and hardware choose launch order and residency. Concurrent execution, register pressure and achieved occupancy require independent counters.
3. **Contiguous descriptors** — One upload starts with N × 32 bytes. A job holds signed XYZ in its cascade, destination slot, world step derived from LOD, CSG program offset, layer table offset and row count. Payload addresses remain relative to one SRV. Source revision travels with the CPU binding and its immutable snapshot. The shader does not check revisions. Mesh input is a separate array of 24-byte pages, incoming first, then survivors, with explicit LOD, slot and visibility bits.
4. **Serialized constants** — CPU staging, CSG compilation, deduplication and descriptor packing loop over pages. Grid and brush constants, the source SRV and the density UAV bind once. A sliced dispatch adds a root job index at chunk boundaries. Width one intentionally pays that cost for each page.
5. **Barriers** — No UAV barrier between independent pages or slices. The density-to-Count barrier protects the whole pool. Later barriers order the scratch producer and consumer stages. No intermediate CPU count readback or per-slice fence.
6. **Publication** — [Residency](../src/dxcompute/residency.h) swaps its CPU next/current tables once before recording. This is a private read set. Compact writes the GPU slot-to-range map and draw commands in a single pass over L. Graphics observes the complete list only after ready(t). CPU upload/readback reuse waits for ready(t−2), while compute destination reuse also waits for graphics consumption at t−2. The preceding vertex buffer is read-only for concurrent graphics and compute. Completion of a matching indirect command does not prove pixel visibility.
7. **Marching Cubes** — [Count and Emit](../src/shaders/computeMesh.hlsl) both use 128 × N groups. Group Y picks the page, X picks a block of 256 cells. ScanPages runs one group per incoming page. Per-block exclusive scans use two 256-word shared banks. Preflight reduces across 11 LODs, checks available coverage and computes the cut. Compact scans 256-page tiles with a carry. Its one-group design orders global placement without a CPU round trip.
8. **Temporary storage** — Per-incoming scratch contains 32,768 cell DWORDs, 128 block offsets and one total. Add 258 DWORDs per physical slot for caps and eight control words. At 32 jobs and 1,536 slots this is 5,796,000 bytes. Live cap offsets begin at N × stride. Density uses 33³ × 4 bytes per physical slot. Mesh has three upload/readback slots, two handle tables, one counters allocation and one queue-ordered scratch resource. The manager rotates two frame indices. Density uploads grow in 64 KiB increments on retired frame slots.
9. **Single-page exclusivity** — One page owns a disjoint row of scratch and its density slot. Splitting dispatches retains every row until emission. Capacity, CPU data readiness and the 16 MiB terrain staging ceiling can reduce N. The ceiling applies to staged contributions including repeated halo owners before upload deduplication. It does not bound the complete upload.
10. **Why eight** — Commit `72e3aae` added a bounded refresh lane alongside 24 camera admissions and expanded scratch to match. Commit `57c2155` shared the limit for pacing across backends. The baseline limit is compile-time. No measured hardware constraint selecting exactly eight was found. Later [focus grouping](../src/compute/svo/virtualGeometryFrame.cpp) relies on space for a 2³ family, including the negative-side consumers of an edited positive halo. Shrinking the refresh grant below eight disables those grouping paths. Dispatch width can go down to one independently.
11. **Content types** — All share Generate. Frozen sectors, overrides and terrain rows reference up to eight snapshot owners. Terrain rows can read a 4,096-byte height tile or 65,536-byte masked voxel brick. CSG executes the job's program after layer composition. Different loop lengths, data dependencies, divergence and upload costs can produce different throughput.
12. **Neighbors** — Rendering evaluates the positive faces, edges and corner from immutable source data. Classification reads only its own slot. Revision and cover dependencies remain real. The separate [Smooth authoring path](../src/dxcompute/authoring.cpp) must generate inputs before its stencil reads six peers or previous faces. It retains its UAV barrier and dependent output pass. Under pressure cap selection also depends on the complete live set.

### From edit to publication

CSG edits intersect regional dirty rectangles with padded page queries. On content-generation changes the manager recomputes resident dependency revisions and repeats the occupancy sweep. Density samples the maximum legacy revision and maximum terrain revision over the eight owners and adds them. Vista protects required ancestors, matches ordinary admissions and chooses dirty retained slots separately. Refresh ordering considers priority, epoch, fine level, visible handoff and focus. A progress grant protects older classes during long holds.

The manager merges funded jobs by priority, stages immutable payloads and rechecks dependencies on generation races. A missing focus-family member can hold the group back for one attempt. Repeated misses may still lead to partial service. Failed additions stay unavailable and stale refreshes keep the previous drawable until replaced. Previous cover and regression checks constrain handoff. This mechanism provides coherent publication **for the selected snapshot**. It cannot guarantee that every neighbor of every brush fits the same generation. Retirement checks pressure cuts and acknowledges protected revisions only when the corresponding GPU result qualifies.

## Experiments

Set these startup options independently. All default to zero. A new process is required for each configuration.

| Option | Range | Effect |
|---|---|---|
| ISOLITH_DENSITY_BATCH | 0–64 | Maximum jobs per Generate call, including callers using the shared density program. Zero takes the full domain. |
| ISOLITH_MESH_BATCH | 0–64 | Maximum incoming jobs per Count, ScanPages and Emit call. Zero takes the full domain. Live-wide cap, allocation and copy passes retain their original scope. |
| ISOLITH_FLAT_GROUPS | 0 or 1 | Linear X workgroups for Generate, Count and Emit. Preserves identical tail guards and group counts. |
| ISOLITH_PACK_CELLS | 0 or 1 | Exact 16-bit cells plus one DWORD per 16 cells. The same choice determines CPU allocation and shader stride. |

Example with eight fixed jobs, density width eight and mesh width four.

~~~text
one upload       J0 J1 J2 J3 J4 J5 J6 J7 | source rows and programs
Generate         [        281 × 8       ]     or X = 2,248
                          ↓ barrier
Count            [ 128 × 4 ][ 128 × 4 ]       or two X = 512
                          ↓ barrier
ScanPages        [    4    ][    4    ]
                          ↓ barrier
live-wide        cap counts → preflight → fallback → compact once
                          ↓ barrier
Emit             [ 128 × 4 ][ 128 × 4 ]       disjoint from caps and copies
publication      one ready fence for the entire snapshot
~~~

[Dispatch slicing](../src/dxcompute/dispatchPages.h) preserves absolute page indices and never rebases the payload SRV. Flat density divides the linear thread index by 35,968 and uses the remainder within the page. Flat MC divides group X by 128 and uses the remainder for the block. The root base is added after decoding, then restored before the next stage. Limits of 233 density or 511 MC pages per flat dispatch keep X ≤ 65,535 even for larger non-editor batches.

For N > 0, the four incoming stages issue ceil(N/D) + 3 × ceil(N/M) dispatches for widths D and M, treating zero as the whole set within API limits. Group totals are 281N for density, 128N each for Count and Emit, and N for ScanPages. Timestamps cover whole stages, including prior barrier effects and intervening command overhead. They cannot isolate barrier cost.

### Memory traffic and fusion

Density already fuses layer selection, height sampling, masks and CSG. It writes 143,748 logical bytes per generated page. Count requests eight DWORD samples per cell, or 1,048,576 logical bytes per page before cache reuse. Emit rereads eight samples per accepted nonempty cell. Cap kernels can reread boundary cells. These operation counts are neither physical bus traffic nor bandwidth measurements.

Count writes cases and within-block offsets to global scratch. ScanPages overwrites block totals with offsets and stores a page total. Compact publishes range starts, then Emit consumes both levels. The packed option uses the final inclusive shared scan to subtract each 16-cell group's origin. The largest relative start is 15 × 15 = 225. Eight bits remain for the MC case. One extra workgroup barrier allows pairs to share a DWORD store without atomics. Emit adds back the exact origin only for active cells.

| Logical storage per incoming page | Control | Packed |
|---|---:|---:|
| Cell descriptors including subblock origins | 131,072 B | 73,728 B |
| Block offsets and total | 516 B | 516 B |
| Total | 131,588 B | 74,244 B |

Both cells sharing a packed word may load it. Reduced allocation and store payload alone do not establish lower memory traffic or faster execution. Fusing classification with page reduction would require synchronizing 128 groups or sacrificing parallelism. Fusing emission before preflight would require over-allocation or a separate reservation scheme. The experiments keep explicit stage boundaries and deterministic order. Unrelated families can share every incoming stage, while live coverage and placement still synchronize globally.

### Cross-check against the retained editor traces

In `C:\ISOLITH\Slots\S01\reports\w821`, summing incoming once per density row in `before/Height/compute.csv` and `patch/Height/compute.csv` gives 1,412 and 1,405 jobs over 210 ticks respectively. Both peak at 21. Patch tick 2 contains eight jobs. Its density, classification, scan and emission intervals are 310.499, 295.749, 13.917 and 298.249 µs. This is one cold-population tick. It does not establish a typical cost or prove that eight is optimal. The two histories differ, so use fixed descriptors to isolate width effects.
