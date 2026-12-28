# ISOLITH Wave 8.2.1 engineering handoff

**Verified implementation and package** `54a3777d60d19a26cd8cea6002579dab3da16167` on `feature/integrated-gpu-compatibility`. The handoff commit changes documentation only. Its full ID is recorded in `C:\ISOLITH\Slots\S01\w821\checkpoint.txt`.

- Work in `C:\ISOLITH\Slots\S01\integration`. S01 is held for `w82-01a2bc26`. Keep sibling workers, evidence and the primary checkout at `C:\VoxelEngine` intact.
- Published build and reports live under `C:\VoxelEngine\artifacts\ISOLITH\Wave8.2.1\54a3777d60d19a26cd8cea6002579dab3da16167`. Open `Reports\Review\index.html`, `Timeline.html` or `shadows.html`. Use the release report for final figures. [Pipeline notes](vg-critical-path.md) also describe an earlier candidate.
- Reference machine was an i7-8700 with Intel UHD 630, native DX12 Release, CUDA off, 1280×720 integrated preview, 512 MiB mesh pair unless specified. Discrete and CUDA behavior remains unverified.

## From input to draw

The editor awaits the stroke worker's preview before planning. Private brush submissions group up to eight independent bricks or height tiles per dab. Vista propagates priority to ancestors. Ordinary admission favors coarse prerequisites. Dirty resident pages retain density slots and refresh fine detail first within eligible cohorts. Preserve protected eviction, prior coverage through handoff, the L0 focus and halo grouping, adjacent faces and same-parent sibling ordering. A complete LOD cut alone cannot guarantee matching neighbor revisions.

**Three distinct limits matter.** The planner grants up to 24 admissions and eight refreshes per tick. DX12 sizes mesh scratch for their sum, 32 incoming pages. Brush batch controls affect authoring separately. See [planner](../src/compute/svo/virtualGeometryFrame.cpp) and [manager](../src/dxcompute/virtualGeometry.cpp).

For N incoming pages, [density](../src/dxcompute/density.cpp) stages descriptors and source data, then dispatches 281 × N groups of 128 threads for 33³ samples per page, including height, voxel layers and live CSG. [Mesh](../src/dxcompute/mesh.cpp) dispatches Count and Emit over 128 × N groups of 256 for 32³ cells. ScanPages uses N groups. Cap passes depend on masks and fallback. Preflight and Compact each use one group across the batch. UAV barriers order producers and consumers within one compute submission. There is no CPU triangle-count round trip. Dispatch dimensions establish available work only.

Compact assigns exact offsets, alternates slot tables and builds indirect draws. Emission, transient LOD caps and surviving bodies write disjoint ranges. Identical layouts in both halves can skip copies. Each half fits 4,473,924 vertices at 60 bytes. Scan and cap scratch adds 5,796,000 bytes. Account separately for density, staging, retirement and driver allocations on UMA.

At tick t the CPU retires ready(t−2) before slot reuse. Compute waits on graphics consumption at t−2, signals ready(t), then graphics waits before drawing and signals consumption. Preserve both lifetimes. PageID feedback can affect planning three ticks later. Join input frame f to geometry tick f+1.

## Evidence and open issues

- Raw captures are in `C:\ISOLITH\Slots\S01\reports\w821`. Use `before` (c63e081), `final` (5381744) and overlay `patch` (a6e09e6, release editor bytes) for seven editing routes. Each case records provenance in `run.json`. Join `events.csv`, `timeline.csv`, `compute.csv`, `compute.csv.pages.csv` and `lod.csv` by producing tick and page owner.
- The [allocator audit](vg-allocation.md) explains `C:\ISOLITH\Slots\S01\w821\allocator\baseline.md` and per-case CSV/JSON simulations. Reference Height copied 21.25 GB of survivor payload. Median copy cost was 24.42 ms versus 0.257 ms assigning offsets. Append and size classes were simulated. Payload does not measure DRAM traffic.
- Scheduling and private fence waits dominated continuous strokes. Canyon Height median input to matching draw fell from 710 to 161 ms. Coalesced draws do not establish pixel visibility. First visible cave Clay worsened from 456 to 570 ms. Lighting and G-buffer cost remain high. Traced strokes achieved 9–12 FPS.
- Compare `failure\Height` frames 83, 97 and 174 with `matched\Height`. The corrected replay lost no frames. Longer CaveFlight still lost coverage in 13 same-pose frames on both builds. CaveTransit passed. Off-focus P0 delays and 256 MiB editing churn remain. Default hard shadows miss small contacts.

## Reproduce from retained data

Run in PowerShell 7.3+ with Python 3.12. The commands write to a fresh slot directory. For future hardware runs follow [the locked replay guide](vg-replay.md) with writable copies and no concurrent builds or analysis.

~~~powershell
$s = 'C:\ISOLITH\Slots\S01'
Set-Location "$s\integration"
$env:TEMP = $env:TMP = "$s\tmp"
$env:PYTHONPATH = "$s\py;$s\integration\tools"
$env:PYTHONUTF8 = '1'
$raw = "$s\reports\w821"
$out = Join-Path "$s\reports" ("replay-" + [guid]::NewGuid())
python -B tools/analyze_vg_allocator.py "$raw\before\Height\compute.csv" --output "$out\allocator"
python -B tools/vg821_collect.py $raw $out before --cases Height CaveClay
python -B tools/vg821_collect.py $raw $out final --patch patch --cases Height CaveClay
# Open $out\Timeline.html for the paired Max-Plus timelines.
~~~
