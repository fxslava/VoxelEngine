# Wave 6 validation protocol

Use Python 3.11+ with Pillow and exclusive adapter access. Select a fresh output directory and keep all raw inputs and results. The reader has been checked against the inherited 300-frame cu-cold-control and dx-cold-control traces. No new GPU result is implied by those parser checks.

~~~powershell
python -B tools/w6_bench.py $Out --release $Package --scene MountainVirtual --cases off on far mid close detail cut reopen gain freeze travel height voxel shaded base roughness gradient microheight metallic ao coat coatrough emission transmission latent active misses normals lod lod5 lod6 lod7
~~~

For local builds use --source with an actual editable Mountain scene instead of --release. Use --field with the absolute .w6f path to override field discovery. The default resolution is 1280 × 720, with 420 frames and fresh local profile per case. Complete both forced arms serially. Avoid comparing runs at different resolutions, frame counts or input hashes. Capture runs include synchronous readback overhead. Compare only off and on for timings. A successful process exit validates data collection only.

## Route

The imported source reaches 249.7 m at (158, −249) in XZ. A steep approach rises from 171 to 216 m over 15 m at X ≈ 92. Fixed poses look along +Z with pitch down in radians. Mid, close and detail approach that face at approximately 280, 15 and 5 m. Far surveys the ridge. Travel uses the editor terrain script for five camera changes including a teleport. The cut script subtracts eight overlapping spheres after frame 95 and ray-tests the original surface, cut, undo, redo and reopened section. Frame 85 precedes the cut. Examine both indirect light and surface masks at the new wall. Verify gallery images against the saved log before publishing. The cut save goes under the run directory and the script checks source hashes.

## Frozen interpretation

- Cold spans frames 1–60 of a new process. No Windows cache flush. Intervals end at Present return, with no first interval. Percentiles use nearest rank. Geometry trace transitions count changed finer keys with overlapping ancestors. A missing coverage observation is unknown.
- A warm result requires an uninterrupted 60-frame stable period before the last 60 measurement frames and stability throughout. Every frame must select the same nonempty draw set, report zero holes and have no geometry churn. Enabled cases must also show active material, positive demand, every request served from cache, no misses, no generation and no pending work. Missing observations or unstable tails leave warm empty. Miss intervals approximate unserved demand duration, not pixel-visible fallback. GPU rate requires complete positive timing of generated batches.
- Require zero geometry holes after first continuous coverage and zero stale publications. Check the last 80 freeze frames for continuous hits and no work. Delta images report RGB8 mean absolute error and peak, without a numerical rendering pass inferred from camera agreement. Inspect every final view for holes, seams, flashes, repeated patterning, clipping, hidden fallback and incorrect excavation. Compare with controls and known palette regions. Distinguish CUDA and DX geometry selection differences from decoder errors via the frozen isolated decoder tolerances in wave6.md. Uniform emission or transmission can be legitimate.
- Compare frame times with the same camera and mesh budget. Retain all cold and nonconvergent results. A pass here cannot establish independent eviction, offscreen demand, untouched geometry during material-only edits, temporal correctness or identical image quality by itself. Keep inherited release gates and unavailable checks open.
A nonzero feedback overflow invalidates the warm window. Run python -B tools/test_w6_bench.py for synthetic parser checks covering dropped observations, inconsistent counters, geometry holes and overflow.
