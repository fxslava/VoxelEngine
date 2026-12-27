# ISOLITH • Wave 6.1 sculpting evaluation

## Manual test card

1. Open LaunchCanyon.cmd. The supplied scene opens in Voxel sculpt mode. Move over the terrain and press 9 for Clay Build. If you enter from the ordinary editor, focus the image and press B first.
2. Use Solid, radius 10 m and strength 1.5. Start just left of center. Hold LMB while moving right across the ridge. Hold Shift to smooth, release Shift to resume building, then repeat. Keep LMB down throughout.
3. Move off the image for a moment, then back. The brush should stop adding material while outside. Return to the ridge and release. One Ctrl+Z should remove the entire stroke. Ctrl+Y should restore it. A new stroke followed by Escape should leave that result intact.
4. Repeat with LaunchMountain.cmd. Try the Rock alpha, N to switch between frozen and live orientation, and Alt or Ctrl to carve. Use Save As to preserve the example.
5. For a deterministic run, launch ReplayStroke.cmd from either extracted package. It uses a fresh temporary profile. The console prints the capture directory. Compare frames 55, 87, 110, 208, 253 and 315 for the initial surface, build, Smooth, resumed stroke, Undo and Redo. The five sky rays occur at input ticks 128–132.

The CUDA edition needs a compatible NVIDIA driver. Both editions need Direct3D 12. Existing keymaps take precedence in manual use. Keep the editor window focused. An actual application focus loss, another UI owner taking capture or a scene change cancels the gesture. A second press or history command may wait while a previous journal write finishes.

## Known limitations

A dark wedge can appear on the unedited Canyon in the CUDA editor during initial refinement. The two sides can use different height samples at a mixed-detail boundary. The edit scheduler cannot join independently triangulated surfaces. Delayed CUDA updates remain possible. A successful input dispatch or an exact page selection at Present does not measure pixel visibility or monitor latency.

## Reproduction from source

Run from the leased integration tree under the primary checkout's benchmark lock. Use a fresh output directory and copies of Canyon.scene and MountainVirtual.scene, their .layers directories, MountainVirtual.w6.json and Mountain.w6f in the fixture directory. The scripts use Python 3.11 or newer. The optional reconstruction check requires NumPy.

~~~powershell
python -B tools/test_sculpt_stability.py --scenes ../fixture --out ../matrix-check --decisions --save
python -B tools/audit_sculpt_snapshot.py ../matrix-check/dx-Canyon-cold-mixed
python -B tools/test_sculpt_stability.py --scenes ../fixture --out ../detail-check --decisions --save dx-Canyon-cold-ridge cu-Canyon-cold-far dx-Canyon-cold-cut
~~~

For extracted packages pass --packages followed by the directory containing Portable and DX12. The default matrix starts cold input at tick 55 and warm or 384 MiB pressure input at tick 420. Warm acceptance requires at least 60 consecutive identical selected draw sets without turnover or coverage gaps before pressing. Cold starts a new process and session and leaves OS and driver caches intact. Use --no-capture for separate timing runs.

The mixed route expects 110 held ticks, exactly five misses and 105 ordered previews, including 33 Smooth updates. Normal uninterrupted routes keep their original 110-preview gate in tools/test_clay.py. The legacy 110-preview audit lists the five planned misses in its missing field for mixed routes. The separate verdict.json checks each missing frame against a real gap event. Unobserved and superseding revisions stay separate. Geometry decisions and captures have overhead.

## Implementation notes

The original physical key owns the gesture. The command resolver can accept a click while the viewport is gaining focus. A miss or pending pick suspends the transaction and discards partial interpolation. Reacquisition uses one current hit and caps the first interval. Hit and Averaged keep their saved frame. Live transports it.

Voxel Smooth reads all six faces from the same pre-pass state and applies the unrounded target with fractional carry. Heightfield Smooth sums differences from the center to keep a constant field stable. Both use the current authoring transaction.

Dirty camera draws share the existing refresh queue with retained work. An edited region can nominate an occupied camera family for refinement without waiting for a pixel from filtered-away geometry. The normal projected-error, occupancy and budget checks still apply. The adapter traces report selections, retirements and revisions at all eleven levels.
