# ISOLITH Wave 8 lighting controls

Open **Window > Lighting** in either editor. Select **Lit** on the viewport toolbar. If the terrain shows a material diagnostic, select **Window > Virtual Materials > View > Shaded**. Keep the camera still while comparing views.

The panel edits the open scene. **File > Save Scene As** preserves a separate copy of the original. The scene stores lighting controls and the selected diagnostic view, so return to **Combined** before saving a scene for normal use. Older scenes start with daylight settings. GPU caches and counters stay out of the scene file.

## Replay the excavation

Use LaunchLightingCanyon.cmd or LaunchLightingCaves.cmd for interactive exploration. The Portable launchers select native CUDA. The DX12 folder runs independently of the NVIDIA toolkit. Allow the terrain and material pages to settle after a long move.

ReplayLightingChamber.cmd runs a scripted 960 × 540 session in the local MountainCaves copy. The script creates a dark room, opens its roof, tests an overhead blocker, changes the fixture floor and undoes the cut. It writes frames in captures. Look at frames 140, 263 and 836 for the sealed, open and restored states. Frames 260 and 448 show red and neutral bounce. No edits are saved to the scene by the replay. The offline gallery includes a time slider for stepping through those changes.

## Start with a preset

Use the **Light** menu to apply a starting point. Each preset restores Combined view, ACES, sunlight, sky, shadows and GI. Your chosen cascade quality, probe spacing and work budgets stay in place.

| Preset | Sun elevation | Temperature | Exposure | Useful for |
|---|---:|---:|---:|---|
| Daylight | 48° | 5700 K | 0 EV | Reading slope and relief |
| Sunset | 8° | 2650 K | 0 EV | Following long shadows on cliffs |
| Cave inspection | 80° | 5700 K | +2.5 EV | Looking for a shaft of light below an opening |

Drag the sun marker across the sky in **Sun**. Horizontal movement rotates the source from +X toward +Z. Vertical movement raises it from the horizon to overhead (+Y). For precise input, Ctrl-click a slider and enter a number. **Color override** switches from approximate blackbody temperature to linear RGB. Intensity scales the sun separately.

Use **Environment** to adjust the sky color and intensity. Each additional EV doubles the exposure before tone mapping. ACES and Reinhard compress bright values. Linear clamp clips them. Hold these settings fixed when comparing two lighting states.

## Inspect sunlight and shadows

1. In **View**, compare **Unlit material**, **Surface normals** and **Direct only**. Rotate the sun to see the response on the same slopes.
2. Select **Shadow factor**. A dark surface indicates blocked sunlight. A bright surface can still face away from the sun.
3. Switch to **Shadow cascades** and travel toward a cliff. The colors indicate which map covers the receiver. **Shadows > Split distances** shows the effective ends in metres.
4. Return to **Combined** to judge how much detail survives at the desired distance.

The default four cascades end at 30, 120, 500 and 2000 m. **Distance** scales all active split distances together so the last active split always reaches the chosen limit. For fewer cascades, check the effective ends after changing the count.

| Shadows > Quality | Resolution per cascade | Cascades | Filter |
|---|---:|---:|---|
| Economy | 512² | 2 | Hard |
| Balanced | 1024² | 3 | PCF 3 × 3 |
| High | 2048² | 4 | PCF 3 × 3 |
| Ultra | 4096² | 4 | PCF 5 × 5 |

Higher resolution costs shadow memory. A wider PCF filter softens edges and takes more samples. Increase **Depth bias** slightly if the lit face of a cliff shows stripes. **Normal bias** moves the sample along the surface normal. Reduce either bias if a shadow detaches from its caster or sunlight penetrates a thin roof. Both values are in shadow texels.

## Inspect indirect lighting

Open **Global illumination**, enable GI and use **Indirect only**. Move the sun, then compare the bounce on walls around an opening with **Direct only**. Watch **Probe positions**, **Probe LOD**, **Probe validity**, **Probe irradiance**, **Probe visibility** and **Lighting update age** to distinguish missing coverage from pending work. The earlier Milestone 1 package includes sunlight and shadows only. Use the full package for this panel.

- **Spacing** and **Density** adjust lighting detail independently of the terrain mesh. Start with 2 m and 1×. Finer spacing helps near openings and leaves less area covered per brick.
- **Updates** limits the probe work per frame. Lower it if updates compete with editing. Raise it when testing rapid changes.
- **History** controls temporal smoothing. Reduce it to follow changes more quickly. **Indirect** scales the displayed contribution.
- **Atlas budget** limits probe storage in MiB. Changing spacing or the atlas budget can rebuild coverage.

Expand **Live counters** for resident pages, active and invalid probes, updates per frame, probe atlas and shadow memory, GPU timings and convergence latency. A dash means no sample is available. Active and invalid counts come from a completed frame of GPU classification. Initialized and pending counts track CPU submissions. Convergence is the elapsed time until the last pending replacement is submitted. The displayed memory counters cover the named resources only. They exclude terrain, material, temporary and driver allocations.
