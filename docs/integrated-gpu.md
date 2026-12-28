# ISOLITH Wave 8.2 · DX12 preview

Extract the entire ZIP into a new writable folder. Start LaunchEditor.cmd for Foundry or use a scene launcher. Save personal work under a new name. Keep the scene, snapshot layers and any referenced material field together. Save As records a relative reference to the field and does not duplicate that file.

The Full edition includes all nine distribution scenes. LaunchMountain uses MountainVirtual. LaunchMountainCaves starts inside the authored cave with camera fill. Press L to switch the light, F6 to switch terrain collision. LaunchCinematicMountainCaves starts outside the entrance. Neutral Modeling and Misty Canyon apply different looks to Canyon. The Modeling ZIP contains Foundry and Canyon only. Neither package needs CUDA. The separate frozen Mountain import and source grids remain available through Git LFS.

## Choosing settings

The editor uses the first DXGI adapter and rejects software rendering. Check logs/engine.log for its name, UMA flags, selected profile and actual allocations. Automatic mode follows the D3D12 architecture query. For an integrated GPU, start at 1280 × 720, with the preview limit enabled. On a UHD 630, try 75 percent render size when screen-space lighting dominates. This changes scene detail and leaves UI resolution alone. Substantial geometry work remains even at lower resolutions.

In PowerShell, environment overrides affect new editor processes started from that shell.

```powershell
$env:ISOLITH_RENDER_PERCENT='75'
./LaunchCanyon.cmd
Remove-Item Env:ISOLITH_RENDER_PERCENT
```

| Variable | Choices and behavior |
|---|---|
| ISOLITH_PROFILE | auto, integrated, authored. Authored keeps the original scene budgets and quality. |
| ISOLITH_MESH_MIB | 128–8192, ceiling on the combined DX12 front and back mesh buffers. The scene can request less. |
| ISOLITH_DENSITY_SLOTS | 512–1536 independent 33³ float pages. |
| ISOLITH_MATERIAL_MIB | 8–64 for decoded virtual bricks. Default 64. Reducing this can leave visible material requests pending. |
| ISOLITH_RENDER_PERCENT | 50–100 on each axis. Default 100. Headless captures have the scaled dimensions. |
| ISOLITH_GI_GRID | 128 or 256 cells per axis plus a sky plane. Same physical span. |
| ISOLITH_PROBE_MIB | 1–32. Overrides the preview cap. |
| ISOLITH_BLOOM_DIVISOR | 1 or 2 for the output pyramid's linear dimensions. |
| ISOLITH_QUALITY | 0–3, explicit Low through Ultra. Applies the existing authoring preset and bypasses automatic lighting limits. |

Use Window > Lighting to opt out of the preview limit or change sampling controls. The preview limits the frame copy to at most two 512-pixel shadow cascades with hard filtering, 32 GI jobs, 4 MiB of probes, a 128³ capture, six volume steps, half-resolution AO with one slice and two steps, and three bloom levels with half-size output. It preserves feature switches. Choosing a base quality or artistic look explicitly changes authoring settings and can be saved. See [cinematic controls](cinematic-controls.md).

On UMA the startup policy takes the smaller of available physical RAM and remaining local DXGI budget. Below 1024 MiB of headroom it requests a ceiling of 128 MiB and 768 density slots. From 1024 to 2047 MiB it uses 256 and 1024, then 512 and 1536. These are conservative starting values, not availability guarantees. The budget can change while the editor is open. Leave room for other applications. Working set and DXGI usage overlap.

Vista still supplies the initial region and inherited priorities. When the complete region and its ancestors exceed the planning estimate, the integrated profile promotes whole sibling regions to parents and reserves capacity for localized splits, seams and editing. The estimate uses 10,240 vertices per page including margin. Hardware preflight, complete cover selection and revision checks still apply. The collision cache and Jolt scratch allocator are independent.

Below 384 MiB the integrated profile remembers the tighter optional split allowance when the mesh exceeds 80 percent occupancy in a stationary Vista partition. A change of coverage or a new edit releases this constraint. The minimum visible LOD can still vary with camera history. Use the 512 MiB default where possible.

## Developer reproduction

Use a leased worktree and a fresh stage inside the lease. Verify with `python -B tools/verify_demo_assets.py`, then run `./tools/build_cinematic.ps1 -Modes dx`. Build the inventory with `cl /std:c++17 /EHsc /O2 /MT tools/dx12_inventory.cpp` from an x64 developer shell, directing outputs to the slot. Run it and the editor under the slot benchmark lock. The editor supports `--exercise-camera` with a fixed headless camera, default input bindings, light and collision initially off, and at least 65 frames. This replays L and F6 without writing those preferences.

With the editor closed, use `python -B tools/package_integrated.py assemble <stage>`, then `python -B tools/package_integrated.py archive <stage>`. Add evaluation reports to the stage and publish from the clean leased branch with `./tools/publish_integrated.ps1 -Slot <slot> -Session <session> -Stage <stage>`. It verifies both extracted editors under the shared lock. On machines without E the slot helper defaults to C. Existing Wave 6 publications retain their paths.
