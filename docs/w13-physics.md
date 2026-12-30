# Wave 13 terrain contact

The Wave 7 MountainCaves test exercised a terrain journal at revision 288.
Mountain uses a visible frozen layer. The previous terrain contact guard
rejected all scenes with voxel layers before creating a world, including
Mountain. Changing the launcher alone could never make that path work.
The Play-mode preferences are separate from editor camera collision.

Use **Terrain capsule** (F6) in a loaded scene. Right-click it for live
statistics and a local Jolt sphere drop. The drop is a transient physics
probe, reported numerically in the panel. It is not a saved scene entity.
The camera and sphere share the same collision meshes. Native DX12 frozen
layers use the production density compositor and halo on a private worker
queue. Journal-only scenes retain their existing CPU composition. Mesh
publication checks the revision before replacing a live page. Replacement
also wakes sleeping probes. CUDA frozen-layer contact is outside this change.

## Targeted validation

After resolving the development asset map and building the editor, run the
following from the integration checkout **inside the slot benchmark lock**.
Use a fresh private destination. Use the same command with `--verify-only` to
recheck saved logs without launching the editor.

    py -3.12 -B tools/w13_physics.py ../reports/physics

The two scenes each run from the mapped asset and then from a private save.
In Mountain the capsule sweeps down against the slope. A subtract stroke opens
the same sweep path. The replacement and cold load must let the capsule pass.
In MountainCaves the upward sweep must stop inside the passage below the
requested destination. In both scenes the sphere must fall and contact terrain,
and virtual material feedback must be active. Inspect physics.json, per-run
engine.log, materials.csv, PNGs, and run.json for outcomes and launch settings.
The stock assets remain untouched.
