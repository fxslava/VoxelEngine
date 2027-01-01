# ISOLITH buggy asset contract v1

Use metres, unit scale, applied transforms, Y up. In engine space the driver looks down +Z, +X is right. VehicleRoot is midway between axles on the chassis centreline, 0.75 m above level ground at design ride height. Root rotation is identity. Dimensions including tires are 2.05 wide × 1.65 high × 3.80 long. Body underside y = -0.40, roof +0.90. No artistic mesh participates in contact.

Author in Blender with +Y forward and +Z up. Export glTF 2.0 with Y up (forward -Z), translate to engine by reflecting Z and reversing winding once. Keep the master GLB hierarchy and also export isolated part GLBs with origin at each pivot, identity transform, no baked scene offsets. Use the following direct children of VehicleRoot.

| Node | Engine location in metres | Local axes |
| --- | --- | --- |
| Chassis | 0,0,0 | fixed |
| Wheel_FL, Wheel_FR | ±0.875,-0.325,1.325 | FL negative X |
| Wheel_RL, Wheel_RR | ±0.875,-0.325,-1.325 | RL negative X |
| Suspension_FL, Suspension_FR, Suspension_RL, Suspension_RR | above corresponding hub at y = 0.25 | extend down -Y |
| SteeringWheel | -0.36,0.28,0.36 | reserved |
| Camera_Cockpit | -0.36,0.58,0.08 | look +Z |
| Camera_Hood | 0,0.29,1.50 | look +Z |
| Camera_Chase | 0,2.4,-6 | aim toward front axle |

Wheel pivots at bearing centres. Front steering about Y, roll about steered X. Both sides use identical axes, no negative scales. Tire radius 0.425, width 0.30. Allow 0.45 total vertical travel. Reserve Arm_*, Shock_*, Spring_*, Link_*, Shaft_* with the same corner suffix and pivots at inboard joints. Optional COL_* boxes are reference only. Use opaque Body, Frame, Rubber, Rim, Seat, Lamp and Glass slots, metallic-roughness PBR, no lighting baked in. Separate the cabin so the driver has a clear sightline. Physics uses independent chassis proxies and Jolt wheel casts. Visual replacement details follow in the runtime guide.

## Replacement procedure

Close the editor. Put Chassis.glb, Wheel_FL.glb, Wheel_FR.glb, Wheel_RL.glb and Wheel_RR.glb in assets/vehicle beside the editor's other assets. Launch the test track, cycle C to front wheel inspection, then verify steering, rolling and full suspension movement. Enable collision bounds and compare the silhouette with the unchanged proxy. Restart the process after replacing a file so the asset cache is fresh.

Each GLB supplies one mesh with one or more triangle primitives, applied transforms and embedded buffers. Bake the geometry relative to the designated pivot. The v1 adapter reads positions and opaque base color factors, computes flat normals, and ignores node transforms, textures, animation and extra sockets. Missing or unsupported parts fall back independently to procedural geometry. Keep the master rig and PBR textures for a later adapter. The reserved joints and socket names document future binding points.
