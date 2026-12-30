# Spatial MCP reference

Use `inspect(op="spatial")` for operations, ranges and ordered enum choices. Examples use `Client.call` in `tools/isolith_mcp/client.py`.

Coordinates are world-space [X, Y, Z] in metres, with Y up. Camera yaw starts at +Z and increases toward +X. Positive pitch points down. Camera angles and vertical FOV are degrees. Pass stable UUIDs as decimal strings.

## Inspect composed geometry

```python
samples = c.call("query", op="batch", queries=[
    dict(op="raycast", origin=[-105, 42, 17], direction=[0, -1, 0]),
    dict(op="density", position=[-105, 32, 17]),
    dict(op="material", position=[-105, 32, 17], limit=2)
])["results"]
```

- `raycast` returns `hit` and, on contact, `position`, `normal` and `distance`. Direction is normalized. `height` casts down. `clearance` casts down and up from an air point, returning `floor`, `ceiling` and the span `height` when both hit. These ray operations accept `origin` and optional `distance` from 0.001 to 10000 m, default 100.
- `nearest(origin)` finds the closest point on a composed triangle, including edges and vertices. Optional `distance` bounds the search radius. The default and maximum radius is 32 voxel pitches (15.625 m on Mountain).
- `density(position)` returns the closest LOD0 lattice sample location, pitch, byte density and solid flag. Density above 127 is solid. For precise surfaces use raycast. Short rays near the surface reduce readbacks.
- Terrain rays traverse two-sided marching-cubes triangles in the live composed field including procedural CSG. Section and isolation are viewport controls. They leave the field intact. A worker shares one captured sampler and readback cache across up to 128 ordered queries. Missing data or a scene revision change fails the batch. Retry after edits settle.
- Static decorative meshes stay outside the density field. `bounds(id)` returns a world AABB for a procedural node or loaded mesh. `nearby(position,radius)` sorts by distance to the AABB. `overlap(min,max)` tests world AABBs. Both return IDs and names, with zero-based `offset` and `limit` from 1 to 128 (default 32). Parent and cutter bounds may overlap.
- `field(id,position)` reads a linear field sample. `material(position)` reports normalized authored geology weights, fallback and distribution masks. Use `offset` and `limit` (1 to 32, default 8) to page distribution assignments. Override density is premultiplied by coverage. The GPU additionally applies placement and exterior rules. These samples describe authoring inputs and cannot certify individual rendered blades.

## Frame the camera and capture

```python
c.call("view", op="set", position=[-105.47, 32.24, 17], target=[-105, 30, 20], fov=65)
frame = c.call("status")["frame"]
c.call("status", op="wait", frame=frame + 8, terrain=True, assets=True)
png = c.call("view", op="capture", name="approach", width=480)["path"]
```

- `view(op="get")` reports the pose and viewport settings. `set` accepts a target position, an entity `id`, or yaw and pitch. `frame` fits an ID or the current selection.
- `set` accepts `section={"axis":1,"plane":24,"positive":False}` and `isolation={"min":[0,0,0],"max":[10,10,10],"inverted":False}`. Null disables each control. Axis indices map to XYZ.
- `look` uses the nine native presets, IDs 1 through 9. `look`, `quality` and `exposure` change scene lighting and participate in undo. `simplified` toggles the geological preview for this session. Full lighting shows the scene presets and camera light. For a brief interior assessment use `simplified=False, look=8, quality=0, cameraLight=2`. Select one diagnostic lane, `diagnostic` or `lightingView`. The independent viewport `mode` covers lit through depth (0 to 6).
- Capture names accept 1 to 64 ASCII letters, digits, underscores and hyphens. The editor writes unique PNGs to its private `captures` directory. Only an explicit capture schedules readback, followed by fence polling and worker encoding. The call returns after the PNG closes. Optional maximum width reduces the PNG at the viewport aspect ratio. Use `--headless-size 640 360` on a headless run to reduce actual rendering cost. Keep capture frames out of timing samples.

## Progress and testing

`status()` reports readiness, scene revision, pending terrain and assets, geometry and material activity, and process and DXGI memory in bytes. CPU wall and GPU graphics milliseconds have separate profiler frame indices. GPU samples can arrive late. `status(op="wait")` waits for readiness and optional minimum frame, revision or completion of terrain edits and asset loads. Continuous geometry streaming may remain active. Use a transport timeout for bounded waits.

Under the adapter lock, launch a dedicated Mountain editor and set `ISOLITH_TEST_INSTANCE` to that editor's instance. Run `py -3.12 -B tools/isolith_mcp/test_spatial.py`. The test restores the camera pose and retains a single small PNG.

## Interactive camera collision

Read `view` to obtain `contact` and `flySpeed` (0.05 to 500 metres per second).
For a camera cut through solid terrain, pass `contact=False` to `view` with
`op="set"`. Restore the previous value after the cut or capture. This setting
only affects the current session. Free flight makes no claim about walkable
clearance. Use terrain queries and inspect static mesh bounds separately.
