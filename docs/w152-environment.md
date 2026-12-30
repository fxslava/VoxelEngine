# Wave 15.2 environmental lighting

## Editing

In **Lighting**, choose **Full** and **Environment**. A preset edits the scene once. The saved file contains the resulting controls. The camera light remains an independent editor preference. Turn it off for controlled comparisons. **Simplified** keeps its existing inspection light. Older scenes have **Day / night environment** off. For a matched previous Full control reload the original scene and leave it off. The legacy Artistic looks switch off the new model.

| Environment preset | Script ID | Sun elevation | Suggested check |
|---|---:|---:|---|
| Clear daylight | 1 | 52° | Compare facing and shaded slopes |
| Warm sunset | 2 | 6° | Turn toward azimuth 310° and inspect the halo |
| Twilight | 3 | −4° | Sweep the elevation across the horizon |
| Moonlit night | 4 | −12° | Face azimuth 225°, elevation 40° and vary the lit fraction |
| Cave interior | 5 | 40° | Compare a sealed room, an opening and the path between them |

- **Sun** has a direction pad, angles in degrees, linear color or temperature, intensity, angular diameter, halo and atmospheric attenuation. Azimuth increases from +X toward +Z. Enable **Atmosphere → Physical sky** for spectral extinction. The diameter control converts to the existing serialized angular radius. Halo intensity also controls the existing Mie term.
- **Moon** has separate direction, color, diameter, intensity, lit fraction and halo. **Show moon** controls its disk and halo. **Illuminate surfaces** controls direct and reflected light. Below the local horizon the moon fades out. Phase approximates a sphere with a fixed terminator orientation.
- **Night sky** controls zenith, horizon, brightness and stars. The transition uses a cubic ramp from solar elevation +2° to −8°. An angular 3D lattice keeps stars fixed relative to the world. Stars have a pixel-dependent footprint and fade near the horizon. They do not light terrain.
- **Sky bounce** requires the environment and GI. **Off** leaves direct sky visibility and the preexisting key-light bounce in place. **One column** adds an inexpensive diffuse sky reflection. **Filtered columns** checks neighboring columns too. **Sky bounce gain** scales that reflection. Use **Global illumination** to tune spacing, temporal history, update count and atlas budget. Allow pending probes to settle after changes.
- **Diagnostics → Lighting** exposes Direct only, Shadow factor, Indirect only, Probe visibility, Probe irradiance and Lighting update age. Indirect only shows reflected RGB, excluding direct sky. For a sky-bounce difference capture two identical runs with the camera light off, one with bounce 0 and one with 2. Keep exposure, quality, camera and probe settings fixed.

A sparse terrain command applies a preset and then explicit overrides. The nested preset is consumed on load. Top-level preset IDs still select the older Artistic looks.

~~~json
{"op":"lighting","environment":{"preset":4,"phase":0.75,"bounce":2,"bounceStrength":1.0},"cameraMode":0}
~~~

## Pipeline and shared interface

The scene serializer and the terrain command use the same bounded environment fields. The renderer takes a scene snapshot, applies existing preview limits and packs eight float4 rows at byte offset 992 of LightingData. The aligned per-bind allocation grows by 256 bytes. No second cascade atlas or new GI volume is allocated. The environment is evaluated in linear HDR before exposure, temporal filtering and display mapping.

For shared shading include common.hlsli, sun.hlsli, probeSample.hlsli, atmosphere.hlsli and environment.hlsli in order. Bind the deferred frame's LightingData, shadow, probe and texture descriptors, including the same PROBE_LOOKUP variant. The API uses world positions in metres and unit world-space normals.

- environmentDirect(world, normal, geom, transmission) returns diffuse sun and moon factors including shadow and a backside term. Multiply by linear albedo once. Terrain retains its solar GGX BRDF and calls environmentMoon with the same shadow sample.
- environmentIndirect(world, normal, geom) returns sky and reflected probe factors. Terrain uses environmentSky and the individual probe terms to preserve contact AO and diagnostics. Apply contact AO to direct sky only when available.
- environmentAir(color, world, uv) applies fog and atmospheric perspective before post-processing. Supply normalized viewport UV.

The one shadow atlas follows the sun until elevation −0.5°, when its direct light has faded. It then follows a contributing moon. The moon can also take ownership with solar intensity zero. During daylight the secondary moon uses an exterior-column estimate, with no separate directional shadow map. The lunar direct term is diffuse. Probe rays reflect the active key. Disabling shadows deliberately removes directional occlusion. At night Shadow factor and Shadow cascades inspect the moon.

## Visibility, transport and limits

The original 64-ray transport stores reflected RGB and sky visibility in separate channels, with six cosine-weighted directions per probe. A sky miss requires an upward ray and measured exterior evidence. Existing trilinear gathering rejects occluded segments and uses direction-dependent moments. Near the viewer the environment supplements this with a measured upward column and orientation. Outside the grid it uses a reduced lit-receiver estimate from the key shadow atlas. Missing coverage can darken distant terrain. The previous Full path retains its original fallback.

For the additional reflection, a front-facing ray hit samples its own exterior column at a normal offset of 0.55 cell. The highest captured upward surface supplies the horizon test. An absent or covered column rejects the contribution. Filtered mode also limits this by a bilinear four-column estimate. The outgoing term uses linear hit albedo, the current sky color and intensity, a hemispherical orientation factor and the gain. It enters existing reflected RGB once. This approximates **one diffuse sky bounce**. There is no recursive transport. A vertical column underestimates lateral apertures. Thin geometry, low capture resolution, incomplete streamed geometry and delayed probe updates can affect occlusion. Temporal history and dynamic camera motion require visual checks.

Use the existing Probe Trace and Deferred composition timestamps, shadow and atlas bytes, active/pending counts and frame distributions for matched measurements. Sky reflection is integrated into Probe Trace. Its marginal cost needs a paired on/off comparison and cannot be read as a separate timestamp. Native tests named EnvironmentLighting.* cover preset persistence, partial inputs, geometry of the moon, independent illumination and visibility, and day/night interpolation.
