# Lighting and camera guide

Open **Window > Lighting**. Use **Artistic look** to apply a starting point, then change individual settings. The look selector applies values once. Edits remain in place when you open or close the panel. **Reset to Default** restores the original daylight settings, clears the cinematic effects and switches off the editor light for the session.

Use **Save As** to keep an independent scene. Lighting settings are stored under `lighting`, with the new controls under `lighting.cine`. Older scenes retain their original rendering choices until you apply a look or enable a feature. The editor light and cinematic diagnostic selector stay out of scene files.

## Starting points

| ID | Artistic look | Suggested use |
| --- | --- | --- |
| 1 | Neutral Modeling | Daylight sculpting and material inspection with gentle contact shading |
| 2 | Clear Mountain Day | Clear ridges and distant terrain |
| 3 | Golden Hour | Warm grazing illumination with long shadows |
| 4 | Misty Canyon Morning | Low sunlight and a mist layer fitted to Canyon floor elevations |
| 5 | Dramatic Sunset | Low solar disk, warm horizon and stronger lens spread |
| 6 | Overcast Mountains | Muted sun, cooler diffuse light and softened distance |
| 7 | Atmospheric Underground | Cave entrances with fixed exposure and camera light off |
| 8 | Cave Exploration | Automatic adaptation and automatic editor illumination |
| 9 | Cinematic Landscape | Layered perspective and volumetric light for open mountains |

Looks preserve the current sampling quality and shadow budgets. **Rendering Quality > Base quality** changes sampling and budgets together. Individual overrides remain available below that selector, under **Shadows** and under **Global illumination**.

| Quality | Volume steps | AO slices × steps | AO resolution | Bloom levels | Shadow tile | GI updates/frame |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Low | 6 | 1 × 2 | Half | 3 | 512 | 32 |
| Medium | 10 | 2 × 3 | Half | 4 | 1024 | 64 |
| High | 16 | 3 × 4 | Half | 5 | 2048 | 128 |
| Ultra | 28 | 5 × 6 | Full | 6 | 4096 | 256 |

## Adjusting the image

- **Sun** uses a draggable azimuth and elevation pad. The gold horizontal line marks the horizon. Horizontal rotation starts at +X and moves toward +Z. Below the horizon, use the physical sky for twilight.
- **Atmosphere** controls sky scattering, absorption, aerial haze, the angular radius of the disk and halo. **Sky RGB** and **Sky intensity** control ambient tint and strength.
- **Height Fog** has separate switches for the exponential layer, valley mist and a local sphere. Set **Base altitude** near the valley floor in world metres. Larger **Falloff** confines the fog to a shallower layer. **Noise scale** is in metres. Zero wind speed freezes motion. Ctrl-click a slider or drag field for precise numeric input.
- **Volumetric Lighting** controls directional scattering. Increase anisotropy to favor light close to the sun direction. Enable shadows to inspect terrain occlusion.
- **Ambient Occlusion** uses a radius in metres. Use a smaller radius in close quarters, and compare the ambient occlusion diagnostic before increasing strength.
- **Bloom** controls highlight spread and threshold. Threshold-free mode includes dimmer regions. Use the bloom diagnostic to check how much terrain enters the filter.
- **Exposure** switches between manual EV and automatic metering. The low and high quantiles delimit the retained luminance range. A value of 0.05 denotes five percent. Reduce the upper EV limit if very dark passages get too bright.
- **Diagnostics** offers two selectors. Choosing a cinematic diagnostic clears the lighting inspection view and vice versa. Select **Final** to restore the composite. Keep virtual materials on **Shaded** and the viewport in the normal lit mode.

## Editor light and reference captures

Press **L** in the viewport or click the flashlight beside the view selector to toggle the light. Right-click the icon to choose a mode. The **Camera Light** section adjusts temperature, intensity, radius, attenuation and the flashlight cone. **Off** disables editor illumination. **Camera Fill Light** is local to the camera. **Directional Flashlight** aims along the view. **Automatic Cave Light** responds to the darkness of the environment. **F6** remains the terrain capsule shortcut.

To rebind the toggle, use **Edit > Editor Settings** and find **Toggle camera light** in the Viewport commands. Existing custom shortcuts take priority if L was already assigned. The light controls save explicit preference changes to `%APPDATA%\ISOLITH\camera-light.json`. Applying a look, running a script, and starting a cinematic launcher do not write those preferences. Headless runs start without editor illumination unless requested by a look or an explicit override.

For a matched capture set the same manual EV on both views, keep the same camera and geometry, switch the editor light **Off** and let streaming settle. Use **Diagnostics > Lighting** to inspect raw shadows or indirect light. Select **Final** before saving a presentation scene.

## Reproducing a setup

The startup environment is read once after the scene loads. These optional values apply to the current process. The terrain script equivalent is an action with `"op": "lighting"`.

| Environment variable | Script key | Meaning |
| --- | --- | --- |
| ISOLITH_PRESET | preset | Artistic ID 1–9 |
| ISOLITH_QUALITY | quality | 0 Low, 1 Medium, 2 High, 3 Ultra |
| ISOLITH_STAGE | stage | 0 Wave 8, 1 AO, 2 add sky, 3 add fog and mist, 4 add volumetrics, 5 add bloom, 6 automatic exposure, 7 combined fixed exposure |
| ISOLITH_DIAGNOSTIC | diagnostic | 0 final, 1 raw color, 2 depth, 3 geometric normals, 4 AO, 5 fog transmittance, 6 volumetric scattering, 7 bloom, 8 histogram |
| ISOLITH_VIEW | view | 0 combined, 1 unlit, 2 material normals, 3 direct, 4 shadows, 5 cascades, 6 indirect, 7–12 probe diagnostics |
| ISOLITH_CAMERA_LIGHT | cameraMode | 0 off, 1 fill, 2 flashlight, 3 automatic |
| ISOLITH_EV | exposure | Manual EV from −8 to +8. For scripts also set `cine.autoExposure` to false. |

Specify the look first, then a stage if needed. A stage overrides the feature switches while retaining the look's parameters. For isolated probes or shadow diagnostics, leave cinematic diagnostic at zero. For scripted comparisons use one action per change, then a later capture action after settling. The following action gives a deterministic manual exposure.

```json
{"op":"lighting","preset":4,"quality":2,"view":0,"diagnostic":0,"cameraMode":0,"exposure":0,"cine":{"autoExposure":false,"windSpeed":0}}
```
