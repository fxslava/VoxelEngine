# Deferred motion blur

Enable **Motion blur** in Editor Settings under Graphics with Full lighting. The interactive editor saves settings in the shared graphics.json alongside VSync. Scripted runs start from defaults. Startup overrides remain local to the session unless the operator edits the shutter.

| Override | Default | Range |
|---|---|---|
| ISOLITH_MOTION_BLUR | 0 | 0 or 1 |
| ISOLITH_SHUTTER_ANGLE | 180 | 0 to 360 degrees |
| ISOLITH_SHUTTER_FPS | 60 | 24 to 120 reference frames per second |
| ISOLITH_MOTION_RADIUS | 24 | 1 to 64 render pixels |
| ISOLITH_MOTION_SAMPLES | 12 | 4 to 32 additional taps, rounded down to pairs |

The exposure lasts angle / (360 × reference fps) seconds. For example, 180 degrees at 60 fps gives 8.33 ms. The renderer scales the measured displacement by exposure / frame duration. Fixed replay uses a 60 Hz simulation clock.

## Pipeline

- PBR transforms, voxel shells, tiles, section caps and HDR foliage already supply current minus previous UV velocity with jitter removed. The resolve uses the winning foliage clip W in preference to the underlying opaque position. Sky motion uses rotation only.
- MotionBlur_HDR gathers the lit HDR buffer before metering, bloom, grid, cursor, guides, transparency, TAA and editor UI. Center alpha preserves the existing luminance measurement. One transient RGBA16F surface adds 15.8 MiB at 1080p or 28.1 MiB at 1440p before pooling. Disabling the shutter removes its dispatch and transient target.
- A wave maximum within each 8×8 group skips gathers for subpixel motion without a separate tile buffer. Each qualifying pixel follows its own velocity. Symmetric pairs use fractional endpoint weights and normalize surviving point samples. Sky and geometry never mix. Depth differences fade out by the larger of 5 mm or 1.5% of receiver depth.
- First frame, interrupted frames, viewport, scene, geometry and projection changes, frame intervals outside 0.25–125 ms and abrupt camera steps bypass the resolve. Steps above 4 m or roughly 12 degrees in the forward or right axis also reset TAA while enabled. Switching the shutter on or off discards old TAA color.

## Focused check

Use the calibrated compare-auto-full-1080 route with MOTION_BLUR=1 in the runner configuration and compare GPU zone MotionBlur_HDR in profile.csv on the moving interval, frames 36–109. The runner clears inherited ISOLITH variables. Keep screenshots out of timing. For visual inspection, strafe past a foreground clump against the sky, roll or pan the camera, then stop and teleport. Check sharp authoring guides and the absence of sky color across near silhouettes. The editor shortcut suite covers shutter timing, profile round-trip and invalid data.

This single-frame reconstruction cannot recover occluded background or produce a trail outside a moving silhouette. Depth rejection can shorten streaks on steep slopes and thin leaves. Motion from procedural deformation needs a valid previous vertex position. Transparent particles and later overlays do not receive the effect.
