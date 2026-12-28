# ISOLITH 8.2.1 · integrated DX12 evaluation

Unpack the complete archive to a writable folder. Use LaunchEditor.cmd to start in Foundry or LaunchCanyon.cmd for the shared terrain control. The Full edition also includes the authored MountainCaves scene and its cinematic views. Start LaunchMountainCaves.cmd for the underground camera with fill light. L toggles the fill. Changes to a saved scene affect your evaluation copy.

The normal launchers keep the selected hardware profile and author settings. On the tested UHD 630 the automatic integrated preview selected a 512 MiB mesh pair. It can select less when available memory is low. Check the log for actual adapter, budget and lighting configuration. Do not equate reported shared memory with a permanent allocation budget.

## Shadow review

- ReviewCanyon.cmd uses High quality and corrected PCF. It is intended for visual checks. High can be very slow on integrated hardware.
- CloseModeling.cmd uses integrated preview with the first of two cascades limited to 60 metres. It gives small nearby objects more shadow texels at the expense of intermediate-distance resolution. The far endpoint, map dimensions, filter width and intensity are unchanged. This is an optional modeling preset. It does not change the stored scene.
- The ordinary integrated preview uses hard comparisons and can miss the shadows of small objects. The receiver-plane correction applies to PCF only. Use High to examine contacts and fine detail.

## Controlled comparisons

Set environment variables before launching a fresh editor. Close the window and clear overrides before returning to the normal launchers.

| Variable | Meaning |
|---|---|
| ISOLITH_SHADOW_PLANE | 1 uses the geometric receiver plane per PCF tap. 0 uses the original constant comparison depth. Enabled by default for integrated profiles. |
| ISOLITH_SHADOW_NEAR_M | 0 follows authored two-cascade normalization. A positive integer up to 2000 caps the first split in metres in the automatic limited preview. |
| ISOLITH_BRUSH_BATCH | 1 through 8 independent bricks per submission in a single native brush dab. Integrated default 8, authored default 1. |
| ISOLITH_HEIGHT_BATCH | 1 through 8 independent height tiles. Defaults to the brick batch setting. |
| ISOLITH_COPY_WORDS | 1 uses vectorized retained-body copies. 0 selects the structured copy. |
| ISOLITH_PAGE_CLIP | 0 restores the full camera command ranges. The integrated path otherwise rejects only page bounds fully outside the current jittered camera. |

The ordinary discrete profile retains its original draw, copy and brush defaults. The residency scheduler is part of the build. Use the archived Wave 8.2 package for an unmodified comparison. The adjacent Reports folder in the published evaluation includes the timing and shadow galleries.
