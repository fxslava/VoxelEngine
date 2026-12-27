# Atmospheric transport and the recovered valley mist

ISOLITH 8.1 uses the same deferred lighting shader for CUDA and DX12 terrain. Atmospheric settings enter the lighting constant buffer through `prepareAtmosphere` in `src/core/atmosphere.h`. The two shader entry points in `src/shaders/atmosphere.hlsli` distinguish background rays from finite camera-to-surface segments.

## What survived from Wave 7

I compared the history of `src/shaders/lighting.hlsl` and `w6Lighting.hlsli`, the delivered shaders in the DX12 releases from 0.7.0 through 0.8.0, the scene serializer and the released Canyon and MountainCaves scene headers. The effect lived directly in the deferred shader's virtual-material branch. No separate fog pass or per-scene fog fields were present there.

| Source | Behavior |
| --- | --- |
| `5c2ad70` | Distance haze started at 45 m with extinction 0.00044 per metre. A sixth-power sunward lobe warmed the blue air. |
| `f6637123bd522640b1b27a3ef87f2916f5f4e14d` | Haze started at 60 m with extinction 0.000080 per metre. The two RGB endpoints were (0.20, 0.29, 0.45) and (0.68, 0.53, 0.34). A second blend filled low ground with the art-directed sky gradient. |
| Released 0.7.0, 0.7.1 and 0.7.1.1 | All three retained the same low-ground and far-distance blend. |
| `087d462` and released 0.8.0 | The new sunlight path removed the low layer. It applied a single distance fade starting at 100 m toward 1.7 times the ambient sky. |

The historical low-ground weight was
`(1 - smoothstep(4, 95, surfaceY - gridOriginY)) * smoothstep(480, 980, range)`.
The larger of this weight and `smoothstep(1150,1720,range)` blended the shaded surface toward the sky. The old sky used RGB (0.065, 0.17, 0.35) at the top and (0.46, 0.57, 0.72) at screen Y 0.56. This explains the clear near field, blue valley floors and long-range silhouette fade.

For a similar starting point on Mountain, set the mist base near 0 m, the falloff to 0.035 per metre, the density to 0.0045 per metre and the near distance to 60 m. The original grid began at −50 m. Canyon's grid starts at 0 m but its actual height source occupies roughly 335 to 583 m, with a median around 450 m. Applying the old cutoff there would miss virtually the entire terrain. Misty Canyon Morning locates the low layer near the valley rim. The new effect integrates along the viewing ray, so a clear summit viewed through fog and the same summit seen from above the inversion can differ. The historic final sky blend is deliberately omitted when the new transport is active.

To reproduce the history check, run the following in the feature checkout.

~~~powershell
git log --oneline -G 'fog|mist|haze' -- src/shaders/lighting.hlsl
git show f663712 -- src/shaders/lighting.hlsl src/shaders/w6Lighting.hlsli
git show 087d462 -- src/shaders/lighting.hlsl
~~~

## Daylight and angular scattering

The projection basis maps display coordinates into a world ray. Solar azimuth rotates from +X toward +Z and altitude is world Y in metres. The artist's black-body or explicit color enters before extinction. Three RGB bands approximate Rayleigh scattering with an 8 km density scale height, Mie particles with a 1.2 km scale height and absorption in a broader ozone layer. An air-mass approximation limits the path length at the horizon. Direct light uses Beer–Lambert transmittance for the entire solar path. This modulated light also drives first-bounce probe transport. Scattering in the upper sky uses a shorter solar path and fades through twilight. The solar disk uses an angular radius and an edge one pixel wide. A Henyey–Greenstein phase function shapes its aerosol halo. The existing ambient sky controls set the scale and tint of a diffuse higher-order approximation.

[Sébastien Hillaire's 2020 atmosphere technique](https://sebh.github.io/publications/egsr2020.pdf) separates transmittance, multiple scattering, sky view and aerial perspective. For these ground-level views, a closed-form optical column replaces the first lookup. The broad diffuse approximation avoids a multiple-scattering LUT. The sky is evaluated on background pixels, while finite paths use a horizon source and band-dependent extinction. A 192 × 108 sky-view LUT or a 3D perspective volume could amortize work at high pixel counts. Both would need refresh after camera or light changes. Neither would contain the short-range, rapidly changing terrain occlusion at cave openings. No LUT textures or persistent atmospheric history need regeneration here. Eleven float4 vectors of frame constants occupy 176 bytes of the shared cinematic block. This approximation is intended for ground-level art direction and does not model space views or a full spherical-atmosphere integral.

## Finite paths and shadow confidence

Global haze, height fog, valley mist and a smooth spherical local volume contribute extinction in a single front-to-back integral. Height terms follow `density * exp((baseY - sampleY) * falloff)` with bounded growth below the base. Fog noise is sampled in a world-space slice displaced by wind velocity times elapsed seconds. The layer remains fixed when the camera moves. The accumulated contribution of one step is `T * (1 - exp(-sigma * ds)) * source`. Incident light and density are evaluated separately. A sky ray already contains atmospheric scattering, so it only receives additional local, height and valley terms.

A quadratic depth sequence spends more samples near the camera. The volume step count controls depth resolution at full screen resolution. TAA-enabled rendering rotates the sub-step offset between frames. Without TAA a fixed, dithered sub-step avoids coherent depth bands. A closed-form average integrates each saturated exponential across the entire segment. The same geometry depth and temporal rejection as the surface shading avoid a second set of reprojection buffers. A froxel implementation would reuse more evaluations across adjacent rays but add spatial reconstruction and disocclusion logic for thin roofs. Direct evaluation can undersample small distant volumes and produce high-frequency noise during motion. Increase depth steps for narrow shafts.

Where present, the probe capture grid gives measured sky exposure above the highest upward-facing surface. Inside that footprint, a missing column contributes no diffuse sky. Outside, the camera's measured column and observed lit cascade samples can supply a reduced estimate. With GI disabled only a measured, lit cascade sample can produce diffuse fog illumination. A sampled cascade texel in front of the volume sample blocks sunlight. A depth behind it supplies evidence of a lit segment. A clear texel admits only a fraction of the measured column exposure. Beyond the final cascade direct shafts fade to zero. Resident geometry cannot prove a missing roof is intact. A partially streamed wall, an incomplete high column, a long tunnel beyond the capture grid or a thin blocker below the shadow pitch may produce incorrect illumination. Inspect raw geometry, shadow factor, fog transmittance and scattering separately on the same camera. A conservative coarse occluder source independent of the visible terrain would improve those cases.
