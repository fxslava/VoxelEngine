# Material inspection and LOD authoring

## Switches

Open **Window → Virtual Materials**. Leave **Enable materials** and **Procedural geology** checked. These select the virtual material system and its geological pipeline. The latter switches to the old latent-field renderer when cleared. The three controls under **Geology** operate within the geological pipeline.

| Control | Effect | Recipe value |
| --- | --- | --- |
| Geological base | Uncheck for a flat 18% linear gray substrate without geological generation. Coatings, colorization and Vista still work. | geologicalBase, defaults on |
| Surface Materials | Uncheck to stop coating dispatch and mask uploads. The field and layer documents stay intact. Re-enabling regenerates affected material data. | surfaceMaterials, defaults on |
| Vegetation in terrain materials | Enables the vegetation material contribution. Choose Statistical Vista under Distant vegetation → Vista Vegetation. | vegetation, preserves the scene's value |

Use just Geological base for rock, just Surface Materials to isolate the coating on gray, or just Vegetation in terrain materials for Vista on gray. Turn off authored color layers separately when inspecting bare rock. Near grass, mesh vegetation and billboards are separate draws. Keep Decode misses enabled while changing the recipe. An already allocated coating atlas stays allocated for reuse.

Use **Save recipe** for the current snapshot, or save the scene to embed the settings. Legacy recipes without the new keys inherit true. A saved false is respected. ISOLITH_SURFACE_MATERIALS and ISOLITH_GEOLOGICAL_BASE accept 0 or 1 as launch overrides. The two overrides do not change saved values unless explicitly edited. Existing ISOLITH_GEO_VEGETATION overrides vegetation on recipe load. ISOLITH_MATERIALS controls the whole pipeline. ISOLITH_SURFACE_EXECUTION selects optimizations and zero still permits coating.

The standard launcher requests ISOLITH_COATING=1 only when it has no explicit fixture choice. This seeds unmodified, empty Mountain sample layers. It selects ISOLITH_COATING_GRAPH=assets/materials/MountainLOD.isograph and the private ISOLITH_FULL_MOUNTAIN seed when available. Without those private inputs it falls back to the original local coating. ISOLITH_COATING=0 suppresses seeding, leaving any saved layers untouched. The full-terrain launcher reopens the saved asset. The 36 m launcher requests SpatialMountain and execution mode 7. Dedicated legacy comparisons opt out of automatic seeding. No launch script forces the new visibility setting over a saved choice.

## Standard launcher check

[The native replay](../tools/w17_stage_check.py) starts LaunchMountain.cmd with no fixture, graph, stage or recipe override. Only diagnostics, camera, timing and the script path are supplied. It records the initial state before changing the stage switches. Each isolated interval below excludes the first two transition frames. The different workloads test routing and are unsuitable for comparing GPU times.

| State | Geological pages | Coating pages | Vista pages | Active mask bytes |
| --- | ---: | ---: | ---: | ---: |
| Initial | 104,643 | 106,221 | 208,362 | 10,444,888 |
| Geological base only | 24,864 | 0 | 0 | 0 |
| Surface Materials only | 0 | 24,836 | 0 | 10,444,888 |
| Vista only | 0 | 0 | 23,578 | 0 |
| All restored | 34 | 18,846 | 18,846 | 10,444,888 |

Every interval ended with zero pending jobs and zero reported uncovered pixels. The MaterialPersistence test checks the legacy default, a saved disabled coating, transient inspection overrides, explicit sidecar saves and independent scene reopen.

## Using the graph

Open MountainLOD.isograph from Asset Manager or **Window → Material Graph**. To try it on a copy of FullMountain, select either surface row under **Terrain Layers**, choose **Details → Graph or instance**, then apply. The two surface rows share one graph. The original FullMountain.isograph remains available.

| Menu name | Binding and units |
| --- | --- |
| Virtual Material LOD | Signed page key from the GPU job. The finest key is −4. One step doubles site spacing. |
| Material Texel World Size | Physical distance in metres between page samples, passed to explicit triplanar mip selection. |
| World Position | World-space evaluation site. On a projected sheet Y is the captured surface altitude. |
| Surface Normal | Normalized authored substrate normal before sampled normal maps or Vista. |
| Surface Coating Coverage | Saturated sum of the two eligible paint channels before height blending. Empty sites bypass evaluation. Distant sheets defer the vertical gate to resolve. |

The LOD diagnostic in the viewport shows the resolved level minus refinement. For an individual page the diagnostic level is the signed key plus 4 minus refinement. At Mountain refinement 3, page key −4 corresponds to display level −3. The viewport can interpolate adjacent levels. The graph receives one integral page key at a time. Mountain spacing in metres is (2000 / 4096) × 2^(key − refinement). Use physical texel size for settings that should survive a refinement change.

- **Smooth LOD Fade** accepts increasing or reversed endpoints. Equal endpoints are a step. Feed the result to Lerp or Material Blend. **Smooth LOD Blend** interpolates a pair of scalar endpoints. Both accept an explicit input instead of the signed LOD.
- **LOD Scale Contributions** gives micro, meso and macro independent start/end levels and fine/coarse weights in XYZ. It normalizes before MultiScale Tiling. All-zero weights fall back to macro. Spatial modulation and height priority follow. The graph has separate curves for scale and layer height contrast and blend widths.
- **Texture Mip Bias** changes the footprint supplied to SampleLevel. Negative bias risks aliasing. The example uses −0.30 on fine pages and zero on coarse ones. **Surface Contrast and Normals** adjusts linear pigment about a 0.10 luminance pivot and scales the tangent slope. Coverage modulates the effect.
- The graph preview has a synthetic level of zero and fixed spacing 5.3/384 m. Change the page node's offset to audition a level, then revert before applying. For a corresponding physical footprint, wire a Scalar Parameter to the pitch input. Only the receiver and request planner use view-dependent information. No new cached graph input reads the camera, view or frame.

## Ground investigation

The [probe](../tools/w17_detail.py) uses a fixed 960 × 540 Lit camera at (−99.4, 35.9, 14), pitch 0.95 radians, with near vegetation geometry disabled to isolate the material. All nine probes had 100% exact requests at the readout. The table reports the RMS of horizontal and vertical differences in display luma over x=[120,840), y=[240,510). It measures screen contrast on this particular patch, not objective texture fidelity or temporal stability.

| Case | Mean | 1 px | 4 px | 12 px |
| --- | ---: | ---: | ---: | ---: |
| Original three scales without Vista | .47458 | .01647 | .04010 | .05148 |
| Only change mip bias to −0.65 | .47416 | .01964 | .04376 | .05433 |
| Micro alone | .46422 | .01625 | .04158 | .05577 |
| Meso alone | .45805 | .01831 | .04589 | .06188 |
| Macro alone | .48261 | .02353 | .04697 | .05685 |
| Original with Vista at suppression 1 | .45318 | .01645 | .03993 | .05075 |
| Same Vista at suppression 0 | .45324 | .01645 | .03991 | .05074 |
| LOD graph without Vista | .47813 | .02384 | .05570 | .06961 |
| LOD graph with original Vista | .45701 | .02459 | .05631 | .06934 |

The resolved display LOD 5th/50th/95th percentiles were −2.04, −1.52 and −0.62. The median corresponds to about 10.7 mm per texel. For the 1.97 m dry soil preset and 1024² scans this gives equivalent mip levels 4.26, 2.47 and 0.70 at the three widths. Actual adjacent pages sample their own mips. Mip selection is explicit and correctly uses physical spacing, but the smallest tiles lose high frequencies first. A −0.65 bias alone raised four-pixel contrast 9.1%. Mixing the scales also reduced contrast relative to every isolated scale at this separation. Their separate rotations and offsets can average unrelated features even with height priority.

Vista reduced mean luma here. Its suppression slider alone changed four-pixel RMS by less than 0.1%. The shader mixes normals toward the geometric normal in proportion to coverage and the greater of suppression and vegetation normal strength. Setting suppression to zero still leaves a 0.30 normal control. The canopy path also softens AO and adjusts the adjacent-level color blend. Keep the original Vista recipe. The adjusted graph increased four-pixel RMS by 41.0% with Vista, with a 0.8% increase in mean display luma. Inspect moving highlights before pushing the bias further.

The [live check](../tools/w17_lod_check.py) ran with editor SHA-256 5e844c50d27e392f5947fd3ed6f734c2615d49e98eebcdcf3cca4a2461c5e9aa before the independent settings rebuild. The panel reported all five input types. Changing the preview offset, contrast, normal strength, layer height contrast and scale weights changed GPU pixels with one shader key and reused PSO. Reopening restored the same preview hash. This test uses the live panel command interface and GPU readback.
