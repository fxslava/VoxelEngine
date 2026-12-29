# ISOLITH Editor 0.12.2

The approved Mountain preset uses **CoverageFirst with P14b**. Visual review of the six demonstrations favored this policy for detail and pacing. The earlier recommendation based on average FPS is superseded. The approval includes the change to sediment morphology.

## Using the release

Open LaunchEditor or LaunchMountainCaves. A normal native launch opens Mountain. LaunchMountainP7a and LaunchMountainCavesP7a retain the previous shader. The Portable edition includes explicit CUDA support, and the DX12 edition runs without CUDA. Existing user projects and saved recipes take precedence over stock sample defaults.

The native sample uses 8× tiling, 0.5 texel per pixel, refinement 3, 20 octaves, preset 9 and quality 2. Feedback dispatches at one eighth of each screen dimension and visits 64 tile phases. The lighting pass still shades at full resolution. No prediction runs. The 512 MiB pool includes the height plane. The GPU directory, scratch and repair buffers are additional.

Set environment variables before starting the editor. ISOLITH_GEO_GENERATOR accepts P14b or P7a. ISOLITH_GEO_STRATEGY accepts CoverageFirst, ProximityFirst, MotionAdaptive or Legacy. ISOLITH_GEO_BUDGET_US defaults to 600, with positive targets up to 5,000 µs. Zero selects the page limit. ISOLITH_MATERIAL_POOL_MIB accepts 8 through 640 on the GPU path. ISOLITH_GEO_REDUCTION accepts 1, 2, 4 or 8. ISOLITH_GEO_GPU=0 selects the CPU control. Runtime policy-file updates remain available through ISOLITH_GEO_POLICY_FILE.

## Performance and limits

During the validated Mountain flight, CoverageFirst with P14b averaged 275.5 FPS at 1080p and 199.2 FPS at 1440p. P99 wall times were 6.98 and 7.10 ms. Valid coverage exceeded 99.997% at both resolutions, including fallback. Unbiased exact coverage was 77.9% and 41.6%. The generation target is soft. Bake and repair stayed within 600 µs on 77.7% and 58.5% of moving frames respectively. Each configuration has one flight. Higher mean FPS with MotionAdaptive came with substantially less detail. Approval reflects the visual review.

The installer is per-user. It preserves existing project files. Use the clean portable folder to inspect the shipped samples independently. The bundled geological seed is immutable. Saved scenes store their own editable fields. The release includes the engineering handoff, measurement definitions and original interactive reports separately from the runtime archives.
