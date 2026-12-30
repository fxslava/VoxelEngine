# Wave 15.3 HDR optics

## Solar lens flare

In Full lighting, choose Sunset, aim toward the sun and enable **Solar lens flare** in Lighting. Set **Lens ghosts** or **Anamorphic streak** to zero to remove that component. The aperture blade count controls the shape of four internal reflections. Dispersion separates their RGB edges. Legacy scenes default to off.

Example for the scene's `lighting` object, looking roughly along +Z with the sun slightly off axis.

```json
{
  "environment": { "preset": 2 },
  "azimuth": 90,
  "cine": {
    "flare": true, "flareIntensity": 0.65, "flareFalloff": 1.25,
    "flareGhosts": 0.8, "flareAperture": 6, "flareDispersion": 0.22,
    "flareStreak": 0.55, "flareLength": 1.0
  }
}
```

The CPU projects the angular disk into a screen ellipse with the sky shader's view basis. A 6.5% edge fade removes offscreen sources. **SolarVisibility** dispatches a single group of 64 stratified disk samples, rejecting terrain, opaque geometry and deferred cutout foliage before sampling HDR highlights. One pair of 1x1 RGBA16F histories stores compressed RGB flux and visible fraction. Camera cuts, resize and skipped frames reset the filter. Loss of visibility caps the result immediately to avoid leaking into an enclosed view. Reappearance uses a 71 ms exponential time constant.

**Tonemap_Pass** adds the lens contribution in linear HDR after bloom and before exposure. The flare stays outside auto exposure and bloom input. Bloom strength attenuates the broad glare. Diagnostics and Simplified mode bypass the effect. Optics are stylized. Only occluders present in the deferred buffers participate. A subpixel disk can vary with render resolution. Compare the sum of SolarVisibility and the change in Tonemap_Pass at a fixed view with flare disabled and enabled.

## Night color grading

Choose Moonlight in Full lighting and enable **Night color grading** in Lighting. The grade starts at +2 degrees solar elevation and reaches full strength at -8 degrees, following the sky's smooth night weight. Legacy scenes default to off. To preview, add these settings to the scene's `lighting` object.

```json
{
  "environment": { "preset": 4 },
  "cine": {
    "nightGrade": true, "nightMix": 0.82, "nightEV": 0.25,
    "nightContrast": 0.94, "nightSaturation": 0.68,
    "nightShadows": [0.56, 0.74, 1.0], "nightMidtones": [0.75, 0.86, 1.0]
  }
}
```

**Tonemap_Pass** works on exposed linear RGB before the tone curve. Two luminance-normalized tints target shadows and midtones. Neutral grey removes tint. Exposure and contrast pivoting around 18% grey remain independent of chromaticity. The grade adds no light to zero-valued pixels and leaves exposure adaptation unchanged. Bright highlights, warm lamps and colors matching the current moon retain their hue. This protection uses chromaticity, so surfaces similar in color to either source can also retain their hue. No extra render target or fullscreen pass is needed.
