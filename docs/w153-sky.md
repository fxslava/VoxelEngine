# Astronomical sky

Enable the environment and lower the sun into twilight. The Night section's Stars slider controls catalog radiance. Under Astronomical sky, adjust each layer's intensity, exposure in stops and saturation. For a dark-sky reference start at zero scintillation and zero diffraction. The halo and spike controls redistribute stellar energy. The sky extinction control scales the atmospheric column seen by both astronomical layers. Terrain masks the sky in deferred composition, the full lunar disk occludes stars even at partial phase, and fog acts on the composite.

## Orientation

Right ascension α and declination δ give the unit vector (cos δ cos α, sin δ, cos δ sin α). Subtract Celestial rotation plus 15 degrees per sidereal hour from α, then tilt the +Z axis toward +Y. The HDR lookup applies the inverse rotation before sampling longitude u = 0.5 − α/(2π) and latitude v = 0.5 − δ/π. The [Galactic Center](https://chandra.harvard.edu/photo/2000/0204/) at about 266.42°, −29° appears over +Z at elevation 20° with the defaults. Sidereal time is independently authored. Geographic coordinates, calendar date, precession and solar ephemerides are outside the model.

## Runtime

The first night frame resolves `assets/sky/astronomy.bin` through the shared asset map. Set `ISOLITH_ASTRONOMY` before launch to override it. Missing or malformed headers or lengths log a warning and leave the existing atmospheric background. Restart after replacing the file. The one-time synchronous read and GPU upload can stall the first night frame. The upload heap is released on reuse of its fenced frame slot. The two immutable assets remain resident through daytime. No star dispatch runs in daylight.

AST1 is little endian. Four bytes of ASCII magic precede three uint32 values for catalog count, texture width and height. Each 32-byte record has eight floats holding xyz direction, relative flux 10^(−0.4 V), linear RGB and a reserved value. The remaining payload consists of tightly packed linear RGBA16F rows in mip order down to 1×1. The 8,920-source 4096×2048 package takes 89,763,944 bytes on disk. Texture, catalog and tile scratch total 94,529,112 bytes before GPU allocation alignment.

`starBins.hlsl` clears active 16×16 tile heads and projects one thread per catalog source. Each visible source has a fixed 64-byte slot with four links, its center, flux and point spread weights. The 13×13 footprint intersects at most four tiles. Only sky pixels traverse their tile's list. Core, halo and crossed Gaussian spikes are individually normalized over all 169 pixel centers, including samples clipped by the viewport. Zero-magnitude flux defaults to 16 integrated linear pixel units. Absolute display brightness depends on artistic exposure and tonemapping. Optional scintillation varies smoothly in time and increases toward the horizon.

The background uses trilinear sampling with an explicit angular footprint across the longitude seam. Four-meridian averaging suppresses the polar singularity, softening detail near the poles. The GPU timestamp `Catalog star bins` measures clearing and projection. The per-pixel resolve and background are included in deferred composition.

A CPU reference sweep tested three halo and spike settings across 256 subpixel phases each. Worst discrete flux error was below 5×10⁻¹⁶ in double precision. Rotation and inverse agreed within the same tolerance. Per-axis tile coverage matched direct enumeration at widths from 1 through 16,384 including partial tiles. These checks cover the reference math only.
