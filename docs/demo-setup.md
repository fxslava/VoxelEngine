# Reproduce the ISOLITH demos on Windows x64

Use PowerShell 7.3+, Git for Windows with Git LFS, Python 3.11+, Visual Studio 2022 C++ x64 build tools, a recent Windows SDK with DXC, CMake 3.25+ and Ninja. Put cmake, ninja, python and dxc on PATH. Use a DirectX 12 GPU with a current driver. The first configure downloads dependencies. The optional CUDA build also needs a compatible NVIDIA driver and CUDA Toolkit (13.2 was used for development).

## Get the assets

~~~powershell
git lfs install
git clone --branch develop --single-branch https://github.com/fxslava/VoxelEngine.git
Set-Location VoxelEngine
git lfs pull origin
python -B tools/verify_demo_assets.py
~~~

Stop if the download or verification fails. Allow room for the LFS cache and working files, roughly 9 GB combined before build outputs. The verifier checks the published scene hashes, snapshot references, material fields and each checked-out LFS object against HEAD.

## Build and launch

Run from the checkout root. The DX12 build works without CUDA.

~~~powershell
./tools/build_cinematic.ps1 -Modes dx -Jobs 8
$env:ISOLITH_ADAPTIVE = '1'
$env:ISOLITH_PRESET = '9'
./out/w4-dx/src/editor/EditorApp.exe --backend dx12 --scene assets/scenes/MountainCaves.scene --initial-camera 468 32 -349 0.80 30
~~~

For CUDA with DX12 fallback, build with `-Modes cu` and use `./out/w4-cu/src/editor/EditorApp.exe --backend auto` with the same scene and camera arguments. Remove the two session variables before opening a scene with its saved lighting. F6 toggles collision and L toggles the camera light.

For all demo launchers, build both modes by omitting `-Modes`. From a clean checkout run `./tools/package_cinematic.ps1 -Destination ./out/demo-release` with a fresh destination. Start `./out/demo-release/LaunchCinematicMountainCaves.cmd`. The packager reads assets/scenes directly. Camera and look selections live in tools/distribution.py and the nine presets in src/editor/input/cinematicPresets.h.

## What to preserve

- MountainCaves and its cinematic views use the same editable VTA1 journal. The 0.8.1 snapshot is 47b015f24c1fe1db at terrain revision 288. The separate edit revision is zero, so no edits.vxd is required. Keep the .scene file, its .layers generation, the .w6.json recipe and Mountain.w6f together. Copy the full set before editing and save personal work outside the tracked demos.
- MountainVirtual is the distributed Mountain. The older Mountain.scene uses a separate frozen VXLR layer. Canyon and the other terrain demos carry their own snapshot references. Gallery and Section share identical terrain bytes, as do LongRun and MountainVirtual. Git LFS stores each distinct object once.
- The full Mountain grid, color and normal maps are in assets. The legacy 4097-square source is mountain_raw.r32. The Canyon import source is assets/heightmaps/Canyon.r32 (8192-square float32). Restoring the authored terrain uses the saved journals directly.
- The verification scope is the distribution catalog plus the original Mountain. Historical voxelized, voxelized_rebake and Untitled experiments are outside this set. Local recovery directories, transient caches, generated packages and binaries stay outside the asset commit.
