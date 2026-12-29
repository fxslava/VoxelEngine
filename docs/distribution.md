# ISOLITH Editor for Windows x64

Start **LaunchCinematicMountainCaves.cmd** for the mountain and the authored cave entrance. Move forward and down through the opening. **LaunchCinematicCaves.cmd** starts inside with automatic cave lighting. **L** toggles the camera light and **F6** toggles collision. Window > Lighting contains nine looks and four quality presets. Use the unlit view to distinguish missing geometry from shadow. Teleporting can temporarily outrun terrain residency.

LaunchEditor and LaunchDX12 open Mountain with native DX12. LaunchMountain and LaunchMountainCaves select the approved P14b generator. LaunchMountainP7a and LaunchMountainCavesP7a select the earlier P7a shader. LaunchFoundry opens the older starting scene. LaunchCUDA selects the optional CUDA backend in the standard package. The GPU geological streaming policy requires the native DX12 editor. The standalone DX12 package has no CUDA payload. Extract the entire ZIP into a writable folder. Keep shaders, config, assets and the D3D12 runtime beside the executables.

## Installed projects

Setup installs per user. Use the Start menu for ISOLITH Editor or ISOLITH Cinematic MountainCaves. The installed editor seeds a writable project under %LOCALAPPDATA%\ISOLITH\Editor\assets without replacing existing files. Leave seed files in the installation unchanged. Save As under a new name in your project and keep the .layers directory, .w6.json recipe and Mountain.w6f alongside the scene. The supplied CreateProject.cmd makes a complete independent copy in a new directory. Existing files are never replaced. Reinstall and uninstall leave personal projects and settings intact.

## Release contents

The distribution root provides standalone packages, the Windows installer, matching symbols and checksums. Assets/Scenes/catalog.json lists the complete scene dependency hashes. Terrain volumes live with each independently extracted editor. Assets/Materials contains the recipe and field references and Assets/Environments lists the looks and cameras. See cinematic-controls.md for manual exposure and lighting shortcuts. The installer is unsigned.
