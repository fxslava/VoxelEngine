# Portable DX12 editor

Double-click `artifacts\Editor\DX12\VoxelEditor.exe` to open Foundry. Copy the entire DX12 folder to a writable Windows x64 location to move the editor. It needs a Direct3D 12 driver and the Windows graphics components. It does not need Visual Studio, CMake, a CUDA toolkit, a checkout or an NVIDIA driver. The first launch compiles shaders while the loading screen is visible.

## Build and publish

Run these commands from the repository root in an ordinary x64 PowerShell window. Install Visual Studio's x64 C++ tools, its CMake and Ninja tools, the x64 CRT redistributable files and a Windows SDK with DXC on the build machine.

```powershell
.\scripts\build_editor.ps1 -Clean
.\scripts\package_editor.ps1
.\scripts\validate_editor.ps1
```

The build imports the MSVC environment using vswhere and vcvars64, then restores the caller's environment. It uses the repository's Ninja `release` preset with `VOXEL_ENABLE_CUDA=OFF` and the full `EditorApp` target, including HLSL deployment. The dedicated build tree is `out\build\editor-dx12`. Omit `-Clean` for incremental builds. Use `-Package` to publish after a successful build. Close the packaged editor before updating or validating.

CMake fetches the pinned dependencies on a fresh checkout. When the extracted sources from the same revisions are available locally, supply their common directory. The clean build on this machine used

```powershell
.\scripts\build_editor.ps1 -Clean -Jobs 6 -DependencyCache .\out\deps -Package
```

CMake retains source overrides in its cache. Continue using the same dependency location or reconfigure the dedicated build tree when changing dependency sources. The runtime package contains no paths to those dependencies.

## Published layout

```text
artifacts/
  Editor/
    DX12/
      VoxelEditor.exe
      LaunchEditor.cmd
      dxcompiler.dll, dxil.dll, WinPixEventRuntime.dll, x64 VC runtime DLLs
      D3D12/                    Agility SDK core and validation layer
      shaders/                  HLSL and includes
      assets/
        scenes/Foundry.scene
        materials/NewMaterial.mat
        DamagedHelmet.gltf, binary and textures
      config/package.json       Release identity and runtime SHA-256 hashes
      logs/engine.log           Generated when launched
      editorLayoutDx12.ini      Generated UI state
    CUDA/                       Reserved, empty in this release
  Logs/                         Build transcripts
  Validation/                   Captures, logs, manifests and test saves
```

`VoxelEditor.exe` is the full native `EditorDx12.exe` binary. Selecting this executable fixes the backend at DX12 Compute. The command launcher sets the working directory, uses a local and Windows-only search path and passes the Foundry scene explicitly. The direct entry point has the same scene default. For direct execution from another working directory, the packaged entry point selects its own folder before opening the log. Relative scene arguments resolve from that folder.

The editor expects scenes in `assets\scenes` and uses compiled configuration defaults and a built-in dock layout. It uses Segoe UI from Windows with an embedded ImGui fallback. No external font download is required. The optional Mountain import assets and CUDA-only example scenes are outside the Foundry package.

Publication checks the configuration, required DLLs and the deployed shader files. It replaces managed runtime files and the receipt in place. Assets are seeded only if absent, including Foundry. Existing material and scene edits, adjacent `.layers` directories, additional scenes, layout and `engineConfig.json` are preserved. Copy a scene together with its entire sidecar directory. A failed publication can be retried after resolving a locked file or storage failure.

## Startup regression

The validator runs both entry points from the system temporary directory with a minimal environment, normal Release device initialization and no debug-layer flag. It checks the runtime hashes and original Foundry input, requires streamed pages and visible GPU draws, captures frames and checks a separate 38-transaction brush save in a timestamped validation directory. Run it against an unmodified Foundry scene. It leaves the source scene untouched.

All generated files under `artifacts` and `out` are ignored by Git. The editor's working folder should be writable so its logs and preferences can be saved.
