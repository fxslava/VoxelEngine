# ISOLITH Editor 0.3.0 for Windows x64

**NO-GO for installer release.** The executable builds, the real wizard starts, and the portable editor passes the DX12 and authoring checks below. Setup was cancelled before it wrote an installation. No disposable Windows account or VM was available in this non-elevated session. An installation under the active account was not authorized as a substitute.

## Local delivery

The build used clean source commit `6ad3017b9c045b763567b6b610af3640739e4495` on local `develop`. This report follows the build. The project had no version number, so Wave 3 initializes the root CMake project at `0.3.0`. No push, upload, permanent installation or existing installation change occurred.

| Item | Absolute path |
| --- | --- |
| Setup | `C:\VoxelEngine\artifacts\ISOLITH\0.3.0\win-x64\ISOLITH-Editor-0.3.0-win-x64-Setup.exe` |
| Portable | `C:\VoxelEngine\artifacts\ISOLITH\0.3.0\win-x64\portable\VoxelEditor.exe` and its entire enclosing folder |
| Manifest | `C:\VoxelEngine\artifacts\ISOLITH\0.3.0\win-x64\build-manifest.json` |
| Hash list | `C:\VoxelEngine\artifacts\ISOLITH\0.3.0\win-x64\SHA256SUMS.txt` |
| Build and setup sources | `C:\VoxelEngine\tools\Build-Installer.ps1`, `C:\VoxelEngine\tools\ISOLITH.iss` |
| Logo master and Windows icon | `C:\VoxelEngine\assets\branding\ISOLITH.png`, `C:\VoxelEngine\assets\branding\ISOLITH.ico` |
| Setup capture | `C:\VoxelEngine\artifacts\wave3-validation\20261225-184006-066\setup.png` |
| Startup capture | `C:\VoxelEngine\artifacts\wave3-validation\20261225-184008-765\splash.png` |
| Foundry editor capture | `C:\VoxelEngine\artifacts\wave3-validation\20261225-184008-765\editor.png` |
| Icon proof | `C:\VoxelEngine\artifacts\Validation\ISOLITH-icons.png` |

Both Setup and VoxelEditor are **unsigned**. No signing certificate was supplied. The hash list covers all 48 portable files, Setup and the manifest. All 50 entries matched.

| File | SHA-256 |
| --- | --- |
| Setup, 14,033,426 bytes | `0622629009d6de9481de057306789c9ed6fe1b97a087d0ce7d63781a2be385a4` |
| VoxelEditor.exe | `27819872adfa490bbe674040e343626b4c89c63f02a182948193af749a1e4228` |
| build-manifest.json | `f9e132bdcc1ff39a88c97b391c51a643ca79e9884b5b5ba9ee605af4cffa9061` |
| SHA256SUMS.txt | `778f442100c934b84bcea839237da39085c8e10a6b06812e4feb1a5520f140d1` |

## Rebuild and verify

Use x64 PowerShell 5.1 or later, Git, Visual Studio with Desktop development with C++, CMake, Ninja, the x64 MSVC redistributable files, Windows SDK with DXC and RC, and Inno Setup 6.3 or later in the 6.x series. The tested toolchain was VS 18 Community, MSVC 14.52, SDK 10.0.26100.0, CMake 4.3.1 and Inno Setup 6.4.3. The local ISCC came from the Tools.InnoSetup 6.4.3 NuGet repack. Its Authenticode signature validated and the compiler hash is in the manifest.

Run from `C:\VoxelEngine`. The exact build command on this workstation was

```powershell
.\tools\Build-Installer.ps1 -DependencyCache .\out\deps -Jobs 6 -ISCC .\out\inno\6.4.3\tools\ISCC.exe
```

With a standard Inno installation and network access to fetch the CMake dependencies, use `.\tools\Build-Installer.ps1 -Clean`. The final local build was incremental. The script selects x64 Release with CUDA off, stages a fresh copy from the existing package rules and compiles Setup. The version comes from CMake. The manifest records Git HEAD and whether the tree had changes. A rebuild keeps the prior distribution in a timestamped sibling directory. The process is repeatable. Compiler and installer metadata can change binary hashes between builds.

```powershell
$dist = 'C:\VoxelEngine\artifacts\ISOLITH\0.3.0\win-x64'
$setup = Join-Path $dist 'ISOLITH-Editor-0.3.0-win-x64-Setup.exe'
foreach ($row in Get-Content -LiteralPath "$dist\SHA256SUMS.txt") {
    $expected, $name = $row -split '  ', 2
    if ((Get-FileHash -LiteralPath (Join-Path $dist $name)).Hash -ne $expected) {
        throw "Hash mismatch in $name"
    }
}
```

For logo regeneration only, run `.\tools\Extract-EditorIcon.ps1 .\artifacts\wave3-input\logo-reference.png`. This extracts design 01 from the specified top-left rectangle, removes the dark matte and writes 16, 24, 32, 48, 64, 128 and 256 px icon frames. The sheet stays outside the release. The splash uses the executable icon, version resource and live initialization status on a separate message thread. Use `--no-splash` to skip it. Automated and headless runs omit it.

## Install, upgrade and remove

These are operating instructions for a test profile or an intended installation. The installation lifecycle remains unverified. Close the editor first. Run the EXE for interactive setup. The per-user default is `%LOCALAPPDATA%\Programs\ISOLITH` with a Start menu entry and optional desktop icon. The finish-page launch is opt-in and disabled during silent setup. The stable Inno AppId is `ISOLITH.Editor`.

The following commands use the variables from the verification block. Run the same setup command with the newer EXE to upgrade in place. Omit `/TASKS=desktopicon` to keep the default on fresh installs. Use `/DIR="C:\Path With Spaces\ISOLITH"` to override the install directory.

```powershell
$options = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /SP- /TASKS=desktopicon'
$p = Start-Process -FilePath $setup -ArgumentList "$options /LOG=""$env:TEMP\ISOLITH-setup.log""" -Wait -PassThru
if ($p.ExitCode -ne 0) { throw "Setup exited with $($p.ExitCode)" }
```

For removal, use Installed Apps or the registered installation directory.

```powershell
$key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\ISOLITH.Editor_is1'
$uninstall = Join-Path (Get-ItemProperty -LiteralPath $key).InstallLocation 'unins000.exe'
$p = Start-Process -FilePath $uninstall -ArgumentList "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /LOG=""$env:TEMP\ISOLITH-uninstall.log""" -Wait -PassThru
if ($p.ExitCode -ne 0) { throw "Uninstall exited with $($p.ExitCode)" }
```

For these commands, 0 indicates completion. [Inno Setup exit codes](https://jrsoftware.org/inno-setup/documentation/topic_setupexitcodes.htm) distinguish initialization failure (1), early cancellation (2), preparation or installation errors (3 or 4), cancellation during install (5), debugger termination (6), and blocked installation (7 or 8, with 8 requiring a restart). Treat any nonzero [uninstaller code](https://jrsoftware.org/inno-setup/documentation/topic_uninstexitcodes.htm) as incomplete.

## Runtime and data

Copy the whole portable directory and start `VoxelEditor.exe` or `LaunchEditor.cmd`. Both packages use the existing native EditorDx12 executable. The development launcher retains its existing automatic selection, explicit CUDA and DX12 policies. The package includes the VC runtime, DXC, DXIL, Agility SDK, PIX runtime, shaders, Foundry scene, material and model assets. Windows provides Direct3D 12 and Segoe UI. ImGui's default font is embedded. A compatible DX12 driver is required.

The version marker selects `%LOCALAPPDATA%\ISOLITH\Editor` before logging starts. Both distributions share this per-user directory. Shader lookup stays executable-relative. Only missing seed assets are copied into the writable `assets` tree. Foundry opens from `assets\scenes\Foundry.scene`. Relative scene arguments resolve here under the data root. Logs are in `logs\engine.log`, UI state in `editorLayoutDx12.ini`, and optional engine settings in `engineConfig.json`. Temporary edit journals use the existing `%TEMP%\VoxelEngine` path. Keep a project together with its adjacent `.layers` directory, including voxel sidecars and edit journals. The installer manages the runtime and seed files only. It has no user-data deletion rules. The previous standalone package keeps its existing local content paths and was left intact.

## Acceptance record

The test host was Windows x64 build 26300 with Intel UHD Graphics 630. GPU tests ran sequentially. The setup evidence directory is `C:\VoxelEngine\artifacts\wave3-validation\20261225-184006-066`. All other final logs and captures below are in `C:\VoxelEngine\artifacts\wave3-validation\20261225-184008-765`.

| Check | Result and evidence |
| --- | --- |
| Real setup startup | Wizard showed the approved mark and version. `interactive.log` records 64-bit per-user mode, HKCU and no elevation. Cancel returned 2. No installed product or personal shortcuts were created. |
| Native regressions | `LastTest.log` and `w3-contracts.log` show 369 host tests including backend selection plus GPU mesh and density tests passed. |
| Portable location | Copied all files to `C:\Users\Admin\AppData\Local\Temp\ISOLITH 6ad3017 山é`, with a separate Unicode data root, unrelated working directory, Windows-only PATH and cleared CUDA variables. The copy was retained under `tested-copy` after verification. See `verification.log`, `imports.log` and `wave3-final.log`. |
| Splash and viewport | `portable.log` records the first presented frame. The harness observed the editor after 5,424 ms. `no-splash.log` and `results.log` confirm startup without a splash. Both returned 0. |
| Save and reopen | `save.log` and `reload.log` show 33,972 drawn vertices at frame 300. Revision 38 included a .voxel file and edits.vxd. Both PNGs had SHA-256 `27cc15a068e275b49b7586d4ce167cbaf644192ca5d7c5325218adf9f24ed4c9`. |
| Additional checks | `additional.log` records identical frame 60 from a disposable portable shortcut, LaunchEditor.cmd, and the development launcher's automatic and forced DX12 selections. An edited seed survived relaunch. A missing scene closed the splash, displayed an error and returned 1. See `missing-scene.log`. |

Repeat the preview and portable checks from the repository root with the variables above. To rerun native contracts, use the x64 Visual Studio developer shell after building the release.

```powershell
.\tools\Test-Deployment.ps1 -Setup $setup -PreviewOnly
.\tools\Test-Deployment.ps1 -PortableOnly "$dist\portable"
cmake --build out\build\editor-dx12 --target VoxelTests --parallel 6
ctest --test-dir out\build\editor-dx12 -R Native --output-on-failure
```

**Release gate still open.** In an interactive disposable Windows profile or VM, run `.\tools\Test-Deployment.ps1 -Setup $setup`. This exercises interactive installation to a Unicode path, the registered entry and Start shortcut, an edited scene, silent same-version installation with a desktop shortcut, reopening, and silent removal with file preservation checks. It changes real per-user shell and registry state. None of those installation checks has passed yet. Also pending are a fresh silent install, default directory install, true previous-version upgrade (no prior ISOLITH installer was supplied), clean-machine offline operation without development tools and multi-monitor DPI transitions. The portable tests used a development workstation and did not disconnect its network.
