# Run from integration inside the slot build action. All products stay in out/dev.
param([Parameter(Mandatory)][string]$Sources)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$vs=& "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
$dest=New-Item -ItemType Directory -Path ("out/dev/check-"+[DateTime]::UtcNow.Ticks)
foreach($name in 'Distribute','Visibility','Generate','Compact','MeshVisibility','MeshVS','MeshPS','GrassVS','GrassPS') {
    $profile=if($name.EndsWith('VS')){'vs_5_1'}elseif($name.EndsWith('PS')){'ps_5_1'}else{'cs_5_1'}
    fxc.exe /nologo /O3 /D GRASS_TRACE_WRITES=1 /T $profile /E $name /Fo "$dest/$name.cso" src/shaders/grass.hlsl
}
# The retail and instrumented blade generation paths must use the same PSO.
fxc.exe /nologo /O3 /T cs_5_1 /E Generate /Fo "$dest/GenerateRetail.cso" src/shaders/grass.hlsl
if((Get-FileHash "$dest/GenerateRetail.cso").Hash -ne (Get-FileHash "$dest/Generate.cso").Hash) {
    throw 'Generate bytecode diverged between retail and traced runs'
}
$flags=@('/nologo','/std:c++17','/EHsc','/O2','/Isrc',"/I$Sources/json-src/include","/Fo$dest\")
cl.exe @flags "/Fe$dest/volume.exe" tests/w151_volume.cpp
& "$dest/volume.exe"
cl.exe @flags "/Fe$dest/fields.exe" tools/test_w15_distribution.cpp src/core/fields.cpp src/scene/uuid.cpp
& "$dest/fields.exe"
cl.exe @flags "/Fe$dest/assets.exe" tools/test_w13_assets.cpp src/scene/uuid.cpp
& "$dest/assets.exe" "$dest/roundtrip"
python -B tools/test_w151_surface.py
python -B tools/w151_triangle_sampling.py
