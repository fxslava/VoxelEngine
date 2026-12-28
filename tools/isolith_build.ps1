#requires -Version 7.3
param([string]$Sources,[string]$Icon,[string[]]$Targets=@('EditorApp'),[int]$Jobs=5)
$ErrorActionPreference='Stop'
$vs=& "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
$PSNativeCommandUseErrorActionPreference=$true
$opts=@()
if ($Sources) {
    $opts+=Get-ChildItem -LiteralPath $Sources -Directory -Filter '*-src' | ForEach-Object {
        "-DFETCHCONTENT_SOURCE_DIR_$($_.Name.Replace('-src','').ToUpper())=$($_.FullName)"
    }
}
if (!$Icon -and !(Test-Path out/dev/build.ninja) -and (Test-Path out/dev/src/editor/inputs.json)) {
    $inputs=Get-Content out/dev/src/editor/inputs.json -Raw | ConvertFrom-Json
    $Icon=$inputs.assets.'assets/branding/ISOLITH.ico'.source
}
if ($Icon) {$opts+="-DISOLITH_ICON=$Icon"}
if ($opts -or !(Test-Path out/dev/build.ninja)) {
    cmake -S . -B out/dev -G Ninja -DCMAKE_BUILD_TYPE=Release -DVOXEL_ENABLE_CUDA=OFF @opts
}
cmake --build out/dev --parallel $Jobs --target @Targets
