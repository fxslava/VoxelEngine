#requires -Version 7.3
# Separate CUDA-enabled tree. Run only inside the slot build action.
param([string]$Sources,[int]$Jobs=8)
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
$icon=(Get-Content out/dev/src/editor/inputs.json -Raw | ConvertFrom-Json).assets.'assets/branding/ISOLITH.ico'.source
cmake --preset release -B out/cu -DVOXEL_ENABLE_CUDA=ON "-DISOLITH_ICON=$icon" @opts
cmake --build out/cu --parallel $Jobs --target EditorApp
