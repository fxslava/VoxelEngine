#requires -Version 7.3
param([Parameter(Mandatory)][string]$Output,[Parameter(Mandatory)][string]$Archive,
      [string]$Integration="$PSScriptRoot/..")
$ErrorActionPreference='Stop'
$root=(Resolve-Path $Integration).Path
$work=(New-Item -ItemType Directory -Force -Path $Output).FullName
$seed=(Resolve-Path -LiteralPath $Archive).Path
$vs=& "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
Push-Location $work
try {
    cl.exe /nologo /EHsc /std:c++17 /O2 /W4 /I "$root/src" "$PSScriptRoot/test_w12_source.cpp" "$root/src/core/fields.cpp" /Fe:geology_source.exe
    if ($LASTEXITCODE) {throw 'Compilation failed'}
    ./geology_source.exe $seed
    if ($LASTEXITCODE) {throw 'Source validation failed'}
} finally { Pop-Location }
