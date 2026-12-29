#requires -Version 7.3
param([Parameter(Mandatory)][string]$Output,[Parameter(Mandatory)][string]$Archive)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/..").Path
$work=(New-Item -ItemType Directory -Force -Path $Output).FullName
$seed=(Resolve-Path -LiteralPath $Archive).Path
$snapshot=Join-Path $work 'edited.vvf'
if(Test-Path -LiteralPath $snapshot){ throw 'Select an unused output path' }
$vs=& "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
Push-Location $work
try {
    cl.exe /nologo /EHsc /std:c++17 /O2 /W4 /I "$root/src" "$root/tools/test_w12_fields.cpp" "$root/src/core/fields.cpp" "$root/src/core/fieldPaint.cpp" /Fe:geology_fields.exe
    if ($LASTEXITCODE) {throw 'Compilation failed'}
    ./geology_fields.exe $seed $snapshot
    if ($LASTEXITCODE) {throw 'Field validation failed'}
} finally { Pop-Location }
