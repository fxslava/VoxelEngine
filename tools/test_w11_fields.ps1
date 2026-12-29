#requires -Version 7.3
param([Parameter(Mandatory)][string]$Output,[string]$MigrationScenes,[string]$SectionSnapshot)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/..").Path
$work=(New-Item -ItemType Directory -Force -Path $Output).FullName
$extra=@()
if ($MigrationScenes) { $extra+= (Resolve-Path $MigrationScenes).Path }
if ($SectionSnapshot) {
    if (!$MigrationScenes) { throw 'Supply the migration directory with the DX12 section snapshot' }
    $extra+= (Resolve-Path -LiteralPath $SectionSnapshot).Path
}
$vs=& "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
Push-Location $work
try {
    cl.exe /nologo /EHsc /std:c++17 /O2 /W4 /I "$root/src" "$root/tools/test_w11_fields.cpp" "$root/src/core/fields.cpp" "$root/src/core/fieldDemo.cpp" "$root/src/core/fieldPaint.cpp" "$root/src/core/voxelMasks.cpp" /Fe:fields_test.exe
    if ($LASTEXITCODE) {throw 'Compilation failed'}
    ./fields_test.exe $work @extra
    if ($LASTEXITCODE) {throw 'Field validation failed'}
} finally { Pop-Location }
