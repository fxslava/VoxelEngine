# Compile only the shared UI and exercise the real ImGui controls without a graphics device.
param([string]$Build='out/w4-dx')
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/..").Path
$buildDir=(Resolve-Path $Build).Path
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $locator=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
    $vs=& $locator -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $setup=Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
    foreach ($line in (& $env:ComSpec /d /c ('call "{0}" >nul && set' -f $setup))) {
        if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1],$Matches[2]) }
    }
}
$imgui=(Get-Content "$buildDir/CMakeCache.txt" | Where-Object { $_ -match '^FETCHCONTENT_SOURCE_DIR_IMGUI:' }) -replace '^.*?=',''
if (!$imgui) { $imgui="$buildDir/_deps/imgui-src" }
$json=(Get-Content "$buildDir/CMakeCache.txt" | Where-Object { $_ -match '^FETCHCONTENT_SOURCE_DIR_JSON:' }) -replace '^.*?=',''
if (!$json) { $json="$buildDir/_deps/json-src" }
$out=New-Item -ItemType Directory -Force "$root/out/test-wave5-ui"
Push-Location $out.FullName
try {
    cl.exe /nologo /std:c++17 /EHsc /MD /DNOMINMAX /DNDEBUG /I"$root/src" /I"$imgui" /I"$json/include" "$root/src/editor/input/editorInput.cpp" "$root/src/editor/input/editorShortcuts.cpp" "$root/src/editor/input/shortcutProfiles.cpp" "$root/src/editor/brushAlphas.cpp" "$root/src/editor/brushPresets.cpp" "$root/src/editor/sculptPalette.cpp" "$PSScriptRoot/test_wave5_sculpt_ui.cpp" "$buildDir/imgui_core_vendor.lib" user32.lib imm32.lib /Fe:palette.exe
    if ($LASTEXITCODE) { throw 'Sculpt UI test build failed' }
    .\palette.exe
    if ($LASTEXITCODE) { throw 'Sculpt UI test failed' }
} finally {
    Pop-Location
}
