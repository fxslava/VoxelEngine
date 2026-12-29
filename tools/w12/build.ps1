param([Parameter(Mandatory)] [string] $Output, [string] $Archive, [switch] $ReferenceOnly)
$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Force $Output | Out-Null
$Output=(Resolve-Path $Output).Path
$vc=(Get-ChildItem 'C:/Program Files/Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat' | Select-Object -Last 1).FullName
$dxc=(Get-ChildItem 'C:/Program Files (x86)/Windows Kits/10/bin/*/x64/dxc.exe' | Select-Object -Last 1).FullName
if (!$vc -or !$dxc) { throw "Install x64 MSVC and the Windows SDK" }
Push-Location $Output
try {
    cmd.exe /d /c "call `"$vc`" && cl /nologo /O2 /EHsc /std:c++17 /W4 /Fe:geoBench.exe `"$PSScriptRoot/geoBench.cpp`" d3d12.lib dxgi.lib"
    if($LASTEXITCODE){throw "MSVC failed"}
    function Build-GeoShader([string]$Source,[string]$Name,[string[]]$Defines=@()) {
        & $dxc -T cs_6_2 -E Main -O3 -I "$PSScriptRoot" -I "$PSScriptRoot/../../src/shaders" -Fo "$Name.cso" -Fc "$Name.asm" @Defines $Source
        if($LASTEXITCODE){throw "DXC failed for $Name"}
    }
    if ($Archive) {
        py -3.12 -B "$PSScriptRoot/reference.py" $Archive $Output
        if($LASTEXITCODE){throw "Failed to prepare reference"}
        foreach ($name in 'ref','tuned') { Build-GeoShader "$name.hlsl" $name }
    }
    if(!$ReferenceOnly) {
        Build-GeoShader "$PSScriptRoot/volume.hlsl" 'check' @('-DGEO_UNPRUNED=1','-DGEO_MATCH_LOOPS=1')
        Build-GeoShader "$PSScriptRoot/volume.hlsl" 'bands' @('-DGEO_CAPTURE_BANDS=1')
        Build-GeoShader "$PSScriptRoot/volume.hlsl" 'height' @('-DGEO_NO_PALETTE=1')
        Build-GeoShader "$PSScriptRoot/volume.hlsl" 'divide' @('-DGEO_DIVIDE=1')
        Build-GeoShader "$PSScriptRoot/volume.hlsl" 'fast'
        Build-GeoShader "$PSScriptRoot/volume.hlsl" 'full' @('-DGEO_UNPRUNED=1')
    }
} finally { Pop-Location }
