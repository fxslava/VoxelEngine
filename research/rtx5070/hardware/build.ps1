# Run in a slot build block, x64 MSVC developer environment with DXC on PATH.
param([Parameter(Mandatory)][string]$Output)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
New-Item -ItemType Directory -Path $Output | Out-Null
Push-Location $Output
try {
    cl /nologo /O2 /DNDEBUG /EHsc /std:c++17 "$PSScriptRoot/probes.cpp" d3d12.lib dxgi.lib
    $macros=[ordered]@{
        initialize=@('INIT')
        copy=@('COPY')
        fp32_vector=@()
        fp32_scalar=@('SCALAR')
        fp16_vector=@('HALF')
        fp16_scalar=@('HALF','SCALAR')
        wave_split=@('SPLIT=5')
        lane_split=@('SPLIT=0')
    }
    foreach($name in $macros.Keys) {
        $defines=@($macros[$name] | ForEach-Object { "-D$_" })
        dxc -E main -T cs_6_2 -O3 -Qstrip_reflect -enable-16bit-types @defines -Fo "$name.dxil" -Fc "$name.ll" "$PSScriptRoot/probes.hlsl"
    }
} finally {
    Pop-Location
}
