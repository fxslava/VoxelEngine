param([Parameter(Mandatory)][string]$Destination,[Parameter(Mandatory)][string]$TraceDir)
$ErrorActionPreference='Stop'
$root=(Get-Location).Path
$out=(New-Item -ItemType Directory $Destination).FullName
$env:LOCALAPPDATA=(New-Item -ItemType Directory "$out/session").FullName
$env:DX12_GEOMETRY_TRACE_DIR=(Resolve-Path $TraceDir).Path
foreach ($fixture in 'pose.trace','big_scene.trace') {
    if (!(Test-Path "$env:DX12_GEOMETRY_TRACE_DIR/$fixture")) { throw "Required fixture $fixture missing" }
}
[void](New-Item out/w4-cu/assets -ItemType Directory -Force)
Copy-Item assets/DamagedHelmet.*,assets/Default_*.jpg out/w4-cu/assets
Push-Location out/w4-cu
try {
    & ./CudaAlgoTests.exe "--gtest_output=xml:$out/cuda.xml" *> "$out/cuda.txt"
    $cuda=$LASTEXITCODE
} finally { Pop-Location }
ctest --test-dir out/w4-dx -V *> "$out/dx.txt"
$dx=$LASTEXITCODE
foreach ($mode in 'cu','dx') {
    ./tools/test_wave5_sculpt_ui.ps1 -Build "out/w4-$mode" *> "$out/palette-$mode.txt"
}
if ($cuda -or $dx) {throw "Regression failures CUDA=$cuda DX12=$dx"}

