param([Parameter(Mandatory)][string]$Destination,[Parameter(Mandatory)][string]$TraceDir)
$ErrorActionPreference='Stop'
$savedLocal=$env:LOCALAPPDATA
$savedTrace=$env:DX12_GEOMETRY_TRACE_DIR
$out=(New-Item -ItemType Directory $Destination).FullName
try {
    $env:LOCALAPPDATA=(New-Item -ItemType Directory "$out/session").FullName
    $env:DX12_GEOMETRY_TRACE_DIR=(Resolve-Path $TraceDir).Path
    foreach ($fixture in 'pose.trace','big_scene.trace') {
        if (!(Test-Path "$env:DX12_GEOMETRY_TRACE_DIR/$fixture")) { throw "Required fixture $fixture missing" }
    }
    # Keep test-only fixtures out of EditorApp's asset discovery path after the run.
    $fixtureRoot=Join-Path (Resolve-Path out/w4-cu).Path 'assets'
    if (Test-Path -LiteralPath $fixtureRoot) { throw "Use a fresh build tree. Existing assets in $fixtureRoot" }
    [void](New-Item -ItemType Directory -Path $fixtureRoot)
    try {
        Copy-Item assets/DamagedHelmet.*,assets/Default_*.jpg -Destination $fixtureRoot
        Push-Location out/w4-cu
        try {
            & ./CudaAlgoTests.exe "--gtest_output=xml:$out/cuda.xml" *> "$out/cuda.txt"
            $cuda=$LASTEXITCODE
        } finally { Pop-Location }
    } finally {
        Move-Item -LiteralPath $fixtureRoot -Destination "$out/fixtures"
    }
    ctest --test-dir out/w4-dx -V *> "$out/dx.txt"
    $dx=$LASTEXITCODE
    foreach ($mode in 'cu','dx') {
        ./tools/test_wave5_sculpt_ui.ps1 -Build "out/w4-$mode" *> "$out/palette-$mode.txt"
    }
    if ($cuda -or $dx) {throw "Regression failures CUDA=$cuda DX12=$dx"}
} finally {
    $env:LOCALAPPDATA=$savedLocal
    $env:DX12_GEOMETRY_TRACE_DIR=$savedTrace
}
