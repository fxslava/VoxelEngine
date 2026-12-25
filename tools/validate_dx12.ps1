# Run against a CUDA-free build. Each invocation uses the editor's unmodified
# 900-frame camera route with an offscreen-independent, fixed target size.
param([string]$Build = 'out/build/native', [string]$Output = 'out/validation')
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $app = Join-Path $Build 'src/editor/EditorApp.exe'
    if (!(Test-Path -LiteralPath $app)) { throw "Build EditorApp first in $Build" }
    $runs = @{}
    foreach ($backend in 'dx12','auto') {
        $dir = New-Item -ItemType Directory -Force -Path (Join-Path $Output $backend)
        $log = Join-Path $dir.FullName 'engine.log'
        Write-Host "Running Mountain on $backend"
        & $app --backend $backend --scene assets/scenes/Mountain.scene --debug-layer --headless-size 1920 1080 --exit-after-frame 900 --capture-dir $dir.FullName
        $code = $LASTEXITCODE
        Copy-Item -LiteralPath 'logs/engine.log' -Destination $log
        if ($code -ne 0) { throw "Exit $code on $backend. See $log" }
        $lines = Get-Content -LiteralPath $log
        if (!($lines -match 'DX12 Compute') -or !($lines -match 'D3D12 debug layer enabled') -or
            !($lines -match 'GPU 900 .*drawn [1-9]') -or !($lines -match 'DX12 session finished') -or
            ($lines -match 'D3D12 #|uncovered [1-9]|overflow [1-9]|\[error\]')) {
            throw "Check runtime validation in $log"
        }
        $runs[$backend] = ($lines -match 'ENGINE: (Frame|GPU) ' -replace '^.*ENGINE: ','')
        foreach ($frame in 240,540,900) {
            $png = Join-Path $dir.FullName "frame-$frame.png"
            $runs[$backend] += (Get-FileHash -LiteralPath $png).Hash
        }
    }
    $diff = Compare-Object $runs.dx12 $runs.auto -SyncWindow 0
    if ($diff) { $diff | Format-Table; throw 'Route counters or captures differ between runs' }
    $runs.dx12 | Set-Content -LiteralPath (Join-Path $Output 'matching-results.txt')
    Write-Host 'Forced and automatic DX12 matched for geometry, sampled density, residency and three captures.'
} finally {
    Pop-Location
}
