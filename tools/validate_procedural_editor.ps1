# Run from a CUDA-independent Release build. Each process owns logs/engine.log.
param([string]$Build = 'out/build/w2', [string]$Output = 'out/validation-foundry')
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $app = Join-Path $Build 'src/editor/EditorApp.exe'
    $runs = @{}
    foreach ($backend in 'dx12','auto') {
        $dir = New-Item -ItemType Directory -Force -Path (Join-Path $Output $backend)
        $log = Join-Path $dir.FullName 'engine.log'
        & $app --backend $backend --scene assets/scenes/Foundry.scene --debug-layer --headless-size 1280 720 --exit-after-frame 300 --exercise-edits --capture-dir $dir.FullName
        $code = $LASTEXITCODE
        Copy-Item -LiteralPath 'logs/engine.log' -Destination $log
        if ($code -ne 0) { throw "Editor exited with $code on $backend. See $log" }
        $lines = Get-Content -LiteralPath $log
        foreach ($pattern in 'DX12 Compute .*procedural CSG','EditorApp ready','D3D12 debug layer enabled',
                'GPU 300 .*drawn [1-9]','Moved Crucible','Undid Crucible','DX12 editor finished with status 0',
                'Frame 210 .*L0..6 [1-9]','Frame 300 .*L0..6 0 0','evictions [1-9]',
                'working set [1-9]','DXGI local [1-9]','fallback [1-9]') {
            if (!($lines -match $pattern)) { throw "Missing $pattern in $log" }
        }
        if ($lines -match 'D3D12 #|uncovered [1-9]|broken chains [1-9]|overflow [1-9]|\[error\]') {
            throw "Check runtime validation in $log"
        }
        $counts = foreach ($frame in 30,60,120) {
            $line = $lines -match "GPU $frame .*drawn (\d+) "
            if (!$line -or !($line[0] -match 'drawn (\d+) ')) { throw "Missing GPU sample at $frame" }
            [int]$Matches[1]
        }
        if (!$counts[0] -or $counts[0] -eq $counts[1] -or $counts[0] -ne $counts[2]) {
            throw "Failed to verify edit and undo in $log"
        }
        $runs[$backend] = ($lines -match 'ENGINE: (Frame|GPU|\[Vista\]) ' -replace '^.*ENGINE: ','')
        foreach ($frame in 45,85,125,210,300) {
            $png = Join-Path $dir.FullName "frame-$frame.png"
            $runs[$backend] += (Get-FileHash -LiteralPath $png).Hash
        }
    }
    $diff = Compare-Object $runs.dx12 $runs.auto -SyncWindow 0
    if ($diff) { $diff | Format-Table; throw 'Route counters or captures differ between runs' }
    $runs.dx12 | Set-Content -LiteralPath (Join-Path $Output 'matching-results.txt')
    Write-Host 'Forced and automatic DX12 matched for geometry, sampled density, streaming and five captures.'
} finally {
    Pop-Location
}
