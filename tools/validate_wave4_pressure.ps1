# Run against staged editors. Both packs have their own assets and working directory.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Run,[string]$PackageRoot)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$Run=(Resolve-Path -LiteralPath $Run).Path
if (!$PackageRoot) { $PackageRoot=$Run }
$out=(New-Item -ItemType Directory -Path "$Run/pressure-$(Get-Date -Format yyyyMMdd-HHmmss)").FullName
$fixture="$root/tests/fixtures/wave4"
$scriptData=Get-Content "$fixture/pressure.json" -Raw | ConvertFrom-Json
$scriptData[0].path="$out/plane.r32"
[IO.File]::WriteAllBytes($scriptData[0].path,[byte[]]([BitConverter]::GetBytes([single]16)*4))
ConvertTo-Json -InputObject $scriptData -Depth 10 | Set-Content "$out/pressure.json" -Encoding UTF8
function Invoke-PressureCase($mode,$test,$scene,$commands,[string]$save='') {
    $id="$mode-$test"
    $folder=if ($mode -eq 'cuda') {'Portable'} else {'DX12'}
    $working="$PackageRoot/$folder"
    $opts=@('--backend',$mode,'--scene',$scene,'--headless-size','960','540','--headless-pitch','0.55',
             '--headless-pivot','54','--terrain-script',$commands,'--exit-after-frame','240','--capture-dir',"$out/$id")
    if ($mode -eq 'dx12') { $opts+='--debug-layer' }
    $y=if ($test -eq 'overhang') {556} else {40}
    $opts+=@('--headless-camera','0',$y,'-48')
    if ($save) { $opts+=@('--save-scene',$save,'--save-after','85') }
    $start=Get-Date
    $p=Start-Process -FilePath "$working/EditorApp.exe" -WorkingDirectory $working -ArgumentList (($opts | ForEach-Object {'"'+$_+'"'}) -join ' ') -Wait -PassThru -WindowStyle Hidden -RedirectStandardError "$out/$id-selection.txt" -RedirectStandardOutput "$out/$id-out.txt"
    $log="$working/logs/engine.log"
    if ((Get-Item $log).LastWriteTime -lt $start) { throw 'No fresh log' }
    Copy-Item $log "$out/$id.log"
    $lines=Get-Content $log
    $expected=@((Get-Content $commands -Raw | ConvertFrom-Json)).Count
    $backend=if ($mode -eq 'cuda') {'CUDA'} else {'DX12 Compute'}
    if ($p.ExitCode -or !(Select-String -LiteralPath "$out/$id-selection.txt" -SimpleMatch -Pattern "$backend (forced)") -or
        $lines -match '\[error\]|ok=false|broken chains [1-9]|Broken mip-chains: [1-9]|overflow [1-9]|D3D12 #' -or
        !($lines -match 'Frame limit reached') -or @($lines -match '\[TerrainScript\].*ok=true').Count -ne $expected) {
        throw 'Editor or script check failed'
    }
    if ($save -and (!(Test-Path $save) -or !($lines -match '--save-scene: wrote') -or
        @($lines -match '(height|voxel) ok=true .*fine 8192 ancestors 2734 ').Count -ne 2)) {
        throw 'Incomplete large stroke or missing snapshot'
    }
}
$userLocalAppData=$env:LOCALAPPDATA
try {
$env:LOCALAPPDATA=(New-Item -ItemType Directory -Path "$out/session").FullName
$failed=0
foreach ($test in 'overhang','stroke','restart') {
    foreach ($mode in 'dx12','cuda') {
        $other=if ($mode -eq 'dx12') {'cuda'} else {'dx12'}
        try {
            switch($test) {
                'overhang' { Invoke-PressureCase $mode $test "$Run/dx-live.scene" "$fixture/overhang.json" }
                'stroke' { Invoke-PressureCase $mode $test "$fixture/pressure.scene" "$out/pressure.json" "$out/$mode.scene" }
                'restart' { Invoke-PressureCase $mode $test "$out/$other.scene" "$fixture/pressure-check.json" }
            }
            "$mode $test PASS" | Tee-Object "$out/results.txt" -Append
        } catch {
            ++$failed
            "$mode $test FAIL $($_.Exception.Message)" | Tee-Object "$out/results.txt" -Append
        }
    }
    if ($test -eq 'stroke') { Move-Item -LiteralPath "$out/plane.r32" -Destination "$out/withdrawn.bin" }
}
python "$PSScriptRoot/compare_wave4.py" "$out/dx12.scene" "$out/cuda.scene" *> "$out/parity.txt"
if ($LASTEXITCODE -or $failed) { throw "Pressure validation failed. See $out" }
Write-Host "Pressure evidence in $out"
} finally { $env:LOCALAPPDATA=$userLocalAppData }
