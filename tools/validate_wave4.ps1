# Serial per adapter. Keep independent failures visible in results.csv.
[CmdletBinding()]
param(
    [string]$Canyon="$env:USERPROFILE/Documents/Gaea/Builds/Canyon/002/Height.r32",
    [string]$DependencyCache,
    [string]$Traces='tests/data',
    [int]$Jobs=8,
    [switch]$SkipBuild
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
$userLocalAppData=$env:LOCALAPPDATA
$originalTraces=$env:DX12_GEOMETRY_TRACE_DIR
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $out=(New-Item -ItemType Directory -Path ('artifacts/ISOLITH/Wave4/run-'+(Get-Date -Format 'yyyyMMdd-HHmmss'))).FullName
    $root=(Get-Location).Path
    $fixture="$root/tests/fixtures/wave4"
    $results=[ordered]@{}
    git rev-parse HEAD | Set-Content "$out/revision.txt"
    git status --short | Add-Content "$out/revision.txt"
    function Invoke-Check([string]$Name,[scriptblock]$Action,[string[]]$Requires=@()) {
        $message=''
        $status='PASS'
        $missing=@($Requires | Where-Object { $results[$_] -ne 'PASS' })
        if ($missing.Count) {
            $status='UNVERIFIED'
            $message="Requires $missing"
        } else {
            try { & $Action }
            catch { $status='FAIL'; $message=$_.Exception.Message }
        }
        $results[$Name]=$status
        [pscustomobject]@{test=$Name;result=$status;detail=$message} |
            Export-Csv "$out/results.csv" -Append
        Write-Host "$Name $status $message"
    }
    function Invoke-Build([string]$Mode) {
        $build="out/w4-$Mode"
        $flag=if ($Mode -eq 'dx') {'OFF'} else {'ON'}
        if (!$SkipBuild) {
            if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
                $locator=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
                $vs=& $locator -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
                $setup=Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
                foreach ($line in (& $env:ComSpec /d /c ('call "{0}" >nul && set' -f $setup))) {
                    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1],$Matches[2]) }
                }
            }
            $deps=@()
            if ($DependencyCache) {
                $deps=@(Get-ChildItem -LiteralPath $DependencyCache -Directory -Filter '*-src' | ForEach-Object {
                    "-DFETCHCONTENT_SOURCE_DIR_$($_.Name.Replace('-src','').ToUpperInvariant())=$($_.FullName.Replace('\','/'))"
                })
            }
            cmake --preset release -B $build "-DVOXEL_ENABLE_CUDA=$flag" @deps *> "$out/configure-$Mode.log"
            if ($LASTEXITCODE) { throw "CMake configure failed" }
            $targets=if ($Mode -eq 'dx') {'VoxelRelease'} else {'EditorApp','CudaAlgoTests','deploy_ptx_CudaAlgoTests','deploy_hlsl_CudaAlgoTests'}
            cmake --build $build --parallel $Jobs --target $targets *> "$out/build-$Mode.log"
            if ($LASTEXITCODE) { throw "Build failed" }
        }
        $cache=Get-Content "$build/CMakeCache.txt"
        if ($cache -notcontains "VOXEL_ENABLE_CUDA:STRING=$flag" -or $cache -notcontains 'CMAKE_BUILD_TYPE:STRING=Release' -or
            $cache -notcontains ('CMAKE_HOME_DIRECTORY:INTERNAL=' + $root.Replace('\','/')) -or
            !(Test-Path "$build/src/editor/EditorApp.exe")) { throw "Wrong build tree" }
        Copy-Item "$build/CMakeCache.txt" "$out/cache-$Mode.txt"
    }
    function Invoke-EditorRoute([string]$Id,[string]$Mode,[string]$Scene,[string]$ScriptFile='',
        [string]$Save='',[string[]]$Extra=@(),[int]$Frames=300,[string]$Package='') {
        $backend=if ($Mode -eq 'cu') {'cuda'} else {'dx12'}
        $app="$root/out/w4-$Mode/src/editor/EditorApp.exe"
        $working=$root
        if ($Package) {
            $working="$out/$Package"
            $app="$working/EditorApp.exe"
            if ($Mode -eq 'dx') { $backend='auto' }
        }
        $opts=@('--backend',$backend,'--scene',$Scene,'--headless-size','960','540','--exit-after-frame',$Frames,'--capture-dir',"$out/$Id")
        if ($Mode -eq 'dx') { $opts+='--debug-layer' }
        if ($Scene -notlike '*Foundry.scene') {
            $opts+=@('--headless-camera','0','556','-48','--headless-pitch','0.55','--headless-pivot','54','--show-sculpt')
        }
        if ($ScriptFile) { $opts+=@('--terrain-script',$ScriptFile) }
        if ($Save) { $opts+=@('--save-scene',$Save,'--save-after','85') }
        $opts+=$Extra
        $opts | ConvertTo-Json | Set-Content "$out/$Id-args.json"
        Push-Location $working
        try {
            $start=Get-Date
            $process=Start-Process -FilePath $app -ArgumentList (($opts | ForEach-Object { '"'+$_+'"' }) -join ' ') -Wait -PassThru -WindowStyle Hidden -RedirectStandardOutput "$out/$Id-out.txt" -RedirectStandardError "$out/$Id-backend.txt"
            if ((Get-Item logs/engine.log).LastWriteTime -lt $start) { throw "Missing fresh log" }
            Copy-Item logs/engine.log "$out/$Id.log"
            if ($process.ExitCode) { throw "Editor exit $($process.ExitCode)" }
        } finally { Pop-Location }
        $log=Get-Content "$out/$Id.log"
        $selection=Get-Content "$out/$Id-backend.txt"
        $device=if ($Mode -eq 'dx') {'DX12 Compute'} else {'CUDA'}
        if (!($selection -match "\[Backend\] $device ") -or $selection -match 'retrying' -or
            !($log -match 'EditorApp ready') -or !($log -match "Frame limit reached \($Frames\)") -or
            $log -match '\[error\]|D3D12 #|overflow [1-9]|broken chains [1-9]|Broken mip-chains: [1-9]|ok=false|errors [1-9]' -or
            !(Test-Path "$out/$Id/frame-$Frames.png")) { throw 'Device, frame, capture or runtime check failed' }
        if ($Mode -eq 'dx') {
            if (!($log -match 'D3D12 debug layer enabled') -or !($log -match 'DX12 editor finished with status 0') -or
                !($log -match "Frame $Frames .*uncovered 0") -or !($log -match "GPU $Frames .*drawn [1-9]")) { throw 'DX12 coverage or debug check failed' }
        } else {
            $last=$log -match 'Render list \(seamless\)' | Select-Object -Last 1
            if (!($log -match 'CUDA Driver API fully loaded') -or $last -notmatch '-> [1-9].* 0 HOLE') { throw 'Missing CUDA coverage' }
        }
        if ($ScriptFile) {
            $expected=@((Get-Content -Raw $ScriptFile | ConvertFrom-Json)).Count
            if (@($log -match '\[TerrainScript\] .*ok=true').Count -ne $expected) { throw 'Incomplete script' }
        }
        if ($Save -and (!(Test-Path $Save) -or !($log -match '--save-scene: wrote'))) { throw 'Missing snapshot' }
        if ($Extra -contains '--exercise-sculpt' -and (!($log -match 'Height stroke committed') -or
            !(Test-Path "$out/$Id/frame-60.png.ui.png"))) { throw 'Docked stroke failed' }
        if ($Extra -contains '--switch-scene' -and !($log -match 'Big.scene sceneBudget 1024 requested 1024 effective 1024')) {
            throw 'Big.scene settings not effective'
        }
    }
    Invoke-Check build-dx { Invoke-Build dx }
    Invoke-Check build-cu { Invoke-Build cu }
    # Keep unsaved validation journals alongside this run, outside user recovery.
    $env:LOCALAPPDATA=(New-Item -ItemType Directory -Path "$out/session").FullName
    Invoke-Check ctest {
        ctest --test-dir out/w4-dx -V *> "$out/dx.txt"
        if ($LASTEXITCODE -or !(Select-String "$out/dx.txt" -Pattern 'Wave4 paired 1537.*all deltas=0') -or
            (Select-String "$out/dx.txt" -Pattern 'SKIPPED|Not Run')) { throw 'See dx.txt' }
    } build-dx
    Invoke-Check cuda {
        $env:DX12_GEOMETRY_TRACE_DIR=(Resolve-Path $Traces).Path
        $assets='out/w4-cu/assets'
        [void](New-Item $assets -ItemType Directory -Force)
        Copy-Item assets/DamagedHelmet.*,assets/Default_*.jpg $assets
        Push-Location out/w4-cu
        try {
            & ./CudaAlgoTests.exe "--gtest_output=xml:$out/cuda.xml" *> "$out/cuda.txt"
            if ($LASTEXITCODE -or !(Select-String "$out/cuda.txt" -Pattern 'CUDA paired 1537.*all deltas=0') -or
                (Select-String "$out/cuda.txt" -Pattern 'SKIPPED')) { throw 'See cuda.xml and cuda.txt' }
        } finally { Pop-Location }
    } build-cu
    Invoke-Check procedural { & ./tools/validate_procedural_editor.ps1 -Build out/w4-dx -Output "$out/procedural" *> "$out/procedural.txt" } build-dx
    Invoke-Check wave31 { & ./tools/validate_wave31.ps1 -Build out/w4-dx -Results "$out/wave31" *> "$out/wave31.txt" } build-dx
    Invoke-Check mountain { & ./tools/validate_dx12.ps1 -Build out/w4-dx -Output "$out/mountain" *> "$out/mountain.txt" } build-dx
    Invoke-Check switch { Invoke-EditorRoute switch dx assets/scenes/Foundry.scene -Extra '--switch-scene','assets/scenes/Big.scene' } build-dx
    Invoke-Check raw8193 {
        $raw=(Get-Item assets/mountain.r32)
        if ($raw.Length -ne 268500996) { throw 'Expected distinct 8193 x 8193 sample grid' }
        $actions=@(@{op='import';replace=$true;path=$raw.FullName;width=8193;height=8193;scale=300})
        ConvertTo-Json -InputObject $actions -Depth 10 | Set-Content "$out/8193.json" -Encoding UTF8
        Invoke-EditorRoute raw8193 dx "$fixture/canyon.scene" "$out/8193.json"
    } build-dx
    Invoke-Check canyon {
        if ((Get-Item -LiteralPath $Canyon).Length -ne 268435456) { throw 'Expected 8192 x 8192 float32' }
        $actions=Get-Content "$fixture/canyon-import.json" -Raw | ConvertFrom-Json
        # Only the validation copy is withdrawn. Never rename a user's input.
        Copy-Item -LiteralPath $Canyon -Destination "$out/import-source.r32"
        if ((Get-FileHash "$out/import-source.r32").Hash -ne (Get-FileHash $Canyon).Hash) { throw 'Fixture mismatch' }
        $actions[0].path="$out/import-source.r32"
        ConvertTo-Json -InputObject $actions -Depth 10 | Set-Content "$out/import.json" -Encoding UTF8
        Get-FileHash $Canyon | Format-List | Out-File "$out/source.txt"
    }
    foreach ($m in 'dx','cu') {
        $live="$out/$m-live.scene"
        Invoke-Check "$m-import" { Invoke-EditorRoute "$m-import" $m "$fixture/canyon.scene" "$out/import.json" $live -Frames 600 } "build-$m",canyon
        Invoke-Check "$m-sculpt" { Invoke-EditorRoute "$m-sculpt" $m $live "$fixture/canyon-sculpt.json" "$out/$m-result.scene" -Frames 600 } "$m-import"
        Invoke-Check "$m-brushes" { Invoke-EditorRoute "$m-brushes" $m $live "$fixture/brushes.json" } "$m-import"
        Invoke-Check "$m-input" { Invoke-EditorRoute "$m-input" $m $live -Extra '--exercise-sculpt' } "$m-import"
        Invoke-Check "$m-stationary" { Invoke-EditorRoute "$m-stationary" $m $live "$fixture/stationary.json" -Frames 960 } "$m-import"
        Invoke-Check "$m-vista" {
            Invoke-EditorRoute "$m-vista" $m $live -Extra '--no-feedback' -Frames 600
            if (Select-String "$out/$m-vista.log" -Pattern 'PageID [1-9]|[1-9]\d* chunks from PageID feedback') { throw 'Feedback was active' }
        } "$m-import"
    }
    Invoke-Check binary32 {
        python -B tools/check_wave4_import.py "$out/import-source.r32" "$out/dx-live.scene" "$out/cu-live.scene" *> "$out/import-oracle.txt"
        if ($LASTEXITCODE) { throw 'See import-oracle.txt' }
    } dx-import,cu-import
    Invoke-Check withdrawn {
        Move-Item -LiteralPath "$out/import-source.r32" -Destination "$out/withdrawn.bin"
        if (Test-Path "$out/import-source.r32") { throw 'Input still available' }
    } canyon
    Invoke-Check dx-reload { Invoke-EditorRoute dx-reload dx "$out/cu-result.scene" "$fixture/canyon-check.json" } build-dx,cu-sculpt,withdrawn
    Invoke-Check cu-reload { Invoke-EditorRoute cu-reload cu "$out/dx-result.scene" "$fixture/canyon-check.json" -Frames 900 } build-cu,dx-sculpt,withdrawn
    Invoke-Check parity {
        python tools/compare_wave4.py "$out/dx-result.scene" "$out/cu-result.scene" *> "$out/parity.txt"
        if ($LASTEXITCODE) { throw 'See parity.txt' }
    } dx-sculpt,cu-sculpt
    Invoke-Check package {
        & ./tools/package_wave4.ps1 -Destination $out -Example "$out/dx-result.scene"
    } build-dx,build-cu,dx-sculpt
    Invoke-Check portable-dx { Invoke-EditorRoute portable-dx dx assets/scenes/Canyon.scene "$fixture/canyon-check.json" -Package DX12 } package
    Invoke-Check portable-cu { Invoke-EditorRoute portable-cu cu assets/scenes/Canyon.scene "$fixture/canyon-check.json" -Package Portable } package
    Invoke-Check pressure { & ./tools/validate_wave4_pressure.ps1 -Run $out *> "$out/pressure.txt" } package
    Write-Host "Evidence in $out"
    if ($results.Values | Where-Object { $_ -ne 'PASS' }) { throw 'Failed or incomplete checks. See results.csv.' }
} finally {
    $env:LOCALAPPDATA=$userLocalAppData
    $env:DX12_GEOMETRY_TRACE_DIR=$originalTraces
    Pop-Location
}
