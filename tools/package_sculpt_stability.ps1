#requires -Version 7.3
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Scenes,[Parameter(Mandatory)][string]$Destination)
$ErrorActionPreference='Stop'
$scenesPath=(Resolve-Path -LiteralPath $Scenes).Path
$dest=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $revision=git rev-parse HEAD
    if ($LASTEXITCODE -or (git status --porcelain)) { throw 'Use the clean tested checkout' }
    & ./tools/package_wave6.ps1 -Destination $dest -Mountain "$scenesPath/MountainVirtual.scene" `
        -Field "$scenesPath/Mountain.w6f" -Example "$scenesPath/Canyon.scene" -CudaBuild out/dual -DxBuild out/native
    $stage=New-Item -ItemType Directory -Path "$dest/stage"
    foreach ($edition in 'Portable','DX12') {
        $dir=Join-Path $dest $edition
        $receipt=Get-Content "$dir/config/wave6.json" -Raw | ConvertFrom-Json -AsHashtable
        if ($receipt.revision -cne $revision) {throw 'Wrong build revision'}
        $backend=if ($edition -eq 'Portable') {'cuda'} else {'dx12'}
        foreach ($map in 'Canyon','Mountain') {
            $scene=if ($map -eq 'Canyon') {'Canyon'} else {'MountainVirtual'}
            $camera=if ($map -eq 'Canyon') {'0 544 -28 0.55 30'} else {'92 192 -330 0.21 40'}
            @('@echo off','cd /d "%~dp0" || exit /b 1',
              "EditorApp.exe --backend $backend --scene assets/scenes/$scene.scene --initial-camera $camera --show-sculpt-voxel %*",
              'exit /b %errorlevel%') | Set-Content "$dir/Launch$map.cmd" -Encoding ascii
        }
        @('@echo off','setlocal','cd /d "%~dp0" || exit /b 1',
          'set "proof=%TEMP%\ISOLITH-replay-%RANDOM%-%RANDOM%"',
          'mkdir "%proof%\profile" || exit /b 1','set "APPDATA=%proof%\profile"','set "LOCALAPPDATA=%APPDATA%"',
          'set ISOLITH_TRACE_INPUT=1','set ISOLITH_ADAPTIVE=1','set "ISOLITH_PAGE_TRACE=%proof%\events.csv"',
          "EditorApp.exe --backend $backend --no-splash --scene assets/scenes/Canyon.scene --headless-size 960 540 --headless-camera 0 544 -28 --headless-pitch 0.55 --headless-pivot 30 --exercise-clay 0 10 --exercise-stroke mixed --sculpt-start 55 --capture-dir `"%proof%`" --exit-after-frame 315",
          'set "code=%errorlevel%"','copy /y "logs\engine.log" "%proof%\engine.log" >nul',
          'echo Captures and trace in "%proof%"','exit /b %code%') | Set-Content "$dir/ReplayStroke.cmd" -Encoding ascii
        Copy-Item docs/architecture/16-sculpt-stability.md "$dir/Readme.md"
        foreach ($name in 'LaunchMountain.cmd','LaunchCanyon.cmd','ReplayStroke.cmd','Readme.md') {
            $receipt.sha256[$name]=(Get-FileHash "$dir/$name").Hash
        }
        $receipt | ConvertTo-Json -Depth 6 | Set-Content "$dir/config/wave6.json"
        [IO.Compression.ZipFile]::CreateFromDirectory($dir,"$stage/ISOLITH-6.1.1-$edition.zip")
    }
    Copy-Item docs/architecture/16-sculpt-stability.md "$stage/Readme.md"
    if ((git rev-parse HEAD) -cne $revision) {throw 'Source changed during packaging'}
} finally {Pop-Location}
