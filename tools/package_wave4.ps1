[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Destination,
    [string]$Example,
    [string]$VerifiedInputs,
    [string]$Mountain,
    [switch]$Wave5,
    [switch]$Wave51,
    [switch]$DxOnly,
    [string]$CudaBuild = 'out/w4-cu',
    [string]$DxBuild = 'out/w4-dx'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $manifest = if ($Wave51) { "wave51" } elseif ($Wave5) { "wave5" } else { "wave4" }
    $root = (Get-Location).Path
    if ($VerifiedInputs) {
        $map = Get-Content -LiteralPath $VerifiedInputs -Raw | ConvertFrom-Json -AsHashtable
        $head = git rev-parse HEAD
        if ($LASTEXITCODE -or $map.commit -ne $head) { throw 'Resolve the asset map again at this commit' }
    }
    $Destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
    foreach ($mode in 'dx','cu') {
        if ($DxOnly -and $mode -eq 'cu') { continue }
        $build = if ($mode -eq "dx") { $DxBuild } else { $CudaBuild }
        $runtime = "$build/src/editor"
        $folder = if ($mode -eq 'dx') { 'DX12' } else { 'Portable' }
        $dest = Join-Path $Destination $folder
        if (Test-Path -LiteralPath $dest) { throw "Use a fresh destination. Existing package at $dest" }
        $cache = Get-Content "$build/CMakeCache.txt"
        $flag = if ($mode -eq 'dx') { 'OFF' } else { 'ON' }
        if ($cache -notcontains 'CMAKE_BUILD_TYPE:STRING=Release' -or
            $cache -notcontains "VOXEL_ENABLE_CUDA:STRING=$flag" -or
            $cache -notcontains ('CMAKE_HOME_DIRECTORY:INTERNAL=' + $root.Replace('\','/'))) {
            throw "Unexpected configuration for $build"
        }
        if ($Wave51 -and $cache -notcontains 'CMAKE_PROJECT_VERSION:STATIC=0.5.1') {
            throw "Reconfigure $build for ISOLITH 0.5.1"
        }
        $compiler = ($cache -match '^CMAKE_CXX_COMPILER:FILEPATH=')[0]
        if ($compiler -notmatch '^CMAKE_CXX_COMPILER:FILEPATH=(.*)/VC/Tools/MSVC/[^/]+/bin/') { throw 'Expected MSVC' }
        $vc = Join-Path $Matches[1] 'VC'
        $version = (Get-Content "$vc/Auxiliary/Build/Microsoft.VCRedistVersion.default.txt" -Raw).Trim()
        $crt = @(Get-ChildItem "$vc/Redist/MSVC/$version/x64" -Directory | Where-Object Name -Match '^Microsoft\.VC\d+\.CRT$')
        if ($crt.Count -ne 1) { throw "Missing or ambiguous x64 runtime" }
        $files = [ordered]@{}
        foreach ($file in 'EditorApp.exe','EditorDx12.exe','dxcompiler.dll','dxil.dll','WinPixEventRuntime.dll',
                            'D3D12/D3D12Core.dll','D3D12/d3d12SDKLayers.dll') {
            $files[$file] = "$runtime/$file"
        }
        foreach ($file in Get-ChildItem $crt[0].FullName -File -Filter '*.dll') { $files[$file.Name]=$file.FullName }
        foreach ($file in Get-ChildItem src/shaders -File | Where-Object Extension -In '.hlsl','.hlsli') {
            $path = "shaders/$($file.Name)"
            if ((Get-FileHash $file.FullName).Hash -ne (Get-FileHash "$runtime/$path").Hash) { throw "Stale $path" }
            $files[$path] = "$runtime/$path"
        }
        $field='shaders/Mountain.vvf'
        if (Test-Path -LiteralPath "$runtime/$field" -PathType Leaf) {
            $files[$field]="$runtime/$field"
        }
        if ($mode -eq 'cu') {
            $files['EditorCuda.exe']="$runtime/EditorCuda.exe"
            foreach ($file in Get-ChildItem "$runtime/shaders/*.ptx" -File) { $files["shaders/$($file.Name)"]=$file.FullName }
            foreach ($kernel in 'mc','csg_eval','composite','render') {
                if (!$files.Contains("shaders/$kernel.ptx")) { throw "Missing CUDA kernel $kernel" }
            }
        }
        foreach ($asset in 'scenes/Foundry.scene','scenes/Big.scene','materials/NewMaterial.mat','DamagedHelmet.gltf',
                           'DamagedHelmet.bin','Default_albedo.jpg','Default_AO.jpg','Default_emissive.jpg',
                           'Default_metalRoughness.jpg','Default_normal.jpg','branding/ISOLITH.ico','branding/ISOLITH.png') {
            $key="assets/$asset"
            $files[$key]=if ($VerifiedInputs) {
                $map.assets[$key].source
            } else { $key }
        }
        [void](New-Item -ItemType Directory -Path "$dest/config")
        $launch = @('@echo off','cd /d "%~dp0"','EditorApp.exe --backend auto --scene assets/scenes/Foundry.scene %*')
        $launch | Set-Content "$dest/LaunchEditor.cmd" -Encoding ascii
        # Put the forced backend last. Wave 5.1 also exercised the DX-only
        # launcher's explicit CUDA rejection, so keep that legacy entry point.
        foreach ($backend in 'cuda','dx12') {
            if ($backend -eq 'cuda' -and $mode -eq 'dx' -and !$Wave51) { continue }
            $lines = @('@echo off','cd /d "%~dp0" || exit /b 1',
                "EditorApp.exe --scene assets/scenes/Foundry.scene %* --backend $backend",
                'exit /b %errorlevel%')
            $lines | Set-Content "$dest/Launch$($backend.ToUpperInvariant()).cmd" -Encoding ascii
        }
        if ($Example) {
            $examplePath = (Resolve-Path -LiteralPath $Example).Path
            $snapshot = (Get-Content -LiteralPath $examplePath -Raw | ConvertFrom-Json).voxelSnapshot
            if (@($snapshot.files.PSObject.Properties.Name).Count -ne 1 -or $snapshot.id -notmatch '^[0-9a-f]{16}$' -or $snapshot.files.PSObject.Properties.Name -ne 'terrain.vta') {
                throw 'Expected a terrain-only example'
            }
            $files['assets/scenes/Canyon.scene'] = $examplePath
            $files["assets/scenes/Canyon.layers/$($snapshot.id)/terrain.vta"] =
                [IO.Path]::ChangeExtension($examplePath, 'layers') + "/$($snapshot.id)/terrain.vta"
            $launch[2]='EditorApp.exe --backend auto --scene assets/scenes/Canyon.scene --initial-camera 0 556 -48 0.55 54 --show-sculpt %*'
            $launch | Set-Content "$dest/LaunchCanyon.cmd" -Encoding ascii
        }
        if ($Mountain) {
            $path = (Resolve-Path -LiteralPath $Mountain).Path
            $doc = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
            $snap = $doc.voxelSnapshot
            if ($snap.id -notmatch '^[0-9a-f]{16}$' -or $doc.entities.Count -or
                @($snap.files.PSObject.Properties.Name).Count -ne 1 -or !$snap.files.'terrain.vta') {
                throw 'Expected a virtual-only Mountain scene'
            }
            $files['assets/scenes/MountainVirtual.scene'] = $path
            $files["assets/scenes/MountainVirtual.layers/$($snap.id)/terrain.vta"] =
                [IO.Path]::ChangeExtension($path, 'layers') + "/$($snap.id)/terrain.vta"
            $launch[2]='EditorApp.exe --backend auto --scene assets/scenes/MountainVirtual.scene --initial-camera 0 240 -800 0.35 840 --show-sculpt %*'
            $launch | Set-Content "$dest/LaunchMountain.cmd" -Encoding ascii
        }
        if ($Wave51) {
            foreach ($name in 'Canyon','MountainVirtual') {
                $scene = $files["assets/scenes/$name.scene"]
                $layer = (Get-Content -LiteralPath $scene -Raw | ConvertFrom-Json).voxelSnapshot
                $blob = $files["assets/scenes/$name.layers/$($layer.id)/terrain.vta"]
                if ((Get-Item -LiteralPath $blob).Length -ne $layer.files.'terrain.vta'.bytes) {
                    throw "Mismatched snapshot for $name"
                }
            }
        }
        $hashes=[ordered]@{}
        foreach ($name in $files.Keys) {
            $target=Join-Path $dest $name
            [void][IO.Directory]::CreateDirectory((Split-Path -Parent ([IO.Path]::GetFullPath($target))))
            Copy-Item -LiteralPath $files[$name] -Destination $target
            $hashes[$name]=(Get-FileHash -LiteralPath $target).Hash
            if ($hashes[$name] -ne (Get-FileHash -LiteralPath $files[$name]).Hash) { throw "Copy failed for $name" }
        }
        foreach ($cmd in Get-ChildItem -LiteralPath $dest -Filter 'Launch*.cmd') {
            $hashes[$cmd.Name]=(Get-FileHash -LiteralPath $cmd.FullName).Hash
        }
        $receipt = [ordered]@{ revision=(git rev-parse HEAD); cuda=$flag; configuration='Release'; sha256=$hashes }
        if ($Wave51) { $receipt['version']='0.5.1' }
        $receipt | ConvertTo-Json -Depth 4 | Set-Content "$dest/config/$manifest.json" -Encoding utf8
        Write-Host "Staged $dest"
    }
} finally { Pop-Location }
