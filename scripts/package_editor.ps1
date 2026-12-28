[CmdletBinding()]
param([string]$StagingDirectory)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'out\build\editor-dx12'
$runtime = Join-Path $build 'src\editor'
$artifacts = Join-Path $root 'out/staging'
$dest = Join-Path $artifacts 'Editor\DX12'
if ($StagingDirectory) {
    # Do not publish from a previously used portable tree. It can contain
    # authored projects, machine settings, stale shaders and log files.
    $dest = [IO.Path]::GetFullPath($StagingDirectory)
    if (Test-Path -LiteralPath $dest) { throw "Expected a new staging directory: $dest" }
}
$cache = Get-Content -LiteralPath (Join-Path $build 'CMakeCache.txt')
if ($cache -notcontains 'CMAKE_BUILD_TYPE:STRING=Release' -or
    $cache -notcontains 'VOXEL_ENABLE_CUDA:STRING=OFF' -or
    $cache -notcontains ('CMAKE_HOME_DIRECTORY:INTERNAL=' + $root.Replace('\','/'))) {
    throw 'Expected the native Release tree produced by scripts\build_editor.ps1.'
}
$running = Get-Process -Name VoxelEditor -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -eq (Join-Path $dest 'VoxelEditor.exe') }
if ($running) { throw 'Close the packaged editor before updating it.' }

# Use the redist from the installation that built this binary, even when
# packaging from an ordinary shell without an active VS environment.
$compiler = ($cache -match '^CMAKE_CXX_COMPILER:FILEPATH=') -replace '^CMAKE_CXX_COMPILER:FILEPATH=', ''
if (!$compiler -or $compiler[0] -notmatch '^(.*)/VC/Tools/MSVC/[^/]+/bin/') { throw 'Expected an MSVC build.' }
$vc = Join-Path $Matches[1] 'VC'
$version = (Get-Content -LiteralPath (Join-Path $vc 'Auxiliary\Build\Microsoft.VCRedistVersion.default.txt') -Raw).Trim()
$redist = Join-Path $vc "Redist\MSVC\$version\x64"
$crt = @(Get-ChildItem -LiteralPath $redist -Directory | Where-Object Name -Match '^Microsoft\.VC\d+\.CRT$')
if ($crt.Count -ne 1) { throw "Missing or ambiguous x64 CRT in $redist" }

# Publish only the editor, runtime and shader inputs. Never mirror a build
# tree or delete a destination directory containing authored data.
$files = [ordered]@{}
$files['VoxelEditor.exe'] = Join-Path $runtime 'EditorDx12.exe'
$files['LaunchEditor.cmd'] = Join-Path $PSScriptRoot 'LaunchEditor.cmd'
foreach ($name in 'dxcompiler.dll','dxil.dll','WinPixEventRuntime.dll','D3D12\D3D12Core.dll','D3D12\d3d12SDKLayers.dll') {
    $files[$name] = Join-Path $runtime $name
}
foreach ($dll in Get-ChildItem -LiteralPath $crt[0].FullName -File -Filter '*.dll') {
    $files[$dll.Name] = $dll.FullName
}
foreach ($src in Get-ChildItem -LiteralPath (Join-Path $root 'src\shaders') -File) {
    if ($src.Extension -notin '.hlsl','.hlsli') { continue }
    $name = 'shaders\' + $src.Name
    $files[$name] = Join-Path $runtime $name
    if ((Get-FileHash -LiteralPath $src.FullName).Hash -ne (Get-FileHash -LiteralPath $files[$name]).Hash) {
        throw "Stale shader $name. Run build_editor.ps1 first."
    }
}
foreach ($required in 'vcruntime140.dll','msvcp140.dll','shaders\computeDensity.hlsl','shaders\computeMesh.hlsl','shaders\mcCases.hlsli') {
    if (!$files.Contains($required)) { throw "Missing component $required" }
}
# Seed editable content once. Existing assets, journals, sidecars, layout
# and machine-specific settings always stay with the user.
foreach ($asset in 'scenes\Foundry.scene','materials\NewMaterial.mat','DamagedHelmet.gltf','DamagedHelmet.bin',
                   'Default_albedo.jpg','Default_AO.jpg','Default_emissive.jpg','Default_metalRoughness.jpg','Default_normal.jpg') {
    $source = Join-Path $root ('assets\' + $asset)
    $name = if ($StagingDirectory) { 'seed\assets\' + $asset } else { 'assets\' + $asset }
    $files[$name] = $source
}
foreach ($source in $files.Values) {
    if (!(Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing package input $source" }
}
if (!$StagingDirectory) {
    foreach ($dir in 'Logs','Validation','Editor\CUDA') {
        [void][IO.Directory]::CreateDirectory((Join-Path $artifacts $dir))
    }
}
[void][IO.Directory]::CreateDirectory((Join-Path $dest 'config'))
$hashes = [ordered]@{}
foreach ($name in $files.Keys) {
    $file = Join-Path $dest $name
    $source = $files[$name]
    $seed = $name.StartsWith('assets\')
    if ($seed -and (Test-Path -LiteralPath $file -PathType Leaf)) { continue }
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $file))
    [IO.File]::Copy($source, $file, !$seed)
    $hash = (Get-FileHash -LiteralPath $file).Hash
    if ($hash -ne (Get-FileHash -LiteralPath $source).Hash) { throw "Copy failed for $name" }
    if (!$seed) { $hashes[$name] = $hash }
}
$manifest = [ordered]@{
    backend = 'DX12 Compute'
    configuration = 'Release'
    defaultScene = 'assets/scenes/Foundry.scene'
    runtimeSha256 = $hashes
} | ConvertTo-Json -Depth 4 -Compress
[IO.File]::WriteAllText((Join-Path $dest 'config\package.json'), $manifest, [Text.UTF8Encoding]::new($false))
$size = (Get-ChildItem -LiteralPath $dest -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("Published {0}\VoxelEditor.exe ({1:N2} MiB including existing content)" -f $dest, ($size / 1MB))
