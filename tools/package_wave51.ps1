#requires -Version 5.1
# Run after both release builds. Never install, rebuild or overwrite an earlier package.
[CmdletBinding()]
param(
    [Parameter(Mandatory,ParameterSetName='Stage')][string]$Canyon,
    [Parameter(Mandatory,ParameterSetName='Stage')][string]$Mountain,
    [Parameter(Mandatory,ParameterSetName='Verify')][switch]$VerifyOnly,
    [string]$CudaBuild='out/w4-cu',
    [string]$DxBuild='out/w4-dx',
    [string]$Destination='artifacts/ISOLITH/0.5.1',
    [string]$ISCC
)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $out=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
    if ($VerifyOnly) {
        # Verify the original package set, including the exact Inno Setup
        # input tree. Additional captures or logs do not invalidate a run.
        $rows=Get-Content -LiteralPath "$out/SHA256SUMS.txt"
        $paths=@{}
        foreach ($row in $rows) {
            $expected,$relative=$row -split '  ',2
            if ($expected -notmatch '^[0-9a-f]{64}$' -or !$relative -or $paths.ContainsKey($relative) -or
                [IO.Path]::IsPathRooted($relative) -or $relative.Contains('..')) {
                throw "Invalid release checksum row $row"
            }
            if ((Get-FileHash -LiteralPath "$out/$relative").Hash -ne $expected) {
                throw "Release checksum mismatch in $relative"
            }
            $paths[$relative]=$true
        }
        foreach ($file in 'build-manifest.json','Installer/ISOLITH-Editor-0.5.1-win-x64-Setup.exe',
                          'Installer/portable/config/isolith.version','Portable/config/wave51.json','DX12/config/wave51.json') {
            if (!$paths.ContainsKey($file)) { throw "Missing $file in checksum list" }
        }
        Write-Host "Verified $($paths.Count) distribution files without running Setup."
        return
    }
    $commit=git rev-parse --verify HEAD
    if ($LASTEXITCODE -or !$commit) { throw 'Cannot identify source revision' }
    $changes=git status --porcelain
    if ($LASTEXITCODE) { throw 'Cannot identify working tree' }
    $builds=[ordered]@{ Portable=$CudaBuild; DX12=$DxBuild }
    $version='0.5.1'
    $outputs=@('Installer','Symbols','build-manifest.json','SHA256SUMS.txt')
    foreach ($name in $builds.Keys) {
        $outputs+=@($name,"ISOLITH-$version-$name.zip","ISOLITH-$version-$name.zip.sha256")
    }
    foreach ($item in $outputs) {
        if (Test-Path -LiteralPath "$out/$item") { throw "Preserving existing $out/$item. Choose a fresh destination." }
    }
    $stage=(New-Item -ItemType Directory -Path "$out/.stage-$([guid]::NewGuid().ToString('N'))").FullName
    Write-Host "Staging at $stage"
    & "$PSScriptRoot/package_wave4.ps1" -Wave51 -CudaBuild $CudaBuild -DxBuild $DxBuild -Example $Canyon -Mountain $Mountain -Destination $stage

    $provenance=[ordered]@{}
    foreach ($name in $builds.Keys) {
        $build=(Resolve-Path -LiteralPath $builds[$name]).Path
        $symbols=(New-Item -ItemType Directory -Path "$stage/Symbols/$name").FullName
        $binaries=[ordered]@{}
        foreach ($app in Get-ChildItem -LiteralPath "$stage/$name" -Filter 'Editor*.exe' -File) {
            if ($app.VersionInfo.ProductVersion -notin $version,"$version.0") {
                throw "Wrong version for $($app.Name) in $name. Rebuild the editor targets."
            }
            $pdb=$app.BaseName+'.pdb'
            $source="$build/src/editor/$pdb"
            Copy-Item -LiteralPath $source -Destination "$symbols/$pdb"
            $hash=(Get-FileHash -LiteralPath "$symbols/$pdb").Hash
            if ($hash -ne (Get-FileHash -LiteralPath $source).Hash) { throw "Symbol copy failed for $pdb" }
            $binaries[$app.Name]=[ordered]@{
                sha256=(Get-FileHash -LiteralPath $app.FullName).Hash
                pdb="Symbols/$name/$pdb"
                pdbSha256=$hash
            }
        }
        $provenance[$name]=[ordered]@{
            cacheSha256=(Get-FileHash -LiteralPath "$build/CMakeCache.txt").Hash
            runtimeManifestSha256=(Get-FileHash -LiteralPath "$stage/$name/config/wave51.json").Hash
            binaries=$binaries
        }
    }

    & "$PSScriptRoot/Build-Installer.ps1" -SourcePackage "$stage/Portable" -InstallerDirectory "$stage/Installer" -ISCC $ISCC
    $setup=Get-Content -LiteralPath "$stage/Installer/build-manifest.json" -Raw | ConvertFrom-Json
    if (!$setup.cuda -or $setup.commit -ne $commit -or $setup.version -ne $version -or
        $setup.editorSha256 -ne $provenance.Portable.binaries.'EditorApp.exe'.sha256 -or
        $setup.setupSha256 -ne (Get-FileHash -LiteralPath "$stage/Installer/$($setup.setup)").Hash) {
        throw 'Setup provenance mismatch'
    }
    python -B "$PSScriptRoot/archive_wave41.py" $stage --wave51
    if ($LASTEXITCODE) { throw 'Archive verification failed' }
    if ((git rev-parse HEAD) -ne $commit) { throw 'Source changed during packaging' }
    $utf8=[Text.UTF8Encoding]::new($false)
    $manifest=[ordered]@{
        product='ISOLITH Editor'; platform='win-x64'; configuration='Release'
        version=$version; commit=$commit; dirty=[bool]$changes
        packages=$provenance; installer=$setup
    }
    [IO.File]::WriteAllText("$stage/build-manifest.json",($manifest | ConvertTo-Json -Depth 8),$utf8)
    $rows=foreach ($file in Get-ChildItem -LiteralPath $stage -File -Recurse | Sort-Object FullName) {
        $relative=$file.FullName.Substring($stage.Length+1).Replace('\','/')
        '{0}  {1}' -f (Get-FileHash -LiteralPath $file.FullName).Hash.ToLowerInvariant(),$relative
    }
    [IO.File]::WriteAllLines("$stage/SHA256SUMS.txt",[string[]]$rows,$utf8)

    # Move only the known distribution outputs. Reports and earlier evidence
    # already under this versioned directory remain untouched.
    foreach ($item in $outputs) {
        if (Test-Path -LiteralPath "$stage/$item" -PathType Container) {
            [IO.Directory]::Move("$stage/$item","$out/$item")
        } else {
            [IO.File]::Move("$stage/$item","$out/$item")
        }
    }
    [IO.Directory]::Delete($stage,$false)
    Write-Host "Published $out for $commit"
} finally { Pop-Location }
