#requires -Version 7.3
[CmdletBinding()]
param([string]$DistributionRoot,[string]$ISCC)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
if(!$DistributionRoot){
    $primary=(git -C $root worktree list --porcelain | Select-Object -First 1).Substring(9)
    $DistributionRoot=Join-Path $primary 'artifacts/ISOLITH'
}
$dist=(Resolve-Path -LiteralPath $DistributionRoot).Path
if(!$ISCC){
    $ISCC=(Get-Command ISCC.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
    foreach($base in @($env:ProgramFiles,${env:ProgramFiles(x86)},"$env:LOCALAPPDATA\Programs")){
        foreach($major in 7,6){
            $file=Join-Path $base "Inno Setup $major/ISCC.exe"
            if(!$ISCC -and (Test-Path -LiteralPath $file)){ $ISCC=$file }
        }
    }
}
if(!$ISCC){throw 'Install Inno Setup 6.3+ or specify -ISCC'}
# Precompose the approved transparent logo for both classic BMP wizard surfaces.
function New-WizardArtwork([string]$Directory) {
    Add-Type -AssemblyName System.Drawing
    [void][IO.Directory]::CreateDirectory($Directory)
    $logo = [Drawing.Image]::FromFile("$brand\ISOLITH.png")
    $font = [Drawing.Font]::new('Segoe UI Semibold', 30, [Drawing.GraphicsUnit]::Pixel)
    try {
        foreach ($panel in 'Welcome','Header') {
            $large = $panel -eq 'Welcome'
            $w, $h, $size = if ($large) { 328, 628, 256 } else { 110, 116, 100 }
            $height = [int]($size * $logo.Height / $logo.Width)
            $top = [int](($h - $height) / 2)
            $bmp = [Drawing.Bitmap]::new($w, $h, [Drawing.Imaging.PixelFormat]::Format24bppRgb)
            $g = [Drawing.Graphics]::FromImage($bmp)
            try {
                if ($large) {
                    $g.Clear([Drawing.Color]::FromArgb(24, 26, 30))
                    $top -= 32
                    $word = 'I S O L I T H'
                    $x = ($w - $g.MeasureString($word, $font).Width) / 2
                    $g.DrawString($word, $font, [Drawing.Brushes]::White, $x, ($top + $height + 14))
                } else {
                    $g.Clear([Drawing.Color]::White)
                }
                $g.InterpolationMode = [Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
                $g.DrawImage($logo, [int](($w - $size) / 2), $top, $size, $height)
                $bmp.Save("$Directory\$panel.bmp", [Drawing.Imaging.ImageFormat]::Bmp)
            } finally { $g.Dispose(); $bmp.Dispose() }
        }
    } finally { $font.Dispose(); $logo.Dispose() }
}

$pkg=Join-Path $dist Portable
$source=Get-Content "$pkg/config/distribution.json" -Raw | ConvertFrom-Json -AsHashtable
$version=$source.version
if($version -notmatch '^\d+\.\d+\.\d+$' -or $source.cuda -ne 'ON' -or $source.configuration -ne 'Release'){throw 'Invalid portable receipt'}
foreach ($key in 'assets/branding/ISOLITH.ico','assets/branding/ISOLITH.png','assets/scenes/Mountain.scene',
                  'assets/scenes/MountainCaves.scene','shaders/Mountain.vvf','LaunchMountainP7a.cmd',
                  'LaunchMountainCavesP7a.cmd','LaunchCUDA.cmd','LaunchFoundry.cmd') {
    if (!$source.sha256.Contains($key)) { throw "Missing release input $key" }
}
foreach($exe in 'EditorApp.exe','EditorCuda.exe','EditorDx12.exe'){
    if((Get-Item "$pkg/$exe").VersionInfo.ProductVersion -ne $version){throw "Version mismatch $exe"}
}
$stage=Join-Path ([IO.Path]::GetTempPath()) ("ISOLITH-"+[guid]::NewGuid().ToString('N'))
$payload=Join-Path $stage 'payload'
$artwork=Join-Path $stage 'artwork'
$destination=Join-Path $dist 'Installer'
$staged=[ordered]@{}
foreach($key in $source.sha256.Keys){
    if($key -match '(^/|\\|:|(^|/)\.\.(/|$))'){throw 'Unsafe runtime path'}
    $relative=if($key.StartsWith('assets/')){"seed/$key"}else{$key}
    $file=Join-Path $payload $relative
    [void][IO.Directory]::CreateDirectory((Split-Path $file))
    Copy-Item -LiteralPath "$pkg/$key" -Destination $file
    if((Get-FileHash -LiteralPath $file).Hash -ne $source.sha256[$key]){throw "Portable input changed $key"}
    $staged[$relative]=$source.sha256[$key]
}
[IO.File]::WriteAllText("$payload/config/isolith.version",$version)
[ordered]@{version=$version;revision=$source.revision;runtimeSha256=$staged} |
    ConvertTo-Json -Depth 5 | Set-Content "$payload/config/package.json" -Encoding utf8
$brand = Join-Path $payload 'seed/assets/branding'
New-WizardArtwork $artwork
& $ISCC /Qp "/DBuildVersion=$version" "/DPackage=$payload" "/DArtwork=$artwork" "/O$stage" "$PSScriptRoot/ISOLITH.iss"
$setup="ISOLITH-Editor-$version-win-x64-Setup.exe"
if($LASTEXITCODE -or !(Test-Path -LiteralPath "$stage/$setup")){throw "Compilation failed in $stage"}
[void][IO.Directory]::CreateDirectory($destination)
$pending=Join-Path $destination ([guid]::NewGuid().ToString()+'.tmp')
Copy-Item -LiteralPath "$stage/$setup" -Destination $pending
$hash=(Get-FileHash -LiteralPath $pending).Hash
if($hash -ne (Get-FileHash -LiteralPath "$stage/$setup").Hash){throw 'Installer copy failed'}
[IO.File]::Move($pending,"$destination/$setup",$true)
[ordered]@{version=$version;revision=$source.revision;compilerSha256=(Get-FileHash $ISCC).Hash;
    file=$setup;sha256=$hash;signature=[string](Get-AuthenticodeSignature "$destination/$setup").Status} |
    ConvertTo-Json | Set-Content "$destination/receipt.json" -Encoding utf8
python -B "$PSScriptRoot/distribution.py" seal $dist
if($LASTEXITCODE){throw 'Manifest generation failed'}
$stagePath=(Resolve-Path -LiteralPath $stage).Path
if($stagePath -ne [IO.Path]::GetFullPath($stage) -or (Split-Path $stagePath -Leaf) -notmatch '^ISOLITH-[0-9a-f]{32}$' -or
   (Get-Item $stagePath -Force).LinkType -or (Get-ChildItem $stagePath -Force -Recurse -Attributes ReparsePoint)){throw 'Unexpected temporary path'}
Remove-Item -LiteralPath $stagePath -Force -Recurse
Write-Output "Verified $destination/$setup $hash"
