#requires -Version 5.1
[CmdletBinding()]
param(
    [switch]$Clean,
    [ValidateRange(1,64)][int]$Jobs = 4,
    [string]$DependencyCache,
    [string]$ISCC
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

if (!$ISCC) {
    $ISCC = (Get-Command ISCC.exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1).Source
    foreach ($base in @("$env:LOCALAPPDATA\Programs", ${env:ProgramFiles(x86)})) {
        $candidate = Join-Path $base 'Inno Setup 6\ISCC.exe'
        if (!$ISCC -and (Test-Path -LiteralPath $candidate)) { $ISCC = $candidate }
    }
}
if (!$ISCC -or !(Test-Path -LiteralPath $ISCC -PathType Leaf)) {
    throw 'Install Inno Setup 6.3+ (6.x) or specify -ISCC <path to ISCC.exe>.'
}
$ISCC = (Resolve-Path -LiteralPath $ISCC).Path
$brand = Join-Path $root 'assets\branding'
foreach ($file in 'ISOLITH.ico','ISOLITH.png') {
    if (!(Test-Path -LiteralPath "$brand\$file" -PathType Leaf)) { throw "Missing $brand\$file" }
}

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

$commit = & git -C $root rev-parse --verify HEAD
if ($LASTEXITCODE -or !$commit) { throw 'Cannot identify the source commit.' }
$changes = & git -C $root status --porcelain
if ($LASTEXITCODE) { throw 'Cannot read source status.' }

& "$root\scripts\build_editor.ps1" -Clean:$Clean -Jobs $Jobs -DependencyCache $DependencyCache
$cache = Get-Content -LiteralPath "$root\out\build\editor-dx12\CMakeCache.txt"
$version = ($cache -match '^CMAKE_PROJECT_VERSION:STATIC=') -replace '^CMAKE_PROJECT_VERSION:STATIC=', ''
if (@($version).Count -ne 1 -or $version[0] -notmatch '^\d+\.\d+\.\d+$') {
    throw 'Expected a three-part project VERSION in the Release CMake cache.'
}
$version = $version[0]
$destination = Join-Path $root "artifacts\ISOLITH\$version"
$stage = Join-Path $destination ('.stage-' + [guid]::NewGuid().ToString('N'))
$portable = Join-Path $stage 'portable'
$artwork = Join-Path $root 'out\build\editor-dx12\installer'
$utf8 = [Text.UTF8Encoding]::new($false)
& "$root\scripts\package_editor.ps1" -StagingDirectory $portable
[IO.File]::WriteAllText("$portable\config\isolith.version", $version, $utf8)

New-WizardArtwork $artwork
& $ISCC "/DBuildVersion=$version" "/DPackage=$portable" "/DArtwork=$artwork" "/O$stage" "$PSScriptRoot\ISOLITH.iss"
$setup = "ISOLITH-Editor-$version-win-x64-Setup.exe"
if ($LASTEXITCODE -or !(Test-Path -LiteralPath "$stage\$setup")) {
    throw "Inno Setup failed with exit code $LASTEXITCODE. Staging retained at $stage"
}

$manifest = [ordered]@{
    product = 'ISOLITH Editor'
    version = $version
    commit = $commit
    dirty = [bool]$changes
    platform = 'win-x64'
    configuration = 'Release'
    backend = 'DX12 Compute'
    cuda = $false
    compilerSha256 = (Get-FileHash -LiteralPath $ISCC).Hash
    setup = $setup
    setupSha256 = (Get-FileHash -LiteralPath "$stage\$setup").Hash
    editorSha256 = (Get-FileHash -LiteralPath "$portable\VoxelEditor.exe").Hash
    signingStatus = [string](Get-AuthenticodeSignature -LiteralPath "$stage\$setup").Status
}
[IO.File]::WriteAllText("$stage\build-manifest.json", ($manifest | ConvertTo-Json), $utf8)
$checksums = foreach ($file in Get-ChildItem -LiteralPath $stage -File -Recurse | Sort-Object FullName) {
    $relative = $file.FullName.Substring($stage.Length + 1).Replace('\','/')
    '{0}  {1}' -f (Get-FileHash -LiteralPath $file.FullName).Hash.ToLowerInvariant(), $relative
}
[IO.File]::WriteAllLines("$stage\SHA256SUMS.txt", [string[]]$checksums, $utf8)

# Never delete an earlier distribution, which may contain local additions.
$output = Join-Path $destination 'win-x64'
if (Test-Path -LiteralPath $output) {
    $backup = "$output.previous-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
    [IO.Directory]::Move($output, $backup)
    Write-Host "Previous distribution retained at $backup"
}
[IO.Directory]::Move($stage, $output)
Write-Host "Published $output\$setup"
