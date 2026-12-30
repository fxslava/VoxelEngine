#requires -Version 7.3
# Arrange the catalog's own front previews, preserving aspect ratio and original files.
param(
    [Parameter(Mandatory)][string]$Inventory,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$data = Get-Content -LiteralPath $Inventory -Raw | ConvertFrom-Json
$items = @($data.assets | Where-Object available)
if (!$items.Count) { throw 'No verified previews' }
$width = 1480
$height = [int](152 + [Math]::Ceiling($items.Count / 6) * 265)
$paper = [Drawing.Bitmap]::new($width, $height)
$g = [Drawing.Graphics]::FromImage($paper)
$fonts = @(28,14,12,11 | ForEach-Object { [Drawing.Font]::new('Segoe UI Semibold', $_) })
$brushes = @('#EDF0E9','#A6B4AE','#BCE6B2','#FFB779' | ForEach-Object {
    [Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml($_))
})
try {
    $g.Clear([Drawing.ColorTranslator]::FromHtml('#172022'))
    $g.TextRenderingHint = 'AntiAliasGridFit'
    $g.InterpolationMode = 'HighQualityBicubic'
    $g.DrawString('Terran Bunker', $fonts[0], $brushes[0], 24, 16)
    $g.DrawString('Source collection   /   Batches 01–03', $fonts[1], $brushes[1], 29, 66)
    $heading = "ISOLITH    /    WAVE 16"
    $g.DrawString($heading,$fonts[1],$brushes[2],$width-30-$g.MeasureString($heading,$fonts[1]).Width,34)
    for ($i=0; $i -lt $items.Count; $i++) {
        $item = $items[$i]
        $x = 30 + ($i % 6) * 238
        $y = 114 + [Math]::Floor($i / 6) * 265
        $file = [IO.Path]::Combine($data.root,$item.preview)
        $img = [Drawing.Image]::FromFile($file)
        try {
            $scale = [Math]::Min(224.0/$img.Width,188.0/$img.Height)
            $w = [int]($scale * $img.Width)
            $h = [int]($scale * $img.Height)
            $g.DrawImage($img, [Drawing.Rectangle]::new($x+(224-$w)/2,$y+(188-$h)/2,$w,$h))
        } finally { $img.Dispose() }
        $variant = $item.original[-1]
        $kind = 'HD'
        if ($item.smart.Count) {
            $variant = $item.smart[-1]
            $kind = 'Smart'
        }
        $ink = $brushes[2]
        if ($item.decision -eq 'HOLD') {
            $kind += '   /   Hold'
            $ink = $brushes[3]
        }
        $g.DrawString($item.id,$fonts[3],$ink,$x,$y+191)
        $g.DrawString(('{0}   /   {1:N0} tris' -f $kind,$variant.triangles),$fonts[3],$brushes[1],$x+38,$y+191)
        $g.DrawString($item.name,$fonts[2],$brushes[0],[Drawing.RectangleF]::new($x,$y+211,226,48))
    }
    $g.DrawString('Catalog front previews. Triangle counts identify the variant shown. Scale varies across images.', $fonts[3],$brushes[1],29,$height-30)
    $stream = [IO.File]::Open([IO.Path]::GetFullPath($Output),[IO.FileMode]::CreateNew)
    try { $paper.Save($stream, [Drawing.Imaging.ImageFormat]::Png) }
    finally { $stream.Dispose() }
} finally {
    $g.Dispose()
    $paper.Dispose()
    foreach ($resource in $fonts + $brushes) { $resource.Dispose() }
}
