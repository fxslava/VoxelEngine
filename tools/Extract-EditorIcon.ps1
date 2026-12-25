# Optional regeneration from the approved original sheet. The build uses
# checked-in resources and never needs to stage the sheet.
param([Parameter(Mandatory)][string]$Reference)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$root = Split-Path -Parent $PSScriptRoot
$assets = [IO.Directory]::CreateDirectory((Join-Path $root 'assets\branding')).FullName
$review = [IO.Directory]::CreateDirectory((Join-Path $root 'artifacts\Validation')).FullName
$sheet = [Drawing.Bitmap]::new((Resolve-Path -LiteralPath $Reference).Path)
$mark = [Drawing.Bitmap]::new(488,295)
$proof = [Drawing.Bitmap]::new(712,512)
$canvas = [Drawing.Graphics]::FromImage($proof)
$sizes = 16,24,32,48,64,128,256
$png = [Drawing.Imaging.ImageFormat]::Png
try {
    if ($sheet.Width -ne 1536 -or $sheet.Height -ne 1024) { throw 'Expected a 1536 x 1024 reference.' }
    # Design 01 only. Preserve the interior pixels and recover edge coverage
    # from red (matte ~7, foreground ~233). Remove black fringe on light UI.
    for ($y=0; $y -lt $mark.Height; $y++) {
        for ($x=0; $x -lt $mark.Width; $x++) {
            $p = $sheet.GetPixel($x+12,$y+90)
            if ($p.R -lt 13) { continue }
            if ($p.R -lt 228) {
                $alpha = [int](255 * ($p.R-7) / 226)
                $p = [Drawing.Color]::FromArgb($alpha,233,102,28)
            }
            $mark.SetPixel($x,$y,$p)
        }
    }
    $mark.Save((Join-Path $assets 'ISOLITH.png'),$png)
    $canvas.Clear([Drawing.Color]::White)
    $canvas.FillRectangle([Drawing.Brushes]::Black,0,256,712,256)
    $offset = 6 + 16 * $sizes.Count
    $images = @()
    $icon = [IO.BinaryWriter]::new([IO.File]::Create((Join-Path $assets 'ISOLITH.ico')))
    $icon.Write([uint16]0)
    $icon.Write([uint16]1)
    $icon.Write([uint16]$sizes.Count)
    $x = 20
    foreach ($s in $sizes) {
        $frame = [Drawing.Bitmap]::new($s,$s)
        $g = [Drawing.Graphics]::FromImage($frame)
        $g.InterpolationMode = 'HighQualityBicubic'
        $g.PixelOffsetMode = 'Half'
        $h = $s * $mark.Height / $mark.Width
        $g.DrawImage($mark,[Drawing.RectangleF]::new(0,($s-$h)/2,$s,$h))
        $g.Dispose()
        $canvas.DrawImageUnscaled($frame,$x,(256-$s)/2)
        $canvas.DrawImageUnscaled($frame,$x,(768-$s)/2)
        $x += $s + 16
        $bytes = [IO.MemoryStream]::new()
        $frame.Save($bytes,$png)
        $frame.Dispose()
        $icon.Write([byte]($s % 256))
        $icon.Write([byte]($s % 256))
        $icon.Write([uint16]0)
        $icon.Write([uint16]1)
        $icon.Write([uint16]32)
        $icon.Write([uint32]$bytes.Length)
        $icon.Write([uint32]$offset)
        $offset += $bytes.Length
        $images += ,$bytes.ToArray()
        $bytes.Dispose()
    }
    foreach ($image in $images) { $icon.Write($image) }
    $proof.Save((Join-Path $review 'ISOLITH-icons.png'),$png)
} finally {
    if ($icon) { $icon.Dispose() }
    $canvas.Dispose()
    $proof.Dispose()
    $mark.Dispose()
    $sheet.Dispose()
}
