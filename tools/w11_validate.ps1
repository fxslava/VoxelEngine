#requires -Version 7.3
# Call inside isolith_slot.ps1 benchmark after Release build + verified map.
param([Parameter(Mandatory)][string]$Reports)
$ErrorActionPreference='Stop'
$root=(New-Item -ItemType Directory -Path $Reports).FullName
$env:ISOLITH_EV='0'
$env:ISOLITH_VSYNC='0'
$env:ISOLITH_GRASS_PIPELINE='1'
$env:ISOLITH_GRASS_REAL='1'
function Invoke-FieldCase([string]$Name,[string]$Mode,[int]$Frames,[string]$Script='') {
    $env:ISOLITH_MOUNTAIN_FIELDS=$Mode
    $env:ISOLITH_GRASS_MODE='0'
    $pose=@('-105.47','34','8','.55','12')
    $extra=@()
    if($Name -eq 'regional') {
        $env:ISOLITH_GRASS_MODE='3'
        $pose=@('-105.47','32.24','17','.22','3')
    }
    if($Name -eq 'snapshot-final') {
        $extra+='--roundtrip'
        $folder=New-Item -ItemType Directory -Path "$root/$Name"
        if((Get-Volume -DriveLetter $folder.PSDrive.Name).FileSystem -eq 'NTFS') {
            compact.exe /c $folder.FullName
            if($LASTEXITCODE) {throw 'Cannot prepare compressed snapshot directory'}
        }
    }
    if($Name -in 'cut','snapshot-final') {$extra+='--raw-section'}
    if($Script) {$extra+=@('--script',"tools/w11_$Script.json")}
    py -3.12 -B tools/w9_run.py "$root/$Name" --trace --shots --frames $Frames --pose @pose @extra
    if($LASTEXITCODE) {throw "Field case failed $Name"}
}
Invoke-FieldCase 'regional' '' 164 'grass'
Invoke-FieldCase 'formats' 'section' 110 'formats'
Invoke-FieldCase 'cut' 'section' 208 'exposure'
Invoke-FieldCase 'empty' '' 96
Invoke-FieldCase 'disabled' 'off' 96
Invoke-FieldCase 'section' 'section' 96
Invoke-FieldCase 'snapshot-final' 'section' 48
py -3.12 -B tools/w11_review.py $root
if($LASTEXITCODE) {throw 'Field evidence check failed'}
