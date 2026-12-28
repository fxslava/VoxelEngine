#requires -Version 7.3
<#
Run only against a fresh, writable DX12 package (not the published copy).
Use the same locked slot for baseline and candidate. The scripts do not save
the modified scene back to the source tree. Output must be a new directory.
#>
param(
  [Parameter(Mandatory)][string]$Slot,
  [Parameter(Mandatory)][string]$Session,
  [Parameter(Mandatory)][string]$Package,
  [Parameter(Mandatory)][string]$OutputRoot,
  [Parameter(Mandatory)][ValidateSet('before','final')][string]$Side,
  [switch]$SkipShadow,
  [switch]$SkipOverhead
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$pkg=(Resolve-Path -LiteralPath $Package).Path
$out=[IO.Path]::GetFullPath($OutputRoot)
$scriptDir=$PSScriptRoot
$settings=(Get-Content -Raw -LiteralPath "$pkg/config/build.json" | ConvertFrom-Json)
if($settings.cuda -or !$settings.release -or !(Test-Path -LiteralPath "$pkg/EditorDx12.exe")){throw 'Expected Release DX12 package'}
if((Get-FileHash -LiteralPath "$pkg/EditorDx12.exe").Hash -ne $settings.sha256){throw 'Executable hash mismatch'}
& "$PSScriptRoot/isolith_slot.ps1" benchmark -Slot $Slot -Session $Session -Run {
    $cases=@('Cave','CaveFlight','CaveTransit','CaveClay','CaveClayControl','Flight','Height','HeightControl',
        'Clay','ClayControl','Smooth','Boundary','Empty','Flight128','Flight256','Clay256')
    python -B "$scriptDir/vg821_run.py" $pkg "$out/$Side" full @cases
    python -B "$scriptDir/vg821_run.py" $pkg "$out/$Side-failure" full Height --shots
    if(!$SkipOverhead){
        python -B "$scriptDir/vg821_run.py" $pkg "$out/clean-$Side" off Cave Flight Height Clay
        python -B "$scriptDir/vg821_run.py" $pkg "$out/timed-$Side" time Cave Flight Height Clay
    }
    if(!$SkipShadow){
        if($Side -eq 'before'){
            python -B "$scriptDir/vg821_shadow.py" $pkg "$out/shadow-before" canyon contact mountain far contact-uma far-uma
        }else{
            python -B "$scriptDir/vg821_shadow.py" $pkg "$out/shadow-after" canyon contact mountain far contact-uma contact-uma-near far-uma-near --plane
        }
    }
}
python -B "$scriptDir/vg821_stats.py" $out $Side
python -B "$scriptDir/vg821_latency.py" "$out/$Side" "$out/detail/$Side"
python -B "$scriptDir/vg821_path.py" $out $Side
foreach($case in @('Height','Boundary','Clay','CaveClay','Smooth','Clay256')){
    python -B "$scriptDir/analyze_sculpt_families.py" "$out/$Side/$case" "$out/detail/$Side/$case" --pages "$out/$Side/$case/compute.csv.pages.csv" | Out-Null
}
if(!$SkipShadow){python -B "$scriptDir/shadow821_metrics.py" $out}
