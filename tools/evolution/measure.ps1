param([Parameter(Mandatory)][string]$Root,
      [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Label,
      [Parameter(Mandatory)][string[]]$Ids,
      [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Dataset='train',
      [int]$Rounds=10,[ValidateRange(0,2)][int]$Quality=1,
      [switch]$KeepIdentical)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
if($Rounds -lt 2 -or $Rounds%2){throw 'Use even paired rounds'}
if(Test-Path "$Root/$Label.csv"){throw 'Choose a new label to preserve previous measurements'}
$seen=@{}
[array]$unique=foreach($id in $Ids){
    if($id -notmatch '^[A-Za-z][A-Za-z0-9_-]*$'){throw 'Invalid build ID'}
    $info=Get-Content "$Root/$id/build.json" -Raw | ConvertFrom-Json
    if($id -eq 'Ref' -and $info.commit -ne '53b00328c1ea5d88be350e3ba46aefcb3cd1f807'){throw 'Unexpected reference revision'}
    foreach($stage in $info.stages.psobject.Properties){
        if((Get-FileHash "$Root/$id/$($stage.Name).dxil" -Algorithm SHA256).Hash -ne $stage.Value.hash){
            throw "Changed shader binary in $id"
        }
    }
    $key=($info.stages.psobject.Properties.Value.hash -join '-')
    if(!$KeepIdentical -and $seen.ContainsKey($key)) { Write-Host "Identical objects $id = $($seen[$key])"; continue }
    $seen[$key]=$id
    $id
}
if($unique[0] -ne 'Ref'){throw 'Reference must come first'}
Push-Location $Root
try {
    ./replay.exe $Dataset $Rounds $Quality $Label @unique > "$Label.csv" 2> "$Label.device"
    Get-Content "$Label.device"
    $all=Import-Csv "$Label.csv"
    if($all.Count -ne ($Rounds+2)*$unique.Count){throw 'Incomplete replay'}
    if($all | Where-Object { [int]$_.unstable_bytes -ne 0 }){throw 'Nondeterministic output'}
    if($all | Where-Object { $_.id -eq 'Ref' -and [int]$_.different_bytes -ne 0 }){throw 'Reference mismatch'}
    $all | Where-Object {[int]$_.round -ge 0} | Group-Object id | ForEach-Object {
        $rows=$_.Group
        $total=($rows.total_us | ForEach-Object {[double]$_} | Sort-Object)
        $detail=($rows.detail_us | ForEach-Object {[double]$_} | Sort-Object)
        $diff=($rows.different_bytes | Measure-Object -Maximum).Maximum
        "$($_.Name) median us $(($total[$Rounds/2-1]+$total[$Rounds/2])/2) detail $(($detail[$Rounds/2-1]+$detail[$Rounds/2])/2) diff $diff"
    }
} finally {Pop-Location}
