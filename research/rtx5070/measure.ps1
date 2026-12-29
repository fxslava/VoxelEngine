# Run Measure only inside isolith_slot.ps1 benchmark -Run { ... }.
# Run Analyze afterwards, outside the adapter lock.
param(
    [Parameter(Mandatory)][string]$Root,
    [ValidateSet('Check','Measure','Analyze')][string]$Phase='Measure'
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$Root=(Resolve-Path $Root).Path
$archive="$PSScriptRoot/../uhd630/evo"
$tools="$PSScriptRoot/../../tools/evolution"
$registry=Get-Content "$archive/registry.json" -Raw | ConvertFrom-Json
$selected='Ref','P7a','X6','P14b'
if($Phase -eq 'Analyze') {
    foreach($dataset in 'train','hold','blind','reserve'){
        $label=if($dataset -eq 'train'){'rtxqa'}else{"rtx$dataset"}
        python -B "$tools/quality.py" $Root $label $dataset
    }
    python -B "$tools/plates.py" $Root render
    return
}
if($registry.Count -ne 49 -or $registry[0].id -ne 'Ref'){throw 'Incomplete registry'}
foreach($entry in $registry) {
    $id=$entry.id
    $info=Get-Content "$Root/$id/build.json" -Raw | ConvertFrom-Json
    if($info.commit -ne $entry.commit){throw "Wrong build for $id"}
    if((Test-Path "$Root/$id/Rock.dxil") -ne [bool]$info.stages.Rock){throw "Unexpected Rock stage in $id"}
}
foreach($name in 'fields','p128','p512','p2048','p8192','train','hold','blind','reserve','plates'){
    if((Get-FileHash "$Root/$name.bin").Hash -ne (Get-FileHash "$archive/$name.bin").Hash){
        throw "Changed $name input"
    }
}
foreach($id in 'Counts','Reuse','Wave'){
    if(!(Test-Path "$Root/$id/build.json")){throw "Missing diagnostic $id"}
}
if($Phase -eq 'Check'){return}

function Invoke-PairedReplay([string]$Label,[string]$Dataset,[string[]]$Ids,[int]$Rounds,[int]$Seed){
    if((Test-Path "$Root/$Label.device") -or (Test-Path "$Root/$Label-*.raw")){
        throw "Prior evidence exists for $Label"
    }
    $env:GEO_PAIR_SEED="$Seed"
    & "$tools/measure.ps1" -Root $Root -Label $Label -Dataset $Dataset -Ids $Ids -Rounds $Rounds -KeepIdentical |
        Out-Host
    $device=Get-Content "$Root/$Label.device" -Raw
    if($device -notmatch 'RTX 5070' -or $device -notmatch "Pair seed $Seed warmup rounds 4"){
        throw "Unverified device or replay settings for $Label"
    }
    $rows=Import-Csv "$Root/$Label.csv"
    $n=$Ids.Count
    $orders=for($round=0;$round -lt $Rounds;$round++){
        $start=($round+1)*$n
        $slice=$rows[$start..($start+$n-1)]
        if((Compare-Object $slice.id $Ids) -or ($slice.round -ne "$round")){
            throw "Incomplete round $round"
        }
        for($pos=0;$pos -lt $n;$pos++){
            $sample=$slice[$pos]
            if([int]$sample.position -ne $pos -or [double]$sample.total_us -le 0){
                throw "Invalid timestamp or position in $Label"
            }
            if($round%2 -and $sample.id -ne $rows[$start-1-$pos].id){throw "Unpaired $Label"}
        }
        if(!($round%2)){ $slice.id -join ',' }
    }
    if($n -eq 49 -and @($orders | Sort-Object -Unique).Count -lt 2){throw 'Missing shuffle'}
}

$adapter,$seed,$save=$env:GEO_ADAPTER,$env:GEO_PAIR_SEED,$env:GEO_SAVE_RAW
try {
    $env:GEO_ADAPTER='RTX 5070'
    $env:GEO_SAVE_RAW=$null
    foreach($n in 128,512,2048,8192){
        Invoke-PairedReplay "rtx-$n" "p$n" $registry.id 20 (507000+$n)
    }
    $env:GEO_SAVE_RAW='1'
    Invoke-PairedReplay rtxqa train $registry.id 4 507001
    Invoke-PairedReplay counts p2048 Ref,Wave,Counts,Reuse 2 507002
    # WaveGetLaneCount is stored in the fourth uint of every 16-byte material record.
    $raw=[IO.File]::ReadAllBytes("$Root/counts-Wave.raw")
    if($raw.Length -ne 2048*1280){throw 'Unexpected Wave readback size'}
    $width=[BitConverter]::ToUInt32($raw,12)
    if($width -lt 4 -or $width -gt 128){throw 'Invalid wave width'}
    for($i=12;$i -lt 2048*1024;$i+=16){
        if([BitConverter]::ToUInt32($raw,$i) -ne $width){throw 'Inconsistent wave width'}
    }
    [ordered]@{probe='WaveGetLaneCount'; dataset='p2048'; samples=2048*64; lanes=$width
               sha256=(Get-FileHash "$Root/counts-Wave.raw").Hash} |
        ConvertTo-Json | Set-Content "$Root/wave.json"
    Invoke-PairedReplay plate plates $selected 4 507003
    Invoke-PairedReplay rtxhold hold $selected 4 507004
    Invoke-PairedReplay rtxblind blind $selected 4 507005
    Invoke-PairedReplay rtxreserve reserve $selected 4 507006
} finally {
    $env:GEO_ADAPTER,$env:GEO_PAIR_SEED,$env:GEO_SAVE_RAW=$adapter,$seed,$save
}
