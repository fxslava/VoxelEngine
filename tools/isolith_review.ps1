#requires -Version 7.3
# Package existing Release outputs for an explicitly requested Mountain review.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Slot,
    [Parameter(Mandatory)][string]$Session,
    [Parameter(Mandatory)][string]$Series,
    [Parameter(Mandatory)][string]$ValidatedCommit,
    [Parameter(Mandatory)][string]$Mountain,
    [Parameter(Mandatory)][string]$Field,
    [Parameter(Mandatory)][string]$Section,
    [string]$Root='E:\ISOLITH\Slots'
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
$tool=Join-Path $PSScriptRoot 'isolith_slot.ps1'
$opts=@{Root=$Root;Slot=$Slot;Session=$Session}
$inputs=@{}
foreach($key in 'Mountain','Field','Section'){
    $inputs[$key]=(Resolve-Path -LiteralPath $PSBoundParameters[$key]).Path
}
$job=[guid]::NewGuid().ToString('N')
$work=Join-Path (Join-Path $Root $Slot) "review-$job"
& $tool operate @opts -Run {
    param($record,$dir)
    $checkout=Join-Path $dir integration
    if((git -C $checkout rev-parse HEAD) -cne $ValidatedCommit -or
       (git -C $checkout branch --show-current) -cne $record.branch -or
       (git -C $checkout status --porcelain) -or $LASTEXITCODE){throw 'Use the clean tested checkout'}
    git merge-base --is-ancestor $ValidatedCommit "refs/heads/feature/$($record.topic)"
    if($LASTEXITCODE){throw 'Finish this wave before review publication'}
    Push-Location $checkout
    try {
        & ./tools/package_wave6.ps1 @inputs -Destination $work -Archive
    } finally {Pop-Location}
    foreach($edition in 'Portable','DX12'){
        $receipt=Get-Content "$work/$edition/config/wave6.json" -Raw |ConvertFrom-Json
        if($receipt.revision -cne $ValidatedCommit){throw 'Package provenance mismatch'}
    }
}
& $tool publish @opts -Series $Series -Stage $work -ExpectedCommit $ValidatedCommit -Smoke {
    param($extracted,$archiveName)
    $backend=switch($archiveName){
        'ISOLITH-Wave6-Portable.zip' {'cuda'}
        'ISOLITH-Wave6-DX12.zip' {'dx12'}
        default {throw "Unknown archive $archiveName"}
    }
    foreach($scene in 'MountainVirtual','Section'){
        & "$work/Validate.ps1" -Package $extracted -Backend $backend -Proof "$extracted-$scene" -Scene $scene | Out-Host
    }
    $true
}
