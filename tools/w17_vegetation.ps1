#requires -Version 7.3
param([Parameter(Mandatory)][string]$Demo,[switch]$Smoke)
$ErrorActionPreference='Stop'
$repo=Split-Path $PSScriptRoot
$slotDir=Split-Path $repo
$lease=Get-Content -Raw -LiteralPath "$slotDir.lease.json" | ConvertFrom-Json
$tool=Join-Path $slotDir 'isolith_slot.ps1'
if (!(Test-Path $tool)) {$tool="$HOME/.codex/skills/isolith-workspace/scripts/isolith_slot.ps1"}
Set-Location $repo
$vegetationArgs=@($Demo)
if ($Smoke) {$vegetationArgs+='--smoke'}
& $tool benchmark -Slot (Split-Path $slotDir -Leaf) -Session $lease.session -Run {
    python -B tools/w17_vegetation.py @vegetationArgs
    if ($LASTEXITCODE) {throw "$Demo failed with exit code $LASTEXITCODE"}
}
