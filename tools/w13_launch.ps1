#requires -Version 7.3
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Session,
    [ValidateSet('Mountain','MountainCaves')][string]$Scene='Mountain',
    [ValidateSet('Launch','Physics','Materials')][string]$Mode='Launch',
    [switch]$Install,
    [switch]$Check
)
$ErrorActionPreference='Stop'
$integrationPath=Split-Path -Parent $PSScriptRoot
$slotPath=Split-Path -Parent $integrationPath
$slotId=Split-Path -Leaf $slotPath
$slotTool=Join-Path (Split-Path -Parent (Split-Path -Parent $slotPath)) 'isolith_slot.ps1'
$registry=Get-Content -LiteralPath "$slotPath.lease.json" -Raw | ConvertFrom-Json
if($registry.session -cne $Session -or $registry.owner -cne $env:USERNAME -or
   $registry.branch -cne (git -C $integrationPath branch --show-current)) {throw 'Wrong slot or integration branch'}
if($Install) {
    foreach($kind in 'Launch','Physics','Materials') {
        foreach($sample in 'Mountain','MountainCaves') {
            $cmd=@"
@echo off
setlocal
pwsh.exe -NoLogo -NoProfile -File "%~dp0integration\tools\w13_launch.ps1" -Session "$Session" -Mode $kind -Scene $sample
if errorlevel 1 pause
"@
            Set-Content -LiteralPath "$slotPath/$kind$sample.cmd" -Value $cmd -Encoding ascii
        }
    }
    return
}

$runtimePath=Join-Path $integrationPath 'out/dev/src/editor'
$recipe="assets/scenes/$Scene.scene"
$inputs=Get-Content -LiteralPath "$runtimePath/inputs.json" -Raw | ConvertFrom-Json
if($inputs.commit -ne (git -C $integrationPath rev-parse HEAD)) {throw 'Re-resolve the development asset map'}
foreach($path in "$runtimePath/EditorApp.exe","$runtimePath/EditorDx12.exe","$runtimePath/assets.tsv",$inputs.assets.$recipe.source) {
    if(!(Test-Path -LiteralPath $path -PathType Leaf)) {throw "Missing input $path"}
}
$eye=if($Mode -eq 'Physics' -and $Scene -eq 'MountainCaves') {'-367.1875','-34.375','-93.75','0','8'}
     elseif($Mode -eq 'Materials') {'-44.921875','42','685.496875','1.5697','49'}
     else {'0','69.94','-30','0.30','6'}
if($Check) {Write-Output "$slotId $Mode $recipe $eye";return}
Set-Location -LiteralPath $integrationPath
& $slotTool benchmark -Slot $slotId -Session $Session -Run {
    Set-Location -LiteralPath $runtimePath
    Get-ChildItem Env: | Where-Object Name -like 'ISOLITH_*' | ForEach-Object {
        [Environment]::SetEnvironmentVariable($_.Name,$null,'Process')
    }
    $env:APPDATA=$env:LOCALAPPDATA="$runtimePath\private"
    $env:TEMP=$env:TMP="$slotPath\tmp"
    [void][IO.Directory]::CreateDirectory($env:APPDATA)
    [void][IO.Directory]::CreateDirectory($env:TEMP)
    $env:ISOLITH_ASSET_MAP="$runtimePath\assets.tsv"
    $env:ISOLITH_VSYNC='0'
    $env:ISOLITH_DRED='1'
    if($Mode -eq 'Physics') {
        $env:ISOLITH_CONTACT='nested'
        $env:ISOLITH_CONTACT_BODY='local'
    }
    if($Mode -eq 'Materials') {$env:ISOLITH_MATERIAL_EDITOR='1'}
    $process=Start-Process -FilePath "$runtimePath\EditorApp.exe" -ArgumentList (@('--backend','dx12','--scene',$recipe ,'--initial-camera') + $eye) -WorkingDirectory $runtimePath -PassThru -Wait -WindowStyle Normal
    if($process.ExitCode) {throw "Editor exited with code $($process.ExitCode)"}
}
