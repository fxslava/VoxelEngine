#requires -Version 7.3
param([Parameter(Mandatory)][string]$Destination,[string]$Inputs)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$target=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if(Test-Path -LiteralPath $target){throw 'Use an empty, new staging path'}
if(!$Inputs){
    $primary=(git -C $root worktree list --porcelain | Select-Object -First 1).Substring(9)
    $Inputs=Join-Path $primary 'distribution-inputs'
}
$Inputs=(Resolve-Path -LiteralPath $Inputs).Path
if(git -C $root status --porcelain){throw 'Use a clean deployment checkout'}
foreach($mode in 'dx','cu'){
    $cache=Get-Content "$root/out/w4-$mode/CMakeCache.txt"
    $version=($cache -match '^CMAKE_PROJECT_VERSION:STATIC=')[0].Split('=')[1]
    foreach($exe in Get-ChildItem "$root/out/w4-$mode/src/editor/*.exe"){
        if($exe.VersionInfo.ProductVersion -ne $version){throw "Incorrect product version $exe"}
    }
}
& "$PSScriptRoot/package_wave4.ps1" -Destination $target
python -B "$PSScriptRoot/distribution.py" assemble $target $Inputs
if($LASTEXITCODE){throw 'Release packaging failed'}
