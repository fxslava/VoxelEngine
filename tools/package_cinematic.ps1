#requires -Version 7.3
param([Parameter(Mandatory)][string]$Destination,[string]$Inputs,[string]$VerifiedInputs,
      [string]$DxBuild='out/w4-dx',[string]$CudaBuild='out/w4-cu')
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$target=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if(Test-Path -LiteralPath $target){throw 'Use an empty, new staging path'}
if($Inputs -and $VerifiedInputs){throw 'Specify either -VerifiedInputs or a legacy -Inputs directory'}
if(!$Inputs -and !$VerifiedInputs){ $VerifiedInputs=Join-Path $root 'out/dev/src/editor/inputs.json' }
$inputPath=if($VerifiedInputs){$VerifiedInputs}else{$Inputs}
$inputPath=(Resolve-Path -LiteralPath $inputPath).Path
$state=git -C $root status --porcelain
if($LASTEXITCODE -or $state){throw 'Use a clean deployment checkout'}
$DxBuild=(Resolve-Path -LiteralPath $DxBuild).Path
$CudaBuild=(Resolve-Path -LiteralPath $CudaBuild).Path
foreach($build in $DxBuild,$CudaBuild){
    $cache=Get-Content "$build/CMakeCache.txt"
    $version=($cache -match '^CMAKE_PROJECT_VERSION:STATIC=')[0].Split('=')[1]
    foreach($exe in Get-ChildItem "$build/src/editor/*.exe"){
        if($exe.VersionInfo.ProductVersion -ne $version){throw "Incorrect product version $exe"}
    }
}
$options=@{ Destination=$target; DxBuild=$DxBuild; CudaBuild=$CudaBuild }
if($VerifiedInputs){ $options.VerifiedInputs=$inputPath }
& "$PSScriptRoot/package_wave4.ps1" @options
python -B "$PSScriptRoot/distribution.py" assemble $target $inputPath $DxBuild $CudaBuild
if($LASTEXITCODE){throw 'Release packaging failed'}
