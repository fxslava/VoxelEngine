#requires -Version 7.3
# Use the actual Mountain assembler with synthetic binary inputs and a local
# substitute for device execution. This fixture never launches an editor.
param([string]$FixtureParent=$env:TEMP)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$flow=Join-Path $PSScriptRoot 'isolith_workflow.ps1'
$review=Join-Path $PSScriptRoot 'isolith_review.ps1'
$tmp=Join-Path (Resolve-Path $FixtureParent).Path "review-$([guid]::NewGuid())"
$repo=Join-Path $tmp repo
$root=Join-Path $tmp slots
[void](New-Item "$repo/tools" -ItemType Directory)
Copy-Item "$PSScriptRoot/package_wave6.ps1","$PSScriptRoot/w6_route.json" "$repo/tools"
@'
param($Destination,$Mountain)
foreach($edition in 'Portable','DX12'){
 $pkg="$Destination/$edition"
 foreach($dir in 'config','assets/scenes','shaders'){[void](New-Item "$pkg/$dir" -ItemType Directory)}
 Copy-Item $Mountain "$pkg/assets/scenes/MountainVirtual.scene"
 if($edition -eq 'Portable'){'test'|Set-Content "$pkg/shaders/w6Material.ptx"}
 @{revision=(git rev-parse HEAD);sha256=@{}}|ConvertTo-Json|Set-Content "$pkg/config/wave4.json"
}
'@|Set-Content "$repo/tools/package_wave4.ps1"
@'
param($Package,$Backend,$Proof,$Scene)
$ErrorActionPreference='Stop'
if(!(Test-Path "$Package/assets/scenes/$Scene.scene")){throw 'Missing scene'}
if((Get-Content "$Package/assets/scenes/Mountain.w6f") -ne 'fixture'){throw 'Missing field'}
if((Test-Path "$Package/shaders/w6Material.ptx") -ne ($Backend -eq 'cuda')){throw 'Wrong edition'}
"$Backend $Scene" | Set-Content "$Proof.txt"
'@|Set-Content "$repo/tools/validate_wave6.ps1"
Push-Location $repo
try{
 git init -q -b develop
 git config user.name Fixture
 git config user.email fixture@example.invalid
 'artifacts/'|Set-Content .gitignore
 git add .
 git commit -qm base
 $session='fixture'
 $wave=& $flow start -Root $root -Topic mountain -Wave 1 -Session $session
 $lease=@{Slot=$wave.slot;Root=$root;Session=$session}
 'fixture'|Set-Content "$($wave.path)/source"
 git -C $wave.path add source
 git -C $wave.path commit -qm wave
 $tip=git -C $wave.path rev-parse HEAD
 $id='0123456789abcdef'
 [void](New-Item "$tmp/Section.layers/$id" -ItemType Directory)
 $blob="$tmp/Section.layers/$id/terrain.vta"
 'terrain'|Set-Content $blob
 @{voxelSnapshot=@{id=$id;files=@{'terrain.vta'=@{bytes=(Get-Item $blob).Length}}}}|ConvertTo-Json -Depth 6|Set-Content "$tmp/Section.scene"
 'mountain'|Set-Content "$tmp/Mountain.scene"
 'fixture'|Set-Content "$tmp/Mountain.w6f"
 $params=@{Series='Review';ValidatedCommit=$tip;Mountain="$tmp/Mountain.scene";Field="$tmp/Mountain.w6f";Section="$tmp/Section.scene"}
 $refused=$false
 try{& $review @lease @params}catch{if($_.Exception.Message -notmatch 'Finish this wave'){throw};$refused=$true}
 if(!$refused){throw 'Unfinished wave was packaged'}
 & $flow finish @lease -Topic mountain -ValidatedCommit $tip | Out-Null
 & $review @lease @params | Out-Null
 $pointer=Get-Content artifacts/ISOLITH/Review/latest.json -Raw|ConvertFrom-Json
 if($pointer.commit -ne $tip){throw 'Wrong publication'}
 $proofs=Get-ChildItem artifacts/ISOLITH/Review -Recurse -Filter '*-*.txt'|ForEach-Object {Get-Content $_.FullName}
 if(Compare-Object @('cuda MountainVirtual','cuda Section','dx12 MountainVirtual','dx12 Section') $proofs){throw 'Missing smoke proof'}
 $stage=Get-ChildItem "$root/$($wave.slot)" -Directory -Filter 'review-*'
 Move-Item -LiteralPath $stage.FullName -Destination "$tmp/stage"
 & $flow close @lease -Topic mountain -IdleVerified
 "PASS package_wave6 assembly, four simulated smoke checks, verified publication and release in $tmp"
}finally{Pop-Location}
