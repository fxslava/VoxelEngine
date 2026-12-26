#requires -Version 7.3
# Exercise real Git and slot tools. No builds, external remotes or real slot paths.
param([string]$FixtureParent=$env:TEMP)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$workflow=Join-Path $PSScriptRoot 'isolith_workflow.ps1'
$manager=Join-Path $PSScriptRoot 'isolith_slot.ps1'
$fixture=Join-Path (Resolve-Path $FixtureParent).Path "workflow-$([guid]::NewGuid())"
$repo=Join-Path $fixture primary
$root=Join-Path $fixture slots
$topic='procedural-materials'
$ctx=@{Topic=$topic;Root=$root}
function Assert-Workflow([bool]$Condition,[string]$Label) {
    if(!$Condition){throw "FAILED $Label"}
    "PASS $Label"
}
function Assert-Rejected([scriptblock]$Operation,[string]$Reason) {
    $refs=git rev-parse develop "feature/$topic"
    $failure=$null
    try { $null=& $Operation } catch { $failure=$_.Exception.Message }
    if(!$failure -or $failure -notmatch $Reason){throw "Expected $Reason. Got $failure"}
    Assert-Workflow (!(Compare-Object $refs (git rev-parse develop "feature/$topic"))) "Rejected $Reason"
}
[void](New-Item $repo -ItemType Directory)
Push-Location $repo
try {
    git init -q -b develop
    git config user.name Fixture
    git config user.email fixture@example.invalid
    git config commit.gpgsign false
    'original' |Set-Content user.txt
    '*.tmp','artifacts/' |Set-Content .gitignore
    git add user.txt .gitignore
    git commit -qm base
    $base=$tip=git rev-parse HEAD
    foreach($version in '6','6.1','6.2'){
        $session="fixture-$version"
        $wave=& $workflow start @ctx -Wave $version -Session $session
        Assert-Workflow ($wave.slot -eq 'S01' -and $wave.base -eq $tip) "Wave $version inherits the topic and reuses S01"
        $lease=@{Slot=$wave.slot;Session=$session}
        $tree=$wave.path
        $dir=Split-Path $tree -Parent
        $worker=Join-Path $dir workers/worker
        git worktree add -q -b "work/$topic/$version/worker" $worker $wave.base
        $version | Set-Content "$worker/rock"
        git -C $worker add rock
        git -C $worker commit -qm rock
        git -C $tree merge -q --ff-only "work/$topic/$version/worker"
        & $manager retire -Root $root @lease -Worker worker -IdleVerified
        $tip=git -C $tree rev-parse HEAD
        Assert-Rejected {& $workflow finish @ctx @lease -ValidatedCommit $base} 'validated integration'
        Assert-Rejected {& $workflow finish @ctx -Slot S01 -Session wrong -ValidatedCommit $tip} 'foreign lease'
        Assert-Rejected {& $workflow close @ctx @lease -IdleVerified} 'merge-base'
        'local'|Set-Content "$tree/local"
        Assert-Rejected {& $workflow finish @ctx @lease -ValidatedCommit $tip} 'Dirty integration'
        Move-Item "$tree/local" "$fixture/local-$version"
        Assert-Workflow ((Get-Content "$tree/rock") -eq $version) 'Fixture content matches'
        & $manager hold @lease -Root $root
        $done=& $workflow finish @ctx @lease -ValidatedCommit $tip
        $again=& $workflow finish @ctx @lease -ValidatedCommit $tip
        Assert-Workflow ($done.result -eq $tip -and $again.result -eq $tip -and
            (git rev-parse develop) -eq $base) 'Idempotent feature advance isolated from develop'
        if($version -eq '6.2'){
            # Exercise the two-ZIP publisher with a tiny executable fixture.
            $stagePath=Join-Path $dir stage
            [void](New-Item $stagePath -ItemType Directory)
            foreach($edition in 'Portable','DX12'){
                $pkg=New-Item "$stagePath/$edition" -ItemType Directory
                "'$edition'"|Set-Content "$pkg/launch.ps1"
                [IO.Compression.ZipFile]::CreateFromDirectory($pkg.FullName,"$stagePath/$edition.zip")
            }
            $pub=@{Root=$root;Stage=$stagePath;Series='Fixture'}
            Assert-Rejected {& $manager publish @lease @pub -Smoke {$false}} 'Smoke'
            Assert-Workflow (!(Test-Path artifacts/ISOLITH/Fixture/latest.json)) 'Failed smoke leaves no pointer'
            & $manager publish @lease @pub -Smoke {
                param($folder,$archive)
                (& "$folder/launch.ps1") -eq [IO.Path]::GetFileNameWithoutExtension($archive)
            } | Out-Null
            $pointer=Get-Content artifacts/ISOLITH/Fixture/latest.json -Raw|ConvertFrom-Json
            Assert-Workflow ($pointer.commit -eq $tip -and $pointer.sha256 -eq
                (Get-FileHash "artifacts/ISOLITH/Fixture/$($pointer.manifest)").Hash) 'Verified primary publication'
            Assert-Rejected {& $manager publish @lease @pub -Smoke {$true}} 'already published'
            Assert-Rejected {& $workflow close @ctx @lease -IdleVerified} 'Archive outputs'
            Move-Item $stagePath "$fixture/verified-stage"
        }
        Assert-Rejected {& $workflow close @ctx @lease} 'idle'
        & $workflow close @ctx @lease -IdleVerified
        Assert-Workflow ((& $manager status -Root $root -Slot S01).state -eq 'free') 'Lease released'
    }
    Assert-Rejected {& $workflow start -Topic rocks-wave6 -Wave 6 -Session bad -Root $root} 'topic slug'
    $plan=& $workflow promote @ctx
    Assert-Workflow (!$plan.merged -and $plan.approvedCommit -eq $tip -and $plan.expectedDevelop -eq $base) 'Read-only promotion'
    $approval=@{ApprovedCommit=$tip;ExpectedDevelop=$base}
    Assert-Rejected {& $workflow promote @ctx @approval} 'Explicit approval'
    Assert-Rejected {& $workflow promote @ctx -ApproveDevelop -ApprovedCommit $base -ExpectedDevelop $base} 'full feature'
    Assert-Rejected {& $workflow promote @ctx -ApproveDevelop -ApprovedCommit $tip -ExpectedDevelop $tip} 'full feature'
    'private edit'|Add-Content user.txt
    git add user.txt
    Assert-Rejected {& $workflow promote @ctx @approval -ApproveDevelop} 'staged'
    git restore --staged user.txt
    $hash=(Get-FileHash user.txt).Hash
    $promoted=& $workflow promote @ctx @approval -ApproveDevelop
    Assert-Workflow ($promoted.merged -and (git log -1 '--format=%P') -eq "$base $tip" -and
        (git rev-parse "feature/$topic") -eq $tip -and (Get-FileHash user.txt).Hash -eq $hash) 'Approved two-parent merge preserves edits'
    # Develop need not be checked out. Two simultaneous minor versions must reconcile.
    git switch -q -c control
    $left=& $workflow start @ctx -Session left -Wave 6.3
    $right=& $workflow start @ctx -Session right -Wave 6.4
    foreach($w in $left,$right){
        $w.slot|Set-Content "$($w.path)/$($w.slot)"
        git -C $w.path add $w.slot
        git -C $w.path commit -qm $w.slot
    }
    $leftTip=git -C $left.path rev-parse HEAD
    $rightTip=git -C $right.path rev-parse HEAD
    & $workflow finish @ctx -Slot $left.slot -Session left -ValidatedCommit $leftTip|Out-Null
    Assert-Rejected {& $workflow finish @ctx -Slot $right.slot -Session right -ValidatedCommit $rightTip} 'merge-base'
    git -C $right.path merge --no-edit -q $leftTip
    $merged=git -C $right.path rev-parse HEAD
    & $workflow finish @ctx -Slot $right.slot -Session right -ValidatedCommit $merged|Out-Null
    & $workflow close @ctx -Slot $left.slot -Session left -IdleVerified
    & $workflow close @ctx -Slot $right.slot -Session right -IdleVerified
    $old=git rev-parse develop
    $end=& $workflow promote @ctx -ApprovedCommit $merged -ExpectedDevelop $old -ApproveDevelop
    Assert-Workflow ($end.merged -and (git log -1 '--format=%P' develop) -eq "$old $merged" -and
        (git branch --show-current) -eq 'control' -and (Get-FileHash user.txt).Hash -eq $hash) 'Reconciled waves promote with no checkout change'
    "PASS disposable workflow in $fixture"
} finally { Pop-Location }
