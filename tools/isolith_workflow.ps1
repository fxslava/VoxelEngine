#requires -Version 7.3
[CmdletBinding()]
param(
    [Parameter(Position=0,Mandatory)][ValidateSet('start','finish','promote','close')][string]$Action,
    [Parameter(Mandatory)][string]$Topic,
    [ValidatePattern('^[0-9]+(\.[0-9]+)*$')][string]$Wave,
    [ValidatePattern('^S0[1-4]$')][string]$Slot,
    [string]$Session, [string]$ValidatedCommit, [switch]$IdleVerified,
    [switch]$ApproveDevelop, [string]$ApprovedCommit, [string]$ExpectedDevelop,
    [string]$Root='E:\ISOLITH\Slots'
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
if ($Topic -cnotmatch '^[a-z][a-z0-9]*(-[a-z0-9]+)*$' -or
    $Topic -match '(^|-)(wave|v|release)-?\d+(-\d+)*($|-)|-\d+(-\d+)*$') {
    throw 'Use a lowercase, version-independent topic slug'
}
$slotTool=Join-Path $PSScriptRoot 'isolith_slot.ps1'
function Invoke-WorkflowGit {
    $out=git --no-optional-locks @args
    if ($LASTEXITCODE) {throw "Git operation failed ($args)"}
    $out
}
function Get-TopicCheckout([string]$Ref) {
    $path=$null
    foreach($line in Invoke-WorkflowGit worktree list --porcelain) {
        if ($line.StartsWith('worktree ')) {$path=$line.Substring(9)}
        if ($line -ceq "branch $Ref") {return $path}
    }
}
function Assert-AvailableCheckout([string]$Directory,[string]$Ref,[string]$Tip) {
    if ((Invoke-WorkflowGit -C $Directory symbolic-ref HEAD) -cne $Ref -or
        (Invoke-WorkflowGit -C $Directory rev-parse HEAD) -ne $Tip -or
        (Invoke-WorkflowGit -C $Directory rev-parse --path-format=absolute --git-common-dir) -ne $common) {
        throw 'Checkout identity changed'
    }
    foreach($marker in 'MERGE_HEAD','CHERRY_PICK_HEAD','REVERT_HEAD','rebase-apply','rebase-merge','index.lock'){
        $path=Invoke-WorkflowGit -C $Directory rev-parse --path-format=absolute --git-path $marker
        if(Test-Path -LiteralPath $path){throw "Existing Git operation $marker"}
    }
    if(Invoke-WorkflowGit -C $Directory diff --cached --name-only){throw 'Preserve staged changes before merging'}
}
function Start-TopicWave {
    if(!$Wave -or !$Session){throw 'Wave and session required'}
    $branch="work/$Topic/$Wave/integration"
    $refs=@(Invoke-WorkflowGit for-each-ref '--format=%(refname)' refs/heads)
    if($refs -contains "refs/heads/$branch"){throw 'Wave exists. Resume its lease or use a new wave number'}
    if($refs -notcontains $feature){
        Invoke-WorkflowGit branch --no-track "feature/$Topic" $developTip
    }
    $baseTip=Invoke-WorkflowGit rev-parse --verify $feature
    # Carry accepted release metadata forward when develop already contains the topic.
    git merge-base --is-ancestor $baseTip $developTip
    if($LASTEXITCODE -gt 1){throw 'Ancestry check failed'}
    $start=if(!$LASTEXITCODE){$developTip}else{$baseTip}
    $opts=@{Root=$Root;Session=$Session;Topic=$Topic;Wave=$Wave;Base=$start;Branch=$branch}
    if($Slot){$opts.Slot=$Slot}
    $dir=& $slotTool acquire @opts
    $id=Split-Path $dir -Leaf
    try {
        Invoke-WorkflowGit worktree add --quiet -b $branch "$dir/integration" $start
    } catch {
        if(Get-ChildItem -LiteralPath $dir -Force){
            & $slotTool hold -Root $Root -Slot $id -Session $Session
        }else{
            & $slotTool release -Root $Root -Slot $id -Session $Session -IdleVerified
        }
        throw
    }
    [pscustomobject]@{slot=$id;path="$dir/integration";feature=$feature;branch=$branch;base=$start}
}
function Complete-TopicWave($Record,[string]$Directory) {
    if($Record.topic -cne $Topic -or $Record.branch -cne "work/$Topic/$($Record.wave)/integration"){
        throw 'Wrong topic or lease'
    }
    $tree=Join-Path $Directory integration
    $tip=Invoke-WorkflowGit -C $tree rev-parse HEAD
    if($ValidatedCommit -cne $tip){throw 'Require the full validated integration commit'}
    Assert-AvailableCheckout $tree "refs/heads/$($Record.branch)" $tip
    if(Invoke-WorkflowGit -C $tree status --porcelain -uall){throw 'Dirty integration'}
    Invoke-WorkflowGit merge-base --is-ancestor $Record.base $tip
    $before=Invoke-WorkflowGit rev-parse --verify $feature
    git merge-base --is-ancestor $tip $before
    if($LASTEXITCODE -eq 1){
        # A divergent topic must be reconciled and validated on the integration branch first.
        Invoke-WorkflowGit merge-base --is-ancestor $before $tip
        $checkout=Get-TopicCheckout $feature
        if($checkout){
            Assert-AvailableCheckout $checkout $feature $before
            Invoke-WorkflowGit -C $checkout merge --no-overwrite-ignore --ff-only $tip | Out-Host
        }else{
            Invoke-WorkflowGit update-ref -m "Finish $($Record.branch)" $feature $tip $before
        }
    }elseif($LASTEXITCODE){throw 'Ancestry check failed'}
    Invoke-WorkflowGit merge-base --is-ancestor $tip $feature
    [pscustomobject]@{wave=$Record.wave;validated=$tip;feature=$feature;previous=$before;result=(Invoke-WorkflowGit rev-parse $feature)}
}
function Invoke-FeaturePromotion {
    $source=Invoke-WorkflowGit rev-parse --verify $feature
    $target='refs/heads/develop'
    $plan=[ordered]@{feature=$feature;approvedCommit=$source;expectedDevelop=$developTip;merged=$false}
    if(!$ApproveDevelop){
        if($ApprovedCommit -or $ExpectedDevelop){throw 'Explicit approval required'}
        return [pscustomobject]$plan
    }
    if($ApprovedCommit -cne $source -or $ExpectedDevelop -cne $developTip){
        throw 'Explicit approval must match full feature and develop commits'
    }
    git merge-base --is-ancestor $source $developTip
    if(!$LASTEXITCODE){return [pscustomobject]$plan}
    if($LASTEXITCODE -ne 1){throw 'Ancestry check failed'}
    $tree=Invoke-WorkflowGit merge-tree --write-tree $developTip $source
    $message="Merge feature/$Topic into develop for local evaluation"
    $receipt="User-approved feature $source on develop $developTip. No production authorization."
    $checkout=Get-TopicCheckout $target
    if((Invoke-WorkflowGit rev-parse $feature) -ne $source){throw 'Feature advanced'}
    if($checkout){
        $primary=(Invoke-WorkflowGit worktree list --porcelain | Select-Object -First 1).Substring(9)
        if($primary -ne $checkout){throw 'Develop is in another worktree'}
        Assert-AvailableCheckout $checkout $target $developTip
        Invoke-WorkflowGit -C $checkout merge --no-ff --no-overwrite-ignore -m $message -m $receipt $source | Out-Host
    }else{
        # No checkout to update. Publish the exact conflict-free tree with an atomic ref guard.
        $commit=Invoke-WorkflowGit commit-tree $tree -p $developTip -p $source -m $message -m $receipt
        if(Get-TopicCheckout $target){throw 'Develop checkout changed'}
        Invoke-WorkflowGit update-ref -m $message $target $commit $developTip
    }
    $result=Invoke-WorkflowGit rev-parse $target
    if((Invoke-WorkflowGit log -1 '--format=%P' $result) -ne "$developTip $source" -or
       (Invoke-WorkflowGit rev-parse "$result^{tree}") -ne $tree){throw 'Inspect unexpected merge result'}
    $plan.merged=$true
    $plan.result=$result
    [pscustomobject]$plan
}
$common=Invoke-WorkflowGit rev-parse --path-format=absolute --git-common-dir
$feature="refs/heads/feature/$Topic"
$lock=[IO.File]::Open("$common/isolith-workflow.lock",'OpenOrCreate','ReadWrite','None')
try{
    $developTip=Invoke-WorkflowGit rev-parse --verify refs/heads/develop
    switch($Action){
        'start' { Start-TopicWave }
        'finish' {
            & $slotTool operate -Topic $Topic -Root $Root -Slot $Slot -Session $Session -Run {
                param($Record,$Directory)
                Complete-TopicWave $Record $Directory
            }
        }
        'close' { & $slotTool close -Root $Root -Slot $Slot -Session $Session -Topic $Topic -IdleVerified:$IdleVerified }
        'promote' { Invoke-FeaturePromotion }
    }
}finally{$lock.Dispose()}
