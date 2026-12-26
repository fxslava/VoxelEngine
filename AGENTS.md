# ISOLITH repository workflow

Automatically use the repository-local Codex skills below whenever the corresponding work begins, including follow-up messages within a wave. Read the indicated SKILL.md before making changes. No explicit skill invocation is needed.

- [$isolith-workspace](.agents/skills/isolith-workspace/SKILL.md) owns new or resumed topic work, slot leasing, worktree setup, inventory, evidence recovery and retirement.
- [$isolith-finish-wave](.agents/skills/isolith-finish-wave/SKILL.md) runs automatically after a wave passes its required checks. Integrate the exact tested commit into the persistent topic branch before reporting completion.
- [$isolith-promote-feature](.agents/skills/isolith-promote-feature/SKILL.md) plans promotion when requested. A local develop merge always requires explicit user approval for the reviewed feature revision. Approval to finish, review, publish or clean up does not authorize a develop merge. Never push without separate authorization.

## Branches and leases

Use one long-lived feature/<topic> per development topic across all minor waves. For example, all procedural material follow-ups use feature/procedural-materials. Preserve earlier branch names as historical refs. A wave number belongs in work/<topic>/<wave>/integration and its sibling workers. Resolve the topic from existing branches and project context. Never fork a new feature for a new minor release. Integrate independent feature advances on the wave branch and rerun checks. Do not force updates.

Run PowerShell 7.3+ from the verified primary Git checkout. Check git worktree list, ancestry and local modifications first. Preserve unrelated work. Use tools/isolith_workflow.ps1 and tools/isolith_slot.ps1. The repository hosting these tools may be ahead of the target branch. Run the scripts from that checkout and operate on the returned integration path. Do not merge workflow code into an engine wave implicitly.

Reuse E:\ISOLITH\Slots\S01 through S04. Each sibling lease file records its owner, session, repository, branch, base and state. Isolate other agents in workers/<name>. Keep temporary builds, caches and captures inside the slot. Serialize adapter access with the benchmark action. Never steal an uncertain lease. Use -Root overrides only in disposable tests.

## Publication and recovery

Use the verified primary checkout's artifacts/ISOLITH area. Preserve every prior publication. For new per-commit review packages supply -Series to the slot publisher. The old unqualified Wave 6 command preserves the historical C:\VoxelEngine path. Require successful extracted-package smoke tests and final hashes before advancing a pointer. Use the existing packaging drivers. No build, installer execution or publication is implied by workflow-only tasks.

Hold pending work. Retire only merged, idle, verified workers. Close slots after verified evidence recovery. Use the legacy inventory and recovery commands in $isolith-workspace for older directories. Acceptance of a successor and explicit cleanup scope are both required. Check ownership, retained history, dependencies, local files, links and active users again before removal. Preserve published artifacts, unique assets and engineering evidence. Never force-remove, traverse junctions, delete unrelated paths or discard refs. Use Git worktree removal for registered checkouts.

## Workflow regression tests

From the repository root, run tools/test_isolith_slot.ps1 -FixtureParent <temporary-directory>, tools/test_isolith_workflow.ps1 -FixtureParent <temporary-directory>, tools/test_isolith_review.ps1 -FixtureParent <temporary-directory> and python -B tools/test_isolith_legacy.py. All use disposable repositories. These tests require no editor or GPU builds.
