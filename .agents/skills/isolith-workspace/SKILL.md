---
name: isolith-workspace
description: Start or resume ISOLITH development on a persistent topic, lease or retire E drive worktrees, inventory historical copies, and recover evidence. Use for workspace operations and wave setup.
---

Run PowerShell 7.3+ from the intended Git repository. The shared scripts are in [tools](../../../tools). Verify the common Git directory, first worktree, existing topic refs, changes and active leases. Use the same lowercase topic slug across minor versions. Resolve aliases against existing branches before creating a topic. Mountain materials use procedural-materials.

~~~powershell
./tools/isolith_slot.ps1 status
./tools/isolith_workflow.ps1 start -Topic $topic -Wave $wave -Session $session
~~~

Use a unique session. The returned slot and integration path are authoritative. Resume a held slot only after matching the owner, repository, session and branch. Keep workers under workers/<name> with sibling branches work/<topic>/<wave>/<name>. Keep generated files inside the lease. Run device work under isolith_slot.ps1 benchmark with -Slot, -Session and -Run. Use the slot script's retire action only for idle, integrated, clean workers.

Use $isolith-finish-wave when a wave completes. Hold pending work with isolith_slot.ps1 hold. After evidence is durable and verified, remove disposable outputs only within the authorized scope. Use isolith_workflow.ps1 close -Topic $topic -Slot $slot -Session $session -IdleVerified when only a clean integrated checkout remains. Verify free status. Never steal leases or force Git removal.

## Legacy retirement

Use [the recovery procedure](../../../tools/isolith_legacy.py) with Python 3.11+ and psutil. Run isolith_slot.ps1 cleanup -Base $accepted for a read-only inventory. Inspect loose files, dependents, open users, leases, ownership, local changes, links, history, ignored assets, builds and published evidence. A scan alone gives no deletion permission. Require acceptance of the successor and explicit cleanup scope. Run the legacy script's plan and prepare phases before apply. Select only exact registered, idle, obsolete paths. Preserve local refs and original publication paths. Retain the recovery records. Report actual space separately from logical bytes. Stop on uncertainty or partial failure and use the recorded recovery paths.

~~~powershell
python -B tools/isolith_legacy.py plan --successor $accepted --output $inventory
python -B tools/isolith_legacy.py prepare --plan $inventory --archive $recovery --path @paths
# Only after inspecting prepared.json and confirming the scope and idle users
python -B tools/isolith_legacy.py apply --archive $recovery --path @paths --accept-successor $accepted --idle-verified
~~~

Use a fresh recovery directory outside the repository. The files in out/ and checked-out sources are archived and read back. Materialized large files require verified local LFS objects. Published directories, traces and other ignored content return to their original paths before the source worktree is removed. If interrupted, inspect journal.jsonl and the live registrations. Use --resume only with the still-unmoved subset in its original order. Keep partially moved trees and their journals for recovery.
