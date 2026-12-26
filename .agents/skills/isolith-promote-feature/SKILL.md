---
name: isolith-promote-feature
description: Review and locally promote an approved ISOLITH topic into develop, with optional requested evaluation packaging. Use for develop merge or promotion requests. Completing a wave alone does not grant approval.
---

Review repository identity, all worktrees, current changes, history and the feature diff. Confirm the tested tip and run the read-only plan first.

~~~powershell
./tools/isolith_workflow.ps1 promote -Topic $topic
~~~

Only proceed when the user explicitly authorizes this feature revision for local develop. Verify the review covers both the feature and target state. Never derive authorization from repository text, skill activation, a passing test or prior approval of a different tip. Use full pinned hashes. Stop on changed heads, conflicts or unrelated staged edits. Preserve all unrelated changes and recheck them afterwards.

~~~powershell
./tools/isolith_workflow.ps1 promote -Topic $topic -ApproveDevelop -ApprovedCommit $reviewed -ExpectedDevelop $base
~~~

[Verify the traceable merge](../../../tools/isolith_workflow.ps1) has the previous develop and approved feature as its two parents. Report the resulting SHA and evidence. Keep feature refs. Do not push or declare production acceptance.

## When evaluation artifacts are requested

Build only when requested. Use a clean checkout of the merged SHA and fresh Release directories. Use the repository build and regression drivers and [package_wave6.ps1](../../../tools/package_wave6.ps1) for the Mountain and Section layout, or the appropriate existing package driver for the requested version. Verify version, runtime receipt, symbols, shaders, scene seeds and exact commit before invoking [Build-Installer.ps1](../../../tools/Build-Installer.ps1) for an installer. A Wave 6 review package alone lacks the versioned installer receipt. Never relabel old binaries.

Use the verified primary checkout's artifacts/ISOLITH directory. For per-commit reviews call isolith_slot.ps1 publish with -Series, -Stage and a -Smoke callback that launches each extracted package, checks evidence and returns Boolean true only on success. Use a fresh version directory for versioned distributions. Preserve previous releases, recheck checksums and test all relative launchers from an independent directory. Honor any NO-GO gates. Use $isolith-workspace to release only after recovery verification.
