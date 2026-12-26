---
name: isolith-finish-wave
description: Complete a tested ISOLITH wave by automatically integrating its exact validated tip into the shared feature branch. Use at wave completion, including minor follow-ups and before holding or releasing a slot.
---

Verify scope, integrate workers, review outstanding changes and run the wave's required checks. Keep failed or incomplete work on its lease. Record exact commands, results, unresolved gates and the full tested Git commit. Pass that recorded SHA only after tests pass. Do not infer completion from an idle agent or an existing binary.

~~~powershell
./tools/isolith_workflow.ps1 finish -Topic $topic -Slot $slot -Session $session -ValidatedCommit $tested
~~~

[The finisher](../../../tools/isolith_workflow.ps1) checks lease ownership, topic, integration branch, clean checkout and ancestry. Run it automatically for completed waves without requesting a separate feature merge approval. It advances feature/<topic> and leaves develop alone. If the feature moved independently, reconcile the new feature tip on the wave integration branch and repeat validation before retrying. Never reset a shared branch or invent a minor-version feature.

Verify the result contains the tested SHA. Record the before and after commits with validation evidence. Preserve the integration branch, publish only requested deliverables and use $isolith-workspace for hold or cleanup. A request to review a feature does not authorize promotion.

When a Mountain review package was requested and both Release outputs were built from this exact commit, run [isolith_review.ps1](../../../tools/isolith_review.ps1) with -Slot, -Session, -Series, -ValidatedCommit, -Mountain, -Field and -Section. It reuses package_wave6.ps1, executes validation on extracted packages and publishes under the primary repository. Keep its temporary stage and proofs until recovery is verified.
