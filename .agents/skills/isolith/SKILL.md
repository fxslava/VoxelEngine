---
name: isolith
description: Manage ISOLITH worktrees, shared inputs, native DX12 development and delivery.
---
Inspect worktrees, status, ancestry and slot status before leasing. Keep integration requests Git-only unless builds or tests were requested.

* Development (default) uses private binaries, runtime DLLs, shaders, a verified map and launchers. Never stage a distribution.
* Evaluation requires an explicit request for a portable build.
* Release requires an explicit request for installer, archives and qualification.

Use PowerShell 7.3+ from a checkout. Acquire the verified base per AGENTS.md. Run tools/isolith_slot.ps1 checkout -Slot $slot -Session $session for integration and repeat with -Worker $name for each isolated worker. Set TMP and TEMP inside the lease. Never use a global smudge setting. Use the same Python 3.12 environment for the following commands inside each development checkout.

    python -B tools/isolith_dev.py
    $inputs=Get-Content out/dev/src/editor/inputs.json -Raw | ConvertFrom-Json
    ./tools/isolith_build.ps1 -Icon $inputs.assets.'assets/branding/ISOLITH.ico'.source -Sources $pinnedSources
    ./out/dev/src/editor/LaunchCanyon.cmd

Sources is optional. Use only a matching read-only FetchContent cache of *-src directories, never a shared build directory. Re-resolve on revision or asset changes. The resolver checks Git blobs against primary files, and hashes LFS content against the checkout commit, falling back to the common object store. Missing inputs fail closed. Keep mapped files immutable. Scene saves go to private runtime paths. Keep recovery terrain.base with its terrain.delta and retain the referenced source. Explicit saves export standalone snapshots. No links are required.

Serialize measurements with isolith_slot.ps1 benchmark and pause builds. Hold the lease through acceptance.
